# -*- coding: utf-8 -*-
"""数字手语第二轮候选训练：平衡采样、温和增强和分层学习率。

候选权重单独保存，不覆盖 10.train_csl_number.py 的基线模型。
"""

import importlib.util
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
BASELINE_SCRIPT = ROOT / '10.train_csl_number.py'
spec = importlib.util.spec_from_file_location('csl_number_baseline', BASELINE_SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

DATA_DIR = ROOT / 'csl_number_images_split'
MODEL_PATH = ROOT / 'models' / 'csl_number_candidate.pth'
IMG_SIZE = 128
BATCH_SIZE = 64
NUM_EPOCHS = 16
BACKBONE_LR = 0.00005
HEAD_LR = 0.0005
NUM_WORKERS = 0

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(8),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.90, 1.0), ratio=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.10, contrast=0.10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def build_loaders():
    train_dataset = datasets.ImageFolder(
        DATA_DIR / 'train', transform=train_transform,
        loader=baseline.pil_loader_rgb, is_valid_file=baseline.is_valid_image)
    test_dataset = datasets.ImageFolder(
        DATA_DIR / 'test', transform=val_transform,
        loader=baseline.pil_loader_rgb, is_valid_file=baseline.is_valid_image)
    if train_dataset.classes != test_dataset.classes:
        raise RuntimeError('训练集与测试集类别不一致')

    class_counts = np.bincount(train_dataset.targets, minlength=len(train_dataset.classes))
    sample_weights = 1.0 / class_counts[np.asarray(train_dataset.targets)]
    sampler = WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_dataset), replacement=True)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS)
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS)
    return train_dataset, test_dataset, train_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    progress = tqdm(loader, desc='Epoch %d/%d' % (epoch, NUM_EPOCHS), ncols=90)
    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
        progress.set_postfix(loss='%.3f' % (running_loss / total),
                             acc='%.3f' % (correct / total))
    return running_loss / total, correct / total


def main():
    if not DATA_DIR.is_dir():
        raise RuntimeError('请先运行 9.prepare_csl_number_data.py')
    MODEL_PATH.parent.mkdir(exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset, test_dataset, train_loader, test_loader = build_loaders()
    class_names = train_dataset.classes
    print('设备：%s' % device)
    print('类别：%s' % class_names)
    print('训练%d张，测试%d张；使用类别平衡采样' % (len(train_dataset), len(test_dataset)))

    model = baseline.GestureCNN(len(class_names), pretrained=True).to(device)
    backbone_params = [
        parameter for name, parameter in model.named_parameters()
        if not name.startswith('backbone.fc')
    ]
    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': BACKBONE_LR},
        {'params': model.backbone.fc.parameters(), 'lr': HEAD_LR},
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_accuracy = 0.0
    history = []
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch)
        test_loss, test_acc, class_correct, class_total = baseline.evaluate(
            model, test_loader, criterion, device, len(class_names))
        macro_acc = float(np.mean([
            correct / max(total, 1)
            for correct, total in zip(class_correct, class_total)
        ]))
        scheduler.step()
        history.append({
            'train_loss': train_loss, 'train_acc': train_acc,
            'test_loss': test_loss, 'test_acc': test_acc,
            'macro_acc': macro_acc,
        })
        print('Epoch %d：训练损失%.4f/准确率%.4f，测试损失%.4f/准确率%.4f，宏平均%.4f' % (
            epoch, train_loss, train_acc, test_loss, test_acc, macro_acc))
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': class_names,
                'img_size': IMG_SIZE,
                'final_accuracy': best_accuracy,
                'macro_accuracy': macro_acc,
                'epochs': epoch,
                'history': history,
                'source': 'https://github.com/tz28/Chinese-number-gestures-recognition',
                'training': 'balanced sampler, horizontal flip, label smoothing, AdamW',
            }, MODEL_PATH)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    _, test_acc, class_correct, class_total = baseline.evaluate(
        model, test_loader, criterion, device, len(class_names))
    for index, name in enumerate(class_names):
        print('%s：%d/%d（%.2f%%）' % (
            name, class_correct[index], class_total[index],
            100 * class_correct[index] / max(class_total[index], 1)))
    print('最佳测试准确率：%.4f' % test_acc)
    print('候选模型已保存：%s' % MODEL_PATH)


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    main()
