# -*- coding: utf-8 -*-
"""从数字手语基线微调高层特征，针对暗光和侧向手形做候选实验。

只保存到独立候选文件；训练前先评估并保存基线，确保不会无意中丢失基线结果。
"""

import importlib.util
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
BASELINE_SCRIPT = ROOT / '10.train_csl_number.py'
spec = importlib.util.spec_from_file_location('csl_number_baseline', BASELINE_SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

DATA_DIR = ROOT / 'csl_number_images_split'
BASELINE_PATH = ROOT / 'models' / 'csl_number_model.pth'
MODEL_PATH = ROOT / 'models' / 'csl_number_candidate2.pth'
IMG_SIZE = 128
BATCH_SIZE = 64
NUM_EPOCHS = 8
NUM_WORKERS = 0

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.82, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.30, contrast=0.25, saturation=0.15),
    ], p=0.7),
    transforms.RandomGrayscale(p=0.10),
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
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS)
    return train_dataset, test_dataset, train_loader, test_loader


def macro_accuracy(class_correct, class_total):
    return float(np.mean([
        correct / max(total, 1)
        for correct, total in zip(class_correct, class_total)
    ]))


def save_checkpoint(model, class_names, accuracy, macro, epoch, history):
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'img_size': IMG_SIZE,
        'final_accuracy': accuracy,
        'macro_accuracy': macro,
        'epochs': epoch,
        'history': history,
        'source': 'https://github.com/tz28/Chinese-number-gestures-recognition',
        'training': 'baseline fine-tune, layer4 and fc, targeted class weights',
    }, MODEL_PATH)


def main():
    if not DATA_DIR.is_dir() or not BASELINE_PATH.is_file():
        raise RuntimeError('请先准备数字手语数据并训练基线模型')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset, test_dataset, train_loader, test_loader = build_loaders()
    class_names = train_dataset.classes
    print('设备：%s' % device)
    print('训练%d张，测试%d张；从基线微调 layer4/fc' % (len(train_dataset), len(test_dataset)))

    checkpoint = torch.load(BASELINE_PATH, map_location=device, weights_only=False)
    model = baseline.GestureCNN(len(class_names), pretrained=False).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith('backbone.layer4') or name.startswith('backbone.fc')

    class_counts = np.bincount(train_dataset.targets, minlength=len(class_names))
    weights = len(train_dataset) / (len(class_names) * class_counts)
    # 基线已经使用逆频率权重，仅对两个最薄弱类别适度加权。
    weights[class_names.index('数字3')] *= 1.25
    weights[class_names.index('数字5')] *= 1.10
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32).to(device))
    optimizer = optim.AdamW([
        {'params': [p for n, p in model.named_parameters()
                    if n.startswith('backbone.layer4')], 'lr': 0.00002},
        {'params': model.backbone.fc.parameters(), 'lr': 0.0001},
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    best_loss, best_accuracy, class_correct, class_total = baseline.evaluate(
        model, test_loader, criterion, device, len(class_names))
    best_macro = macro_accuracy(class_correct, class_total)
    history = []
    save_checkpoint(model, class_names, best_accuracy, best_macro, 0, history)
    print('基线：测试损失%.4f/准确率%.4f，宏平均%.4f' % (
        best_loss, best_accuracy, best_macro))

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = baseline.train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch)
        test_loss, test_acc, class_correct, class_total = baseline.evaluate(
            model, test_loader, criterion, device, len(class_names))
        macro = macro_accuracy(class_correct, class_total)
        scheduler.step()
        history.append({
            'train_loss': train_loss, 'train_acc': train_acc,
            'test_loss': test_loss, 'test_acc': test_acc, 'macro_acc': macro,
        })
        print('Epoch %d：训练损失%.4f/准确率%.4f，测试损失%.4f/准确率%.4f，宏平均%.4f' % (
            epoch, train_loss, train_acc, test_loss, test_acc, macro))
        if test_acc > best_accuracy or (test_acc == best_accuracy and macro > best_macro):
            best_accuracy, best_macro = test_acc, macro
            save_checkpoint(model, class_names, best_accuracy, best_macro, epoch, history)

    best_checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint['model_state_dict'])
    _, test_acc, class_correct, class_total = baseline.evaluate(
        model, test_loader, criterion, device, len(class_names))
    for index, name in enumerate(class_names):
        print('%s：%d/%d（%.2f%%）' % (
            name, class_correct[index], class_total[index],
            100 * class_correct[index] / max(class_total[index], 1)))
    print('最佳测试准确率：%.4f，宏平均：%.4f' % (
        test_acc, macro_accuracy(class_correct, class_total)))
    print('候选模型已保存：%s' % MODEL_PATH)


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    main()
