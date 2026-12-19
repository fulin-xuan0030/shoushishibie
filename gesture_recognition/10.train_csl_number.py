# -*- coding: utf-8 -*-
"""训练中国数字手语 0-10 分类模型，按原图分组的测试集用于评估。"""

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'csl_number_images_split'
MODEL_PATH = ROOT / 'models' / 'csl_number_model.pth'
IMG_SIZE = 128
BATCH_SIZE = 64
NUM_EPOCHS = 8
LEARNING_RATE = 0.0005
NUM_WORKERS = 0
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(10),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def pil_loader_rgb(path):
    with open(path, 'rb') as file:
        return Image.open(file).convert('RGB')


def is_valid_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        return Path(path).suffix.lower() in IMG_EXTS
    except Exception:
        return False


class GestureCNN(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, inputs):
        return self.backbone(inputs)


def build_loaders():
    train_dataset = datasets.ImageFolder(
        DATA_DIR / 'train', transform=train_transform,
        loader=pil_loader_rgb, is_valid_file=is_valid_image)
    test_dataset = datasets.ImageFolder(
        DATA_DIR / 'test', transform=val_transform,
        loader=pil_loader_rgb, is_valid_file=is_valid_image)
    if train_dataset.classes != test_dataset.classes:
        raise RuntimeError('训练集与测试集类别不一致')
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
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


def evaluate(model, loader, criterion, device, class_count):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    class_correct = [0] * class_count
    class_total = [0] * class_count
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            predictions = outputs.argmax(1)
            running_loss += loss.item() * labels.size(0)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            for target, prediction in zip(labels, predictions):
                index = int(target)
                class_total[index] += 1
                class_correct[index] += int(target == prediction)
    return running_loss / total, correct / total, class_correct, class_total


def main():
    if not DATA_DIR.is_dir():
        raise RuntimeError('请先运行 9.prepare_csl_number_data.py')
    MODEL_PATH.parent.mkdir(exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset, test_dataset, train_loader, test_loader = build_loaders()
    class_names = train_dataset.classes
    print('设备：%s' % device)
    print('类别：%s' % class_names)
    print('训练%d张，测试%d张' % (len(train_dataset), len(test_dataset)))

    model = GestureCNN(len(class_names), pretrained=True).to(device)
    class_counts = np.bincount(train_dataset.targets, minlength=len(class_names))
    weights = len(train_dataset) / (len(class_names) * class_counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(device))
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-5)

    best_accuracy = 0.0
    history = []
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch)
        test_loss, test_acc, _, _ = evaluate(
            model, test_loader, criterion, device, len(class_names))
        scheduler.step()
        history.append({'train_loss': train_loss, 'train_acc': train_acc,
                        'test_loss': test_loss, 'test_acc': test_acc})
        print('Epoch %d：训练损失%.4f/准确率%.4f，测试损失%.4f/准确率%.4f' % (
            epoch, train_loss, train_acc, test_loss, test_acc))
        if test_acc > best_accuracy:
            best_accuracy = test_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'class_names': class_names,
                'img_size': IMG_SIZE,
                'final_accuracy': best_accuracy,
                'epochs': epoch,
                'history': history,
                'source': 'https://github.com/tz28/Chinese-number-gestures-recognition',
            }, MODEL_PATH)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    _, test_acc, class_correct, class_total = evaluate(
        model, test_loader, criterion, device, len(class_names))
    for index, name in enumerate(class_names):
        print('%s：%d/%d（%.2f%%）' % (
            name, class_correct[index], class_total[index],
            100 * class_correct[index] / max(class_total[index], 1)))
    print('最佳测试准确率：%.4f' % test_acc)
    print('模型已保存：%s' % MODEL_PATH)


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    main()
