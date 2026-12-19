# -*- coding: utf-8 -*-
"""
⑧ AlexNet 模型训练与评估（与 3.train_cnn.py 的 ResNet18 做对比）

用法（必须在 gesture_recognition/ 目录下运行）：
    python 8.train_alexnet.py
    python 8.train_alexnet.py --scratch     # 不加载 ImageNet 预训练权重（离线兜底）

说明：数据集划分、数据增强、优化器与 ResNet18 保持一致；
      但输入尺寸用 AlexNet 原生的 224x224（128 时 AlexNet 明显欠拟合），
      因此这是一次「各自最优配置」的对比，而不是逐项完全对齐的对比。

输入：./gesture_images_split_v4/train、./gesture_images_split_v4/test
输出：./models/gesture_alexnet.pth             AlexNet 权重（含 class_names、img_size）
      ./training_history_alexnet.png          训练曲线
      ./compare_resnet_alexnet.png            ResNet18 vs AlexNet 对比柱状图
"""

import os
import sys
import time
import glob
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from PIL import Image
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 全局配置：与 3.train_cnn.py 完全一致，保证对比公平
# ----------------------------------------------------------------------------
DATA_DIR = './gesture_images_split_v4'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')
MODEL_DIR = './models'
MODEL_PATH = os.path.join(MODEL_DIR, 'gesture_alexnet.pth')
RESNET_MODEL_PATH = os.path.join(MODEL_DIR, 'gesture_classification_model.pth')
HISTORY_PATH = './training_history_alexnet.png'
COMPARE_PATH = './compare_resnet_alexnet.png'

IMG_SIZE = 224               # AlexNet 的原生输入尺寸，128 会让它明显欠拟合
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 0.0003
NUM_WORKERS = 0                # Windows 下必须为 0
WEIGHT_DECAY = 0.0

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


# ----------------------------------------------------------------------------
# 数据加载：与 3.train_cnn.py 同一套（强制 RGB + 校验 + 过滤损坏图）
# ----------------------------------------------------------------------------
def pil_loader_rgb(path):
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')


def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return os.path.splitext(path)[1].lower() in IMG_EXTS
    except Exception:
        return False


train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(12),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0)),
    transforms.ColorJitter(brightness=0.2, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ----------------------------------------------------------------------------
# 网络结构：AlexNet 迁移学习（ImageNet 预训练骨干 + 手势分类头）
# ----------------------------------------------------------------------------
class GestureAlexNet(nn.Module):
    """AlexNet 迁移学习版本，结构与 gesture_alexnet.pth 一致。

    注意：AlexNet 的 classifier 第 6 层（index=6）是输出层，替换为手势类别数。
    预训练权重加载失败（无网络）时自动退化为随机初始化。
    """

    def __init__(self, num_classes=5, pretrained=True):
        super(GestureAlexNet, self).__init__()
        weights = None
        if pretrained:
            try:
                weights = models.AlexNet_Weights.IMAGENET1K_V1
                self.backbone = models.alexnet(weights=weights)
                print('已加载 AlexNet ImageNet 预训练权重')
            except Exception as e:
                print('预训练权重加载失败，改为随机初始化：%s' % e)
                self.backbone = models.alexnet(weights=None)
        else:
            self.backbone = models.alexnet(weights=None)
            print('使用随机初始化（未加载预训练权重）')

        in_features = self.backbone.classifier[6].in_features
        self.backbone.classifier[6] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


# ----------------------------------------------------------------------------
# 训练 / 评估
# ----------------------------------------------------------------------------
def build_loaders():
    train_dataset = datasets.ImageFolder(
        TRAIN_DIR, transform=train_transform,
        loader=pil_loader_rgb, is_valid_file=is_valid_image)
    test_dataset = datasets.ImageFolder(
        TEST_DIR, transform=val_transform,
        loader=pil_loader_rgb, is_valid_file=is_valid_image)

    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise RuntimeError('训练集或测试集为空，请检查图片是否可正常读取')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS)
    return train_dataset, test_dataset, train_loader, test_loader


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc='Epoch %d/%d [Train]' % (epoch, NUM_EPOCHS), ncols=90)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        pbar.set_postfix({'loss': '%.3f' % (running_loss / max(total, 1)),
                          'acc': '%.3f' % (correct / max(total, 1))})
    return running_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * labels.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return running_loss / total, correct / total


def save_history(history, path):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history['train_acc'], 'o-', label='Train Acc')
    axes[0].plot(epochs, history['test_acc'], 's-', label='Test Acc')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('AlexNet Accuracy')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history['train_loss'], 'o-', label='Train Loss')
    axes[1].plot(epochs, history['test_loss'], 's-', label='Test Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('AlexNet Loss')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def load_resnet_accuracy():
    """读取 3.train_cnn.py 产出的 ResNet18 权重中记录的测试集准确率。"""
    if not os.path.exists(RESNET_MODEL_PATH):
        return None
    try:
        ckpt = torch.load(RESNET_MODEL_PATH, map_location='cpu', weights_only=False)
        return float(ckpt.get('final_accuracy', 0.0))
    except TypeError:
        ckpt = torch.load(RESNET_MODEL_PATH, map_location='cpu')
        return float(ckpt.get('final_accuracy', 0.0))


def save_compare_chart(resnet_acc, alexnet_acc, path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    names = ['ResNet18', 'AlexNet']
    values = [resnet_acc * 100, alexnet_acc * 100]
    bars = ax.bar(names, values, color=['#4C7DFF', '#FF7A45'], width=0.5)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.8,
                '%.2f%%' % value, ha='center', fontsize=12)
    ax.set_ylim(0, 105)
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('ResNet18 (128px) vs AlexNet (224px)')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def main():
    if not os.path.isdir(DATA_DIR):
        print('未找到划分后的数据集目录！请先运行 2.split_data.py')
        return

    pretrained = '--scratch' not in sys.argv
    os.makedirs(MODEL_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('使用计算设备：%s' % device)

    try:
        train_dataset, test_dataset, train_loader, test_loader = build_loaders()
    except (FileNotFoundError, RuntimeError) as e:
        print('数据集读取失败：%s' % e)
        print('请先运行 2.split_data.py 生成 ./gesture_images_split_v4/train 与 test')
        return

    class_names = train_dataset.classes
    if test_dataset.classes != class_names:
        print('警告：训练集与测试集类别不一致，请重新运行 2.split_data.py')
        return

    print('类别顺序（按文件夹 unicode 排序）：%s' % class_names)
    print('训练集：%d 张 | 测试集：%d 张' % (len(train_dataset), len(test_dataset)))

    model = GestureAlexNet(num_classes=len(class_names), pretrained=pretrained).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE,
                           weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS,
                                                     eta_min=1e-5)

    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    start_time = time.time()
    print('开始训练 AlexNet ...')
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion,
                                                optimizer, device, epoch)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)

        print('Epoch %d 总结：' % epoch)
        print('训练损失: %.4f | 训练准确率: %.4f' % (train_loss, train_acc))
        print('测试损失: %.4f | 测试准确率: %.4f' % (test_loss, test_acc))
        print('当前学习率: %.6f' % optimizer.param_groups[0]['lr'])
        scheduler.step()

    _, final_acc = evaluate(model, test_loader, criterion, device)
    correct = int(round(final_acc * len(test_dataset)))
    elapsed = time.time() - start_time
    print('测试集最终准确率：%.4f (%d/%d)' % (final_acc, correct, len(test_dataset)))
    print('训练总耗时：%.1f 秒' % elapsed)

    save_history(history, HISTORY_PATH)
    print('训练曲线已保存为：%s' % HISTORY_PATH)

    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'final_accuracy': final_acc,
        'epochs': NUM_EPOCHS,
        'img_size': IMG_SIZE,
        'history': history,
        'train_seconds': round(elapsed, 1),
    }, MODEL_PATH)
    print('AlexNet 模型已保存为：%s' % MODEL_PATH)

    resnet_acc = load_resnet_accuracy()
    print('\n================ 模型对比（同一数据集划分）================')
    print('%-10s %-10s %-14s %s' % ('模型', '输入尺寸', '测试准确率', '权重文件'))
    if resnet_acc is not None:
        print('%-10s %-10s %-14s %s' % ('ResNet18', '128x128', '%.2f%%' % (resnet_acc * 100),
                                        os.path.basename(RESNET_MODEL_PATH)))
    else:
        print('%-10s %-10s %-14s %s' % ('ResNet18', '128x128', '未找到权重',
                                        RESNET_MODEL_PATH))
    print('%-10s %-10s %-14s %s' % ('AlexNet', '%dx%d' % (IMG_SIZE, IMG_SIZE),
                                    '%.2f%%' % (final_acc * 100),
                                    os.path.basename(MODEL_PATH)))
    if resnet_acc is not None:
        diff = (final_acc - resnet_acc) * 100
        print('差值（AlexNet - ResNet18）：%+.2f 个百分点' % diff)
        save_compare_chart(resnet_acc, final_acc, COMPARE_PATH)
        print('对比图已保存为：%s' % COMPARE_PATH)


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    main()
