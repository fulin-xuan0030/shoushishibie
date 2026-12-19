# -*- coding: utf-8 -*-
"""
③ CNN 模型训练与评估

用法（必须在 gesture_recognition/ 目录下运行）：
    python 3.train_cnn.py

输入：./gesture_images_split_v4/train、./gesture_images_split_v4/test
输出：./models/gesture_classification_model.pth   教师模型
      ./training_history.png                      训练曲线
      ./prediction_<类别>.png                     单张预测可视化
"""

import os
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
matplotlib.use('Agg')          # 只保存图片，不弹窗，兼容无 GUI 环境
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 全局配置
# ----------------------------------------------------------------------------
DATA_DIR = './gesture_images_split_v4'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')
MODEL_DIR = './models'
MODEL_PATH = os.path.join(MODEL_DIR, 'gesture_classification_model.pth')
HISTORY_PATH = './training_history.png'

IMG_SIZE = 128
BATCH_SIZE = 32
NUM_EPOCHS = 15
LEARNING_RATE = 0.0005
NUM_WORKERS = 0                # Windows 下必须为 0

FALLBACK_CLASS_NAMES = ['OK', '比心', '拳头', '手掌', '竖大拇指']

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


# ----------------------------------------------------------------------------
# 数据加载（三级容错：强制 RGB → verify 校验 → 过滤 None）
# ----------------------------------------------------------------------------
def pil_loader_rgb(path):
    """用二进制流读图并强制转 RGB，兼容黑白图 / 带 alpha 通道的 PNG。"""
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')


def is_valid_image(path):
    """校验图片头，损坏文件直接过滤掉。"""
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
# 网络结构（与 4/5/6/7 中的 GestureCNN 完全一致，改结构必须同步修改）
# ----------------------------------------------------------------------------
class GestureCNN(nn.Module):
    """ResNet18 迁移学习版本：ImageNet 预训练骨干 + 手势分类头。

    结构与 3/4/5/6/7 完全一致，改结构必须同步改五个文件；
    界面、蒸馏加载权重时传 pretrained=False，避免重复下载预训练参数。
    """

    def __init__(self, num_classes=5, pretrained=False):
        super(GestureCNN, self).__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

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
    axes[0].set_title('Accuracy')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history['train_loss'], 'o-', label='Train Loss')
    axes[1].plot(epochs, history['test_loss'], 's-', label='Test Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def predict_one(model, image_path, class_names, device):
    """单张图片预测，返回 (类别名, 置信度, 各类概率数组)。"""
    image = pil_loader_rgb(image_path)
    tensor = val_transform(image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    index = int(np.argmax(probs))
    return class_names[index], float(probs[index]), probs


def save_prediction_demo(model, class_names, device):
    """取测试集第一张图做预测，结果保存为 ./prediction_<类别>.png。"""
    sample_path = None
    for class_name in class_names:
        candidates = []
        for ext in IMG_EXTS:
            candidates.extend(glob.glob(os.path.join(TEST_DIR, class_name, '*' + ext)))
            candidates.extend(glob.glob(os.path.join(TEST_DIR, class_name, '*' + ext.upper())))
        candidates = [p for p in candidates if is_valid_image(p)]
        if candidates:
            sample_path = sorted(candidates)[0]
            break
    if sample_path is None:
        print('未在测试集中找到可用图片，跳过预测可视化')
        return

    pred_name, confidence, probs = predict_one(model, sample_path, class_names, device)
    true_name = os.path.basename(os.path.dirname(sample_path))

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(pil_loader_rgb(sample_path))
    ax.axis('off')
    ax.set_title('True: %s | Pred: %s (%.2f%%)' % (true_name, pred_name, confidence * 100))
    out_path = './prediction_%s.png' % pred_name
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    print('单张预测示例：%s' % sample_path)
    print('真实类别：%s | 预测类别：%s | 置信度：%.2f%%' % (true_name, pred_name, confidence * 100))
    print('预测可视化已保存为：%s' % out_path)


def main():
    if not os.path.isdir(DATA_DIR):
        print('未找到划分后的数据集目录！请先运行 2.split_data.py')
        return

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
        print('训练集类别：%s' % class_names)
        print('测试集类别：%s' % test_dataset.classes)
        return

    print('类别顺序（按文件夹 unicode 排序）：%s' % class_names)
    print('训练集：%d 张 | 测试集：%d 张' % (len(train_dataset), len(test_dataset)))

    model = GestureCNN(num_classes=len(class_names), pretrained=True).to(device)
    print('模型结构：')
    print(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-5)

    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    print('开始训练模型...')
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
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
    print('测试集最终准确率：%.4f (%d/%d)' % (final_acc, correct, len(test_dataset)))

    save_history(history, HISTORY_PATH)
    print('训练曲线已保存为：%s' % HISTORY_PATH)

    save_prediction_demo(model, class_names, device)

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'class_names': class_names,
        'final_accuracy': final_acc,
        'epochs': NUM_EPOCHS,
        'history': history,
    }, MODEL_PATH)
    print('模型已保存为：%s' % MODEL_PATH)


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    main()
