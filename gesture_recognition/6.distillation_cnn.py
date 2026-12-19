# -*- coding: utf-8 -*-
"""
⑥ 知识蒸馏训练（教师 → 学生）

用法（必须在 gesture_recognition/ 目录下运行）：
    python 6.distillation_cnn.py

前置条件：
    ./models/gesture_classification_model.pth  教师模型（先跑 3.train_cnn.py）
    ./gesture_images_split_v4/                    划分后的数据集（先跑 2.split_data.py）

输出：./models/distilled_gesture_model.pth     测试集准确率最高的学生模型
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from PIL import Image
from tqdm import tqdm

DATA_DIR = './gesture_images_split_v4'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')
TEACHER_PATH = './models/gesture_classification_model.pth'
STUDENT_PATH = './models/distilled_gesture_model.pth'

IMG_SIZE = 128
BATCH_SIZE = 32
NUM_EPOCHS = 20
LEARNING_RATE = 0.0005
NUM_WORKERS = 0
TEMPERATURE = 2.0      # 蒸馏温度 T
ALPHA = 2.0            # 软标签损失权重 α（可实验 0.3 ~ 1.0、2.0 做对比）

FALLBACK_CLASS_NAMES = ['OK', '比心', '拳头', '手掌', '竖大拇指']
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


# ----------------------------------------------------------------------------
# 数据加载
# ----------------------------------------------------------------------------
def pil_loader_rgb(path):
    with open(path, 'rb') as f:
        return Image.open(f).convert('RGB')


def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return os.path.splitext(path)[1].lower() in IMG_EXTS
    except Exception:
        return False


train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(30),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0)),
    transforms.ColorJitter(brightness=0.3, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ----------------------------------------------------------------------------
# 网络结构（教师、学生结构完全相同，改结构必须同步 3/4/5/7）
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
# 蒸馏损失：KL(学生软输出 ‖ 教师软输出) × T² + α × 交叉熵
# ----------------------------------------------------------------------------
class DistillationLoss(nn.Module):
    def __init__(self, temperature=TEMPERATURE, alpha=ALPHA):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha

    def forward(self, student_logits, teacher_logits, labels):
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        kd_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean') * (self.temperature ** 2)
        ce_loss = F.cross_entropy(student_logits, labels)
        return self.alpha * kd_loss + ce_loss


def load_checkpoint(path, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    return checkpoint


def build_model(class_names, device, path=None, pretrained=True):
    model = GestureCNN(num_classes=len(class_names), pretrained=pretrained).to(device)
    if path is not None:
        checkpoint = load_checkpoint(path, device)
        model.load_state_dict(checkpoint['model_state_dict'])
    return model


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def main():
    if not os.path.isdir(DATA_DIR):
        print('未找到划分后的数据集目录！请先运行 2.split_data.py')
        return
    if not os.path.exists(TEACHER_PATH):
        print('未找到教师模型 %s！请先运行 3.train_cnn.py' % TEACHER_PATH)
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('使用计算设备：%s' % device)

    try:
        train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform,
                                             loader=pil_loader_rgb, is_valid_file=is_valid_image)
        test_dataset = datasets.ImageFolder(TEST_DIR, transform=val_transform,
                                            loader=pil_loader_rgb, is_valid_file=is_valid_image)
    except FileNotFoundError as e:
        print('数据集读取失败：%s' % e)
        print('请先运行 2.split_data.py 生成 ./gesture_images_split_v4/train 与 test')
        return
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        print('训练集或测试集为空，请检查图片是否可正常读取')
        return

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS)

    # ---------------- 教师模型（冻结全部参数） ----------------
    teacher_checkpoint = load_checkpoint(TEACHER_PATH, device)
    class_names = teacher_checkpoint.get('class_names', train_dataset.classes)
    if list(train_dataset.classes) != list(class_names):
        print('教师模型类别与当前数据集类别不一致，请重新训练教师模型')
        print('教师模型类别：%s' % class_names)
        print('数据集类别：%s' % train_dataset.classes)
        return
    teacher = build_model(class_names, device, TEACHER_PATH)
    for param in teacher.parameters():
        param.requires_grad = False
    teacher.eval()

    teacher_acc = evaluate(teacher, test_loader, device)
    print('教师模型在测试集上的准确率：%.4f (%.2f%%)' % (teacher_acc, teacher_acc * 100))

    # ---------------- 学生模型（结构相同，随机初始化） ----------------
    student = build_model(class_names, device)
    criterion = DistillationLoss(temperature=TEMPERATURE, alpha=ALPHA)
    optimizer = optim.Adam(student.parameters(), lr=LEARNING_RATE)

    best_acc = 0.0
    os.makedirs(os.path.dirname(STUDENT_PATH), exist_ok=True)
    print('开始蒸馏训练（T=%.1f, α=%.1f, %d epoch）...' % (TEMPERATURE, ALPHA, NUM_EPOCHS))

    for epoch in range(1, NUM_EPOCHS + 1):
        student.train()
        running_loss, total = 0.0, 0
        pbar = tqdm(train_loader, desc='Epoch %d/%d [Distill]' % (epoch, NUM_EPOCHS), ncols=90)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                teacher_logits = teacher(images)
            student_logits = student(images)

            loss = criterion(student_logits, teacher_logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)
            pbar.set_postfix({'loss': '%.4f' % (running_loss / max(total, 1))})

        avg_loss = running_loss / max(total, 1)
        student_acc = evaluate(student, test_loader, device)

        print('Epoch %d 总结：' % epoch)
        print('平均训练损失：%.4f' % avg_loss)
        print('学生模型测试准确率：%.4f (%.2f%%)' % (student_acc, student_acc * 100))
        print('教师模型基准准确率：%.4f (%.2f%%)' % (teacher_acc, teacher_acc * 100))

        if student_acc > best_acc:
            best_acc = student_acc
            torch.save({
                'model_state_dict': student.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'class_names': class_names,
                'teacher_accuracy': teacher_acc,
                'student_accuracy': student_acc,
                'temperature': TEMPERATURE,
                'alpha': ALPHA,
                'epoch': epoch,
                'epochs': NUM_EPOCHS,
            }, STUDENT_PATH)
            print('✅ 最优模型已保存（测试准确率：%.4f）' % best_acc)

    print('蒸馏模型保存路径：%s' % STUDENT_PATH)
    print('学生模型最优测试准确率：%.2f%% | 教师模型：%.2f%%'
          % (best_acc * 100, teacher_acc * 100))


if __name__ == '__main__':
    np.random.seed(42)
    torch.manual_seed(42)
    main()
