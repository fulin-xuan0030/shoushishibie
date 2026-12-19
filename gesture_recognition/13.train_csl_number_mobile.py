# -*- coding: utf-8 -*-
"""训练轻量数字手语模型：ResNet18 教师蒸馏 MobileNetV3-Small 学生。

候选模型独立保存，使用与当前模型相同的原图分组测试集评估。
"""

import importlib.util
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
BASELINE_SCRIPT = ROOT / '10.train_csl_number.py'
spec = importlib.util.spec_from_file_location('csl_number_baseline', BASELINE_SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

DATA_DIR = ROOT / 'csl_number_images_split'
TEACHER_PATH = ROOT / 'models' / 'csl_number_model.pth'
MODEL_PATH = ROOT / 'models' / 'csl_number_mobile_candidate.pth'
IMG_SIZE = 96
TEACHER_IMG_SIZE = 128
BATCH_SIZE = 64
NUM_EPOCHS = 16
TEMPERATURE = 2.0
KD_WEIGHT = 0.5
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


def build_student(num_classes, pretrained=True):
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
    return model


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


def distillation_loss(student_logits, teacher_logits, labels, class_weights):
    hard_loss = F.cross_entropy(student_logits, labels, weight=class_weights)
    soft_student = F.log_softmax(student_logits / TEMPERATURE, dim=1)
    soft_teacher = F.softmax(teacher_logits / TEMPERATURE, dim=1)
    soft_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean') * (TEMPERATURE ** 2)
    return hard_loss + KD_WEIGHT * soft_loss


def save_checkpoint(model, class_names, accuracy, macro, epoch, history):
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'img_size': IMG_SIZE,
        'arch': 'mobilenetv3',
        'final_accuracy': accuracy,
        'macro_accuracy': macro,
        'epochs': epoch,
        'history': history,
        'source': 'https://github.com/tz28/Chinese-number-gestures-recognition',
        'training': 'MobileNetV3-Small, ResNet18 distillation, 96px',
    }, MODEL_PATH)


def main():
    if not DATA_DIR.is_dir() or not TEACHER_PATH.is_file():
        raise RuntimeError('请先准备数字手语数据和教师模型')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset, test_dataset, train_loader, test_loader = build_loaders()
    class_names = train_dataset.classes

    teacher_checkpoint = torch.load(TEACHER_PATH, map_location=device, weights_only=False)
    teacher = baseline.GestureCNN(len(class_names), pretrained=False).to(device)
    teacher.load_state_dict(teacher_checkpoint['model_state_dict'])
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    student = build_student(len(class_names), pretrained=True).to(device)
    class_counts = np.bincount(train_dataset.targets, minlength=len(class_names))
    weights = len(train_dataset) / (len(class_names) * class_counts)
    weights[class_names.index('数字3')] *= 1.25
    weights[class_names.index('数字5')] *= 1.10
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW([
        {'params': student.features.parameters(), 'lr': 0.0001},
        {'params': student.classifier.parameters(), 'lr': 0.0005},
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-5)

    print('设备：%s' % device)
    print('训练%d张，测试%d张；MobileNetV3-Small 96px 蒸馏训练' % (
        len(train_dataset), len(test_dataset)))
    best_accuracy, best_macro = 0.0, 0.0
    history = []
    for epoch in range(1, NUM_EPOCHS + 1):
        student.train()
        running_loss, correct, total = 0.0, 0, 0
        progress = tqdm(train_loader, desc='Epoch %d/%d' % (epoch, NUM_EPOCHS), ncols=90)
        for images, labels in progress:
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                teacher_images = F.interpolate(
                    images, size=(TEACHER_IMG_SIZE, TEACHER_IMG_SIZE),
                    mode='bilinear', align_corners=False)
                teacher_logits = teacher(teacher_images)
            student_logits = student(images)
            loss = distillation_loss(student_logits, teacher_logits, labels, class_weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (student_logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
            progress.set_postfix(loss='%.3f' % (running_loss / total),
                                 acc='%.3f' % (correct / total))

        test_loss, test_acc, class_correct, class_total = baseline.evaluate(
            student, test_loader, criterion, device, len(class_names))
        macro = macro_accuracy(class_correct, class_total)
        scheduler.step()
        history.append({
            'train_loss': running_loss / total, 'train_acc': correct / total,
            'test_loss': test_loss, 'test_acc': test_acc, 'macro_acc': macro,
        })
        print('Epoch %d：训练损失%.4f/准确率%.4f，测试损失%.4f/准确率%.4f，宏平均%.4f' % (
            epoch, running_loss / total, correct / total, test_loss, test_acc, macro))
        if test_acc > best_accuracy or (test_acc == best_accuracy and macro > best_macro):
            best_accuracy, best_macro = test_acc, macro
            save_checkpoint(student, class_names, best_accuracy, best_macro, epoch, history)

    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    student.load_state_dict(checkpoint['model_state_dict'])
    _, test_acc, class_correct, class_total = baseline.evaluate(
        student, test_loader, criterion, device, len(class_names))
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
