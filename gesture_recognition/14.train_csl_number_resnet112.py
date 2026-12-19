# -*- coding: utf-8 -*-
"""将现有数字手语 ResNet18 微调到 112 像素，128 像素教师提供蒸馏监督。

候选模型独立保存，不覆盖当前正式权重。
"""

import importlib.util
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
BASELINE_SCRIPT = ROOT / '10.train_csl_number.py'
spec = importlib.util.spec_from_file_location('csl_number_baseline', BASELINE_SCRIPT)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

DATA_DIR = ROOT / 'csl_number_images_split'
TEACHER_PATH = ROOT / 'models' / 'csl_number_model.pth'
MODEL_PATH = ROOT / 'models' / 'csl_number_resnet112_candidate.pth'
IMG_SIZE = 112
TEACHER_IMG_SIZE = 128
BATCH_SIZE = 64
NUM_EPOCHS = 6
NUM_WORKERS = 0
TEMPERATURE = 2.0
KD_WEIGHT = 0.5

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
        'arch': 'resnet18',
        'final_accuracy': accuracy,
        'macro_accuracy': macro,
        'epochs': epoch,
        'history': history,
        'source': 'https://github.com/tz28/Chinese-number-gestures-recognition',
        'training': 'ResNet18 112px adaptation, ResNet18 128px distillation',
    }, MODEL_PATH)


def main():
    if not DATA_DIR.is_dir() or not TEACHER_PATH.is_file():
        raise RuntimeError('请先准备数字手语数据和教师模型')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset, test_dataset, train_loader, test_loader = build_loaders()
    class_names = train_dataset.classes

    checkpoint = torch.load(TEACHER_PATH, map_location=device, weights_only=False)
    teacher = baseline.GestureCNN(len(class_names), pretrained=False).to(device)
    teacher.load_state_dict(checkpoint['model_state_dict'])
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad = False

    student = baseline.GestureCNN(len(class_names), pretrained=False).to(device)
    student.load_state_dict(checkpoint['model_state_dict'])
    for name, parameter in student.named_parameters():
        parameter.requires_grad = name.startswith((
            'backbone.layer3', 'backbone.layer4', 'backbone.fc'))

    class_counts = np.bincount(train_dataset.targets, minlength=len(class_names))
    weights = len(train_dataset) / (len(class_names) * class_counts)
    weights[class_names.index('数字3')] *= 1.25
    weights[class_names.index('数字5')] *= 1.10
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW([
        {'params': [p for n, p in student.named_parameters()
                    if n.startswith('backbone.layer3')], 'lr': 0.00001},
        {'params': [p for n, p in student.named_parameters()
                    if n.startswith('backbone.layer4')], 'lr': 0.00002},
        {'params': student.backbone.fc.parameters(), 'lr': 0.0001},
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    print('设备：%s' % device)
    print('训练%d张，测试%d张；ResNet18 %dpx 蒸馏微调' % (
        len(train_dataset), len(test_dataset), IMG_SIZE))
    _, best_accuracy, class_correct, class_total = baseline.evaluate(
        student, test_loader, criterion, device, len(class_names))
    best_macro = macro_accuracy(class_correct, class_total)
    history = []
    save_checkpoint(student, class_names, best_accuracy, best_macro, 0, history)
    print('112px基线：测试准确率%.4f，宏平均%.4f' % (best_accuracy, best_macro))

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

    best_checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    student.load_state_dict(best_checkpoint['model_state_dict'])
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
