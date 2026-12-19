# -*- coding: utf-8 -*-
"""手势识别模型强化训练（目标：测试集准确率 95%+）

相比 3.train_cnn.py 的改进：
1. 渐进式分辨率：先用 160 训练，再用 224 微调，兼顾 CPU 速度与精度；
2. 强数据增强：RandomResizedCrop / 旋转 / 色彩抖动 / 灰度 / 随机擦除；
3. MixUp + 标签平滑，抑制小数据集过拟合（原训练集 99.5% 而测试 75%）；
4. 从训练集分层切出验证集选模型，测试集只在最后评估一次；
5. 权重 EMA 平滑；
6. 测试时 TTA（原图 + 水平翻转）评估。

用法（在 gesture_recognition/ 下运行）：
    python 15.train_gesture_improved.py

输出：
    ./models/gesture_classification_improved.pth
"""

import argparse
import glob
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

DATA_DIR = './gesture_images_split_v4'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')
MODEL_DIR = './models'
OUT_PATH = os.path.join(MODEL_DIR, 'gesture_classification_improved.pth')
CLASS_NAMES = ['OK', '比心', '拳头', '手掌', '竖大拇指']
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

PHASE1_SIZE = 160
PHASE1_EPOCHS = 28
PHASE2_SIZE = 224
PHASE2_EPOCHS = 10
BATCH_160 = 24
BATCH_224 = 16
LR = 3e-4
WEIGHT_DECAY = 5e-2
LABEL_SMOOTHING = 0.1
MIXUP_PROB = 0.3
MIXUP_ALPHA = 0.2
VAL_PER_CLASS = 12
EMA_DECAY = 0.999
SEED = 42

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def pil_loader_rgb(path):
    with open(path, 'rb') as f:
        return Image.open(f).convert('RGB')


def list_images(class_dir):
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(class_dir, '*' + ext)))
        files.extend(glob.glob(os.path.join(class_dir, '*' + ext.upper())))
    valid = []
    for path in sorted(set(files)):
        try:
            with Image.open(path) as img:
                img.verify()
            valid.append(path)
        except Exception:
            continue
    return valid


class ImageListDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(pil_loader_rgb(path)), label


def build_train_transform(size):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.65, 1.0), ratio=(0.85, 1.18)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])


def build_eval_transform(size):
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])


def split_train_val():
    """按类别分层切出验证集，其余作为训练集。"""
    train_samples, val_samples = [], []
    for label, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(TRAIN_DIR, class_name)
        files = list_images(class_dir)
        if not files:
            raise RuntimeError('训练集缺少类别目录或图片：%s' % class_dir)
        random.Random(SEED).shuffle(files)
        take = min(VAL_PER_CLASS, max(1, len(files) // 8))
        val_samples.extend((path, label) for path in files[:take])
        train_samples.extend((path, label) for path in files[take:])
    return train_samples, val_samples


def load_test_samples():
    samples = []
    for label, class_name in enumerate(CLASS_NAMES):
        for path in list_images(os.path.join(TEST_DIR, class_name)):
            samples.append((path, label))
    return samples


def build_model(pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    return model


def mixup_batch(images, targets, num_classes):
    """MixUp：返回混合后的图像与软标签。"""
    lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
    lam = max(lam, 1.0 - lam)
    index = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1.0 - lam) * images[index]
    soft = torch.zeros(images.size(0), num_classes, device=images.device)
    soft.scatter_(1, targets.view(-1, 1), lam)
    soft.scatter_add_(1, targets[index].view(-1, 1), torch.full_like(soft[:, :1], 1.0 - lam))
    return mixed, soft


def soft_cross_entropy(logits, soft_targets):
    return -(soft_targets * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


class ModelEMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def update(self, model):
        with torch.no_grad():
            for key, value in model.state_dict().items():
                if value.dtype.is_floating_point:
                    self.shadow[key].mul_(self.decay).add_(value.detach(), alpha=1 - self.decay)
                else:
                    self.shadow[key].copy_(value)

    def copy_to(self, model):
        model.load_state_dict(self.shadow, strict=True)


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    per_class_correct = [0] * len(CLASS_NAMES)
    per_class_total = [0] * len(CLASS_NAMES)
    confusion = [[0] * len(CLASS_NAMES) for _ in CLASS_NAMES]
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            preds = logits.argmax(dim=1).cpu()
            correct += int((preds == labels).sum())
            total += labels.numel()
            for true_label, pred_label in zip(labels.tolist(), preds.tolist()):
                per_class_total[true_label] += 1
                confusion[true_label][pred_label] += 1
                if true_label == pred_label:
                    per_class_correct[true_label] += 1
    acc = correct / max(total, 1)
    per_class = [
        per_class_correct[i] / per_class_total[i] if per_class_total[i] else 0.0
        for i in range(len(CLASS_NAMES))
    ]
    return acc, correct, total, per_class, confusion


def evaluate_tta(model, samples, device, size):
    """TTA：原图 + 水平翻转，概率取平均。"""
    model.eval()
    base = build_eval_transform(size)
    flip = transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    correct, total = 0, 0
    confusion = [[0] * len(CLASS_NAMES) for _ in CLASS_NAMES]
    with torch.inference_mode():
        for start in range(0, len(samples), 16):
            chunk = samples[start:start + 16]
            batch_a = torch.stack([base(pil_loader_rgb(p)) for p, _ in chunk]).to(device)
            batch_b = torch.stack([flip(pil_loader_rgb(p)) for p, _ in chunk]).to(device)
            probs = (F.softmax(model(batch_a), dim=1) + F.softmax(model(batch_b), dim=1)) / 2
            preds = probs.argmax(dim=1).cpu()
            for (_, true_label), pred_label in zip(chunk, preds.tolist()):
                total += 1
                confusion[true_label][pred_label] += 1
                if true_label == pred_label:
                    correct += 1
    return correct / max(total, 1), correct, total, confusion


def run_phase(model, train_loader, val_loader, device, epochs, lr, tag, best_state, best_acc):
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
    ema = ModelEMA(model, EMA_DECAY)
    ema_model = build_model(pretrained=False).to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        started = time.time()
        running_loss, seen = 0.0, 0
        pbar = tqdm(train_loader, desc='%s %d/%d' % (tag, epoch, epochs), ncols=88)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            if np.random.rand() < MIXUP_PROB:
                mixed, soft = mixup_batch(images, labels, len(CLASS_NAMES))
                logits = model(mixed)
                loss = soft_cross_entropy(logits, soft)
            else:
                logits = model(images)
                loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            ema.update(model)
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
            pbar.set_postfix({'loss': '%.3f' % (running_loss / max(seen, 1))})
        scheduler.step()

        val_acc, _, _, per_class, _ = evaluate(model, val_loader, device)
        ema.copy_to(ema_model)
        ema_acc, _, _, ema_per_class, _ = evaluate(ema_model, val_loader, device)
        chosen_acc = max(val_acc, ema_acc)
        chosen = 'ema' if ema_acc >= val_acc else 'raw'
        if chosen_acc > best_acc:
            best_acc = chosen_acc
            source = ema_model if chosen == 'ema' else model
            best_state = {k: v.detach().cpu().clone() for k, v in source.state_dict().items()}
            print('  -> 新的最佳验证准确率 %.4f（%s），已缓存权重' % (best_acc, chosen))
        print('%s epoch %d | %.1fs | val=%.4f ema=%.4f best=%.4f | 各类=%s' % (
            tag, epoch, time.time() - started, val_acc, ema_acc, best_acc,
            ' '.join('%s:%.2f' % (CLASS_NAMES[i], per_class[i]) for i in range(len(CLASS_NAMES)))))
    return best_state, best_acc


def main():
    global DATA_DIR, TRAIN_DIR, TEST_DIR, OUT_PATH, PHASE1_EPOCHS, PHASE2_EPOCHS, VAL_PER_CLASS
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default=DATA_DIR, help='包含 train/ 与 test/ 的数据目录')
    parser.add_argument('--out', default=OUT_PATH, help='权重输出路径')
    parser.add_argument('--p1-epochs', type=int, default=PHASE1_EPOCHS)
    parser.add_argument('--p2-epochs', type=int, default=PHASE2_EPOCHS)
    parser.add_argument('--val-per-class', type=int, default=VAL_PER_CLASS, help='每类切出多少张做验证集')
    args = parser.parse_args()
    DATA_DIR = args.data_dir
    TRAIN_DIR = os.path.join(DATA_DIR, 'train')
    TEST_DIR = os.path.join(DATA_DIR, 'test')
    OUT_PATH = args.out
    PHASE1_EPOCHS = args.p1_epochs
    PHASE2_EPOCHS = args.p2_epochs
    VAL_PER_CLASS = args.val_per_class

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('设备：%s' % device)

    train_samples, val_samples = split_train_val()
    test_samples = load_test_samples()
    print('训练 %d | 验证 %d | 测试 %d' % (len(train_samples), len(val_samples), len(test_samples)))

    val_loader = DataLoader(
        ImageListDataset(val_samples, build_eval_transform(PHASE1_SIZE)),
        batch_size=24, shuffle=False, num_workers=0)

    # ---------------- 阶段一：160 分辨率 ----------------
    train_loader = DataLoader(
        ImageListDataset(train_samples, build_train_transform(PHASE1_SIZE)),
        batch_size=BATCH_160, shuffle=True, num_workers=0, drop_last=False)

    model = build_model(pretrained=True).to(device)
    best_state, best_acc = None, -1.0
    best_state, best_acc = run_phase(
        model, train_loader, val_loader, device,
        PHASE1_EPOCHS, LR, 'P1', best_state, best_acc)

    # ---------------- 阶段二：224 分辨率微调 ----------------
    model.load_state_dict(best_state)
    train_loader = DataLoader(
        ImageListDataset(train_samples, build_train_transform(PHASE2_SIZE)),
        batch_size=BATCH_224, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(
        ImageListDataset(val_samples, build_eval_transform(PHASE2_SIZE)),
        batch_size=16, shuffle=False, num_workers=0)
    best_state, best_acc = run_phase(
        model, train_loader, val_loader, device,
        PHASE2_EPOCHS, LR * 0.12, 'P2', best_state, best_acc)

    # ---------------- 最终评估（测试集，带 TTA） ----------------
    model.load_state_dict(best_state)
    model.to(device)
    test_acc, correct, total, per_class, confusion = evaluate(model, DataLoader(
        ImageListDataset(test_samples, build_eval_transform(PHASE2_SIZE)),
        batch_size=16, shuffle=False), device)
    tta_acc, tta_correct, tta_total, tta_confusion = evaluate_tta(model, test_samples, device, PHASE2_SIZE)

    print('=' * 70)
    print('验证集最佳准确率：%.4f' % best_acc)
    print('测试集准确率（单次）：%.4f (%d/%d)' % (test_acc, correct, total))
    print('测试集准确率（TTA）  ：%.4f (%d/%d)' % (tta_acc, tta_correct, tta_total))
    print('各类准确率：%s' % ' '.join('%s:%.3f' % (CLASS_NAMES[i], per_class[i]) for i in range(len(CLASS_NAMES))))
    print('混淆矩阵（行=真实，列=预测）：')
    print('        ' + ' '.join('%6s' % name for name in CLASS_NAMES))
    for i, name in enumerate(CLASS_NAMES):
        print('%6s  ' % name + ' '.join('%6d' % v for v in tta_confusion[i]))

    torch.save({
        'model_state_dict': best_state,
        'class_names': CLASS_NAMES,
        'img_size': PHASE2_SIZE,
        'val_accuracy': best_acc,
        'test_accuracy': test_acc,
        'test_accuracy_tta': tta_acc,
        'per_class_accuracy': per_class,
        'epochs': PHASE1_EPOCHS + PHASE2_EPOCHS,
    }, OUT_PATH)
    print('模型已保存：%s' % OUT_PATH)


if __name__ == '__main__':
    main()
