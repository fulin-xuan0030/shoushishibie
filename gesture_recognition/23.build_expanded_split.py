# -*- coding: utf-8 -*-
"""把新抓取的原始图片经过模型预筛后并入训练集，测试集保持不变。

策略：
    1. 测试集 = gesture_images_split_clean2/test 原样复制（人工复核过的基准，确保可比性）；
    2. 训练集 = gesture_images_split_clean2/train + 新抓取图片中「模型高置信判为标注类别」的样本；
    3. 新图片必须通过 dHash 去重（与已有全部图片比较，汉明距离 <= 6 丢弃）。

用法（在 gesture_recognition/ 下运行）：
    python 23.build_expanded_split.py

输出：./gesture_images_split_expanded/{train,test}/<类别>/
"""

import argparse
import glob
import json
import os
import shutil

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

CLASS_NAMES = ['OK', '比心', '拳头', '手掌', '竖大拇指']
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def dhash(image, size=8):
    gray = image.convert('L').resize((size + 1, size), Image.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = pixels[row * (size + 1) + col]
            right = pixels[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming(a, b):
    return bin(a ^ b).count('1')


def list_images(directory):
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(directory, '*' + ext)))
        files.extend(glob.glob(os.path.join(directory, '*' + ext.upper())))
    return sorted(set(files))


def load_model(ckpt):
    checkpoint = torch.load(ckpt, map_location='cpu', weights_only=False)
    names = checkpoint['class_names']
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(names))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    size = int(checkpoint.get('img_size', 224))
    transform = transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    return model, names, transform, size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clean-split', default='./gesture_images_split_clean2')
    parser.add_argument('--raw', nargs='+', default=['./gesture_images_raw3', './gesture_images_raw2'])
    parser.add_argument('--out', default='./gesture_images_split_expanded')
    parser.add_argument('--ckpt', default='./models/gesture_classification_clean2.pth')
    parser.add_argument('--conf', type=float, default=0.55, help='新图片被保留所需的最低预测置信度')
    args = parser.parse_args()

    model, names, transform, size = load_model(args.ckpt)
    print('预筛模型：%s（输入 %d，验证准确率 %s）' % (
        args.ckpt, size, str(torch.load(args.ckpt, map_location='cpu', weights_only=False).get('val_accuracy'))))

    out_train = os.path.join(args.out, 'train')
    out_test = os.path.join(args.out, 'test')
    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    for split in (out_train, out_test):
        for class_name in CLASS_NAMES:
            os.makedirs(os.path.join(split, class_name), exist_ok=True)

    # 1) 复制既有划分：训练集与测试集都原样保留
    copied = {'train': 0, 'test': 0}
    for split_name, target in (('train', out_train), ('test', out_test)):
        for class_name in CLASS_NAMES:
            for path in list_images(os.path.join(args.clean_split, split_name, class_name)):
                shutil.copy2(path, os.path.join(target, class_name, os.path.basename(path)))
                copied[split_name] += 1
    print('已复制基准划分：train %d / test %d' % (copied['train'], copied['test']))

    # 2) 已有图片哈希（用于去重）
    known = []
    for split_name in ('train', 'test'):
        for class_name in CLASS_NAMES:
            for path in list_images(os.path.join(out_train if split_name == 'train' else out_test, class_name)):
                try:
                    with Image.open(path) as image:
                        known.append(dhash(image.convert('RGB')))
                except Exception:
                    continue
    print('基准图片哈希 %d 条' % len(known))

    # 3) 新图片预筛 + 去重 + 并入训练集
    stats = {name: {'keep': 0, 'reject': 0, 'dup': 0} for name in CLASS_NAMES}
    for raw_root in args.raw:
        if not os.path.isdir(raw_root):
            continue
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(raw_root, class_name)
            if not os.path.isdir(class_dir):
                continue
            files = list_images(class_dir)
            for start in range(0, len(files), 24):
                chunk = files[start:start + 24]
                images, valid_paths = [], []
                for path in chunk:
                    try:
                        images.append(transform(Image.open(path).convert('RGB')))
                        valid_paths.append(path)
                    except Exception:
                        stats[class_name]['reject'] += 1
                if not images:
                    continue
                with torch.inference_mode():
                    probs = F.softmax(model(torch.stack(images)), dim=1)
                for path, image, prob in zip(valid_paths, images, probs):
                    conf, index = float(prob.max()), int(prob.argmax())
                    if names[index] != class_name or conf < args.conf:
                        stats[class_name]['reject'] += 1
                        continue
                    digest = dhash(Image.open(path).convert('RGB'))
                    if any(hamming(digest, h) <= 6 for h in known):
                        stats[class_name]['dup'] += 1
                        continue
                    known.append(digest)
                    target_name = 'ext_%s_%s' % (
                        os.path.basename(raw_root).replace('gesture_images_', ''), os.path.basename(path))
                    shutil.copy2(path, os.path.join(out_train, class_name, target_name))
                    stats[class_name]['keep'] += 1
            print('  %s / %s 处理完毕：%s' % (raw_root, class_name, stats[class_name]), flush=True)

    total_train = 0
    total_test = 0
    print('-' * 62)
    for class_name in CLASS_NAMES:
        train_count = len(list_images(os.path.join(out_train, class_name)))
        test_count = len(list_images(os.path.join(out_test, class_name)))
        total_train += train_count
        total_test += test_count
        print('%-5s 训练 %4d（新增 %3d / 低置信或错判 %3d / 重复 %3d） 测试 %3d' % (
            class_name, train_count, stats[class_name]['keep'],
            stats[class_name]['reject'], stats[class_name]['dup'], test_count))
    print('合计：训练 %d / 测试 %d' % (total_train, total_test))
    print('输出目录：%s' % args.out)


if __name__ == '__main__':
    main()
