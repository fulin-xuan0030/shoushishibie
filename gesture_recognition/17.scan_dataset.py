# -*- coding: utf-8 -*-
"""数据集清洗第一步：全量扫描 + 去重 + 预筛可疑样本，并生成复核拼图。

输出：
    ../.screenshots/clean/scan.json    每张图的路径、类别、预测、置信度、哈希
    ../.screenshots/clean/review_*.jpg 可疑样本拼图（共 N 页）
    ../.screenshots/clean/dup_*.jpg    近重复样本拼图
"""

import argparse
import glob
import json
import os

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import models, transforms

ROOT = './gesture_images_clean2'
CKPT = './models/gesture_classification_clean.pth'
OUT_DIR = '../.screenshots/clean2'
CONF_THRESHOLD = 0.45
CLASS_NAMES = ['OK', '比心', '拳头', '手掌', '竖大拇指']
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_model():
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    names = ck['class_names']
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(names))
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    size = int(ck.get('img_size', 224))
    tf = transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    return model, names, tf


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


def get_font(size=15):
    for name in ['msyh.ttc', 'simhei.ttf', 'arial.ttf']:
        try:
            return ImageFont.truetype('C:/Windows/Fonts/' + name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def make_sheet(items, out_path, cols=8, cell=150):
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new('RGB', (cell * cols, (cell + 24) * rows), (248, 248, 248))
    draw = ImageDraw.Draw(sheet)
    font = get_font(14)
    for i, item in enumerate(items):
        try:
            image = Image.open(item['path']).convert('RGB')
        except Exception:
            continue
        image.thumbnail((cell - 6, cell - 6))
        x, y = (i % cols) * cell, (i // cols) * (cell + 24)
        sheet.paste(image, (x + 3, y + 3))
        draw.text((x + 4, y + cell - 20), '#%d %s' % (item['idx'], item['label']), fill=(20, 20, 20), font=font)
        draw.text((x + 4, y + cell - 4), 'p:%s %.2f' % (item['pred'], item['conf']), fill=(170, 40, 40), font=font)
    sheet.save(out_path, quality=86)


def main():
    global ROOT, CKPT, OUT_DIR, CONF_THRESHOLD
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=ROOT)
    parser.add_argument('--ckpt', default=CKPT)
    parser.add_argument('--out-dir', default=OUT_DIR)
    parser.add_argument('--conf', type=float, default=CONF_THRESHOLD)
    args = parser.parse_args()
    ROOT, CKPT, OUT_DIR, CONF_THRESHOLD = args.root, args.ckpt, args.out_dir, args.conf

    os.makedirs(OUT_DIR, exist_ok=True)
    model, names, tf = load_model()
    records = []
    idx = 0
    for label in CLASS_NAMES:
        files = []
        for ext in IMG_EXTS:
            files.extend(glob.glob(os.path.join(ROOT, label, '*' + ext)))
            files.extend(glob.glob(os.path.join(ROOT, label, '*' + ext.upper())))
        for path in sorted(set(files)):
            try:
                image = Image.open(path).convert('RGB')
            except Exception:
                continue
            tensor = tf(image).unsqueeze(0)
            with torch.inference_mode():
                probs = F.softmax(model(tensor), dim=1)[0]
            conf, index = float(probs.max()), int(probs.argmax())
            idx += 1
            records.append({
                'idx': idx,
                'path': path,
                'label': label,
                'pred': names[index],
                'conf': round(conf, 3),
                'hash': dhash(image),
            })

    # 近重复检测
    dups = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if hamming(records[i]['hash'], records[j]['hash']) <= 6:
                dups.append((i, j))

    with open(os.path.join(OUT_DIR, 'scan.json'), 'w', encoding='utf-8') as f:
        json.dump(records, f, ensure_ascii=False, indent=1)

    mismatched = [r for r in records if r['pred'] != r['label']]
    uncertain = [r for r in records if r['pred'] == r['label'] and r['conf'] < CONF_THRESHOLD]
    print('总数 %d | 预测不符 %d | 低置信正确 %d | 近重复对 %d' % (
        len(records), len(mismatched), len(uncertain), len(dups)))

    review = mismatched + uncertain
    for page in range(0, len(review), 40):
        make_sheet(review[page:page + 40], os.path.join(OUT_DIR, 'review_%d.jpg' % (page // 40 + 1)))
    print('复核拼图页数：%d' % ((len(review) + 39) // 40))

    for page in range(0, len(dups), 30):
        items = []
        for a, b in dups[page:page + 30]:
            items.append(records[a])
            items.append(records[b])
        make_sheet(items, os.path.join(OUT_DIR, 'dup_%d.jpg' % (page // 30 + 1)), cols=10, cell=130)
    print('重复拼图页数：%d' % ((len(dups) + 29) // 30))


if __name__ == '__main__':
    main()
