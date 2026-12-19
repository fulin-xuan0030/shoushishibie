# -*- coding: utf-8 -*-
"""难样本人工复核与 v4 训练集构建。

第一步（生成复核拼图，不使用模型预筛，避免再次漏掉当前模型的错例）：
    python 25.review_hard_cases.py

第二步（人工查看 ../.screenshots/hard/ 中的拼图，把可保留编号填入 KEEP）：
    python 25.review_hard_cases.py --apply

输出：./gesture_images_split_rebuilt_hard/{train,test}/<类别>/
测试集从 v3 原样复制，新增图片只进入训练集。
"""

import argparse
import glob
import json
import os
import shutil

from PIL import Image, ImageDraw, ImageFont

RAW_ROOT = './gesture_images_hard'
BASE_SPLIT = './gesture_images_split_v4'
OUT_SPLIT = './gesture_images_split_rebuilt_hard'
OUT_DIR = '../.screenshots/hard'
HARD_CLASSES = ['比心', '手掌']
ALL_CLASSES = ['OK', '比心', '拳头', '手掌', '竖大拇指']
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

# 人工复核后填写：每类保留的拼图编号（编号从 1 开始，按文件名排序）。
KEEP = {
    '比心': [
        1, 5, 7, 8, 10, 11, 13, 16, 17, 19, 22, 24, 25, 29, 30, 32, 33,
        34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
        52, 53, 54, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 68, 71,
        72, 73, 74, 75, 77, 80, 82, 84, 85, 88, 89, 90, 91, 93, 95, 102,
        103, 105, 110, 113, 114, 119, 120, 124, 125, 136, 142, 149, 156,
        162, 165, 167, 168, 170, 180, 187, 188, 189, 208, 211, 218, 223,
        224, 225, 232, 241, 274, 275, 284, 287, 288, 292, 293, 297, 304,
        305, 307, 308, 311, 312, 313, 317, 318, 320, 321, 327, 328, 331,
        338, 341, 343, 345, 347, 349, 350, 352, 353, 354, 355, 357, 358,
        364, 366, 370, 373, 374, 375, 378, 379, 380, 381, 383, 386, 389,
        391, 394, 396, 399, 406, 408, 410, 412, 417, 421, 428, 433, 437,
        441, 442, 443, 444, 445, 446, 447, 448, 449,
    ],
    '手掌': [2, 7, 46, 47, 48, 51, 75, 129, 367, 416],
}


def list_images(directory):
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(directory, '*' + ext)))
        files.extend(glob.glob(os.path.join(directory, '*' + ext.upper())))
    return sorted(set(files))


def get_font(size=15):
    for name in ['msyh.ttc', 'simhei.ttf', 'arial.ttf']:
        try:
            return ImageFont.truetype('C:/Windows/Fonts/' + name, size)
        except Exception:
            continue
    return ImageFont.load_default()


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


def build_manifest():
    manifest = {}
    for class_name in HARD_CLASSES:
        records = []
        for idx, path in enumerate(list_images(os.path.join(RAW_ROOT, class_name)), start=1):
            records.append({'idx': idx, 'path': path, 'filename': os.path.basename(path)})
        manifest[class_name] = records
    return manifest


def make_sheet(records, out_path, cols=8, cell=160):
    rows = (len(records) + cols - 1) // cols
    sheet = Image.new('RGB', (cell * cols, (cell + 26) * rows), (248, 248, 248))
    draw = ImageDraw.Draw(sheet)
    font = get_font(14)
    for i, record in enumerate(records):
        try:
            image = Image.open(record['path']).convert('RGB')
        except Exception:
            continue
        image.thumbnail((cell - 6, cell - 6))
        x, y = (i % cols) * cell, (i // cols) * (cell + 26)
        sheet.paste(image, (x + 3, y + 3))
        draw.text((x + 4, y + cell - 21), '#%d' % record['idx'], fill=(10, 10, 10), font=font)
        draw.text((x + 4, y + cell - 5), record['filename'][:20], fill=(80, 80, 80), font=font)
    sheet.save(out_path, quality=90)


def review():
    os.makedirs(OUT_DIR, exist_ok=True)
    manifest = build_manifest()
    with open(os.path.join(OUT_DIR, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    for class_name, records in manifest.items():
        for start in range(0, len(records), 40):
            page = start // 40 + 1
            out_path = os.path.join(OUT_DIR, '%s_%02d.jpg' % (class_name, page))
            make_sheet(records[start:start + 40], out_path)
        print('%s：%d 张，%d 页复核拼图' % (class_name, len(records), (len(records) + 39) // 40))
    print('复核目录：%s' % OUT_DIR)


def apply_keep():
    if not any(KEEP.values()):
        raise RuntimeError('KEEP 为空，请先人工复核并填写保留编号')
    if os.path.isdir(OUT_SPLIT):
        shutil.rmtree(OUT_SPLIT)
    shutil.copytree(BASE_SPLIT, OUT_SPLIT)

    known = []
    for split in ('train', 'test'):
        for class_name in ALL_CLASSES:
            for path in list_images(os.path.join(OUT_SPLIT, split, class_name)):
                try:
                    with Image.open(path) as image:
                        known.append(dhash(image.convert('RGB')))
                except Exception:
                    continue

    manifest = build_manifest()
    added = {name: 0 for name in HARD_CLASSES}
    skipped = {name: 0 for name in HARD_CLASSES}
    for class_name in HARD_CLASSES:
        by_idx = {record['idx']: record for record in manifest[class_name]}
        for idx in sorted(set(KEEP[class_name])):
            record = by_idx.get(idx)
            if record is None:
                raise RuntimeError('%s 中不存在编号 #%d，请重新生成复核拼图' % (class_name, idx))
            try:
                image = Image.open(record['path']).convert('RGB')
                digest = dhash(image)
            except Exception:
                skipped[class_name] += 1
                continue
            if any(hamming(digest, old) <= 6 for old in known):
                skipped[class_name] += 1
                continue
            known.append(digest)
            target = 'hard_%04d_%s' % (idx, record['filename'])
            shutil.copy2(record['path'], os.path.join(OUT_SPLIT, 'train', class_name, target))
            added[class_name] += 1

    for class_name in ALL_CLASSES:
        train_count = len(list_images(os.path.join(OUT_SPLIT, 'train', class_name)))
        test_count = len(list_images(os.path.join(OUT_SPLIT, 'test', class_name)))
        extra = '（新增 %d，重复或损坏跳过 %d）' % (added[class_name], skipped[class_name]) \
            if class_name in HARD_CLASSES else ''
        print('%-5s 训练 %4d 测试 %3d %s' % (class_name, train_count, test_count, extra))
    print('输出：%s；测试集与 v3 完全一致' % OUT_SPLIT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    apply_keep() if args.apply else review()
