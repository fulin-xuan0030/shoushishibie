# -*- coding: utf-8 -*-
"""第二轮清洗：应用复核结果，去重后重建数据集划分。

复核序号来自 17.scan_dataset.py 对 gesture_images_clean2 的扫描结果：
    review = 预测不符 + 低置信（<0.45），第 1 页 = 1~40，第 2 页 = 41~49。

输出：
    ./gesture_images_clean2/...
    ./gesture_images_split_clean2/train、test
"""

import glob
import json
import os
import random
import shutil

SCAN = '../.screenshots/clean2/scan.json'
SRC_ROOT = './gesture_images_clean2'
CLEAN_ROOT = './gesture_images_rebuilt_v2'
SPLIT_ROOT = './gesture_images_split_rebuilt_v2'
CLASS_NAMES = ['OK', '比心', '拳头', '手掌', '竖大拇指']
SEED = 42
TEST_RATIO = 0.2
DUP_HAMMING = 6

DELETE_POSITIONS = {
    2, 3, 6, 7, 9, 13, 14, 15, 17, 20, 21, 25, 26, 27, 28, 30, 31, 32, 33, 34, 36, 38, 40,
    41, 42, 43, 44, 46, 49,
}

RELABEL = {
    4: '比心', 5: '比心', 16: '竖大拇指', 22: '拳头', 23: '比心',
}


def hamming(a, b):
    return bin(a ^ b).count('1')


def main():
    with open(SCAN, encoding='utf-8') as f:
        records = json.load(f)

    mismatched = [r for r in records if r['pred'] != r['label']]
    uncertain = [r for r in records if r['pred'] == r['label'] and r['conf'] < 0.45]
    review = mismatched + uncertain
    print('复核列表 %d 条（不符 %d / 低置信 %d）' % (len(review), len(mismatched), len(uncertain)))

    final_label = {r['path']: r['label'] for r in records}
    for position in DELETE_POSITIONS:
        final_label.pop(review[position - 1]['path'], None)
    for position, name in RELABEL.items():
        final_label[review[position - 1]['path']] = name

    # 按图像哈希去重，优先保留先出现的样本
    kept, kept_hashes = [], []
    removed_dup = 0
    for record in records:
        if record['path'] not in final_label:
            continue
        if any(hamming(record['hash'], h) <= DUP_HAMMING for h in kept_hashes):
            removed_dup += 1
            continue
        kept_hashes.append(record['hash'])
        kept.append(record['path'])

    if os.path.isdir(CLEAN_ROOT):
        shutil.rmtree(CLEAN_ROOT)
    for name in CLASS_NAMES:
        os.makedirs(os.path.join(CLEAN_ROOT, name), exist_ok=True)

    counter = {name: 0 for name in CLASS_NAMES}
    for path in kept:
        name = final_label[path]
        counter[name] += 1
        ext = os.path.splitext(path)[1].lower()
        shutil.copy2(path, os.path.join(CLEAN_ROOT, name, '%s_%03d%s' % (name, counter[name], ext)))

    if os.path.isdir(SPLIT_ROOT):
        shutil.rmtree(SPLIT_ROOT)
    rng = random.Random(SEED)
    print('清洗后各类样本数：')
    for name in CLASS_NAMES:
        files = sorted(glob.glob(os.path.join(CLEAN_ROOT, name, '*')))
        rng.shuffle(files)
        take = max(1, int(round(len(files) * TEST_RATIO)))
        for split, chunk in (('test', files[:take]), ('train', files[take:])):
            out_dir = os.path.join(SPLIT_ROOT, split, name)
            os.makedirs(out_dir, exist_ok=True)
            for path in chunk:
                shutil.copy2(path, os.path.join(out_dir, os.path.basename(path)))
        print('  %s: %d 张（训练 %d / 测试 %d）' % (name, len(files), len(files) - take, take))

    total_train = sum(len(glob.glob(os.path.join(SPLIT_ROOT, 'train', n, '*'))) for n in CLASS_NAMES)
    total_test = sum(len(glob.glob(os.path.join(SPLIT_ROOT, 'test', n, '*'))) for n in CLASS_NAMES)
    print('去除重复 %d 张；总计：训练 %d / 测试 %d' % (removed_dup, total_train, total_test))


if __name__ == '__main__':
    main()
