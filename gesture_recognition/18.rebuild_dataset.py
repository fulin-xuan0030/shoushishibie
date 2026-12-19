# -*- coding: utf-8 -*-
"""数据集清洗第二步：按人工复核结果删除错图、修正标签，重建训练/测试划分。

复核编号（position）对应 17.scan_dataset.py 生成的复核列表顺序：
    review = 预测不符样本 + 低置信正确样本
    第 1 页 = 1~40，第 2 页 = 41~80，依次类推。

输出：
    ./gesture_images_clean2/<类别>/...   清洗后的数据集
    ./gesture_images_split_v4/train、test   重新划分（分层 80/20）
"""

import glob
import json
import os
import random
import shutil

from PIL import Image

SCAN = '../.screenshots/clean/scan.json'
SRC_ROOT = './gesture_images_clean2'
CLEAN_ROOT = './gesture_images_rebuilt'
SPLIT_ROOT = './gesture_images_split_rebuilt'
CLASS_NAMES = ['OK', '比心', '拳头', '手掌', '竖大拇指']
SEED = 42
TEST_RATIO = 0.2

# 需要删除的复核序号（无关图、拼图、海报、明显错标、无手势）
DELETE_POSITIONS = {
    1, 8, 9, 10, 11, 13, 15, 16, 28, 32, 33,
    45, 48, 49, 50, 51, 52, 54, 56, 57, 59, 60, 62, 64, 65, 80,
    92, 95, 96, 97, 99,
    126, 128, 129, 133, 134, 141, 150,
    163, 164, 165, 167, 172, 173, 174, 175, 176, 178, 180, 182, 184, 186, 187, 188, 190,
    205, 207, 210,
}

# 需要修正标签的复核序号 -> 正确类别
RELABEL = {
    2: '竖大拇指', 4: '竖大拇指', 20: '竖大拇指',
    47: '比心', 53: '竖大拇指', 55: '竖大拇指', 58: 'OK', 63: 'OK',
    124: '竖大拇指', 162: '比心', 179: 'OK', 208: '比心',
}


def main():
    with open(SCAN, encoding='utf-8') as f:
        records = json.load(f)

    mismatched = [r for r in records if r['pred'] != r['label']]
    uncertain = [r for r in records if r['pred'] == r['label'] and r['conf'] < 0.55]
    review = mismatched + uncertain

    if len(review) != 212:
        raise RuntimeError('复核列表数量与预期不一致：%d' % len(review))

    final_label = {r['path']: r['label'] for r in records}
    for position in sorted(set(DELETE_POSITIONS) | set(RELABEL)):
        if not 1 <= position <= len(review):
            raise RuntimeError('复核序号越界：%d' % position)
    for position in DELETE_POSITIONS:
        final_label.pop(review[position - 1]['path'], None)
    for position, name in RELABEL.items():
        final_label[review[position - 1]['path']] = name

    # 写入清洗后的目录，并按内容哈希去重
    if os.path.isdir(CLEAN_ROOT):
        shutil.rmtree(CLEAN_ROOT)
    for name in CLASS_NAMES:
        os.makedirs(os.path.join(CLEAN_ROOT, name), exist_ok=True)

    counter = {name: 0 for name in CLASS_NAMES}
    for path, name in final_label.items():
        counter[name] += 1
        target = os.path.join(CLEAN_ROOT, name, '%s_%03d%s' % (name, counter[name], os.path.splitext(path)[1].lower()))
        shutil.copy2(path, target)

    # 分层划分 train / test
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
    print('总计：训练 %d / 测试 %d' % (total_train, total_test))


if __name__ == '__main__':
    main()
