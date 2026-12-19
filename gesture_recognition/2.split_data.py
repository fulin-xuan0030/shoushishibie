# -*- coding: utf-8 -*-
"""
② 训练 / 测试集划分（8:2）

用法（必须在 gesture_recognition/ 目录下运行）：
    python 2.split_data.py

输入：./gesture_images_clean2/<类别>/    清洗后的手势图片
输出：./gesture_images_split_rebuilt/train/<类别>/   每类 80%
      ./gesture_images_split_rebuilt/test/<类别>/    每类 20%

说明：
    固定随机种子 42，保证每次划分结果一致，便于复现实验。
"""

import os
import random
import shutil

SRC_DIR = './gesture_images_clean2'
DST_DIR = './gesture_images_split_rebuilt'
SPLIT_RATIO = 0.8
RANDOM_SEED = 42

# Windows 下 glob 会大小写重复匹配，这里统一用后缀小写集合过滤
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def list_images(folder):
    """列出文件夹内的图片文件（按文件名排序，保证顺序稳定）。"""
    if not os.path.isdir(folder):
        return []
    files = []
    seen = set()
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        if os.path.splitext(name)[1].lower() not in IMG_EXTS:
            continue
        key = name.lower()
        if key in seen:      # 去掉 Windows 大小写重复项
            continue
        seen.add(key)
        files.append(path)
    return files


def split_train_test_dataset(src_dir=SRC_DIR, dst_dir=DST_DIR, ratio=SPLIT_RATIO):
    """按类别做 8:2 划分，复制到 train / test 目录。"""
    if not os.path.isdir(src_dir):
        print('未找到原始数据目录：%s，请先运行 1.download_data.py' % src_dir)
        return

    class_names = [d for d in sorted(os.listdir(src_dir))
                   if os.path.isdir(os.path.join(src_dir, d)) and list_images(os.path.join(src_dir, d))]
    if not class_names:
        print('原始数据目录 %s 下没有可用的图片，请先运行 1.download_data.py' % src_dir)
        return

    # 清空旧的划分结果，避免残留旧文件导致统计不一致
    for sub in ('train', 'test'):
        sub_dir = os.path.join(dst_dir, sub)
        if os.path.isdir(sub_dir):
            shutil.rmtree(sub_dir)

    print('========== 开始划分训练集/测试集（8:2）==========')
    random.seed(RANDOM_SEED)
    total_train, total_test = 0, 0

    for class_name in class_names:
        images = list_images(os.path.join(src_dir, class_name))
        random.shuffle(images)
        split_idx = int(len(images) * ratio)
        train_images = images[:split_idx]
        test_images = images[split_idx:]

        for subset, subset_images in (('train', train_images), ('test', test_images)):
            save_dir = os.path.join(dst_dir, subset, class_name)
            os.makedirs(save_dir, exist_ok=True)
            for path in subset_images:
                shutil.copy2(path, os.path.join(save_dir, os.path.basename(path)))

        total_train += len(train_images)
        total_test += len(test_images)
        print('✋ 「%s」：总%d张 → 训练集%d张 | 测试集%d张'
              % (class_name, len(images), len(train_images), len(test_images)))

    print('========== 数据集划分完成 ==========')
    print('📊 整体统计：训练集%d张 | 测试集%d张' % (total_train, total_test))


if __name__ == '__main__':
    split_train_test_dataset()
