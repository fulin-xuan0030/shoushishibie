# -*- coding: utf-8 -*-
"""第三轮清洗（只针对人工复核确认的问题测试图）：
    1. 删除不是有效手势的图片（插画、首饰、V 手势、点踩、无手势人像、拼图）；
    2. 修正明显错标的标签（竖大拇指被标成 OK、双手比心被标成手掌）。

作用范围：gesture_images_clean2（合并库）与 gesture_images_split_clean2/test（测试划分）。
处理完成后需重新运行 23.build_expanded_split.py 重建 v3 划分。

用法（在 gesture_recognition/ 下运行）：
    python 24.cleanup_test_set.py
"""

import os
import shutil

MERGED_ROOT = './gesture_images_clean2'
SPLIT_TEST = './gesture_images_split_clean2/test'

# 文件名 -> 所在类别（删除整张图）
DELETE = {
    'OK_019.jpg': 'OK',          # 卡通 OK logo，非真实手部照片
    '比心_018.jpg': '比心',        # 人像，无手势
    '比心_027.jpg': '比心',        # 双手围脸，非明确比心
    '比心_030.jpg': '比心',        # 人像，无手势
    '比心_104.jpg': '比心',        # 双手比 V，非比心
    '拳头_114.jpg': '拳头',        # 线稿插画，非真实照片
    '手掌_066.jpg': '手掌',        # 六宫格插画
    '手掌_086.jpg': '手掌',        # 插画
    '手掌_113.jpg': '手掌',        # 手形首饰，无手势
    '竖大拇指_044.jpg': '竖大拇指',  # 四张点踩手势
}

# 文件名 -> (原类别, 正确类别)
RELABEL = {
    'OK_037.jpg': ('OK', '竖大拇指'),   # 图中是双手竖大拇指
    'OK_073.jpg': ('OK', '竖大拇指'),   # 图中是双手竖大拇指
    '手掌_054.jpg': ('手掌', '比心'),    # 双手围成心形
}


def apply(root, split=None):
    deleted, relabeled = 0, 0
    base = os.path.join(root, split) if split else root
    for name, class_name in DELETE.items():
        path = os.path.join(base, class_name, name)
        if os.path.exists(path):
            os.remove(path)
            deleted += 1
    for name, (old_name, new_name) in RELABEL.items():
        source = os.path.join(base, old_name, name)
        target = os.path.join(base, new_name, name)
        if os.path.exists(source):
            shutil.move(source, target)
            relabeled += 1
    print('%s：删除 %d 张，改标 %d 张' % (base, deleted, relabeled))


def count(root, split=None):
    base = os.path.join(root, split) if split else root
    total = 0
    detail = []
    for class_name in sorted(os.listdir(base)):
        class_dir = os.path.join(base, class_name)
        if not os.path.isdir(class_dir):
            continue
        number = len([f for f in os.listdir(class_dir) if os.path.isfile(os.path.join(class_dir, f))])
        total += number
        detail.append('%s:%d' % (class_name, number))
    print('%s -> %d（%s）' % (base, total, ' '.join(detail)))


if __name__ == '__main__':
    apply(MERGED_ROOT)
    apply(SPLIT_TEST.rsplit('/', 1)[0], 'test')
    count(MERGED_ROOT)
    count(SPLIT_TEST.rsplit('/', 1)[0], 'test')
