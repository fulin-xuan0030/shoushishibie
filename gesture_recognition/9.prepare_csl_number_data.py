# -*- coding: utf-8 -*-
"""下载中国数字手语数据，并按原始图片分组划分训练集和测试集。"""

import random
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import requests

SOURCE_URL = (
    'https://codeload.github.com/tz28/Chinese-number-gestures-recognition/'
    'zip/refs/heads/master'
)
ARCHIVE_PATH = Path(tempfile.gettempdir()) / 'chinese_number_gestures_master.zip'
ARCHIVE_ROOT = 'Chinese-number-gestures-recognition-master/'
IMAGE_ROOT = ARCHIVE_ROOT + 'digital_gesture_recognition/resized_img/'
DATA_DIR = Path(__file__).resolve().parent / 'csl_number_images_split'
SAMPLES_PER_GROUP = 24
TEST_RATIO = 0.2
RANDOM_SEED = 42


def download_archive():
    if ARCHIVE_PATH.exists():
        return
    print('下载中国数字手语数据...')
    with requests.get(SOURCE_URL, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with ARCHIVE_PATH.open('wb') as file:
            shutil.copyfileobj(response.raw, file)


def read_groups(archive):
    groups = defaultdict(list)
    for member in archive.namelist():
        if not member.startswith(IMAGE_ROOT) or not member.lower().endswith('.jpg'):
            continue
        parts = Path(member[len(IMAGE_ROOT):]).name.split('_')
        if len(parts) < 2:
            continue
        try:
            group_key = (int(parts[0]), int(parts[1]))
        except ValueError:
            continue
        groups[group_key].append(member)

    expected_labels = set(range(11))
    actual_labels = {label for label, _ in groups}
    if actual_labels != expected_labels:
        raise RuntimeError('数据标签不完整：%s' % sorted(actual_labels))
    return groups


def main():
    download_archive()
    rng = random.Random(RANDOM_SEED)
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)

    total = {'train': 0, 'test': 0}
    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        groups = read_groups(archive)
        for label in range(11):
            label_groups = [groups[(label, original_id)]
                            for original_id in sorted({oid for lab, oid in groups if lab == label})]
            rng.shuffle(label_groups)
            test_group_count = max(1, round(len(label_groups) * TEST_RATIO))
            test_groups = {id(group) for group in label_groups[:test_group_count]}
            class_name = '数字%d' % label
            counts = {'train': 0, 'test': 0}

            for group in label_groups:
                subset = 'test' if id(group) in test_groups else 'train'
                selected = sorted(group)
                rng.shuffle(selected)
                selected = selected[:SAMPLES_PER_GROUP]
                save_dir = DATA_DIR / subset / class_name
                save_dir.mkdir(parents=True, exist_ok=True)
                for member in selected:
                    (save_dir / Path(member).name).write_bytes(archive.read(member))
                counts[subset] += len(selected)
                total[subset] += len(selected)

            print('%s：原图%d张，训练%d张，测试%d张' % (
                class_name, len(label_groups), counts['train'], counts['test']))

        license_path = ARCHIVE_ROOT + 'LICENSE'
        (DATA_DIR / 'LICENSE.txt').write_bytes(archive.read(license_path))

    print('数据准备完成：训练%d张，测试%d张' % (total['train'], total['test']))
    print('保存目录：%s' % DATA_DIR)


if __name__ == '__main__':
    main()
