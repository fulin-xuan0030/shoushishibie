# -*- coding: utf-8 -*-
"""难例回流：把识别错判的原图写回训练集。

- 类别体系从真实训练目录扫描得到，避免写进不存在的类别目录。
- 通用手势写进 gesture_images_split_v4/train，数字手语写进 csl_number_images_split/train。
- 只写训练集，不碰测试集（测试集是评估基准，见 25.review_hard_cases.py）。
- 用 dhash + 汉明距离去重，逻辑与 25.review_hard_cases.py 保持一致。
"""

import os
import uuid
from pathlib import Path

from PIL import Image

GESTURE_ROOT = Path(
    os.getenv("GESTURE_ROOT", r"D:\shoushishibie\gesture_recognition")
).resolve()

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DUP_HAMMING = 6

# 目标数据集：key -> (展示名, train 目录)。类别在首次使用时从目录扫描。
DATASETS = {
    "gesture": {
        "name": "通用手势(5类)",
        "train_dir": GESTURE_ROOT / "gesture_images_split_v4" / "train",
    },
    "csl_number": {
        "name": "中国数字手语(0-10)",
        "train_dir": GESTURE_ROOT / "csl_number_images_split" / "train",
    },
}


def list_images(directory: Path):
    if not directory.is_dir():
        return []
    found = []
    for ext in IMG_EXTS:
        found.extend(directory.glob("*" + ext))
        found.extend(directory.glob("*" + ext.upper()))
    return sorted(set(found))


def classes_of(dataset_key: str):
    """从训练目录扫描类别（子目录名），按名称排序。"""
    config = DATASETS.get(dataset_key)
    if config is None:
        return []
    root = config["train_dir"]
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def list_labels():
    """前端下拉用的有序标签：先 5 类手势，再数字 0-10。"""
    order = ["OK", "比心", "拳头", "手掌", "竖大拇指"]
    labels = []
    for key in ("gesture", "csl_number"):
        present = classes_of(key)
        labels.extend([name for name in order if name in present])
        labels.extend(name for name in present if name not in order and name not in labels)
    # 去重保序
    seen = set()
    return [label for label in labels if not (label in seen or seen.add(label))]


def dataset_for_label(label: str):
    """返回包含该类别的数据集 key；找不到返回 None。"""
    for key in DATASETS:
        if label in classes_of(key):
            return key
    return None


def dhash(image: Image.Image, size=8):
    gray = image.convert("L").resize((size + 1, size), Image.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(size):
        for col in range(size):
            left = pixels[row * (size + 1) + col]
            right = pixels[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def write_back(source: Path, label: str, record_id: int) -> dict:
    """把一张原图写进 train/<label>/。

    返回 {status, label, dataset, path, detail}：
      status = 'written' | 'duplicate'
      path 为相对 GESTURE_ROOT 的路径，可用于撤销；duplicate 时为 None。
    """
    dataset_key = dataset_for_label(label)
    if dataset_key is None:
        raise ValueError("类别 %s 在训练数据集中不存在，无法写回" % label)

    with Image.open(source) as image:
        rgb = image.convert("RGB")
        digest = dhash(rgb)

    target_dir = DATASETS[dataset_key]["train_dir"] / label
    if not target_dir.is_dir():
        raise FileNotFoundError("训练类别目录不存在：%s" % target_dir)

    for existing in list_images(target_dir):
        try:
            with Image.open(existing) as other:
                if hamming(digest, dhash(other.convert("RGB"))) <= DUP_HAMMING:
                    return {
                        "status": "duplicate",
                        "label": label,
                        "dataset": dataset_key,
                        "path": None,
                        "detail": "与已有样本近似，已跳过",
                    }
        except Exception:
            continue

    filename = "feedback_%d_%s_%s.jpg" % (record_id, label, uuid.uuid4().hex[:8])
    target = target_dir / filename
    rgb.save(target, "JPEG", quality=90)
    return {
        "status": "written",
        "label": label,
        "dataset": dataset_key,
        "path": str(target.resolve().relative_to(GESTURE_ROOT)),
        "detail": "已写回训练集（仅 train，不影响测试集）",
    }


def remove_backfill(relative: str | None) -> bool:
    """撤销写回：删除训练目录里的那份拷贝。"""
    if not relative:
        return False
    target = (GESTURE_ROOT / relative).resolve()
    if GESTURE_ROOT not in target.parents or not target.is_file():
        return False
    try:
        target.unlink()
        return True
    except OSError:
        return False


def dataset_overview():
    """返回各数据集的类别与样本数，供页面顶部展示。"""
    return [
        {
            "key": key,
            "name": config["name"],
            "classes": [
                {"label": name, "count": len(list_images(config["train_dir"] / name))}
                for name in classes_of(key)
            ],
        }
        for key, config in DATASETS.items()
    ]
