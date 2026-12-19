# -*- coding: utf-8 -*-
"""训练实验看板的数据源。

设计要点：直接从 gesture_recognition/models/*.pth 的 checkpoint 内嵌元数据
还原实验指标——训练脚本无需任何改动，保存一次权重就自动生成一条实验记录。
训练曲线取 checkpoint 的 history；混淆矩阵 checkpoint 未存储，按统一测试集
现算并缓存，保证不同版本在同一测试集上可比。
"""

import glob
import os
import re
import threading
from datetime import datetime

import torch
from PIL import Image

import predictor

GESTURE_ROOT = predictor.GESTURE_ROOT
MODEL_DIR = os.path.join(GESTURE_ROOT, "models")
TEST_DIRS = {
    "gesture5": os.path.join(GESTURE_ROOT, "gesture_images_split_v4", "test"),
    "csl_number": os.path.join(GESTURE_ROOT, "csl_number_images_split", "test"),
}
FAMILY_NAMES = {
    "gesture5": "手势 5 类",
    "csl_number": "数字手语 0-10",
    "other": "其他体系",
}
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

_lock = threading.Lock()
_meta_cache = {}       # exp_id -> (signature, meta)
_confusion_cache = {}  # exp_id -> (signature, result)


def _signature(path):
    stat = os.stat(path)
    return (stat.st_mtime_ns, stat.st_size)


def _resolve(exp_id):
    """把实验 id 解析为模型文件，拒绝路径穿越。"""
    if not SAFE_ID.match(exp_id or ""):
        raise ValueError("非法的实验标识")
    path = os.path.join(MODEL_DIR, exp_id + ".pth")
    root = os.path.abspath(MODEL_DIR)
    target = os.path.abspath(path)
    if os.path.commonpath([root, target]) != root or not os.path.isfile(target):
        raise FileNotFoundError("未找到实验权重：" + exp_id)
    return target


def _load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _to_float(value):
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def _history_points(history):
    """兼容两种 history 格式：逐 epoch 的 list[dict] 或按指标分组的 dict[list]。"""
    points = []
    if isinstance(history, dict):
        series = {key: value for key, value in history.items() if isinstance(value, list)}
        length = max((len(value) for value in series.values()), default=0)
        for index in range(length):
            points.append({
                "epoch": index + 1,
                "train_loss": _to_float(series.get("train_loss", [None] * length)[index]) if len(series.get("train_loss", [])) > index else None,
                "train_acc": _to_float(series.get("train_acc", [None] * length)[index]) if len(series.get("train_acc", [])) > index else None,
                "test_loss": _to_float(series.get("test_loss", [None] * length)[index]) if len(series.get("test_loss", [])) > index else None,
                "test_acc": _to_float(series.get("test_acc", [None] * length)[index]) if len(series.get("test_acc", [])) > index else None,
                "macro_acc": _to_float(series.get("macro_acc", [None] * length)[index]) if len(series.get("macro_acc", [])) > index else None,
            })
    elif isinstance(history, list):
        for index, item in enumerate(history):
            if not isinstance(item, dict):
                continue
            points.append({
                "epoch": index + 1,
                "train_loss": _to_float(item.get("train_loss")),
                "train_acc": _to_float(item.get("train_acc")),
                "test_loss": _to_float(item.get("test_loss")),
                "test_acc": _to_float(item.get("test_acc")),
                "macro_acc": _to_float(item.get("macro_acc")),
            })
    return points


def _load_eval_model(exp_id, checkpoint, arch, num_classes):
    """构造评估模型，兼容两种权重结构。

    训练脚本有的直接用 models.resnet18(...)（键名 conv1.weight），有的套了
    GestureCNN/GestureAlexNet 外壳（键名 backbone.conv1.weight）。predictor 的
    网络统一带 backbone 外壳，因此给原生权重补前缀后再加载。
    MobileNetV3 的 checkpoint 本身就是原生网络，保持原样。
    """
    model = predictor.build_network(arch, num_classes)
    state = checkpoint["model_state_dict"]
    if arch != "mobilenetv3":
        keys = list(state.keys())
        if keys and not keys[0].startswith("backbone."):
            state = {"backbone." + key: value for key, value in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


def _family_of(class_names):
    names = list(class_names or [])
    if len(names) == 11 and any(str(name).startswith("数字") for name in names):
        return "csl_number"
    if set(names) == {"OK", "比心", "拳头", "手掌", "竖大拇指"}:
        return "gesture5"
    return "other"


def _arch_of(exp_id, checkpoint):
    low = exp_id.lower()
    arch = str(checkpoint.get("arch") or "").lower()
    if "alexnet" in low or arch == "alexnet":
        return "alexnet"
    if "mobilenet" in low or arch == "mobilenetv3":
        return "mobilenetv3"
    return "resnet18"


def _meta(exp_id, path):
    """读取并归一单个 checkpoint 的元数据，按文件签名缓存。"""
    signature = _signature(path)
    with _lock:
        cached = _meta_cache.get(exp_id)
        if cached and cached[0] == signature:
            return cached[1]

    checkpoint = _load(path)
    class_names = list(checkpoint.get("class_names") or [])
    has_history = bool(_history_points(checkpoint.get("history")))
    per_class = checkpoint.get("per_class_accuracy")
    img_size = _to_float(checkpoint.get("img_size"))
    meta = {
        "id": exp_id,
        "file": exp_id + ".pth",
        "family": _family_of(class_names),
        "family_name": FAMILY_NAMES[_family_of(class_names)],
        "classes": [str(name) for name in class_names],
        "num_classes": len(class_names),
        "arch": _arch_of(exp_id, checkpoint),
        "img_size": int(img_size) if img_size else 128,
        "epochs": int(checkpoint.get("epochs") or checkpoint.get("epoch") or 0),
        "size_mb": round(os.path.getsize(path) / 1024 / 1024, 1),
        "trained_at": datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M"),
        "has_history": has_history,
        "per_class_accuracy": [_to_float(value) for value in per_class] if per_class else [],
        "note": checkpoint.get("training") or checkpoint.get("source") or "",
        "val_accuracy": _to_float(checkpoint.get("val_accuracy")),
        "test_accuracy": _to_float(checkpoint.get("test_accuracy")),
        "tta_accuracy": _to_float(checkpoint.get("test_accuracy_tta")),
        "final_accuracy": _to_float(checkpoint.get("final_accuracy")),
        "macro_accuracy": _to_float(checkpoint.get("macro_accuracy")),
        "teacher_accuracy": _to_float(checkpoint.get("teacher_accuracy")),
        "student_accuracy": _to_float(checkpoint.get("student_accuracy")),
    }
    # 主指标优先级：TTA 测试集 > 单次测试集 > 最终准确率 > 学生模型准确率
    for key, label in (
        ("tta_accuracy", "TTA 测试集"),
        ("test_accuracy", "测试集"),
        ("final_accuracy", "最终准确率"),
        ("student_accuracy", "学生模型"),
    ):
        if meta[key] is not None:
            meta["primary_accuracy"] = meta[key]
            meta["primary_source"] = label
            break
    else:
        meta["primary_accuracy"] = None
        meta["primary_source"] = "—"

    with _lock:
        _meta_cache[exp_id] = (signature, meta)
    return meta


def list_experiments():
    """扫描所有权重，返回实验列表与汇总信息。"""
    if not os.path.isdir(MODEL_DIR):
        return {"experiments": [], "summary": {}, "families": [], "active_models": []}

    active_by_file = {}
    for key, config in predictor.MODEL_REGISTRY.items():
        active_by_file[os.path.splitext(os.path.basename(config["path"]))[0]] = key

    rows = []
    for path in glob.glob(os.path.join(MODEL_DIR, "*.pth")):
        exp_id = os.path.splitext(os.path.basename(path))[0]
        try:
            meta = _meta(exp_id, path)
        except Exception:
            continue
        meta["is_active"] = exp_id in active_by_file
        meta["active_key"] = active_by_file.get(exp_id)
        rows.append(meta)
    rows.sort(key=lambda item: (item["trained_at"], item["primary_accuracy"] or 0), reverse=True)

    scored = [row for row in rows if row["primary_accuracy"] is not None]
    best = max(scored, key=lambda row: row["primary_accuracy"]) if scored else None

    families = []
    for key in ("gesture5", "csl_number", "other"):
        items = [row for row in rows if row["family"] == key]
        if not items:
            continue
        family_best = max(
            (row for row in items if row["primary_accuracy"] is not None),
            key=lambda row: row["primary_accuracy"],
            default=None,
        )
        families.append({
            "key": key,
            "name": FAMILY_NAMES[key],
            "count": len(items),
            "best_accuracy": family_best["primary_accuracy"] if family_best else None,
            "best_id": family_best["id"] if family_best else None,
        })

    gesture_runs = sorted(
        (row for row in rows if row["family"] == "gesture5" and row["primary_accuracy"] is not None),
        key=lambda row: row["trained_at"],
    )
    latest_gain = None
    if len(gesture_runs) >= 2:
        latest_gain = round(
            (gesture_runs[-1]["primary_accuracy"] - gesture_runs[-2]["primary_accuracy"]) * 100, 2
        )

    summary = {
        "total": len(rows),
        "with_metrics": len(scored),
        "best_accuracy": best["primary_accuracy"] if best else None,
        "best_id": best["id"] if best else None,
        "best_name": best["file"] if best else None,
        "latest_trained_at": rows[0]["trained_at"] if rows else None,
        "gesture_latest_gain": latest_gain,
        "total_size_mb": round(sum(row["size_mb"] for row in rows), 1),
    }
    return {
        "experiments": rows,
        "summary": summary,
        "families": families,
        "active_models": [
            {"key": key, "name": config["name"], "file": os.path.basename(config["path"])}
            for key, config in predictor.MODEL_REGISTRY.items()
        ],
    }


def get_history(exp_id):
    """返回训练曲线（逐 epoch 的 loss / acc）。"""
    path = _resolve(exp_id)
    checkpoint = _load(path)
    points = _history_points(checkpoint.get("history"))
    return {
        "id": exp_id,
        "file": exp_id + ".pth",
        "has_history": bool(points),
        "points": points,
        "message": None if points else "该权重未保存逐 epoch 训练曲线",
    }


def compute_confusion(exp_id):
    """在统一测试集上现算混淆矩阵；结果按文件签名缓存。"""
    path = _resolve(exp_id)
    signature = _signature(path)
    with _lock:
        cached = _confusion_cache.get(exp_id)
        if cached and cached[0] == signature:
            return cached[1]

    checkpoint = _load(path)
    class_names = [str(name) for name in (checkpoint.get("class_names") or [])]
    family = _family_of(class_names)
    test_dir = TEST_DIRS.get(family)
    if not class_names or not test_dir or not os.path.isdir(test_dir):
        return {"available": False, "reason": "该模型体系暂无可评估的测试集"}

    samples = []
    for label, name in enumerate(class_names):
        class_dir = os.path.join(test_dir, name)
        if not os.path.isdir(class_dir):
            return {"available": False, "reason": "测试集缺少类别目录：" + name}
        for filename in os.listdir(class_dir):
            if filename.lower().endswith(IMG_EXTS):
                samples.append((os.path.join(class_dir, filename), label))
    if not samples:
        return {"available": False, "reason": "测试集为空"}

    arch = _arch_of(exp_id, checkpoint)
    img_size = int(_to_float(checkpoint.get("img_size")) or 128)
    try:
        model = _load_eval_model(exp_id, checkpoint, arch, len(class_names))
    except Exception as error:
        return {"available": False, "reason": "模型结构加载失败：" + str(error)[:120]}

    transform = predictor.build_transform(img_size, center_crop=(arch == "resnet18"))
    matrix = [[0] * len(class_names) for _ in class_names]
    correct = 0
    evaluated = 0
    with torch.inference_mode():
        for start in range(0, len(samples), 32):
            chunk = samples[start:start + 32]
            images = []
            labels = []
            for image_path, label in chunk:
                try:
                    with Image.open(image_path) as image:
                        images.append(transform(image.convert("RGB")))
                    labels.append(label)
                except Exception:
                    continue
            if not images:
                continue
            predictions = model(torch.stack(images)).argmax(dim=1).tolist()
            for true_label, pred_label in zip(labels, predictions):
                matrix[true_label][pred_label] += 1
                evaluated += 1
                if true_label == pred_label:
                    correct += 1

    if not evaluated:
        return {"available": False, "reason": "测试集图片均无法解析"}

    per_class = []
    for label in range(len(class_names)):
        row_total = sum(matrix[label])
        per_class.append(round(matrix[label][label] / row_total, 4) if row_total else None)

    result = {
        "available": True,
        "id": exp_id,
        "classes": class_names,
        "matrix": matrix,
        "accuracy": round(correct / evaluated, 4),
        "per_class_accuracy": per_class,
        "total": evaluated,
        "dataset": os.path.relpath(test_dir, GESTURE_ROOT).replace("\\", "/"),
        "note": "统一测试集现算，可跨版本对比；与训练时记录的准确率可能不同",
    }
    with _lock:
        _confusion_cache[exp_id] = (signature, result)
    return result
