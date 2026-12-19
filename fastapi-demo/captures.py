# -*- coding: utf-8 -*-
"""识别原图落盘与读取。

图片按日期分目录存放在 CAPTURE_DIR（默认 fastapi-demo/captures）下，
数据库只保存相对路径（如 20261219/<uuid>.jpg），便于整体迁移目录。
所有读取都做目录穿越校验，避免通过 api 读取 capture 根目录之外的文件。
"""

import os
import uuid
from datetime import datetime
from pathlib import Path

CAPTURE_ROOT = Path(
    os.getenv(
        "CAPTURE_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "captures"),
    )
).resolve()

SUFFIX_BY_FORMAT = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "BMP": ".bmp",
}


def suffix_for_format(image_format: str | None) -> str:
    """根据 PIL 识别出的图片格式选择磁盘后缀，保证浏览器能正确解析。"""
    return SUFFIX_BY_FORMAT.get((image_format or "").upper(), ".jpg")


def save_capture(data: bytes, suffix: str = ".jpg") -> str:
    """保存一张原始图片，返回相对 CAPTURE_ROOT 的路径。"""
    day = datetime.now().strftime("%Y%m%d")
    folder = CAPTURE_ROOT / day
    folder.mkdir(parents=True, exist_ok=True)
    filename = uuid.uuid4().hex + suffix
    (folder / filename).write_bytes(data)
    return f"{day}/{filename}"


def resolve_capture(relative: str | None) -> Path | None:
    """把相对路径解析为绝对路径；路径非法或文件不存在时返回 None。"""
    if not relative:
        return None
    target = (CAPTURE_ROOT / relative).resolve()
    if target.parent != CAPTURE_ROOT:
        # 只允许 capture 根目录下「日期」这一层，拦截 ../ 与多级嵌套
        if CAPTURE_ROOT not in target.parents:
            return None
    if not target.is_file():
        return None
    return target


def delete_capture(relative: str | None) -> None:
    """尽力删除图片文件；文件缺失不应影响记录删除。"""
    target = resolve_capture(relative)
    if target is None:
        return
    try:
        target.unlink()
    except OSError:
        pass
