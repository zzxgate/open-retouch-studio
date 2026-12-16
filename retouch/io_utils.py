"""图像读写工具，兼容 Windows 中文路径与手机照片 EXIF 方向。

读取优先使用 Pillow（自动应用 EXIF Orientation），失败时回退到
``numpy.fromfile`` + ``cv2.imdecode``；写出使用 ``imencode`` + ``tofile``，
避免 ``cv2.imwrite`` 在非 ASCII 路径上失败。
"""

from __future__ import annotations

import os
from typing import List

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _read_with_pillow(path: str) -> np.ndarray:
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        rgb = np.asarray(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _read_with_cv2(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"文件为空或无法读取: {path}")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法解码图像（格式不支持或文件已损坏）: {path}")
    return img


def read_image(path: str) -> np.ndarray:
    """读取图像为 BGR uint8；自动按 EXIF 方向旋转，失败时抛出异常。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到图像文件: {path}")

    try:
        return _read_with_pillow(path)
    except Exception:
        return _read_with_cv2(path)


def write_image(
    path: str, image_bgr: np.ndarray, jpeg_quality: int = 95
) -> None:
    """写出图像，自动创建父目录，并按扩展名选择编码参数。"""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)

    ext = os.path.splitext(path)[1] or ".jpg"
    params: List[int] = []
    if ext.lower() in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    elif ext.lower() == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]

    ok, buffer = cv2.imencode(ext, image_bgr, params)
    if not ok:
        raise IOError(f"图像编码失败: {path}")
    buffer.tofile(path)


def list_images(folder: str) -> List[str]:
    """列出文件夹下（不递归）所有支持的图像文件，按文件名排序。"""
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"不是有效目录: {folder}")

    result = []
    for name in sorted(os.listdir(folder)):
        full = os.path.join(folder, name)
        if os.path.isfile(full) and os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
            result.append(full)
    return result
