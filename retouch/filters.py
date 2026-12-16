"""一键滤镜预设。

第一版用稳定的色调参数组合实现；后续可扩展为读取 ``.cube`` LUT 文件，
只需在 :func:`apply_filter` 中增加 LUT 分支即可。
"""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from . import adjustments as adj

# 每个预设是一组调节参数；mono=True 时先去色。
PRESETS: Dict[str, Dict[str, float]] = {
    "none": {},
    "natural": {"contrast": 6, "saturation": 6},
    "japanese": {
        "brightness": 10,
        "contrast": -12,
        "saturation": -12,
        "temperature": -8,
    },
    "film": {
        "contrast": 12,
        "saturation": -8,
        "temperature": 8,
        "sharpen": 10,
    },
    "cool": {"temperature": -26},
    "warm": {"temperature": 26},
    "mono": {"mono": True},
}

# 界面展示顺序与中文名。
FILTER_LABELS = {
    "none": "原图",
    "natural": "自然",
    "japanese": "日系",
    "film": "胶片",
    "cool": "冷调",
    "warm": "暖调",
    "mono": "黑白",
}

LABEL_TO_KEY = {v: k for k, v in FILTER_LABELS.items()}


def apply_filter(bgr: np.ndarray, name: str = "none") -> np.ndarray:
    """按名称应用滤镜；未知名称或 ``none`` 原样返回。"""
    key = str(name or "none").strip().lower()
    preset = PRESETS.get(key)
    if preset is None:
        return bgr

    if preset.get("mono"):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    out = adj.brightness_contrast(
        bgr,
        int(preset.get("brightness", 0)),
        int(preset.get("contrast", 0)),
    )
    out = adj.saturation(out, int(preset.get("saturation", 0)))
    out = adj.temperature(out, int(preset.get("temperature", 0)))
    out = adj.sharpen(out, int(preset.get("sharpen", 0)))
    return out
