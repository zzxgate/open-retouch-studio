"""人像美化：磨皮、美白、红润。

这些函数都支持传入皮肤蒙版，只作用于皮肤区域；``mask`` 为 0-255 的单通道图。
蒙版在调色之前基于原图计算，避免调色后肤色阈值漂移。
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def _blend_with_mask(
    original: np.ndarray,
    effect: np.ndarray,
    amount: int,
    mask: Optional[np.ndarray],
    no_mask_strength: float,
) -> np.ndarray:
    """按强度与蒙版把效果层混合回原图。"""
    a = max(0.0, min(1.0, float(amount) / 100.0))
    if a <= 0:
        return original

    if mask is not None:
        m = np.clip(mask.astype(np.float32) * a, 0, 255).astype(np.uint8)
        alpha = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
    else:
        # 没有蒙版时只使用较低的全局强度，避免头发 / 背景被过度处理。
        alpha = a * no_mask_strength

    out = original.astype(np.float32) * (1.0 - alpha) + effect.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# 公共别名：供流水线在不同磨皮算法之间复用同一套蒙版混合逻辑。
blend_with_mask = _blend_with_mask


def smooth_skin(
    bgr: np.ndarray, amount: int = 0, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """保边磨皮：使用双边滤波在抹平皮肤瑕疵的同时保留五官边缘。"""
    if amount <= 0:
        return bgr

    a = float(amount) / 100.0
    sigma_color = 30.0 + a * 50.0

    smoothed = cv2.bilateralFilter(bgr, d=9, sigmaColor=sigma_color, sigmaSpace=sigma_color)
    smoothed = cv2.bilateralFilter(
        smoothed, d=7, sigmaColor=sigma_color * 0.6, sigmaSpace=sigma_color * 0.6
    )
    return _blend_with_mask(bgr, smoothed, amount, mask, no_mask_strength=0.5)


def whiten_skin(
    bgr: np.ndarray, amount: int = 0, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """皮肤美白：提亮皮肤区域，强度过高时会自然趋向高光而不是死白。"""
    if amount <= 0:
        return bgr

    a = float(amount) / 100.0
    lifted = np.clip(bgr.astype(np.float32) + a * 22.0, 0, 255).astype(np.uint8)
    return _blend_with_mask(bgr, lifted, amount, mask, no_mask_strength=0.4)


def blush_skin(
    bgr: np.ndarray, amount: int = 0, mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """增加气色红润感：用淡红色以 screen 方式低透明度叠加。"""
    if amount <= 0:
        return bgr

    # BGR 淡红色
    tint = np.empty_like(bgr)
    tint[:, :] = (120, 150, 230)

    x = bgr.astype(np.float32)
    c = tint.astype(np.float32)
    screen = 255.0 - (255.0 - x) * (255.0 - c) / 255.0

    # 红润效果本身再收敛一半，避免变成“高原红”。
    effective = int(round(amount * 0.5))
    return _blend_with_mask(bgr, screen.astype(np.uint8), effective, mask, no_mask_strength=0.2)
