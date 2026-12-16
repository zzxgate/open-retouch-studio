"""全局色调与光影调节。

约定：所有函数输入 / 输出均为 BGR、``uint8`` 图像，参数范围统一为 -100~100
（锐化、暗角等强度类为 0~100），方便界面滑块直接对接。
"""

from __future__ import annotations

import cv2
import numpy as np


def brightness_contrast(
    bgr: np.ndarray, brightness: int = 0, contrast: int = 0
) -> np.ndarray:
    """以 128 灰阶为中心调整亮度与对比度。"""
    if brightness == 0 and contrast == 0:
        return bgr

    x = bgr.astype(np.float32)
    delta = float(brightness) / 100.0 * 255.0
    factor = 1.0 + float(contrast) / 100.0  # 0 ~ 2

    out = (x - 127.5) * factor + 127.5 + delta
    return np.clip(out, 0, 255).astype(np.uint8)


def saturation(bgr: np.ndarray, value: int = 0) -> np.ndarray:
    """调整饱和度，``value`` 为 -100~100。"""
    if value == 0:
        return bgr

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    factor = 1.0 + float(value) / 100.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def temperature(bgr: np.ndarray, value: int = 0) -> np.ndarray:
    """调整色温：正值偏暖（加红减蓝），负值偏冷（加蓝减红）。"""
    if value == 0:
        return bgr

    x = bgr.astype(np.float32)
    delta = float(value) / 100.0 * 30.0
    # BGR 通道：0=蓝，2=红
    x[:, :, 2] = np.clip(x[:, :, 2] + delta, 0, 255)
    x[:, :, 0] = np.clip(x[:, :, 0] - delta * 0.6, 0, 255)
    return x.astype(np.uint8)


def sharpen(bgr: np.ndarray, amount: int = 0, threshold: float = 4.0) -> np.ndarray:
    """带边缘阈值的 Unsharp Mask 锐化，``amount`` 为 0~100。

    只有高频反差超过软阈值的边缘 / 纹理才会被强化，避免把磨皮后残留的
    平坦区噪声和皮肤颗粒重新放大；小半径高斯也比大半径卷积更不易产生白边光晕。
    """
    if amount <= 0:
        return bgr

    strength = 0.9 * float(amount) / 100.0
    x = bgr.astype(np.float32)
    blurred = cv2.GaussianBlur(x, (0, 0), sigmaX=1.2)
    high = x - blurred

    # 取三通道高频最大反差作为边缘强度，构造 0~1 的软阈值蒙版。
    edge = np.max(np.abs(high), axis=2)
    mask = np.clip((edge - threshold) / 8.0, 0.0, 1.0)[:, :, None]

    out = x + high * (strength * mask)
    return np.clip(out, 0, 255).astype(np.uint8)


def auto_enhance(bgr: np.ndarray, amount: int = 0) -> np.ndarray:
    """一键自动校色：灰度世界白平衡 + 亮度百分位色阶 + 轻微饱和度。

    ``amount`` 为 0~100，最终效果与原图按比例混合，保证强度可调、结果保守。
    全部基于统计量，不需要任何模型。
    """
    if amount <= 0:
        return bgr

    a = float(amount) / 100.0
    original = bgr.astype(np.float32)

    # 1) 灰度世界白平衡：按通道均值向全局灰阶收敛，增益限幅避免大面积单色误判。
    means = original.reshape(-1, 3).mean(axis=0)
    gray_mean = float(means.mean())
    gain = np.clip(gray_mean / np.maximum(means, 1e-6), 0.8, 1.25)
    balanced = np.clip(original * gain[None, None, :], 0, 255).astype(np.uint8)

    # 2) 在 LAB 的 L 通道做 0.5%~99.5% 色阶拉伸，只动明暗、不易偏色。
    lab = cv2.cvtColor(balanced, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0]
    low, high = np.percentile(lightness, [0.5, 99.5])
    if high - low > 1e-3:
        stretched = np.clip((lightness - low) / (high - low) * 255.0, 0, 255)
        # 0.8 的拉伸系数进一步避免硬切与过强对比。
        lab[:, :, 0] = lightness + (stretched - lightness) * 0.8
    corrected = cv2.cvtColor(
        np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR
    )

    # 3) 轻微提升饱和度，让肤色更通透。
    corrected = saturation(corrected, 6)

    out = original * (1.0 - a) + corrected.astype(np.float32) * a
    return np.clip(out, 0, 255).astype(np.uint8)


def vignette(bgr: np.ndarray, amount: int = 0) -> np.ndarray:
    """添加径向暗角，``amount`` 为 0~100。"""
    if amount <= 0:
        return bgr

    h, w = bgr.shape[:2]
    y, x = np.ogrid[:h, :w]
    cx, cy = w / 2.0, h / 2.0
    radius = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    radius /= max(radius.max(), 1e-6)

    strength = float(amount) / 100.0 * 0.55
    mask = 1.0 - strength * (radius ** 2)

    out = bgr.astype(np.float32) * mask[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)
