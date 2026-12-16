"""面部细节精修：祛痘祛斑、高低频磨皮、亮眼、牙齿美白。

全部基于传统图像处理，不需要下载深度学习模型，CPU 即可运行。
依赖人脸框 / 皮肤蒙版进行区域限制；若人脸带有关键点（YuNet），
亮眼与美牙会按真实眼角、嘴角定位，否则回退到人脸框经验比例。

核大小与模糊半径会按图像分辨率自适应（以短边 512 为基准），
避免同一组参数在手机大图上效果偏弱、在小图上又过度。
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from .detect import FaceRegion


def resolution_scale(bgr: np.ndarray) -> float:
    """以短边 512 为基准的尺度因子，限制在 0.5~4。"""
    h, w = bgr.shape[:2]
    return float(np.clip(min(h, w) / 512.0, 0.5, 4.0))


def _odd(value: float, low: int, high: int) -> int:
    """把数值约束到 [low, high] 并转为奇数（形态学核要求奇数）。"""
    size = int(round(value))
    size = max(low, min(high, size))
    return size if size % 2 == 1 else size + 1


def remove_blemishes(
    bgr: np.ndarray, amount: int = 0, skin_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """自动检测并修复深色小瑕疵（痘印、斑点、痣）。

    用黑帽变换提取比周围暗的小结构，再用图像修复（inpaint）填补。
    ``amount`` 越大，检测阈值越宽松、修复混合越强。
    """
    if amount <= 0:
        return bgr

    a = float(amount) / 100.0
    scale = resolution_scale(bgr)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    kernel_size = _odd(15.0 * scale, 9, 31)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # 强度越高阈值越低，越多轻微瑕疵会被纳入。
    threshold = int(round(48 - 30 * a))
    _, spots = cv2.threshold(blackhat, threshold, 255, cv2.THRESH_BINARY)

    if skin_mask is not None:
        spots = cv2.bitwise_and(spots, skin_mask)

    dilate_size = _odd(kernel_size / 3.0, 3, 9)
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (dilate_size, dilate_size)
    )
    spots = cv2.dilate(spots, dilate_kernel, iterations=2)

    if cv2.countNonZero(spots) == 0:
        return bgr

    inpaint_radius = max(3, min(9, int(round(3.0 * scale))))
    inpainted = cv2.inpaint(bgr, spots, inpaint_radius, cv2.INPAINT_TELEA)

    feather_sigma = float(np.clip(3.0 * scale, 1.5, 8.0))
    feather = cv2.GaussianBlur(
        spots, (0, 0), sigmaX=feather_sigma
    ).astype(np.float32) / 255.0
    alpha = (feather * a)[:, :, None]
    out = bgr.astype(np.float32) * (1.0 - alpha) + inpainted.astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def frequency_smooth(bgr: np.ndarray) -> np.ndarray:
    """高低频分离磨皮的“平滑层”。

    低频层承载肤色与明暗，高频层承载皮肤纹理。这里对低频做大半径高斯
    平滑，再保留一部分高频细节，相比单纯双边滤波更不容易出现塑料感。
    返回完全强度的效果层，最终混合强度由调用方 / 蒙版控制。
    """
    sigma = float(np.clip(9.0 * resolution_scale(bgr), 3.0, 28.0))
    low = cv2.GaussianBlur(bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    high = bgr.astype(np.float32) - low.astype(np.float32)
    # 保留少量高频纹理，避免完全抹平。
    smoothed = low.astype(np.float32) + high * 0.25
    return np.clip(smoothed, 0, 255).astype(np.uint8)


def _clip_box(x0, y0, x1, y1, w, h):
    x0 = max(0, int(x0))
    y0 = max(0, int(y0))
    x1 = min(w, int(x1))
    y1 = min(h, int(y1))
    return x0, y0, x1, y1


def _eye_band(face: FaceRegion):
    """返回眼部条带的浮点框 ``(x0, y0, x1, y1)``，优先使用关键点。"""
    eyes = face.eyes()
    if eyes is not None:
        (rx, ry), (lx, ly) = eyes
        mid_x = (rx + lx) * 0.5
        mid_y = (ry + ly) * 0.5
        eye_dist = float(np.hypot(lx - rx, ly - ry))
        half_w = max(10.0, 1.10 * eye_dist)
        half_h = max(6.0, 0.45 * eye_dist)
        return (
            mid_x - half_w,
            mid_y - half_h,
            mid_x + half_w,
            mid_y + half_h,
        )

    return (
        face.x + 0.16 * face.w,
        face.y + 0.26 * face.h,
        face.x + 0.84 * face.w,
        face.y + 0.50 * face.h,
    )


def _mouth_box(face: FaceRegion):
    """返回嘴部区域浮点框，优先使用双嘴角关键点。"""
    mouth = face.mouth_corners()
    if mouth is not None:
        (rx, ry), (lx, ly) = mouth
        mid_x = (rx + lx) * 0.5
        mid_y = (ry + ly) * 0.5
        mouth_w = max(4.0, float(np.hypot(lx - rx, ly - ry)))
        return (
            mid_x - 0.62 * mouth_w,
            mid_y - 0.28 * mouth_w,
            mid_x + 0.62 * mouth_w,
            mid_y + 0.55 * mouth_w,
        )

    return (
        face.x + 0.24 * face.w,
        face.y + 0.62 * face.h,
        face.x + 0.76 * face.w,
        face.y + 0.90 * face.h,
    )


def brighten_eyes(
    bgr: np.ndarray, amount: int = 0, faces: Optional[List[FaceRegion]] = None
) -> np.ndarray:
    """在眼部条带内做温和的局部对比增强与提亮。"""
    if amount <= 0 or not faces:
        return bgr

    a = float(amount) / 100.0
    h, w = bgr.shape[:2]
    out = bgr.astype(np.float32)

    for face in faces:
        x0, y0, x1, y1 = _clip_box(*_eye_band(face), w, h)
        if x1 <= x0 or y1 <= y0:
            continue

        roi = bgr[y0:y1, x0:x1]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(4, 4))
        l_enhanced = clahe.apply(l_chan)
        enhanced = cv2.cvtColor(
            cv2.merge([l_enhanced, a_chan, b_chan]), cv2.COLOR_LAB2BGR
        )

        # 椭圆羽化蒙版，避免条带边缘出现硬边。
        mh, mw = roi.shape[:2]
        mask = np.zeros((mh, mw), dtype=np.uint8)
        cv2.ellipse(
            mask,
            (mw // 2, mh // 2),
            (int(mw * 0.48), int(mh * 0.46)),
            0,
            0,
            360,
            255,
            -1,
        )
        feather_sigma = max(3.0, 0.06 * min(mw, mh))
        alpha = (
            cv2.GaussianBlur(mask, (0, 0), sigmaX=feather_sigma).astype(np.float32)
            / 255.0
        )[:, :, None] * (0.55 * a)

        region = out[y0:y1, x0:x1]
        out[y0:y1, x0:x1] = (
            region * (1.0 - alpha) + enhanced.astype(np.float32) * alpha
        )

    return np.clip(out, 0, 255).astype(np.uint8)


def whiten_teeth(
    bgr: np.ndarray, amount: int = 0, faces: Optional[List[FaceRegion]] = None
) -> np.ndarray:
    """在嘴部区域内筛选高亮、低饱和且不过分红 / 黄的牙齿像素并提亮。"""
    if amount <= 0 or not faces:
        return bgr

    a = float(amount) / 100.0
    h, w = bgr.shape[:2]

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # YCrCb 中牙齿偏中性（Cr 不高），用于排除偏红的嘴唇与偏黄的皮肤。
    cr = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[:, :, 1]
    teeth = (
        (value >= 150)
        & (saturation <= 95)
        & (cr >= 115)
        & (cr <= 162)
    ).astype(np.uint8) * 255

    mouth_roi = np.zeros((h, w), dtype=np.uint8)
    for face in faces:
        x0, y0, x1, y1 = _clip_box(*_mouth_box(face), w, h)
        if x1 > x0 and y1 > y0:
            mouth_roi[y0:y1, x0:x1] = 255

    teeth = cv2.bitwise_and(teeth, mouth_roi)

    scale = resolution_scale(bgr)
    kernel_size = _odd(5.0 * scale, 3, 9)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    teeth = cv2.morphologyEx(teeth, cv2.MORPH_OPEN, kernel, iterations=1)
    teeth = cv2.GaussianBlur(
        teeth, (0, 0), sigmaX=max(1.5, 2.5 * scale)
    )

    if cv2.countNonZero(teeth) == 0:
        return bgr

    alpha = (teeth.astype(np.float32) / 255.0 * 0.75 * a)[:, :, None]
    lifted = np.clip(bgr.astype(np.float32) + 28.0, 0, 255)
    out = bgr.astype(np.float32) * (1.0 - alpha) + lifted * alpha
    return np.clip(out, 0, 255).astype(np.uint8)
