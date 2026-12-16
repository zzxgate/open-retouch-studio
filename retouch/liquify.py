"""轻量面部液化：大眼、瘦脸。

使用局部坐标重映射（``cv2.remap``）实现径向膨胀 / 收缩，只在局部 ROI 内
计算，内存占用与分辨率增长可控。

若人脸带 YuNet 关键点，大眼中心与半径按双眼位置和眼距确定；否则回退到
人脸框经验比例。瘦脸仍依赖人脸框（5 点模型没有下颌轮廓点），建议小幅。
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from .detect import FaceRegion


def _warp_radial(
    image: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    max_scale: float,
) -> np.ndarray:
    """以 ``(cx, cy)`` 为中心做平滑径向缩放并贴回原图。

    ``max_scale > 1`` 产生放大（膨胀），``< 1`` 产生收缩。
    影响权重在半径边缘平滑归零，因此 ROI 边缘与原图完全一致，无接缝。
    """
    h, w = image.shape[:2]
    pad = int(radius * 0.15) + 3
    x0 = max(0, int(cx - radius) - pad)
    x1 = min(w, int(cx + radius) + pad)
    y0 = max(0, int(cy - radius) - pad)
    y1 = min(h, int(cy + radius) + pad)
    if x1 <= x0 or y1 <= y0 or radius <= 1:
        return image

    roi = image[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    lcx, lcy = cx - x0, cy - y0

    ys, xs = np.mgrid[0:rh, 0:rw].astype(np.float32)
    dx = xs - lcx
    dy = ys - lcy
    dist = np.sqrt(dx * dx + dy * dy)

    t = np.clip(1.0 - dist / radius, 0.0, 1.0)
    weight = t * t * (3.0 - 2.0 * t)  # smoothstep
    scale = 1.0 + (max_scale - 1.0) * weight

    map_x = (lcx + dx / scale).astype(np.float32)
    map_y = (lcy + dy / scale).astype(np.float32)
    warped = cv2.remap(
        roi,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    out = image.copy()
    out[y0:y1, x0:x1] = warped
    return out


def _eye_targets(face: FaceRegion):
    """返回大眼变形的 ``(中心列表, 半径)``，优先关键点。"""
    eyes = face.eyes()
    if eyes is not None:
        (rx, ry), (lx, ly) = eyes
        eye_dist = max(4.0, float(np.hypot(lx - rx, ly - ry)))
        radius = max(10.0, 0.46 * eye_dist)
        return [(rx, ry), (lx, ly)], radius

    radius = 0.30 * face.w
    centers = [
        (face.x + 0.32 * face.w, face.y + 0.40 * face.h),
        (face.x + 0.68 * face.w, face.y + 0.40 * face.h),
    ]
    return centers, radius


def face_liquify(
    bgr: np.ndarray,
    faces: Optional[List[FaceRegion]] = None,
    eye_enlarge: int = 0,
    face_thin: int = 0,
) -> np.ndarray:
    """对最大的一张脸应用大眼 / 瘦脸。

    参数均为 0~100；没有人脸或强度为 0 时原样返回。
    """
    eye_enlarge = max(0, min(100, int(eye_enlarge)))
    face_thin = max(0, min(100, int(face_thin)))
    if (eye_enlarge == 0 and face_thin == 0) or not faces:
        return bgr

    face = max(faces, key=lambda r: r.w * r.h)
    out = bgr

    if eye_enlarge > 0:
        scale = 1.0 + 0.20 * (eye_enlarge / 100.0)
        centers, radius = _eye_targets(face)
        for cx, cy in centers:
            out = _warp_radial(out, cx, cy, radius, scale)

    if face_thin > 0:
        # 轻微收缩，避免过度变形。
        scale = 1.0 - 0.10 * (face_thin / 100.0)
        radius = 0.42 * face.w
        for cx in (face.x + 0.10 * face.w, face.x + 0.90 * face.w):
            cy = face.y + 0.60 * face.h
            out = _warp_radial(out, cx, cy, radius, scale)

    return out
