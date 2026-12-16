"""专业 3D LUT（``.cube``）解析与应用。

支持常见的 ``LUT_3D_SIZE N`` 三维查找表，使用三线性插值，并处理
``DOMAIN_MIN`` / ``DOMAIN_MAX`` / ``LUT_3D_INPUT_RANGE`` 声明的输入域。
标准 ``.cube`` 使用 0~1 浮点域；对部分软件导出的 0~255 整数域（输入声明
与 / 或表数据为 0~255）也做了归一化兼容。

为控制大图内存，按行分块计算。LUT 数据行顺序为 R 变化最快、G 次之、
B 最慢，因此读入后数组轴顺序为 ``(B, G, R, 3)``。
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

# 超过该峰值即判定为整数（8bit）域，而不是标准 0~1 浮点 LUT。
_INTEGER_DOMAIN_THRESHOLD = 1.5


class CubeLUT(np.ndarray):
    """带输入域信息的 LUT 表；本身仍是 ``(N,N,N,3)`` 的 ndarray。"""

    def __new__(
        cls,
        table: np.ndarray,
        domain_min: Optional[np.ndarray] = None,
        domain_max: Optional[np.ndarray] = None,
    ):
        obj = np.asarray(table, dtype=np.float32).view(cls)
        obj.domain_min = np.asarray(
            0.0 if domain_min is None else domain_min, dtype=np.float32
        )
        obj.domain_max = np.asarray(
            1.0 if domain_max is None else domain_max, dtype=np.float32
        )
        # 表数据若为 0~255 整数域，插值结果需要除以 255 回到 0~1。
        obj.output_scale = (
            255.0 if float(np.max(obj)) > _INTEGER_DOMAIN_THRESHOLD else 1.0
        )
        return obj


def _parse_triplet(line: str) -> Optional[np.ndarray]:
    parts = line.split()
    if len(parts) < 4:
        return None
    try:
        return np.array([float(parts[1]), float(parts[2]), float(parts[3])])
    except ValueError:
        return None


def parse_cube(path: str) -> CubeLUT:
    """解析 ``.cube`` 文件，返回带输入 / 输出域信息的查找表。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"LUT 文件不存在: {path}")

    size: Optional[int] = None
    domain_min = np.zeros(3, dtype=np.float32)
    domain_max = np.ones(3, dtype=np.float32)
    values = []

    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            upper = line.upper()
            if upper.startswith("LUT_3D_SIZE"):
                parts = line.split()
                if len(parts) >= 2:
                    size = int(parts[1])
                continue

            if upper.startswith("DOMAIN_MIN"):
                parsed = _parse_triplet(line)
                if parsed is not None:
                    domain_min = parsed
                continue

            if upper.startswith("DOMAIN_MAX"):
                parsed = _parse_triplet(line)
                if parsed is not None:
                    domain_max = parsed
                continue

            if upper.startswith("LUT_3D_INPUT_RANGE"):
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        lo, hi = float(parts[1]), float(parts[2])
                        domain_min = np.full(3, lo, dtype=np.float32)
                        domain_max = np.full(3, hi, dtype=np.float32)
                    except ValueError:
                        pass
                continue

            if upper.startswith(("TITLE", "LUT_1D_SIZE", "LUT_1D_INPUT_RANGE")):
                continue

            parts = line.split()
            if len(parts) >= 3:
                try:
                    values.append(
                        [float(parts[0]), float(parts[1]), float(parts[2])]
                    )
                except ValueError:
                    continue

    if size is None:
        raise ValueError("仅支持 3D .cube LUT（缺少 LUT_3D_SIZE 声明）")

    table = np.asarray(values, dtype=np.float32)
    expected = size ** 3
    if table.shape[0] != expected:
        raise ValueError(
            f"LUT 数据行数 {table.shape[0]} 与 {size}^3={expected} 不符"
        )

    # 行顺序 R 最快 -> 轴为 (B, G, R, RGB)
    table = table.reshape(size, size, size, 3)
    return CubeLUT(table, domain_min, domain_max)


def _interpolate_block(
    rgb01: np.ndarray,
    lut: np.ndarray,
    domain_min_norm: np.ndarray,
    domain_max_norm: np.ndarray,
) -> np.ndarray:
    """对一个 HxWx3、取值 0~1 的 RGB 块做三线性插值，返回 LUT 原始值域结果。"""
    n = lut.shape[0]

    span = domain_max_norm - domain_min_norm
    span = np.where(np.abs(span) < 1e-8, 1.0, span)
    normalized = (rgb01 - domain_min_norm) / span
    coords = np.clip(normalized, 0.0, 1.0) * (n - 1)

    r = coords[:, :, 0]
    g = coords[:, :, 1]
    b = coords[:, :, 2]

    r0 = np.floor(r).astype(np.int32)
    g0 = np.floor(g).astype(np.int32)
    b0 = np.floor(b).astype(np.int32)
    r1 = np.minimum(r0 + 1, n - 1)
    g1 = np.minimum(g0 + 1, n - 1)
    b1 = np.minimum(b0 + 1, n - 1)

    fr = (r - r0)[:, :, None]
    fg = (g - g0)[:, :, None]
    fb = (b - b0)[:, :, None]

    c000 = lut[b0, g0, r0]
    c100 = lut[b0, g0, r1]
    c010 = lut[b0, g1, r0]
    c110 = lut[b0, g1, r1]
    c001 = lut[b1, g0, r0]
    c101 = lut[b1, g0, r1]
    c011 = lut[b1, g1, r0]
    c111 = lut[b1, g1, r1]

    x00 = c000 * (1 - fr) + c100 * fr
    x10 = c010 * (1 - fr) + c110 * fr
    x01 = c001 * (1 - fr) + c101 * fr
    x11 = c011 * (1 - fr) + c111 * fr

    y0 = x00 * (1 - fg) + x10 * fg
    y1 = x01 * (1 - fg) + x11 * fg

    return y0 * (1 - fb) + y1 * fb


def apply_cube_lut(
    bgr: np.ndarray, lut: np.ndarray, strength: int = 100
) -> np.ndarray:
    """把 LUT 应用到 BGR uint8 图像，``strength`` 为 0~100 的混合强度。"""
    if lut is None or strength <= 0:
        return bgr

    strength = max(0, min(100, int(strength))) / 100.0

    domain_min = getattr(lut, "domain_min", np.float32(0.0))
    domain_max = getattr(lut, "domain_max", np.float32(1.0))
    output_scale = getattr(lut, "output_scale", 1.0)

    # 输入域若为 0~255 整数声明，先把域端点归一化到与图像一致的 0~1。
    domain_peak = float(np.max(np.abs(domain_max)))
    input_scale = 255.0 if domain_peak > _INTEGER_DOMAIN_THRESHOLD else 1.0
    domain_min_norm = domain_min / input_scale
    domain_max_norm = domain_max / input_scale

    rgb01 = bgr[:, :, ::-1].astype(np.float32) / 255.0
    h, w = rgb01.shape[:2]
    result = np.empty_like(rgb01)

    block_rows = 256
    for y0 in range(0, h, block_rows):
        y1 = min(h, y0 + block_rows)
        sampled = _interpolate_block(
            rgb01[y0:y1], lut, domain_min_norm, domain_max_norm
        )
        result[y0:y1] = sampled / output_scale

    result_rgb = rgb01 * (1.0 - strength) + result * strength
    result_bgr = result_rgb[:, :, ::-1]
    return np.clip(result_bgr * 255.0, 0, 255).astype(np.uint8)
