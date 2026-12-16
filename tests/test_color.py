"""v0.5 色彩精修测试：自动校色、阈值锐化、LUT 输入 / 输出域、参数同步。"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retouch import adjustments as adj  # noqa: E402
from retouch import process  # noqa: E402
from retouch.color_lut import apply_cube_lut, parse_cube  # noqa: E402
from retouch.pipeline import (  # noqa: E402
    RetouchParams,
    load_preset_dict,
    normalize_params,
    save_preset,
)


def test_auto_enhance():
    img = (np.random.rand(64, 64, 3) * 255).astype("uint8")

    # 强度 0 时原样返回（同一对象）。
    assert adj.auto_enhance(img, 0) is img

    # 明显偏蓝、低对比的色块应能被处理且不越界。
    blue = np.full((64, 64, 3), 110, dtype=np.uint8)
    blue[:, :, 0] = 190  # B 通道偏高
    out = adj.auto_enhance(blue, 100)
    assert out.shape == blue.shape and out.dtype == np.uint8

    # 完整流水线可用。
    processed = process(img, {"auto_color": 80})
    assert processed.shape == img.shape and processed.dtype == np.uint8


def test_sharpen_threshold():
    img = (np.random.rand(48, 48, 3) * 255).astype("uint8")
    assert adj.sharpen(img, 0) is img
    out = adj.sharpen(img, 60)
    assert out.shape == img.shape and out.dtype == np.uint8


def _write_identity_cube(path: str, integer_domain: bool):
    """写一个 2x2x2 恒等 LUT；integer_domain 时端点与数据均为 0/255。"""
    hi = 255 if integer_domain else 1
    lines = [
        "TITLE identity",
        "LUT_3D_SIZE 2",
        f"DOMAIN_MIN 0 0 0",
        f"DOMAIN_MAX {hi} {hi} {hi}",
    ]
    # .cube 行序：R 变化最快，然后 G，最后 B。
    for b in range(2):
        for g in range(2):
            for r in range(2):
                lines.append(f"{r * hi} {g * hi} {b * hi}")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def test_integer_domain_identity_lut():
    tmp = tempfile.mkdtemp(prefix="ors_lut_domain_")
    cube_path = os.path.join(tmp, "id255.cube")
    _write_identity_cube(cube_path, integer_domain=True)

    lut = parse_cube(cube_path)
    assert float(lut.domain_max[0]) == 255.0
    assert float(lut.output_scale) == 255.0

    # BGR 中间调像素；恒等 LUT 应近似还原（2 顶点线性插值，误差仅来自 uint8）。
    src = np.array([[[32, 64, 128]]], dtype=np.uint8)
    out = apply_cube_lut(src, lut, 100)
    diff = np.abs(out.astype(int) - src.astype(int))
    assert diff.max() <= 3, f"整数域恒等 LUT 偏差过大: {out} vs {src}"


def test_standard_domain_identity_lut():
    tmp = tempfile.mkdtemp(prefix="ors_lut_std_")
    cube_path = os.path.join(tmp, "id01.cube")
    _write_identity_cube(cube_path, integer_domain=False)

    lut = parse_cube(cube_path)
    assert float(lut.output_scale) == 1.0

    src = np.array([[[200, 100, 50]]], dtype=np.uint8)
    out = apply_cube_lut(src, lut, 100)
    diff = np.abs(out.astype(int) - src.astype(int))
    assert diff.max() <= 3


def test_auto_color_param_and_preset():
    params = normalize_params({"auto_color": 250})
    assert params.auto_color == 100
    assert RetouchParams().auto_color == 0

    tmp = tempfile.mkdtemp(prefix="ors_preset_")
    path = os.path.join(tmp, "p.json")
    save_preset(path, RetouchParams(auto_color=42, smooth=30))
    data = load_preset_dict(path)
    assert data["auto_color"] == 42

    restored = normalize_params(data)
    assert restored.auto_color == 42 and restored.smooth == 30


def main():
    test_auto_enhance()
    test_sharpen_threshold()
    test_integer_domain_identity_lut()
    test_standard_domain_identity_lut()
    test_auto_color_param_and_preset()
    print("✅ COLOR ENHANCEMENT TESTS PASSED")
    print("   自动校色 / 阈值锐化 / LUT 0~1 与 0~255 域 / 参数预设均正常")


if __name__ == "__main__":
    main()
