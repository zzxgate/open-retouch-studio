"""v0.2 增强功能测试：祛痘 / 频率磨皮 / 五官 / 液化 / LUT / 预设。

直接运行：python tests/test_enhancements.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retouch import color_lut, detail, liquify  # noqa: E402
from retouch.detect import FaceRegion  # noqa: E402
from retouch.pipeline import (  # noqa: E402
    RetouchParams,
    load_preset_dict,
    process,
    save_preset,
)


def make_image() -> np.ndarray:
    h, w = 480, 640
    img = np.full((h, w, 3), 205, np.uint8)
    cv2.ellipse(img, (320, 250), (120, 160), 0, 0, 360, (150, 190, 230), -1)
    cv2.circle(img, (282, 232), 12, (50, 50, 50), -1)
    cv2.circle(img, (358, 232), 12, (50, 50, 50), -1)
    cv2.ellipse(img, (320, 320), (36, 18), 0, 0, 180, (90, 90, 160), 3)
    # 一些“斑点”
    for x, y in [(250, 300), (380, 290), (300, 350)]:
        cv2.circle(img, (x, y), 3, (90, 110, 140), -1)
    return img


def assert_same(out, ref, tag):
    assert out is not None and out.shape == ref.shape, f"{tag}: 尺寸异常"
    assert out.dtype == np.uint8 and np.isfinite(out.astype(np.float32)).all(), (
        f"{tag}: 类型或数值异常"
    )


def test_full_pipeline_without_detected_faces():
    img = make_image()
    out = process(
        img,
        {
            "smooth": 55,
            "smooth_mode": "frequency",
            "blemish": 45,
            "whiten": 25,
            "blush": 20,
            "brighten_eyes": 40,
            "whiten_teeth": 40,
            "enlarge_eyes": 35,
            "thin_face": 35,
            "filter": "film",
            "lut_strength": 80,
        },
    )
    # 未提供 LUT 路径时 lut_strength 不影响；五官 / 液化在无人脸时安全跳过。
    assert_same(out, img, "full-no-face")


def test_face_features_with_estimated_box():
    img = make_image()
    face = FaceRegion(205, 80, 230, 300)

    assert_same(detail.remove_blemishes(img, 50), img, "blemish")
    assert_same(detail.frequency_smooth(img), img, "frequency")
    assert_same(detail.whiten_teeth(img, 60, [face]), img, "teeth")
    assert_same(detail.brighten_eyes(img, 60, [face]), img, "eyes")
    assert_same(liquify.face_liquify(img, [face], 60, 60), img, "liquify")

    # 液化应实际改变像素（变形生效），而不是原样返回。
    warped = liquify.face_liquify(img, [face], 80, 0)
    assert warped.shape == img.shape
    assert np.abs(warped.astype(int) - img.astype(int)).mean() > 0.05, "大眼变形未生效"


def test_identity_cube_lut():
    tmp = tempfile.mkdtemp(prefix="lut_test_")
    cube_path = os.path.join(tmp, "identity.cube")
    lines = [
        'TITLE "identity"',
        "LUT_3D_SIZE 2",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    for b in range(2):
        for g in range(2):
            for r in range(2):
                lines.append(f"{r}.0 {g}.0 {b}.0")
    with open(cube_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    lut = color_lut.parse_cube(cube_path)
    assert lut.shape == (2, 2, 2, 3), lut.shape

    img = make_image()
    out = color_lut.apply_cube_lut(img, lut, 100)
    diff = np.abs(out.astype(int) - img.astype(int)).mean()
    assert diff < 2.0, f"恒等 LUT 误差过大: {diff}"

    # 通过 pipeline 加载
    out2 = process(img, {"lut_path": cube_path, "lut_strength": 100})
    assert_same(out2, img, "pipeline-lut")


def test_preset_roundtrip():
    tmp = tempfile.mkdtemp(prefix="preset_test_")
    path = os.path.join(tmp, "p.json")
    params = RetouchParams(smooth=42, filter="japanese", enlarge_eyes=18)
    save_preset(path, params)

    data = load_preset_dict(path)
    assert data["smooth"] == 42 and data["filter"] == "japanese"

    img = make_image()
    out = process(img, data)
    assert_same(out, img, "preset-apply")


def main():
    test_full_pipeline_without_detected_faces()
    test_face_features_with_estimated_box()
    test_identity_cube_lut()
    test_preset_roundtrip()
    print("✅ ENHANCEMENT TESTS PASSED")


if __name__ == "__main__":
    main()
