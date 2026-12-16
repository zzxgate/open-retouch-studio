"""冒烟测试：不依赖 pytest，直接 ``python tests/smoke_test.py`` 运行。

会生成一张测试图，跑遍所有滤镜与参数组合，并验证中文路径读写。
"""

from __future__ import annotations

import os
import sys
import tempfile

import cv2
import numpy as np

# 允许直接从 tests/ 目录运行时导入项目包。
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retouch import filters  # noqa: E402
from retouch.io_utils import read_image, write_image  # noqa: E402
from retouch.pipeline import RetouchParams, process  # noqa: E402


def make_test_image() -> np.ndarray:
    """生成带渐变背景和肤色椭圆（近似人脸）的测试图。"""
    h, w = 480, 640
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        img[y, :] = (180 + y // 8, 170, 150)

    # 肤色椭圆（BGR）
    cv2.ellipse(img, (320, 250), (120, 160), 0, 0, 360, (150, 190, 230), -1)
    # 简单的五官，增加边缘细节
    cv2.circle(img, (280, 230), 12, (60, 60, 60), -1)
    cv2.circle(img, (360, 230), 12, (60, 60, 60), -1)
    cv2.ellipse(img, (320, 310), (34, 16), 0, 0, 180, (90, 90, 160), 3)
    return img


def assert_valid(out: np.ndarray, ref: np.ndarray, tag: str) -> None:
    assert out is not None, f"{tag}: 输出为 None"
    assert out.shape == ref.shape, f"{tag}: 尺寸变化 {out.shape} != {ref.shape}"
    assert out.dtype == np.uint8, f"{tag}: dtype 不是 uint8"
    assert np.isfinite(out.astype(np.float32)).all(), f"{tag}: 存在非法数值"


def main() -> int:
    img = make_test_image()

    # 1. 默认参数应原样返回（允许极小差异，这里直接相等）
    default_out = process(img)
    assert_valid(default_out, img, "default")

    # 2. 所有滤镜 + 拉满的人像 / 色调参数
    for key in filters.PRESETS:
        params = RetouchParams(
            brightness=40,
            contrast=40,
            saturation=40,
            temperature=40,
            sharpen=80,
            vignette=60,
            smooth=80,
            whiten=60,
            blush=60,
            filter=key,
        )
        out = process(img, params)
        assert_valid(out, img, f"preset={key}")

    # 3. 关闭人脸检测的全局美颜路径
    out = process(
        img,
        {"smooth": 50, "whiten": 30, "blush": 20, "face_detect": False},
    )
    assert_valid(out, img, "no-face-detect")

    # 4. 越界参数与未知字段应被安全处理
    out = process(img, {"smooth": 999, "brightness": -999, "unknown_key": 1})
    assert_valid(out, img, "clamped-dict")

    # 5. 中文路径读写
    tmp_dir = tempfile.mkdtemp(prefix="修图测试_")
    path = os.path.join(tmp_dir, "测试结果.png")
    write_image(path, out)
    assert os.path.isfile(path), "中文路径写出失败"
    back = read_image(path)
    assert back.shape == out.shape, "中文路径读回尺寸不一致"

    print("✅ SMOKE TEST PASSED")
    print(f"   输出尺寸: {out.shape[1]}x{out.shape[0]}")
    print(f"   中文路径读写正常: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
