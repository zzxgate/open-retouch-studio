"""健壮性测试：通道兼容、分辨率自适应、异常 LUT、CLI 快速失败。"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retouch import process  # noqa: E402
from retouch.color_lut import parse_cube  # noqa: E402
from retouch.detail import resolution_scale  # noqa: E402
from retouch.io_utils import write_image  # noqa: E402


def main():
    # 1. 灰度与 BGRA 输入统一为三通道
    gray = (np.random.rand(80, 100) * 255).astype("uint8")
    out_gray = process(gray, {"smooth": 20})
    assert out_gray.ndim == 3 and out_gray.shape[2] == 3

    bgra = np.dstack(
        [
            (np.random.rand(80, 100, 3) * 255).astype("uint8"),
            np.full((80, 100), 255, dtype="uint8"),
        ]
    )
    out_bgra = process(bgra, {"whiten": 20})
    assert out_bgra.shape == (80, 100, 3)

    # 2. 尺度因子边界
    assert abs(resolution_scale(np.zeros((512, 512, 3), "uint8")) - 1.0) < 1e-6
    assert resolution_scale(np.zeros((200, 200, 3), "uint8")) >= 0.5
    assert resolution_scale(np.zeros((4000, 4000, 3), "uint8")) <= 4.0

    # 3. 大图上祛痘 / 频率磨皮 / 五官类（无人脸）应稳定返回且尺寸不变
    big = (np.random.rand(1400, 1800, 3) * 255).astype("uint8")
    big_out = process(
        big,
        {
            "blemish": 55,
            "smooth": 60,
            "smooth_mode": "frequency",
            "whiten_teeth": 60,
            "brighten_eyes": 60,
            "enlarge_eyes": 40,
            "thin_face": 40,
        },
    )
    assert big_out.shape == big.shape

    # 4. 非法 LUT 应抛出明确异常
    tmp = tempfile.mkdtemp(prefix="ors_robust_")
    bad_cube = os.path.join(tmp, "bad.cube")
    with open(bad_cube, "w", encoding="utf-8") as handle:
        handle.write("this is not a cube file\n")
    try:
        parse_cube(bad_cube)
        raise AssertionError("非法 .cube 应当解析失败")
    except (ValueError, IndexError):
        pass

    # 5. CLI 在批量处理前对坏 LUT 快速返回退出码 2
    img_path = os.path.join(tmp, "p.png")
    write_image(img_path, gray)
    cli = os.path.join(ROOT, "cli.py")
    proc = subprocess.run(
        [sys.executable, cli, img_path, "-o", tmp, "--lut", bad_cube],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2, f"期望退出码 2，实际 {proc.returncode}: {proc.stderr}"

    print("✅ ROBUSTNESS TESTS PASSED")
    print("   灰度/BGRA、尺度自适应、大图稳定、坏 LUT 与 CLI 快速失败均正常")


if __name__ == "__main__":
    main()
