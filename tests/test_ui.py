"""界面层无头测试：构建 Blocks、调用回调、预设导入导出、批量格式保留。

需要安装 gradio；未安装时跳过（退出码 0）。
直接运行：python tests/test_ui.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

try:
    import app  # noqa: E402
except ImportError:
    print("SKIP: 未安装 gradio，跳过界面测试")
    raise SystemExit(0)

from retouch.io_utils import write_image  # noqa: E402
from retouch.pipeline import RetouchParams  # noqa: E402


def control_values(**overrides):
    params = RetouchParams(**overrides)
    values = []
    for key in app.KEY_ORDER:
        if key == "lut_path":
            values.append(None)
        else:
            values.append(getattr(params, key))
    return values


def main():
    demo = app.build_ui()
    assert demo is not None, "Blocks 构建失败"

    image = (np.random.rand(120, 160, 3) * 255).astype("uint8")

    # 1. 单张回调返回前后对比二元组
    before, after = app.retouch_one(image, *control_values(smooth=35, filter="film"))
    assert before is not None and after is not None
    assert before.shape == image.shape and after.shape == image.shape

    # Gradio 能把 (前, 后) 元组序列化为对比滑块数据
    import gradio as gr

    slider = next(
        component
        for component in demo.blocks.values()
        if isinstance(component, gr.ImageSlider)
    )
    assert slider.postprocess((before, after)) is not None

    # 2. 重置值数量与控件一致，文件控件为 None
    reset_values = app.reset_all()
    assert len(reset_values) == len(app.KEY_ORDER)
    assert reset_values[app.KEY_ORDER.index("lut_path")] is None

    # 3. 导出预设 -> 导入回填
    preset_path = app.export_preset(*control_values(smooth=77, whiten=12))
    assert os.path.isfile(preset_path)
    imported = app.import_preset(preset_path)
    assert len(imported) == len(app.PRESET_KEYS)
    smooth_idx = app.PRESET_KEYS.index("smooth")
    assert imported[smooth_idx] == 77

    # 4. 批量保留 PNG 扩展名并打包
    work = tempfile.mkdtemp(prefix="ors_ui_batch_")
    png_path = os.path.join(work, "photo.png")
    write_image(png_path, image)
    zip_path = app.retouch_batch([png_path], *control_values(smooth=20))
    assert zip_path and os.path.isfile(zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    assert any(name.endswith("_retouched.png") for name in names), names

    print("✅ UI TESTS PASSED")
    print("   对比回调 / 重置 / 预设往返 / PNG 批量导出均正常")


if __name__ == "__main__":
    main()
