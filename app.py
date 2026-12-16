"""Gradio 本地网页界面。

启动：
    python app.py
然后浏览器会自动打开 http://127.0.0.1:7860

所有图片只在本机处理，不会上传。
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid

import cv2
import gradio as gr

from retouch.detect import detector_backend
from retouch.filters import FILTER_LABELS
from retouch.io_utils import read_image, write_image
from retouch.pipeline import RetouchParams, normalize_params, process

FILTER_CHOICES = [(label, key) for key, label in FILTER_LABELS.items()]

# 控件分组规格：
# slider : ("slider", key, 标签, 最小, 最大, 默认)
# radio  : ("radio",  key, 标签, [(显示, 值), ...], 默认)
# dropdown / file 同理
GROUPS = [
    (
        "色调光影",
        [
            ("slider", "auto_color", "一键自动校色", 0, 100, 0),
            ("slider", "brightness", "亮度", -100, 100, 0),
            ("slider", "contrast", "对比度", -100, 100, 0),
            ("slider", "saturation", "饱和度", -100, 100, 0),
            ("slider", "temperature", "色温（冷 ↔ 暖）", -100, 100, 0),
            ("slider", "sharpen", "锐化", 0, 100, 0),
            ("slider", "vignette", "暗角", 0, 100, 0),
        ],
    ),
    (
        "皮肤精修",
        [
            ("slider", "smooth", "磨皮强度", 0, 100, 0),
            (
                "radio",
                "smooth_mode",
                "磨皮算法",
                [("保边经典", "classic"), ("高低频自然", "frequency")],
                "classic",
            ),
            ("slider", "blemish", "祛痘祛斑", 0, 100, 0),
            ("slider", "whiten", "美白", 0, 100, 0),
            ("slider", "blush", "红润", 0, 100, 0),
        ],
    ),
    (
        "五官与脸型（依赖正脸检测，建议小幅度）",
        [
            ("slider", "whiten_teeth", "牙齿美白", 0, 100, 0),
            ("slider", "brighten_eyes", "亮眼", 0, 100, 0),
            ("slider", "enlarge_eyes", "大眼", 0, 100, 0),
            ("slider", "thin_face", "瘦脸", 0, 100, 0),
        ],
    ),
    (
        "风格与 LUT",
        [
            ("dropdown", "filter", "一键滤镜", FILTER_CHOICES, "none"),
            ("file", "lut_path", "3D LUT 文件（.cube，可选）", [".cube"]),
            ("slider", "lut_strength", "LUT 强度", 0, 100, 100),
        ],
    ),
]

# 控件按创建顺序对应的参数字段。
KEY_ORDER = [spec[1] for _title, specs in GROUPS for spec in specs]

# 可写入 JSON 预设并回填的字段；LUT 是本机文件路径，不随预设迁移。
PRESET_KEYS = [key for key in KEY_ORDER if key != "lut_path"]


def _make_component(spec):
    kind = spec[0]
    if kind == "slider":
        _, _key, label, lo, hi, default = spec
        return gr.Slider(minimum=lo, maximum=hi, value=default, step=1, label=label)
    if kind == "radio":
        _, _key, label, choices, default = spec
        return gr.Radio(choices=choices, value=default, label=label)
    if kind == "dropdown":
        _, _key, label, choices, default = spec
        return gr.Dropdown(choices=choices, value=default, label=label)
    if kind == "file":
        _, _key, label, file_types = spec
        return gr.File(label=label, file_types=file_types, type="filepath")
    raise ValueError(f"未知控件类型: {kind}")


def _default_value(key: str):
    if key == "lut_path":
        return None
    return getattr(RetouchParams(), key)


def default_values() -> list:
    """全部控件的默认值（文件控件为 None）。"""
    return [_default_value(key) for key in KEY_ORDER]


def reset_all() -> list:
    return default_values()


def export_preset(*values) -> str:
    """把当前控件值（不含 LUT 文件）导出为临时 JSON，返回文件路径。"""
    data = {}
    for key, value in zip(KEY_ORDER, values):
        if key == "lut_path":
            continue
        data[key] = value

    path = os.path.join(
        tempfile.gettempdir(), f"retouch_preset_{uuid.uuid4().hex[:8]}.json"
    )
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    return path


def import_preset(preset_file):
    """读取 JSON 预设，按 PRESET_KEYS 顺序返回控件值。"""
    if not preset_file:
        return [gr.update() for _ in PRESET_KEYS]

    with open(preset_file, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    params = normalize_params(data if isinstance(data, dict) else {})
    return [getattr(params, key) for key in PRESET_KEYS]


def create_parameter_panel():
    """创建分组参数控件、预设与重置工具，并绑定与处理无关的事件。

    返回按 KEY_ORDER 排列的组件列表，供主处理按钮绑定。
    """
    components = {}
    for title, specs in GROUPS:
        with gr.Accordion(title, open=(title == "皮肤精修")):
            for spec in specs:
                key = spec[1]
                components[key] = _make_component(spec)

    ordered = [components[key] for key in KEY_ORDER]
    preset_components = [components[key] for key in PRESET_KEYS]

    with gr.Accordion("参数预设（JSON，可跨图片复用）", open=False):
        with gr.Row():
            preset_import = gr.File(
                label="导入预设 .json",
                file_types=[".json"],
                type="filepath",
                scale=2,
            )
            import_btn = gr.Button("导入", scale=1)
            export_btn = gr.Button("导出当前参数", scale=1)
            preset_export = gr.File(label="导出的预设", scale=2)

    import_btn.click(import_preset, inputs=preset_import, outputs=preset_components)
    export_btn.click(export_preset, inputs=ordered, outputs=preset_export)

    return ordered


def _params_from_locals(local_values: dict) -> RetouchParams:
    data = {}
    for key in KEY_ORDER:
        if key == "filter":
            # filter 是 Python 保留字，回调形参命名为 filter_name。
            value = local_values.get("filter_name", local_values.get("filter"))
        else:
            value = local_values.get(key)
        data[key] = value
    lut = data.get("lut_path")
    data["lut_path"] = lut if isinstance(lut, str) else ""
    return RetouchParams(**data)


def retouch_one(
    image,
    auto_color,
    brightness,
    contrast,
    saturation,
    temperature,
    sharpen,
    vignette,
    smooth,
    smooth_mode,
    blemish,
    whiten,
    blush,
    whiten_teeth,
    brighten_eyes,
    enlarge_eyes,
    thin_face,
    filter_name,
    lut_path,
    lut_strength,
):
    """单张预览：返回 (原图, 效果图) 供前后对比滑块使用。"""
    if image is None:
        return None

    params = _params_from_locals(locals())
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    result = process(bgr, params)
    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    return image, result_rgb


def retouch_batch(
    files,
    auto_color,
    brightness,
    contrast,
    saturation,
    temperature,
    sharpen,
    vignette,
    smooth,
    smooth_mode,
    blemish,
    whiten,
    blush,
    whiten_teeth,
    brighten_eyes,
    enlarge_eyes,
    thin_face,
    filter_name,
    lut_path,
    lut_strength,
):
    """批量处理多张图片并打包为 zip，保留原始扩展名。"""
    if not files:
        return None
    if isinstance(files, str):
        files = [files]

    params = _params_from_locals(locals())

    work_dir = tempfile.mkdtemp(prefix="retouch_batch_")
    done = 0
    for path in files:
        src = path if isinstance(path, str) else getattr(path, "name", None)
        if not src:
            continue
        try:
            img = read_image(src)
            result = process(img, params)
            stem = os.path.splitext(os.path.basename(src))[0]
            ext = os.path.splitext(src)[1] or ".jpg"
            write_image(os.path.join(work_dir, f"{stem}_retouched{ext}"), result)
            done += 1
        except Exception as exc:  # 跳过损坏文件，不影响整批
            print(f"跳过 {src}: {exc}")

    if done == 0:
        return None

    archive_base = os.path.join(tempfile.gettempdir(), f"retouch_result_{uuid.uuid4().hex[:8]}")
    return shutil_make_archive(archive_base, work_dir)


def shutil_make_archive(base_name: str, root_dir: str) -> str:
    """单独封装便于测试与替换。"""
    import shutil

    return shutil.make_archive(base_name, "zip", root_dir)


def build_ui() -> gr.Blocks:
    backend = detector_backend()
    if backend == "yunet":
        status = "✅ YuNet 人脸关键点可用：亮眼、美牙、大眼按真实五官定位"
    elif backend == "haar":
        status = "✅ Haar 人脸模型可用：五官按人脸比例估算"
    else:
        status = "⚠️ 未找到人脸模型：祛痘 / 肤色可用，五官与液化将跳过"

    with gr.Blocks(title="Open Retouch Studio") as demo:
        gr.Markdown(
            "# 🎨 Open Retouch Studio\n"
            "开源本地精修工坊：祛痘、磨皮、美白红润、亮眼美牙、大眼瘦脸、"
            "调色滤镜、3D LUT、预设与批量处理。\n\n"
            f"{status}。所有图片仅在本机处理，不会上传。"
        )

        with gr.Tabs():
            with gr.Tab("单张精修"):
                with gr.Row():
                    input_image = gr.Image(label="原图", type="numpy")
                    compare_slider = gr.ImageSlider(label="前后对比（拖动分隔线）")

                controls = create_parameter_panel()

                with gr.Row():
                    run_btn = gr.Button("生成预览", variant="primary")
                    reset_btn = gr.Button("重置全部参数")

                run_btn.click(
                    retouch_one,
                    inputs=[input_image, *controls],
                    outputs=compare_slider,
                )
                reset_btn.click(reset_all, outputs=controls)

            with gr.Tab("批量处理"):
                gr.Markdown("选择多张照片，使用同一组参数批量导出并打包下载。")
                batch_files = gr.File(
                    file_count="multiple",
                    file_types=["image"],
                    label="选择多张图片",
                )
                batch_controls = create_parameter_panel()
                batch_btn = gr.Button("开始批量处理", variant="primary")
                batch_zip = gr.File(label="下载结果压缩包")
                batch_btn.click(
                    retouch_batch,
                    inputs=[batch_files, *batch_controls],
                    outputs=batch_zip,
                )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="127.0.0.1", inbrowser=True)
