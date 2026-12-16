"""命令行批量修图工具。

示例：
    # 单张：祛痘 + 自然频率磨皮 + 美白 + 日系滤镜
    python cli.py photo.jpg -o out.jpg --blemish 40 --smooth 45 \
        --smooth-mode frequency --whiten 20 --filter japanese

    # 批量处理整个文件夹，并应用预设
    python cli.py ./photos -o ./retouched --preset my_preset.json

    # 把本次参数保存为预设
    python cli.py photo.jpg -o out.jpg --smooth 40 --save-preset my.json
"""

from __future__ import annotations

import argparse
import os
import sys

from retouch.io_utils import list_images, read_image, write_image
from retouch.pipeline import (
    RetouchParams,
    load_preset_dict,
    process,
    save_preset,
)

FILTER_CHOICES = ["none", "natural", "japanese", "film", "cool", "warm", "mono"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Open Retouch Studio —— 本地批量人像精修命令行"
    )
    parser.add_argument("input", help="输入图像文件，或包含图像的文件夹")
    parser.add_argument("-o", "--output", required=True, help="输出文件或输出文件夹")
    parser.add_argument("--preset", help="JSON 预设文件；命令行显式参数会覆盖预设")
    parser.add_argument("--save-preset", help="把本次最终参数另存为 JSON 预设")

    # 全局色调
    parser.add_argument("--brightness", type=int, default=0)
    parser.add_argument("--contrast", type=int, default=0)
    parser.add_argument("--saturation", type=int, default=0)
    parser.add_argument("--temperature", type=int, default=0)
    parser.add_argument("--sharpen", type=int, default=0)
    parser.add_argument("--vignette", type=int, default=0)
    parser.add_argument(
        "--auto-color",
        dest="auto_color",
        type=int,
        default=0,
        help="一键自动校色（白平衡 + 色阶）0~100",
    )

    # 皮肤
    parser.add_argument("--smooth", type=int, default=0, help="磨皮 0~100")
    parser.add_argument(
        "--smooth-mode",
        choices=["classic", "frequency"],
        default="classic",
        help="磨皮算法：classic 保边双边，frequency 高低频自然质感",
    )
    parser.add_argument("--blemish", type=int, default=0, help="祛痘祛斑 0~100")
    parser.add_argument("--whiten", type=int, default=0)
    parser.add_argument("--blush", type=int, default=0)

    # 五官与脸型
    parser.add_argument("--teeth", dest="whiten_teeth", type=int, default=0, help="牙齿美白 0~100")
    parser.add_argument("--eyes", dest="brighten_eyes", type=int, default=0, help="亮眼 0~100")
    parser.add_argument("--eye-enlarge", dest="enlarge_eyes", type=int, default=0, help="大眼 0~100")
    parser.add_argument("--face-thin", dest="thin_face", type=int, default=0, help="瘦脸 0~100")

    # 风格
    parser.add_argument("--filter", default="none", choices=FILTER_CHOICES)
    parser.add_argument("--lut", dest="lut_path", default="", help=".cube 3D LUT 文件路径")
    parser.add_argument("--lut-strength", type=int, default=100, help="LUT 强度 0~100")

    parser.add_argument("--quality", type=int, default=95, help="JPEG 输出质量 1~100")
    parser.add_argument(
        "--no-face-detect",
        action="store_true",
        help="关闭人脸检测（依赖人脸的五官 / 液化功能将不生效）",
    )
    parser.add_argument("--suffix", default="_retouched", help="批量输出文件名后缀")
    return parser


def _resolve_jobs(input_path: str, output: str, suffix: str):
    """返回 [(输入路径, 输出路径), ...]。"""
    if os.path.isdir(input_path):
        os.makedirs(output, exist_ok=True)
        jobs = []
        for src in list_images(input_path):
            stem, ext = os.path.splitext(os.path.basename(src))
            jobs.append((src, os.path.join(output, f"{stem}{suffix}{ext}")))
        return jobs

    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"输入路径不存在: {input_path}")

    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    if os.path.splitext(output)[1].lower() in img_exts:
        dst = output
    else:
        os.makedirs(output, exist_ok=True)
        stem, ext = os.path.splitext(os.path.basename(input_path))
        dst = os.path.join(output, f"{stem}{suffix}{ext}")
    return [(input_path, dst)]


def main(argv=None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    # 预解析 --preset，把预设作为 argparse 默认值，显式 CLI 参数仍可覆盖。
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--preset")
    pre_args, _ = pre_parser.parse_known_args(raw_argv)

    parser = build_parser()
    if pre_args.preset:
        preset = load_preset_dict(pre_args.preset)
        if "face_detect" in preset:
            preset["no_face_detect"] = not bool(preset.pop("face_detect"))
        known_dests = {action.dest for action in parser._actions}
        parser.set_defaults(
            **{k: v for k, v in preset.items() if k in known_dests}
        )

    args = parser.parse_args(raw_argv)

    params = RetouchParams(
        brightness=args.brightness,
        contrast=args.contrast,
        saturation=args.saturation,
        temperature=args.temperature,
        sharpen=args.sharpen,
        vignette=args.vignette,
        auto_color=args.auto_color,
        smooth=args.smooth,
        smooth_mode=args.smooth_mode,
        blemish=args.blemish,
        whiten=args.whiten,
        blush=args.blush,
        brighten_eyes=args.brighten_eyes,
        whiten_teeth=args.whiten_teeth,
        enlarge_eyes=args.enlarge_eyes,
        thin_face=args.thin_face,
        filter=args.filter,
        lut_path=args.lut_path or "",
        lut_strength=args.lut_strength,
        face_detect=not args.no_face_detect,
    )

    if args.save_preset:
        save_preset(args.save_preset, params)
        print(f"预设已保存: {args.save_preset}")

    # 提前校验 LUT，避免批量时每张都重复失败。
    if args.lut_path:
        from retouch.color_lut import parse_cube

        try:
            parse_cube(args.lut_path)
        except Exception as exc:
            print(f"LUT 文件无效: {exc}", file=sys.stderr)
            return 2

    jobs = _resolve_jobs(args.input, args.output, args.suffix)
    if not jobs:
        print("没有找到可处理的图像。")
        return 1

    total = len(jobs)
    for index, (src, dst) in enumerate(jobs, start=1):
        try:
            img = read_image(src)
            result = process(img, params)
            write_image(dst, result, jpeg_quality=args.quality)
            print(f"[{index}/{total}] 已完成: {dst}")
        except Exception as exc:  # 单张失败不中断整批
            print(f"[{index}/{total}] 处理失败 {src}: {exc}", file=sys.stderr)

    print(f"全部结束，共 {total} 张。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
