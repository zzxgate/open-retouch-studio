"""非破坏性修图流水线：把一组参数按固定顺序应用到图像上。

处理顺序：
    1. 人脸 / 皮肤检测（基于原图，只算一次）
    2. 祛痘祛斑 → 磨皮 → 美白 → 红润
    3. 美牙 → 亮眼 → 大眼 / 瘦脸液化
    4. 亮度对比度 → 饱和度 → 色温
    5. 锐化 → 暗角 → 一键滤镜 → 3D LUT
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional, Union

import numpy as np

from . import adjustments as adj
from . import color_lut, detect, detail, filters, liquify, portrait

_NUMERIC_RANGES = {
    "brightness": (-100, 100),
    "contrast": (-100, 100),
    "saturation": (-100, 100),
    "temperature": (-100, 100),
    "sharpen": (0, 100),
    "vignette": (0, 100),
    "auto_color": (0, 100),
    "smooth": (0, 100),
    "whiten": (0, 100),
    "blush": (0, 100),
    "blemish": (0, 100),
    "brighten_eyes": (0, 100),
    "whiten_teeth": (0, 100),
    "enlarge_eyes": (0, 100),
    "thin_face": (0, 100),
    "lut_strength": (0, 100),
}

_VALID_SMOOTH_MODES = {"classic", "frequency"}

# 简单的 .cube LUT 缓存：路径 -> (修改时间, 表)
_lut_cache: Dict[str, tuple[float, np.ndarray]] = {}


@dataclass
class RetouchParams:
    """全部修图参数，取值范围与界面滑块一致。"""

    # 全局光影
    auto_color: int = 0             # 一键自动校色（白平衡 + 色阶）
    brightness: int = 0
    contrast: int = 0
    saturation: int = 0
    temperature: int = 0
    sharpen: int = 0
    vignette: int = 0

    # 皮肤
    smooth: int = 0
    smooth_mode: str = "classic"   # classic(双边保边) | frequency(高低频)
    blemish: int = 0               # 祛痘祛斑
    whiten: int = 0
    blush: int = 0

    # 五官精修（依赖人脸定位）
    brighten_eyes: int = 0
    whiten_teeth: int = 0
    enlarge_eyes: int = 0
    thin_face: int = 0

    # 风格
    filter: str = "none"
    lut_path: str = ""
    lut_strength: int = 100

    # 检测开关
    face_detect: bool = True

    def clamped(self) -> "RetouchParams":
        """把数值参数限制在合法区间，避免外部传入越界值。"""
        for name, (lo, hi) in _NUMERIC_RANGES.items():
            value = int(getattr(self, name))
            setattr(self, name, max(lo, min(hi, value)))

        if not isinstance(self.filter, str):
            self.filter = "none"
        if self.smooth_mode not in _VALID_SMOOTH_MODES:
            self.smooth_mode = "classic"
        if self.lut_path is None:
            self.lut_path = ""
        return self

    def to_dict(self) -> Dict[str, Any]:
        """序列化为可保存为预设 JSON 的普通字典。"""
        return asdict(self)


def normalize_params(
    params: Optional[Union[RetouchParams, Dict[str, Any]]] = None,
) -> RetouchParams:
    """把 dict / RetouchParams / None 统一成合法的 :class:`RetouchParams`。"""
    if params is None:
        return RetouchParams()
    if isinstance(params, RetouchParams):
        return params.clamped()

    allowed = {f.name for f in fields(RetouchParams)}
    clean = {k: v for k, v in params.items() if k in allowed}
    return RetouchParams(**clean).clamped()


def save_preset(path: str, params: Union[RetouchParams, Dict[str, Any]]) -> None:
    """把参数保存为 JSON 预设。"""
    data = params.to_dict() if isinstance(params, RetouchParams) else dict(params)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def load_preset_dict(path: str) -> Dict[str, Any]:
    """读取 JSON 预设为字典（只保留已知字段）。"""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("预设文件格式不正确：顶层应为 JSON 对象")
    allowed = {f.name for f in fields(RetouchParams)}
    return {k: v for k, v in data.items() if k in allowed}


def _get_lut(path: str) -> Optional[np.ndarray]:
    """按修改时间缓存并解析 .cube 文件。"""
    if not path:
        return None
    mtime = os.path.getmtime(path)
    cached = _lut_cache.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    lut = color_lut.parse_cube(path)
    _lut_cache[path] = (mtime, lut)
    return lut


def process(
    image_bgr: np.ndarray,
    params: Optional[Union[RetouchParams, Dict[str, Any]]] = None,
) -> np.ndarray:
    """对一张 BGR 图像执行完整修图流水线，返回新的 uint8 BGR 图像。

    输入不会被原地修改。
    """
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        raise ValueError("输入图像为空")

    # 兼容外部直接传入灰度图或带 Alpha 的图像，统一为三通道 BGR。
    if image_bgr.ndim == 2:
        image_bgr = np.repeat(image_bgr[:, :, None], 3, axis=2)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        image_bgr = image_bgr[:, :, :3]
    elif not (image_bgr.ndim == 3 and image_bgr.shape[2] == 3):
        raise ValueError("仅支持灰度、BGR 或 BGRA 图像")

    p = normalize_params(params)
    out = image_bgr.copy()

    skin_active = any(
        v > 0 for v in (p.smooth, p.whiten, p.blush, p.blemish)
    )
    face_active = any(
        v > 0
        for v in (
            p.brighten_eyes,
            p.whiten_teeth,
            p.enlarge_eyes,
            p.thin_face,
        )
    )

    faces = []
    skin_mask = None
    if p.face_detect and (skin_active or face_active):
        faces = detect.detect_faces(out)
        if skin_active:
            skin_mask = detect.skin_mask(out, faces)

    # 1. 皮肤：先祛痘，再磨皮与肤色
    if p.blemish > 0:
        out = detail.remove_blemishes(out, p.blemish, skin_mask)

    if p.smooth > 0:
        if p.smooth_mode == "frequency":
            smooth_layer = detail.frequency_smooth(out)
            out = portrait.blend_with_mask(
                out, smooth_layer, p.smooth, skin_mask, no_mask_strength=0.5
            )
        else:
            out = portrait.smooth_skin(out, p.smooth, skin_mask)

    if p.whiten > 0:
        out = portrait.whiten_skin(out, p.whiten, skin_mask)
    if p.blush > 0:
        out = portrait.blush_skin(out, p.blush, skin_mask)

    # 2. 五官精修（依赖人脸框；无人脸时函数内部安全跳过）
    if p.whiten_teeth > 0:
        out = detail.whiten_teeth(out, p.whiten_teeth, faces)
    if p.brighten_eyes > 0:
        out = detail.brighten_eyes(out, p.brighten_eyes, faces)

    # 3. 液化
    if p.enlarge_eyes > 0 or p.thin_face > 0:
        out = liquify.face_liquify(
            out, faces, p.enlarge_eyes, p.thin_face
        )

    # 4. 全局色调（先自动校色打底，再叠加手动调节）
    if p.auto_color > 0:
        out = adj.auto_enhance(out, p.auto_color)
    out = adj.brightness_contrast(out, p.brightness, p.contrast)
    out = adj.saturation(out, p.saturation)
    out = adj.temperature(out, p.temperature)

    # 5. 质感、光影与风格
    out = adj.sharpen(out, p.sharpen)
    out = adj.vignette(out, p.vignette)
    out = filters.apply_filter(out, p.filter)

    if p.lut_path:
        lut = _get_lut(p.lut_path)
        out = color_lut.apply_cube_lut(out, lut, p.lut_strength)

    return out
