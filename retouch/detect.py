"""人脸与皮肤区域检测。

检测后端优先级：

1. **YuNet（OpenCV DNN）**：输出人脸框与 5 个关键点（双眼、鼻尖、双嘴角），
   CPU 即可运行，定位明显优于 Haar；模型缺失时由 ``model_download`` 自动下载；
2. **Haar 级联**：YuNet 模型或 DNN 不可用时的兜底，仅有人脸框；
3. 都不可用时返回空列表，上层会安全降级为基于肤色阈值的处理。

``detect_faces`` 始终返回 :class:`FaceRegion` 列表；关键点存放在
``FaceRegion.landmarks`` 中，没有关键点时为 ``None``。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import model_download

HAAR_FILENAME = "haarcascade_frontalface_default.xml"
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"

Point = Tuple[float, float]


@dataclass
class FaceRegion:
    """人脸矩形框（像素坐标），可选附带 5 个关键点。"""

    x: int
    y: int
    w: int
    h: int
    landmarks: Optional[Dict[str, Point]] = field(default=None)

    def expanded(
        self, img_w: int, img_h: int, sx: float = 1.15, sy: float = 1.25
    ) -> tuple[int, int, int, int]:
        """以人脸中心为基准向外扩展，返回裁剪框 ``(x0, y0, x1, y1)``。"""
        cx = self.x + self.w / 2.0
        cy = self.y + self.h / 2.0
        nw = self.w * sx
        nh = self.h * sy
        x0 = int(max(0, cx - nw / 2.0))
        y0 = int(max(0, cy - nh / 2.0))
        x1 = int(min(img_w, cx + nw / 2.0))
        y1 = int(min(img_h, cy + nh / 2.0))
        return x0, y0, x1, y1

    def eyes(self) -> Optional[Tuple[Point, Point]]:
        """返回 ``(右眼中心, 左眼中心)``；无关键点时为 ``None``。"""
        if not self.landmarks:
            return None
        right = self.landmarks.get("right_eye")
        left = self.landmarks.get("left_eye")
        if right is None or left is None:
            return None
        return right, left

    def mouth_corners(self) -> Optional[Tuple[Point, Point]]:
        """返回 ``(右嘴角, 左嘴角)``；无关键点时为 ``None``。"""
        if not self.landmarks:
            return None
        right = self.landmarks.get("mouth_right")
        left = self.landmarks.get("mouth_left")
        if right is None or left is None:
            return None
        return right, left


# ---------------------------------------------------------------------------
# 模型目录与自动下载
# ---------------------------------------------------------------------------

_auto_downloaded: set[str] = set()


def _data_dir() -> str:
    # 与 model_download 保持一致，支持用 ORS_MODEL_DIR 覆盖模型目录。
    return model_download.model_dir()


def _try_auto_download(filename: str) -> Optional[str]:
    """每个模型在每个进程内最多尝试一次联网下载，任何失败都安全返回 ``None``。"""
    if filename in _auto_downloaded:
        return None
    _auto_downloaded.add(filename)
    try:
        return model_download.ensure_model(filename, verbose=True)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Haar 兜底检测器
# ---------------------------------------------------------------------------

_classifier: Optional["cv2.CascadeClassifier"] = None
_classifier_tried = False
_model_path: Optional[str] = None


def candidate_haar_paths() -> List[str]:
    """返回 Haar 模型可能存在的位置（按优先级）。"""
    paths: List[str] = [os.path.join(_data_dir(), HAAR_FILENAME)]

    try:
        base = cv2.data.haarcascades  # type: ignore[attr-defined]
        paths.append(os.path.join(str(base), HAAR_FILENAME))
    except Exception:
        pass

    try:
        cv2_dir = os.path.dirname(os.path.abspath(cv2.__file__))
        paths.append(os.path.join(cv2_dir, "data", HAAR_FILENAME))
    except Exception:
        pass

    return paths


# 向后兼容旧名称。
def candidate_model_paths() -> List[str]:
    return candidate_haar_paths()


def get_model_path() -> Optional[str]:
    """返回实际可用的 Haar 模型文件路径，找不到则尝试自动下载。"""
    global _model_path
    for path in candidate_haar_paths():
        if path and os.path.isfile(path):
            return path

    downloaded = _try_auto_download(HAAR_FILENAME)
    if downloaded:
        return downloaded
    return _model_path


def get_face_classifier() -> Optional["cv2.CascadeClassifier"]:
    """返回 Haar 人脸分类器；若模型文件不可用则返回 ``None``。"""
    global _classifier, _classifier_tried, _model_path
    if _classifier is not None:
        return _classifier
    if _classifier_tried:
        return None

    _classifier_tried = True
    for path in candidate_haar_paths():
        try:
            if not path or not os.path.isfile(path):
                continue
            clf = cv2.CascadeClassifier(path)
            if not clf.empty():
                _classifier = clf
                _model_path = path
                return clf
        except Exception:
            continue

    # 内置目录与 OpenCV 自带模型都不可用时，尝试自动下载一次。
    downloaded = _try_auto_download(HAAR_FILENAME)
    if downloaded:
        try:
            clf = cv2.CascadeClassifier(downloaded)
            if not clf.empty():
                _classifier = clf
                _model_path = downloaded
                return clf
        except Exception:
            pass

    _classifier = None
    return None


def _detect_faces_haar(bgr: np.ndarray, max_side: int = 960) -> List[FaceRegion]:
    clf = get_face_classifier()
    if clf is None:
        return []

    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = bgr

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    try:
        # OpenCV 5 已移除 CASCADE_SCALE_IMAGE 等旧枚举，使用默认参数即可。
        rects = clf.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(48, 48),
        )
    except cv2.error:
        return []

    inv = 1.0 / scale if scale < 1.0 else 1.0
    faces: List[FaceRegion] = []
    for x, y, fw, fh in rects:
        faces.append(
            FaceRegion(
                x=int(round(x * inv)),
                y=int(round(y * inv)),
                w=int(round(fw * inv)),
                h=int(round(fh * inv)),
            )
        )
    return faces


# ---------------------------------------------------------------------------
# YuNet 关键点检测器
# ---------------------------------------------------------------------------

_yunet: Optional["cv2.FaceDetectorYN"] = None
_yunet_tried = False
_yunet_path: Optional[str] = None

# YuNet 每行 15 列：
# x, y, w, h, re_x, re_y, le_x, le_y, nt_x, nt_y,
# rcm_x, rcm_y, lcm_x, lcm_y, score
_YUNET_LANDMARK_KEYS = (
    "right_eye",
    "left_eye",
    "nose",
    "mouth_right",
    "mouth_left",
)


def candidate_yunet_paths() -> List[str]:
    """返回 YuNet ONNX 模型可能存在的位置。"""
    paths = [os.path.join(_data_dir(), YUNET_FILENAME)]
    try:
        cv2_dir = os.path.dirname(os.path.abspath(cv2.__file__))
        paths.append(os.path.join(cv2_dir, "data", YUNET_FILENAME))
    except Exception:
        pass
    return paths


def get_yunet_model_path() -> Optional[str]:
    """返回本地可用的 YuNet 模型路径，缺失时尝试自动下载一次。"""
    for path in candidate_yunet_paths():
        if path and os.path.isfile(path) and os.path.getsize(path) > 50_000:
            return path
    return _try_auto_download(YUNET_FILENAME)


def get_yunet_detector() -> Optional["cv2.FaceDetectorYN"]:
    """返回已加载的 YuNet 检测器；不可用时返回 ``None``（只尝试一次）。"""
    global _yunet, _yunet_tried, _yunet_path
    if _yunet is not None:
        return _yunet
    if _yunet_tried:
        return None

    _yunet_tried = True
    if not hasattr(cv2, "FaceDetectorYN_create"):
        return None

    path = get_yunet_model_path()
    if not path:
        return None

    try:
        detector = cv2.FaceDetectorYN_create(path, "", (320, 320))
        try:
            detector.setScoreThreshold(0.6)
            detector.setNMSThreshold(0.3)
        except Exception:
            pass
        _yunet = detector
        _yunet_path = path
        return detector
    except Exception:
        _yunet = None
        return None


def yunet_row_to_face(row: np.ndarray, inv_scale: float = 1.0) -> FaceRegion:
    """把 YuNet 的一行（15 个 float）转换为 :class:`FaceRegion`。"""
    values = [float(v) * inv_scale for v in row[:14]]
    x, y, w, h = values[0:4]

    landmarks: Dict[str, Point] = {}
    for i, key in enumerate(_YUNET_LANDMARK_KEYS):
        landmarks[key] = (values[4 + i * 2], values[5 + i * 2])

    return FaceRegion(
        x=int(round(x)),
        y=int(round(y)),
        w=int(round(w)),
        h=int(round(h)),
        landmarks=landmarks,
    )


def _detect_faces_yunet(
    bgr: np.ndarray, max_side: int = 1280
) -> Optional[List[FaceRegion]]:
    """使用 YuNet 检测。

    返回 ``None`` 表示检测器运行失败（调用方可回退 Haar）；
    返回空列表表示检测器正常但没有人脸。
    """
    detector = get_yunet_detector()
    if detector is None:
        return None

    h, w = bgr.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = bgr

    sh, sw = small.shape[:2]
    try:
        detector.setInputSize((sw, sh))
        _, results = detector.detect(small)
    except cv2.error:
        return None

    if results is None:
        return []

    inv = 1.0 / scale if scale < 1.0 else 1.0
    faces: List[FaceRegion] = []
    for row in results:
        try:
            score = float(row[14])
        except Exception:
            score = 1.0
        if score < 0.5:
            continue
        faces.append(yunet_row_to_face(row, inv))
    return faces


def detector_backend() -> Optional[str]:
    """返回当前可用的检测后端名称：``"yunet"`` / ``"haar"`` / ``None``。"""
    if get_yunet_detector() is not None:
        return "yunet"
    if get_face_classifier() is not None:
        return "haar"
    return None


def detect_faces(bgr: np.ndarray, max_side: Optional[int] = None) -> List[FaceRegion]:
    """检测正面人脸，优先 YuNet（含关键点），失败时回退 Haar。

    为提速会先把长边缩放到 ``max_side`` 以内，检测后再把坐标映射回原图。
    检测不到时返回空列表，调用方会退化为基于肤色的处理。
    """
    if bgr is None or getattr(bgr, "size", 0) == 0:
        return []

    if get_yunet_detector() is not None:
        faces = _detect_faces_yunet(bgr, max_side or 1280)
        if faces is not None:
            return faces
        # YuNet 运行异常时继续尝试 Haar。

    return _detect_faces_haar(bgr, max_side or 960)


def skin_mask(
    bgr: np.ndarray,
    faces: Optional[List[FaceRegion]] = None,
    feather_sigma: float = 9.0,
) -> np.ndarray:
    """生成 0-255 的皮肤区域蒙版（已做形态学清理与羽化）。

    优先在人脸框内用 YCrCb 肤色阈值筛选，避免把背景中相近颜色误判为皮肤；
    若没有检测到人脸，则对全图做肤色检测（可用于手部等场景）。
    """
    h, w = bgr.shape[:2]
    if faces is None:
        faces = detect_faces(bgr)

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin = ((cr >= 133) & (cr <= 180) & (cb >= 73) & (cb <= 135)).astype(np.uint8) * 255

    if faces:
        roi = np.zeros((h, w), dtype=np.uint8)
        for face in faces:
            x0, y0, x1, y1 = face.expanded(w, h)
            if x1 > x0 and y1 > y0:
                roi[y0:y1, x0:x1] = 255
        skin = cv2.bitwise_and(skin, roi)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel, iterations=1)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, kernel, iterations=2)

    if feather_sigma > 0:
        skin = cv2.GaussianBlur(skin, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
    return skin
