"""YuNet 关键点检测与五官定位测试。

不依赖真实人脸照片：重点验证输出解析、坐标缩放、关键点 ROI 几何，
以及带 / 不带关键点时各处理函数都能稳定运行。
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from retouch import detail, liquify  # noqa: E402
from retouch.detect import FaceRegion, detect_faces, detector_backend, yunet_row_to_face  # noqa: E402


def landmark_face() -> FaceRegion:
    return FaceRegion(
        x=60,
        y=60,
        w=180,
        h=200,
        landmarks={
            "right_eye": (115.0, 140.0),
            "left_eye": (185.0, 140.0),
            "nose": (150.0, 172.0),
            "mouth_right": (126.0, 212.0),
            "mouth_left": (174.0, 212.0),
        },
    )


def test_row_conversion_and_scale():
    row = np.array(
        [10, 20, 100, 120, 40, 50, 80, 50, 60, 80, 45, 95, 75, 95, 0.99],
        dtype=np.float32,
    )
    face = yunet_row_to_face(row, inv_scale=2.0)

    assert (face.x, face.y, face.w, face.h) == (20, 40, 200, 240)
    assert face.landmarks is not None
    assert face.landmarks["left_eye"] == (160.0, 100.0)
    assert face.landmarks["mouth_right"] == (90.0, 190.0)

    eyes = face.eyes()
    mouth = face.mouth_corners()
    assert eyes is not None and mouth is not None
    assert face.eyes() == eyes


def test_detector_backend_and_empty_image():
    backend = detector_backend()
    assert backend in ("yunet", "haar", None)

    # 随机噪声图通常检测不到人脸，但任何后端都应返回列表而不是抛异常。
    img = (np.random.rand(240, 320, 3) * 255).astype("uint8")
    faces = detect_faces(img)
    assert isinstance(faces, list)

    assert detect_faces(np.zeros((0, 0, 3), dtype="uint8")) == []


def test_keypoint_roi_geometry():
    face = landmark_face()

    ex0, ey0, ex1, ey1 = detail._eye_band(face)
    # 条带应同时覆盖两只眼睛。
    assert ex0 < 115 and ex1 > 185
    assert ey0 < 140 < ey1

    mx0, my0, mx1, my1 = detail._mouth_box(face)
    assert mx0 < 126 and mx1 > 174
    assert my0 < 212 < my1

    centers, radius = liquify._eye_targets(face)
    assert len(centers) == 2
    assert radius > 0

    # 无关键点时回退到人脸框比例，仍返回合法区域。
    plain = FaceRegion(60, 60, 180, 200)
    assert plain.eyes() is None and plain.mouth_corners() is None
    assert detail._eye_band(plain)[2] > detail._eye_band(plain)[0]
    assert detail._mouth_box(plain)[3] > detail._mouth_box(plain)[1]
    _, fallback_radius = liquify._eye_targets(plain)
    assert fallback_radius > 0


def test_detail_and_liquify_run_with_landmarks():
    img = (np.random.rand(300, 300, 3) * 255).astype("uint8")
    face = landmark_face()

    eyes_out = detail.brighten_eyes(img, 70, [face])
    teeth_out = detail.whiten_teeth(img, 70, [face])
    liquify_out = liquify.face_liquify(img, [face], 55, 35)

    for out in (eyes_out, teeth_out, liquify_out):
        assert out.shape == img.shape
        assert out.dtype == np.uint8

    # 强度为 0 时原样返回。
    assert detail.brighten_eyes(img, 0, [face]) is img
    assert liquify.face_liquify(img, [face], 0, 0) is img


def main():
    test_row_conversion_and_scale()
    test_detector_backend_and_empty_image()
    test_keypoint_roi_geometry()
    test_detail_and_liquify_run_with_landmarks()
    print("✅ LANDMARK TESTS PASSED")
    print("   YuNet 解析 / 坐标缩放 / 关键点 ROI / 五官液化路径均正常")


if __name__ == "__main__":
    main()
