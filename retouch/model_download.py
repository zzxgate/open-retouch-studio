"""首次运行时下载未随 Git 仓库分发的轻量人脸模型。

模型均来自 OpenCV 官方公开仓库（Apache-2.0）。下载过程只获取公开的静态
模型文件，**不包含任何用户照片上传或埋点上报**。

也可以在安装依赖后手动预下载::

    python -m retouch.model_download

环境变量
--------
``ORS_MODEL_DIR``
    自定义模型存放目录，默认为本包下的 ``retouch/data``。
``ORS_NO_DOWNLOAD``
    设为 ``1`` / ``true`` / ``yes`` 时禁止自动联网下载（适合离线与测试）。
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import urllib.request
from typing import Dict, List, Optional

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
HAAR_FILENAME = "haarcascade_frontalface_default.xml"

# 每个模型的可信来源与完整性校验值。URL 按顺序尝试，全部失败才放弃。
MODELS: Dict[str, Dict[str, object]] = {
    YUNET_FILENAME: {
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "min_size": 50_000,
        "urls": [
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ],
    },
    HAAR_FILENAME: {
        "sha256": "0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0",
        "min_size": 100_000,
        "urls": [
            "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/"
            "haarcascade_frontalface_default.xml",
            "https://fastly.jsdelivr.net/gh/opencv/opencv@4.x/data/haarcascades/"
            "haarcascade_frontalface_default.xml",
            "https://gcore.jsdelivr.net/gh/opencv/opencv@4.x/data/haarcascades/"
            "haarcascade_frontalface_default.xml",
        ],
    },
}

_USER_AGENT = "open-retouch-studio-model-downloader"
_TIMEOUT_SECONDS = 60


def model_dir() -> str:
    """返回模型存放目录，允许用 ``ORS_MODEL_DIR`` 覆盖。"""
    custom = os.environ.get("ORS_MODEL_DIR", "").strip()
    if custom:
        return os.path.abspath(os.path.expanduser(custom))
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def download_disabled() -> bool:
    """是否通过环境变量禁用了自动下载。"""
    return os.environ.get("ORS_NO_DOWNLOAD", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def model_path(filename: str) -> str:
    """返回模型文件的默认目标路径。"""
    return os.path.join(model_dir(), filename)


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    """计算本地文件的 SHA256。"""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def is_model_valid(filename: str, path: Optional[str] = None) -> bool:
    """检查模型是否存在、大小合理且 SHA256 匹配（若配置了校验值）。"""
    spec = MODELS.get(filename)
    if spec is None:
        return False

    target = path or model_path(filename)
    min_size = int(spec.get("min_size", 1))  # type: ignore[arg-type]
    if not os.path.isfile(target) or os.path.getsize(target) < min_size:
        return False

    expected = spec.get("sha256")
    if expected:
        try:
            return sha256_file(target) == str(expected)
        except OSError:
            return False
    return True


def _fetch_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:  # noqa: S310
        return response.read()


def _atomic_write(path: str, data: bytes) -> None:
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".download-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def ensure_model(
    filename: str,
    *,
    verbose: bool = True,
    force: bool = False,
) -> Optional[str]:
    """确保指定模型可用，必要时联网下载并校验。

    成功返回模型路径；无法获得时返回 ``None``，调用方应安全降级，
    而不是让修图主流程崩溃。
    """
    spec = MODELS.get(filename)
    if spec is None:
        return None

    dest = model_path(filename)
    if not force and is_model_valid(filename, dest):
        return dest

    if download_disabled():
        if verbose:
            print(
                f"[模型] 缺少 {filename}，且 ORS_NO_DOWNLOAD 已禁用自动下载；"
                "相关功能将降级运行。"
            )
        return None

    urls: List[str] = list(spec.get("urls", []))  # type: ignore[arg-type]
    expected_sha = str(spec.get("sha256", ""))
    min_size = int(spec.get("min_size", 1))  # type: ignore[arg-type]
    last_error: Optional[BaseException] = None

    for url in urls:
        try:
            if verbose:
                print(f"[模型] 首次使用，正在下载 {filename} ...")
                print(f"        来源：{url}")
            data = _fetch_bytes(url)
            if len(data) < min_size:
                raise IOError(f"下载内容仅 {len(data)} 字节，疑似错误页面或被截断。")

            actual_sha = hashlib.sha256(data).hexdigest()
            if expected_sha and actual_sha != expected_sha:
                raise IOError(
                    "SHA256 校验不匹配，文件可能已损坏或被篡改："
                    f"期望 {expected_sha}，实际 {actual_sha}。"
                )

            _atomic_write(dest, data)
            if verbose:
                print(f"[模型] 已保存到 {dest}（{len(data) / 1024:.0f} KB）。")
            return dest
        except Exception as exc:  # noqa: BLE001 - 任何源失败都尝试下一个
            last_error = exc
            if verbose:
                print(f"[模型] 该下载源失败：{exc}")

    if verbose:
        print(f"[模型] {filename} 自动下载未成功：{last_error}")
        print("[模型] 可检查网络后重试，或手动从以下地址下载：")
        for url in urls:
            print(f"        {url}")
        print(f"[模型] 并将文件放到：{dest}")
    return None


def ensure_all(*, verbose: bool = True) -> Dict[str, Optional[str]]:
    """下载全部模型，返回 ``{文件名: 路径或 None}``。"""
    return {name: ensure_model(name, verbose=verbose) for name in MODELS}


def main(argv: Optional[List[str]] = None) -> int:
    """命令行入口：``python -m retouch.model_download [模型名 ...]``。"""
    args = list(sys.argv[1:] if argv is None else argv)
    names = args or list(MODELS.keys())

    unknown = [name for name in names if name not in MODELS]
    if unknown:
        print(f"未知模型：{', '.join(unknown)}")
        print(f"可选：{', '.join(MODELS.keys())}")
        return 2

    failed = 0
    for name in names:
        if ensure_model(name, verbose=True) is None:
            failed += 1

    if failed:
        print(f"完成，但有 {failed} 个模型未能就绪（程序仍可降级运行）。")
        return 1

    print("全部模型已就绪。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
