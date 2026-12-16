"""model_download 的目录覆盖、SHA256 校验与离线开关测试（不访问网络）。"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retouch import model_download as md  # noqa: E402


def test_manifest_fields() -> None:
    assert md.YUNET_FILENAME in md.MODELS
    assert md.HAAR_FILENAME in md.MODELS
    for spec in md.MODELS.values():
        assert len(str(spec["sha256"])) == 64
        assert all(str(u).startswith("https://") for u in spec["urls"])
        assert int(spec["min_size"]) > 0


def test_model_dir_override() -> None:
    old = os.environ.get("ORS_MODEL_DIR")
    try:
        os.environ["ORS_MODEL_DIR"] = "  D:/some-model-dir  "
        assert md.model_dir() == os.path.abspath(
            os.path.expanduser("D:/some-model-dir")
        )
    finally:
        if old is None:
            os.environ.pop("ORS_MODEL_DIR", None)
        else:
            os.environ["ORS_MODEL_DIR"] = old


def test_validity_size_and_hash() -> None:
    payload = b"x" * 100_000
    with tempfile.TemporaryDirectory() as directory:
        target = os.path.join(directory, md.YUNET_FILENAME)

        # 文件不存在。
        assert md.is_model_valid(md.YUNET_FILENAME, target) is False

        with open(target, "wb") as handle:
            handle.write(payload)

        # 大小达标但 SHA 不匹配。
        with mock.patch.dict(
            md.MODELS[md.YUNET_FILENAME],
            {"sha256": "0" * 64, "min_size": 1},
        ):
            assert md.is_model_valid(md.YUNET_FILENAME, target) is False

        expected = hashlib.sha256(payload).hexdigest()
        with mock.patch.dict(
            md.MODELS[md.YUNET_FILENAME],
            {"sha256": expected, "min_size": 1},
        ):
            assert md.is_model_valid(md.YUNET_FILENAME, target) is True


def test_existing_valid_file_skips_network() -> None:
    payload = b"model-bytes" * 10_000
    digest = hashlib.sha256(payload).hexdigest()
    with tempfile.TemporaryDirectory() as directory:
        target = os.path.join(directory, md.YUNET_FILENAME)
        with open(target, "wb") as handle:
            handle.write(payload)

        with mock.patch.object(md, "model_dir", return_value=directory), \
             mock.patch.object(md, "_fetch_bytes") as fetch, \
             mock.patch.dict(
                 md.MODELS[md.YUNET_FILENAME],
                 {"sha256": digest, "min_size": 1},
             ):
            result = md.ensure_model(md.YUNET_FILENAME, verbose=False)

        assert result == target
        fetch.assert_not_called()


def test_disabled_returns_none_without_network() -> None:
    with tempfile.TemporaryDirectory() as directory:
        with mock.patch.dict(os.environ, {"ORS_NO_DOWNLOAD": "1"}), \
             mock.patch.object(md, "model_dir", return_value=directory), \
             mock.patch.object(md, "_fetch_bytes") as fetch:
            assert md.download_disabled() is True
            assert md.ensure_model(md.YUNET_FILENAME, verbose=False) is None
            fetch.assert_not_called()


def test_corrupt_download_is_not_written() -> None:
    with tempfile.TemporaryDirectory() as directory:
        target = os.path.join(directory, md.YUNET_FILENAME)
        with mock.patch.dict(os.environ, {"ORS_NO_DOWNLOAD": ""}), \
             mock.patch.object(md, "model_dir", return_value=directory), \
             mock.patch.object(md, "_fetch_bytes", return_value=b"bad-content"), \
             mock.patch.dict(
                 md.MODELS[md.YUNET_FILENAME],
                 {
                     "sha256": "0" * 64,
                     "min_size": 1,
                     "urls": ["https://example.invalid/model.onnx"],
                 },
             ):
            result = md.ensure_model(md.YUNET_FILENAME, verbose=False)

        assert result is None
        assert not os.path.exists(target)


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")

    if failures:
        raise SystemExit(1)
    print("MODEL_DOWNLOAD_TESTS_PASSED")
