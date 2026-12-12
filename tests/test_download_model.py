"""Tests for build-time external ONNX model downloading and API initialization."""

from __future__ import annotations

import io
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from roadscan.api.app import create_app
from roadscan.config import REPO_ROOT, Settings
from roadscan.download_model import ModelDownloadError, download_model_if_needed, main


class _FakeHTTPResponse:
    """Minimal streaming HTTP response stub for urllib.request.urlopen."""

    def __init__(self, payload: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(payload)
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


def test_download_model_success_creates_directory(tmp_path: Path) -> None:
    """Valid download creates parent directory and writes non-empty ONNX file."""
    payload = b"onnx-binary-payload-v1"
    dest = Path("models/smoke/best.onnx")

    with patch(
        "roadscan.download_model.urllib.request.urlopen",
        return_value=_FakeHTTPResponse(payload, status=200),
    ) as mock_open:
        result = download_model_if_needed(
            model_path=dest,
            download_url="https://example.com/releases/best.onnx",
            base_dir=tmp_path,
        )

    assert mock_open.call_count == 1
    assert result == (tmp_path / dest).resolve()
    assert result.is_file()
    assert result.read_bytes() == payload
    assert not result.with_suffix(".onnx.part").exists()


def test_download_model_skips_existing_valid_file(tmp_path: Path) -> None:
    """Existing non-empty model file is preserved unless force=True."""
    dest = tmp_path / "models" / "smoke" / "best.onnx"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"existing-valid-onnx")

    with patch("roadscan.download_model.urllib.request.urlopen") as mock_open:
        result = download_model_if_needed(
            model_path=Path("models/smoke/best.onnx"),
            download_url="https://example.com/new.onnx",
            base_dir=tmp_path,
        )
        assert mock_open.call_count == 0
        assert result.read_bytes() == b"existing-valid-onnx"

    with patch(
        "roadscan.download_model.urllib.request.urlopen",
        return_value=_FakeHTTPResponse(b"replaced-onnx", status=200),
    ) as mock_open_force:
        result_forced = download_model_if_needed(
            model_path=Path("models/smoke/best.onnx"),
            download_url="https://example.com/new.onnx",
            base_dir=tmp_path,
            force=True,
        )
        assert mock_open_force.call_count == 1
        assert result_forced.read_bytes() == b"replaced-onnx"


def test_download_model_http_failure_raises_and_cleans_temp(tmp_path: Path) -> None:
    """HTTP error raises ModelDownloadError and leaves no partial/target files."""
    http_err = urllib.error.HTTPError(
        url="https://example.com/missing.onnx",
        code=404,
        msg="Not Found",
        hdrs=None,  # type: ignore[arg-type]
        fp=None,
    )
    dest = Path("models/smoke/best.onnx")

    with (
        patch("roadscan.download_model.urllib.request.urlopen", side_effect=http_err),
        pytest.raises(ModelDownloadError, match="HTTP 404"),
    ):
        download_model_if_needed(
            model_path=dest,
            download_url="https://example.com/missing.onnx",
            base_dir=tmp_path,
        )

    assert not (tmp_path / dest).exists()
    assert not (tmp_path / dest).with_suffix(".onnx.part").exists()


def test_download_model_empty_response_raises(tmp_path: Path) -> None:
    """Zero-byte download fails verification and removes temporary file."""
    dest = Path("models/best.onnx")

    with (
        patch(
            "roadscan.download_model.urllib.request.urlopen",
            return_value=_FakeHTTPResponse(b"", status=200),
        ),
        pytest.raises(ModelDownloadError, match="empty"),
    ):
        download_model_if_needed(
            model_path=dest,
            download_url="https://example.com/empty.onnx",
            base_dir=tmp_path,
        )

    assert not (tmp_path / dest).exists()
    assert not (tmp_path / dest).with_suffix(".onnx.part").exists()


def test_download_model_missing_url_and_cli_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing URL when model file is absent fails cleanly and stops build."""
    with pytest.raises(ModelDownloadError, match="MODEL_DOWNLOAD_URL is not set"):
        download_model_if_needed(
            model_path=Path("models/smoke/best.onnx"),
            download_url=None,
            base_dir=tmp_path,
        )

    monkeypatch.setattr("roadscan.download_model.REPO_ROOT", tmp_path)
    monkeypatch.setenv("MODEL_PATH", "models/smoke/best.onnx")
    monkeypatch.delenv("MODEL_DOWNLOAD_URL", raising=False)
    monkeypatch.setattr("sys.argv", ["roadscan.download_model"])

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1


def test_model_initialization_after_download_and_missing_state(tmp_path: Path) -> None:
    """Missing model yields degraded 503; downloaded model initializes predictor on startup."""
    missing_settings = Settings(
        _env_file=None,
        model_path=tmp_path / "models" / "smoke" / "best.onnx",
        model_version="smoke-v0",
        prediction_log_path=tmp_path / "logs" / "preds.jsonl",
    )
    missing_app = create_app(settings=missing_settings)
    with TestClient(missing_app) as client:
        assert client.get("/health").json() == {
            "status": "degraded",
            "model_loaded": False,
            "model_version": "smoke-v0",
        }
        buf = io.BytesIO()
        Image.new("RGB", (320, 320), color=(100, 100, 100)).save(buf, format="JPEG")
        resp = client.post("/predict", files={"file": ("t.jpg", buf.getvalue(), "image/jpeg")})
        assert resp.status_code == 503

    smoke_onnx = REPO_ROOT / "models" / "smoke" / "best.onnx"
    if not smoke_onnx.exists():
        pytest.skip("Local models/smoke/best.onnx not present for ONNX Runtime init test")

    with patch(
        "roadscan.download_model.urllib.request.urlopen",
        return_value=_FakeHTTPResponse(smoke_onnx.read_bytes(), status=200),
    ):
        downloaded = download_model_if_needed(
            model_path=Path("models/smoke/best.onnx"),
            download_url="https://example.com/smoke/best.onnx",
            base_dir=tmp_path,
        )

    ready_settings = Settings(
        _env_file=None,
        model_path=downloaded,
        model_version="smoke-v0",
        prediction_log_path=tmp_path / "logs" / "preds.jsonl",
    )
    ready_app = create_app(settings=ready_settings)
    with TestClient(ready_app) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "model_loaded": True,
            "model_version": "smoke-v0",
        }
        buf = io.BytesIO()
        Image.new("RGB", (320, 320), color=(100, 100, 100)).save(buf, format="JPEG")
        resp = client.post("/predict", files={"file": ("t.jpg", buf.getvalue(), "image/jpeg")})
        assert resp.status_code == 200
        assert resp.json()["model_version"] == "smoke-v0"
