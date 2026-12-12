"""Tests for RoadScan FastAPI inference service and Prometheus metrics."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from roadscan.api.app import create_app
from roadscan.api.predictor import OnnxRoadDamagePredictor
from roadscan.config import REPO_ROOT, Settings, load_params


class _FakePredictor:
    """Deterministic stub predictor for fast API contract tests."""

    imgsz = 640
    model_version = "v0.1.0-test"

    def predict(self, image: Image.Image) -> tuple[list[dict[str, Any]], float]:
        return (
            [
                {
                    "class": "pothole",
                    "code": "D40",
                    "confidence": 0.94,
                    "bbox": [10.0, 20.0, 120.0, 140.0],
                }
            ],
            12.34,
        )


def _make_image_bytes(fmt: str = "JPEG", size: tuple[int, int] = (640, 480)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(90, 110, 130)).save(buf, format=fmt)
    return buf.getvalue()


def test_health_and_model_info_loaded() -> None:
    """GET /health and GET /model-info report loaded status and config thresholds."""
    settings = Settings(_env_file=None, model_version="v0.1.0-test")
    app = create_app(predictor=_FakePredictor(), settings=settings)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {
            "status": "ok",
            "model_loaded": True,
            "model_version": "v0.1.0-test",
        }

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 200
        info = info_resp.json()
        assert info["model_version"] == "v0.1.0-test"
        assert info["imgsz"] == 640
        assert set(info["classes"].keys()) == {"D00", "D10", "D20", "D40"}


def test_predict_contract_and_prometheus_metrics(tmp_path: Path) -> None:
    """POST /predict conforms to the fixed API contract and updates Prometheus metrics."""
    settings = Settings(
        _env_file=None,
        model_version="v0.1.0-test",
        prediction_log_path=tmp_path / "predictions.jsonl",
    )
    app = create_app(predictor=_FakePredictor(), settings=settings)
    img_bytes = _make_image_bytes("JPEG", (640, 480))

    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("road.jpg", img_bytes, "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["image"] == {"width": 640, "height": 480}
        assert body["model_version"] == "v0.1.0-test"
        assert isinstance(body["latency_ms"], float)
        assert len(body["detections"]) == 1
        det = body["detections"][0]
        assert det["class"] == "pothole"
        assert det["code"] == "D40"
        assert det["confidence"] == pytest.approx(0.94)
        assert det["bbox"] == [10.0, 20.0, 120.0, 140.0]

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        text = metrics_resp.text
        assert "roadscan_requests_total" in text
        assert "roadscan_inference_latency_seconds" in text
        assert "roadscan_detections_per_image" in text
        assert "roadscan_detection_mean_confidence" in text


def test_predict_bad_inputs_and_missing_model(tmp_path: Path) -> None:
    """Invalid MIME type, corrupt payload, empty file, oversized upload, and missing model fail."""
    params = load_params()
    params.serve.max_image_mb = 1
    settings = Settings(_env_file=None, model_version="v0.1.0-test")
    app = create_app(predictor=_FakePredictor(), settings=settings, params=params)

    with TestClient(app) as client:
        # Unsupported MIME type -> 415
        bad_mime = client.post(
            "/predict",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert bad_mime.status_code == 415

        # Corrupt bytes claiming to be JPEG -> 400
        corrupt = client.post(
            "/predict",
            files={"file": ("broken.jpg", b"not-a-real-jpeg", "image/jpeg")},
        )
        assert corrupt.status_code == 400

        # Empty file -> 400
        empty = client.post(
            "/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert empty.status_code == 400

        # Oversized payload (> 1 MB) -> 413
        oversized = client.post(
            "/predict",
            files={"file": ("big.jpg", b"x" * (1024 * 1024 + 10), "image/jpeg")},
        )
        assert oversized.status_code == 413

        # Missing file field -> 422
        missing = client.post("/predict")
        assert missing.status_code == 422

    # Missing model on disk -> degraded health and 503 on /predict
    missing_settings = Settings(_env_file=None, model_path=tmp_path / "missing.onnx")
    unloaded_app = create_app(settings=missing_settings)
    with TestClient(unloaded_app) as client:
        assert client.get("/health").json()["status"] == "degraded"
        resp = client.post(
            "/predict",
            files={"file": ("road.jpg", _make_image_bytes(), "image/jpeg")},
        )
        assert resp.status_code == 503


def test_predict_with_real_smoke_onnx(tmp_path: Path) -> None:
    """If smoke ONNX artifact exists locally, verify end-to-end ONNX Runtime serving."""
    smoke_onnx = REPO_ROOT / "models" / "smoke" / "best.onnx"
    if not smoke_onnx.exists():
        pytest.skip("Smoke ONNX model not generated locally")

    params = load_params()
    predictor = OnnxRoadDamagePredictor(
        model_path=smoke_onnx,
        classes=params.classes,
        conf_threshold=params.eval.conf_threshold,
        iou_threshold=params.eval.iou_threshold,
        default_imgsz=params.serve.default_imgsz,
        model_version="smoke-v0",
    )
    settings = Settings(_env_file=None, prediction_log_path=tmp_path / "predictions.jsonl")
    app = create_app(predictor=predictor, settings=settings)
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("sample.jpg", _make_image_bytes("JPEG", (600, 600)), "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["image"] == {"width": 600, "height": 600}
        assert body["model_version"] == "smoke-v0"
        assert isinstance(body["detections"], list)


def test_cors_and_frontend_route() -> None:
    """CORS headers and GET / frontend UI route work as configured."""
    settings = Settings(
        _env_file=None,
        model_version="v0.1.0-test",
        cors_origins=["http://localhost:3000"],
    )
    app = create_app(predictor=_FakePredictor(), settings=settings)

    with TestClient(app) as client:
        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "text/html" in ui_resp.headers["content-type"]
        assert "preview-canvas" in ui_resp.text
        assert "conf-slider" in ui_resp.text
        assert "/predict" in ui_resp.text

        preflight = client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert preflight.headers.get("access-control-allow-credentials") == "true"


def test_default_cors_allows_netlify_and_frontend_targets_render() -> None:
    """Default API CORS permits Netlify origin and frontend points to Render API."""
    settings = Settings(_env_file=None, model_version="smoke-v0")
    app = create_app(predictor=_FakePredictor(), settings=settings)

    with TestClient(app) as client:
        preflight = client.options(
            "/predict",
            headers={
                "Origin": "https://roaddamage.netlify.app",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight.status_code == 200
        assert (
            preflight.headers.get("access-control-allow-origin") == "https://roaddamage.netlify.app"
        )

        health_resp = client.get(
            "/health",
            headers={"Origin": "https://roaddamage.netlify.app"},
        )
        assert health_resp.status_code == 200
        assert (
            health_resp.headers.get("access-control-allow-origin")
            == "https://roaddamage.netlify.app"
        )

        ui_resp = client.get("/")
        assert "https://roadscan-ygp6.onrender.com" in ui_resp.text
        assert "resolveDefaultApiBase" in ui_resp.text
