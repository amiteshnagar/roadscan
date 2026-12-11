"""Tests for Phase 7 monitoring, prediction metadata logging, Evidently drift, and relabeling."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from roadscan.api.app import create_app
from roadscan.config import Settings, load_params
from roadscan.monitoring.drift import generate_drift_report
from roadscan.monitoring.logger import PredictionMetadataLogger
from roadscan.monitoring.relabel_export import (
    export_low_confidence_from_dir,
    export_low_confidence_from_logs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class _StubPredictor:
    imgsz = 320
    model_version = "v0.1.0-mon"

    def predict(self, image: Image.Image) -> tuple[list[dict[str, Any]], float]:
        return (
            [
                {
                    "class": "pothole",
                    "code": "D40",
                    "confidence": 0.42,
                    "bbox": [10.0, 10.0, 50.0, 50.0],
                }
            ],
            8.5,
        )


def test_metadata_logger_skips_raw_images_by_default(tmp_path: Path) -> None:
    """PredictionMetadataLogger logs image stats to JSONL without writing raw images."""
    log_path = tmp_path / "predictions.jsonl"
    capture_dir = tmp_path / "captured"
    logger = PredictionMetadataLogger(
        log_path=log_path,
        save_raw_images=False,
        raw_capture_dir=capture_dir,
    )
    img = Image.new("RGB", (640, 480), color=(100, 120, 140))
    record = logger.log_prediction(
        request_id="req1",
        filename="road.jpg",
        image=img,
        detections=[{"code": "D40", "confidence": 0.88}],
        latency_ms=11.2,
        model_version="v1",
        raw_bytes=b"abc",
    )

    assert log_path.exists()
    assert not capture_dir.exists()
    assert record["saved_image_path"] is None
    assert record["width"] == 640
    assert record["height"] == 480
    assert record["mean_confidence"] == 0.88


def test_api_predict_writes_metadata_log(tmp_path: Path) -> None:
    """POST /predict appends prediction metadata JSONL without storing raw images."""
    log_path = tmp_path / "predictions.jsonl"
    capture_dir = tmp_path / "captured"
    settings = Settings(
        _env_file=None,
        model_version="v0.1.0-mon",
        prediction_log_path=log_path,
        save_raw_prediction_images=False,
        raw_capture_dir=capture_dir,
    )
    app = create_app(predictor=_StubPredictor(), settings=settings)

    buf = io.BytesIO()
    Image.new("RGB", (320, 240), color=(80, 90, 100)).save(buf, format="JPEG")
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            files={"file": ("street.jpg", buf.getvalue(), "image/jpeg")},
        )
        assert resp.status_code == 200

    assert log_path.exists()
    assert not capture_dir.exists()
    entry = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert entry["filename"] == "street.jpg"
    assert entry["detections_count"] == 1
    assert entry["mean_confidence"] == 0.42


def test_prometheus_and_grafana_configs() -> None:
    """Compose, Prometheus scrape, and Grafana dashboard configs are valid."""
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert {"api", "mlflow", "frontend", "prometheus", "grafana"}.issubset(
        compose["services"].keys()
    )

    prom = yaml.safe_load((REPO_ROOT / "monitoring" / "prometheus.yml").read_text(encoding="utf-8"))
    targets = prom["scrape_configs"][0]["static_configs"][0]["targets"]
    assert "api:8000" in targets

    ds = yaml.safe_load(
        (
            REPO_ROOT / "monitoring" / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
        ).read_text(encoding="utf-8")
    )
    assert ds["datasources"][0]["url"] == "http://prometheus:9090"

    dash = json.loads(
        (REPO_ROOT / "monitoring" / "grafana" / "dashboards" / "roadscan_overview.json").read_text(
            encoding="utf-8"
        )
    )
    assert len(dash["panels"]) >= 4


def test_evidently_drift_report_detects_shift(tmp_path: Path) -> None:
    """Evidently DataDriftPreset writes HTML + JSON reports and detects shifted features."""
    ref_df = pd.DataFrame(
        {
            "width": [600] * 12,
            "height": [600] * 12,
            "aspect_ratio": [1.0] * 12,
            "brightness": [120.0 + (i % 4) for i in range(12)],
            "contrast": [40.0 + (i % 3) for i in range(12)],
            "detections_count": [2 + (i % 2) for i in range(12)],
            "mean_confidence": [0.85 + 0.01 * (i % 3) for i in range(12)],
        }
    )
    cur_df = pd.DataFrame(
        {
            "width": [600] * 12,
            "height": [600] * 12,
            "aspect_ratio": [1.0] * 12,
            "brightness": [35.0 + (i % 4) for i in range(12)],
            "contrast": [15.0 + (i % 3) for i in range(12)],
            "detections_count": [0 if i % 2 == 0 else 1 for i in range(12)],
            "mean_confidence": [0.30 + 0.01 * (i % 3) for i in range(12)],
        }
    )

    html_out = tmp_path / "drift_report.html"
    json_out = tmp_path / "drift_summary.json"
    summary = generate_drift_report(ref_df, cur_df, html_path=html_out, summary_path=json_out)

    assert html_out.exists()
    assert html_out.stat().st_size > 1000
    assert json_out.exists()
    assert summary["dataset_drift"] is True
    assert summary["number_of_drifted_columns"] >= 2


def test_relabel_export_dir_and_logs(tmp_path: Path) -> None:
    """Low-confidence images and zero-detection items are exported for relabeling."""
    params = load_params()
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("high.jpg", "low.jpg", "empty.jpg"):
        Image.new("RGB", (200, 100), color=(90, 90, 90)).save(img_dir / name)

    fake_onnx = tmp_path / "fake.onnx"
    fake_onnx.write_bytes(b"fake")

    call_idx = 0

    class _MockPredictor:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def predict(self, image: Image.Image) -> tuple[list[dict[str, Any]], float]:
            nonlocal call_idx
            call_idx += 1
            # Images sorted alphabetically: empty.jpg, high.jpg, low.jpg
            if call_idx == 1:
                return [], 5.0
            if call_idx == 2:
                return [
                    {"class": "pothole", "code": "D40", "confidence": 0.92, "bbox": [0, 0, 50, 50]}
                ], 5.0
            return [
                {"class": "pothole", "code": "D40", "confidence": 0.31, "bbox": [10, 10, 60, 60]}
            ], 5.0

    export_dir = tmp_path / "relabel"
    with patch("roadscan.monitoring.relabel_export.OnnxRoadDamagePredictor", _MockPredictor):
        manifest_path = export_low_confidence_from_dir(
            images_dir=img_dir,
            model_path=fake_onnx,
            export_dir=export_dir,
            params=params,
            threshold=0.45,
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["scanned_images"] == 3
    assert manifest["flagged_count"] == 2
    assert {item["image"] for item in manifest["items"]} == {"empty.jpg", "low.jpg"}
    assert (export_dir / "images" / "low.jpg").exists()
    assert (export_dir / "labels" / "low.txt").read_text(encoding="utf-8").startswith("3 ")
    assert not (export_dir / "images" / "high.jpg").exists()

    # Log-based export
    log_file = tmp_path / "preds.jsonl"
    log_file.write_text(
        json.dumps(
            {
                "request_id": "a",
                "detections_count": 1,
                "min_confidence": 0.85,
                "mean_confidence": 0.85,
            }
        )
        + "\n"
        + json.dumps(
            {
                "request_id": "b",
                "detections_count": 1,
                "min_confidence": 0.25,
                "mean_confidence": 0.25,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    log_manifest = json.loads(
        export_low_confidence_from_logs(log_file, tmp_path / "log_relabel", 0.45).read_text(
            encoding="utf-8"
        )
    )
    assert log_manifest["flagged_count"] == 1
    assert log_manifest["items"][0]["request_id"] == "b"
