"""End-to-end smoke verification script for RoadScan serving & UI contract."""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from roadscan.api.app import create_app
from roadscan.config import REPO_ROOT, Settings, load_params


def run_smoke_e2e() -> dict[str, object]:
    """Run an end-to-end check across config, FastAPI, ONNX Runtime, metrics, and UI."""
    params = load_params()
    smoke_onnx = REPO_ROOT / params.paths.models_dir / "smoke" / "best.onnx"
    full_onnx = REPO_ROOT / params.paths.models_dir / "best.onnx"
    model_path = full_onnx if full_onnx.exists() else smoke_onnx
    if not model_path.exists():
        raise FileNotFoundError(
            f"No ONNX model found at {full_onnx} or {smoke_onnx}. "
            "Run `python -m roadscan.export_onnx --smoke` first."
        )

    with tempfile.TemporaryDirectory() as tmp_dir:
        settings = Settings(
            _env_file=None,
            model_path=model_path,
            model_version="smoke-e2e",
            prediction_log_path=Path(tmp_dir) / "predictions.jsonl",
            save_raw_prediction_images=False,
        )
        app = create_app(settings=settings, params=params)

        sample_dir = REPO_ROOT / params.paths.processed_dir / "smoke" / "images" / "test"
        sample_images = sorted(sample_dir.glob("*.jpg")) if sample_dir.exists() else []
        if sample_images:
            raw_bytes = sample_images[0].read_bytes()
            filename = sample_images[0].name
        else:
            buf = io.BytesIO()
            Image.new("RGB", (640, 640), color=(110, 115, 120)).save(buf, format="JPEG")
            raw_bytes = buf.getvalue()
            filename = "synthetic.jpg"

        with TestClient(app) as client:
            health = client.get("/health")
            health.raise_for_status()
            health_json = health.json()
            assert health_json["model_loaded"] is True

            ui = client.get("/")
            ui.raise_for_status()
            assert "RoadScan" in ui.text

            pred = client.post(
                "/predict",
                files={"file": (filename, raw_bytes, "image/jpeg")},
            )
            pred.raise_for_status()
            pred_json = pred.json()
            assert pred_json["model_version"] == "smoke-e2e"
            assert "detections" in pred_json
            assert "latency_ms" in pred_json

            metrics = client.get("/metrics")
            metrics.raise_for_status()
            assert "roadscan_requests_total" in metrics.text
            assert "roadscan_inference_latency_seconds" in metrics.text

        log_lines = (Path(tmp_dir) / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(log_lines) == 1

    return {
        "status": "ok",
        "model_path": str(model_path),
        "sample_image": filename,
        "detections_count": len(pred_json["detections"]),
        "latency_ms": pred_json["latency_ms"],
    }


if __name__ == "__main__":
    try:
        result = run_smoke_e2e()
        print(json.dumps(result, indent=2))
    except Exception as exc:
        print(f"Smoke E2E failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
