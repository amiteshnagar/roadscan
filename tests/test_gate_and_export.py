"""Unit tests for evaluation reporting, quality gate, MLflow registry, and ONNX decoding."""

from pathlib import Path

import mlflow
import numpy as np
import pytest
from PIL import Image

from roadscan.config import load_params
from roadscan.evaluate import build_eval_report
from roadscan.gate import evaluate_quality_gate, promote_model_if_passed
from roadscan.onnx_utils import decode_yolov8_output, letterbox_image


def test_quality_gate_no_production_baseline() -> None:
    """First model passes only when mAP@50 meets min_map50."""
    passed, _ = evaluate_quality_gate(
        candidate_metrics={"map50": 0.45, "class_D40_recall": 0.40},
        production_metrics=None,
        min_map50=0.45,
    )
    assert passed is True

    failed, reason = evaluate_quality_gate(
        candidate_metrics={"map50": 0.44, "class_D40_recall": 0.90},
        production_metrics=None,
        min_map50=0.45,
    )
    assert failed is False
    assert "below minimum threshold" in reason


def test_quality_gate_against_production_baseline() -> None:
    """Candidate must strictly beat Production mAP@50 without regressing pothole recall."""
    prod = {"map50": 0.60, "class_D40_recall": 0.55}

    # Equal mAP@50 fails strict beat rule
    ok_equal, _ = evaluate_quality_gate(
        {"map50": 0.60, "class_D40_recall": 0.70}, prod, min_map50=0.45
    )
    assert ok_equal is False

    # Higher mAP@50 but worse pothole recall fails
    ok_regress, reason = evaluate_quality_gate(
        {"map50": 0.70, "class_D40_recall": 0.54}, prod, min_map50=0.45
    )
    assert ok_regress is False
    assert "regressed" in reason

    # Higher mAP@50 and equal pothole recall passes
    ok_pass, _ = evaluate_quality_gate(
        {"map50": 0.61, "class_D40_recall": 0.55}, prod, min_map50=0.45
    )
    assert ok_pass is True


def test_mlflow_registry_promotion_and_rejection(tmp_path: Path) -> None:
    """promote_model_if_passed registers and transitions Production models in MLflow."""
    params = load_params()
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"pt-checkpoint")

    # 1. Promote baseline v1
    d1 = promote_model_if_passed(
        params=params,
        candidate_metrics={"map50": 0.50, "class_D40_recall": 0.48},
        weights_path=weights,
        tracking_uri=tracking_uri,
    )
    assert d1.passed is True
    assert d1.registered_version == "1"

    # 2. Reject v2 due to pothole recall regression
    d2 = promote_model_if_passed(
        params=params,
        candidate_metrics={"map50": 0.62, "class_D40_recall": 0.40},
        weights_path=weights,
        tracking_uri=tracking_uri,
    )
    assert d2.passed is False
    assert d2.registered_version is None

    # 3. Promote v2 when both criteria satisfied
    d3 = promote_model_if_passed(
        params=params,
        candidate_metrics={"map50": 0.62, "class_D40_recall": 0.52},
        weights_path=weights,
        tracking_uri=tracking_uri,
    )
    assert d3.passed is True
    assert d3.registered_version == "2"

    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    versions = client.search_model_versions(f"name='{params.eval.registered_model_name}'")
    stages = {str(v.version): v.current_stage for v in versions}
    assert stages["1"] == "Archived"
    assert stages["2"] == "Production"


def test_build_eval_report_structure(tmp_path: Path) -> None:
    """build_eval_report structures overall and all four per-class entries."""
    params = load_params()
    flat = {
        "precision": 0.7,
        "recall": 0.6,
        "map50": 0.65,
        "map50_95": 0.35,
        "fitness": 0.38,
        "class_D00_precision": 0.71,
        "class_D00_recall": 0.61,
        "class_D00_map50": 0.66,
        "class_D00_map50_95": 0.36,
        "class_D40_recall": 0.72,
    }
    report = build_eval_report(
        flat_metrics=flat,
        params=params,
        weights_path=tmp_path / "best.pt",
        split="test",
    )
    assert report["overall"]["map50"] == pytest.approx(0.65)
    assert set(report["per_class"].keys()) == {"D00", "D10", "D20", "D40"}
    assert report["per_class"]["D40"]["name"] == "pothole"
    assert report["per_class"]["D40"]["recall"] == pytest.approx(0.72)


def test_letterbox_and_decode_yolov8_output() -> None:
    """YOLOv8 output decoding unscales letterbox coordinates and applies NMS."""
    img = Image.new("RGB", (800, 400), color=(128, 128, 128))
    arr, meta = letterbox_image(img, imgsz=640)
    assert arr.shape == (1, 3, 640, 640)
    assert meta.ratio == pytest.approx(0.8)
    assert meta.pad_x == pytest.approx(0.0)
    assert meta.pad_y == pytest.approx(160.0)

    # Construct raw (1, 8, 3) tensor:
    # anchor 0 & 1 overlap heavily on class 3 (pothole) -> NMS keeps higher score (0.9)
    # anchor 2 is below conf_threshold (0.1) -> filtered out
    raw = np.zeros((1, 8, 3), dtype=np.float32)
    # anchor 0: center (320, 320), size (160, 160) -> orig [300, 100, 500, 300]
    raw[0, :4, 0] = [320.0, 320.0, 160.0, 160.0]
    raw[0, 4 + 3, 0] = 0.90
    # anchor 1: heavily overlapping duplicate with lower score
    raw[0, :4, 1] = [324.0, 322.0, 160.0, 160.0]
    raw[0, 4 + 3, 1] = 0.75
    # anchor 2: low confidence
    raw[0, :4, 2] = [100.0, 200.0, 40.0, 40.0]
    raw[0, 4 + 0, 2] = 0.10

    dets = decode_yolov8_output(raw, meta=meta, conf_threshold=0.25, iou_threshold=0.45)
    assert len(dets) == 1
    det = dets[0]
    assert det.class_id == 3
    assert det.confidence == pytest.approx(0.90)
    assert det.x1 == pytest.approx(300.0)
    assert det.y1 == pytest.approx(100.0)
    assert det.x2 == pytest.approx(500.0)
    assert det.y2 == pytest.approx(300.0)
