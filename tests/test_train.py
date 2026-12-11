"""Unit tests for Phase 2 training helpers and MLflow logging."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlflow
import pytest

from roadscan.config import load_params
from roadscan.train import (
    extract_yolo_metrics,
    get_dvc_data_hash,
    resolve_model_variant,
    run_training,
)


def test_resolve_model_variant() -> None:
    """Variant aliases and allowed model variants resolve accurately."""
    params = load_params()
    assert resolve_model_variant(None, params) == "yolov8n.pt"
    assert resolve_model_variant("s", params) == "yolov8s.pt"
    assert resolve_model_variant("yolov8m", params) == "yolov8m.pt"

    with pytest.raises(ValueError, match="Unsupported model variant"):
        resolve_model_variant("yolov8x.pt", params)


def test_extract_yolo_metrics_with_per_class() -> None:
    """Overall and per-class detection metrics extract cleanly from YOLO results."""
    params = load_params()
    fake_box = SimpleNamespace(
        mp=0.71,
        mr=0.64,
        map50=0.68,
        map=0.41,
        ap_class_index=[0, 3],
        class_result=lambda idx: (0.80, 0.70, 0.75, 0.45) if idx == 0 else (0.62, 0.58, 0.61, 0.37),
    )
    fake_results = SimpleNamespace(
        box=fake_box,
        results_dict={"fitness": 0.44},
    )

    metrics = extract_yolo_metrics(fake_results, params.classes)
    assert metrics["precision"] == pytest.approx(0.71)
    assert metrics["recall"] == pytest.approx(0.64)
    assert metrics["map50"] == pytest.approx(0.68)
    assert metrics["map50_95"] == pytest.approx(0.41)
    assert metrics["fitness"] == pytest.approx(0.44)
    assert metrics["class_D00_map50"] == pytest.approx(0.75)
    assert metrics["class_D40_recall"] == pytest.approx(0.58)
    assert metrics["class_D10_map50"] == pytest.approx(0.0)


def test_get_dvc_data_hash(tmp_path: Path) -> None:
    """Reads prepare stage data/processed MD5 hash from dvc.lock."""
    lock = tmp_path / "dvc.lock"
    lock.write_text(
        """
stages:
  prepare:
    outs:
      - path: data/processed
        md5: abc123def456.dir
""".strip(),
        encoding="utf-8",
    )
    assert get_dvc_data_hash(lock) == "abc123def456.dir"
    assert get_dvc_data_hash(tmp_path / "missing.lock") == "unknown"


def test_colab_notebook_valid_json() -> None:
    """Colab training notebook is valid nbformat JSON referencing DVC and train.py."""
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "roadscan_colab_train.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    source_text = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    assert "dvc" in source_text
    assert "roadscan.train" in source_text
    assert "MLFLOW_TRACKING_URI" in source_text


def test_run_training_logs_to_mlflow_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_training logs params, metrics, weights, and plot artifacts to MLflow."""
    params = load_params()
    smoke_yaml = tmp_path / "data" / "processed" / "smoke" / "data.yaml"
    smoke_yaml.parent.mkdir(parents=True)
    smoke_yaml.write_text("path: .\ntrain: images/train\nval: images/val\n", encoding="utf-8")

    save_dir = tmp_path / "runs" / "train" / "yolov8n_smoke"
    (save_dir / "weights").mkdir(parents=True)
    (save_dir / "weights" / "best.pt").write_bytes(b"fake-pt-weights")
    (save_dir / "BoxPR_curve.png").write_bytes(b"fake-png")

    fake_box = SimpleNamespace(
        mp=0.5,
        mr=0.4,
        map50=0.45,
        map=0.25,
        ap_class_index=[3],
        class_result=lambda _idx: (0.5, 0.4, 0.45, 0.25),
    )
    fake_results = SimpleNamespace(box=fake_box, results_dict={"fitness": 0.27})

    mock_yolo_instance = MagicMock()
    mock_yolo_instance.train.return_value = fake_results
    mock_yolo_instance.trainer = SimpleNamespace(save_dir=save_dir)

    monkeypatch.setattr("roadscan.train.REPO_ROOT", tmp_path)
    params.paths.processed_dir = Path("data/processed")
    params.paths.models_dir = Path("models")
    params.train.runs_dir = Path("runs/train")

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    with patch("ultralytics.YOLO", return_value=mock_yolo_instance):
        summary = run_training(
            params=params,
            smoke=True,
            variant="yolov8n.pt",
            tracking_uri=tracking_uri,
        )

    assert Path(summary["best_weights"]).exists()
    assert summary["metrics"]["class_D40_map50"] == pytest.approx(0.45)

    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
    run = client.get_run(summary["mlflow_run_id"])
    assert run.data.params["model_variant"] == "yolov8n.pt"
    assert run.data.params["smoke"] == "True"
    assert run.data.metrics["map50"] == pytest.approx(0.45)

    artifacts = [a.path for a in client.list_artifacts(summary["mlflow_run_id"])]
    assert "weights" in artifacts
    assert "plots" in artifacts
    assert "metadata" in artifacts
