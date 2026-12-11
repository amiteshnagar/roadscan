"""Unit tests for configuration loading and reproducibility utilities."""

import random
from pathlib import Path

import pytest
from pydantic import ValidationError

from roadscan.config import ParamsConfig, Settings, load_params
from roadscan.utils.seed import set_seed


def test_load_default_params() -> None:
    """Default params.yaml loads cleanly with expected RDD2022 classes."""
    params = load_params()
    assert isinstance(params, ParamsConfig)
    assert params.project.name == "roadscan"
    assert params.project.seed == 42
    assert set(params.classes.keys()) == {"D00", "D10", "D20", "D40"}
    assert params.classes["D40"].name == "pothole"
    assert params.classes["D40"].id == 3


def test_invalid_split_sum_raises(tmp_path: Path) -> None:
    """Split ratios that do not sum to 1.0 fail validation."""
    bad_yaml = tmp_path / "params.yaml"
    bad_yaml.write_text(
        """
project:
  name: roadscan
  seed: 42
classes:
  D00: {id: 0, name: longitudinal_crack}
paths:
  raw_dir: data/raw
  processed_dir: data/processed
  reports_dir: reports
  models_dir: models
data:
  figshare_zip_url: https://example.com/rdd2022.zip
  subsets: [India]
  splits: {train: 0.5, val: 0.2, test: 0.2}
  image_extensions: [.jpg]
  stratify_min_count: 3
  smoke_subset_size: 10
  report_sample_count: 4
train:
  model_variant: yolov8n.pt
  allowed_variants: [yolov8n.pt, yolov8s.pt, yolov8m.pt]
  epochs: 1
  imgsz: 640
  batch: 4
  device: cpu
  patience: 1
  lr0: 0.01
  optimizer: auto
  workers: 0
  runs_dir: runs/train
  smoke_epochs: 1
  smoke_imgsz: 320
  smoke_batch: 4
  smoke_workers: 0
eval:
  conf_threshold: 0.25
  iou_threshold: 0.45
  min_map50: 0.45
  registered_model_name: roadscan-detector
  onnx_opset: 17
  parity_sample_count: 20
  parity_atol: 0.001
  parity_rtol: 0.01
serve:
  max_image_mb: 10
  allowed_mime_types: [image/jpeg, image/png]
  default_imgsz: 640
monitoring:
  reference_baseline_path: reports/reference_baseline.csv
  drift_html_path: reports/drift_report.html
  drift_summary_path: reports/drift_summary.json
  baseline_sample_limit: 50
  low_conf_threshold: 0.45
  low_conf_export_dir: reports/relabel_queue
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="sum to 1.0"):
        load_params(bad_yaml)


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables override Settings defaults."""
    monkeypatch.setenv("API_PORT", "9001")
    monkeypatch.setenv("MODEL_VERSION", "v1.2.3")
    settings = Settings(_env_file=None)
    assert settings.api_port == 9001
    assert settings.model_version == "v1.2.3"


def test_set_seed_reproducible() -> None:
    """Calling set_seed with the same seed reproduces stdlib random sequences."""
    set_seed(123)
    seq_a = [random.random() for _ in range(5)]
    set_seed(123)
    seq_b = [random.random() for _ in range(5)]
    assert seq_a == seq_b


def test_load_params_env_override_and_missing_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ROADSCAN_PARAMS_PATH overrides config location and missing paths raise clear errors."""
    root_params = Path.cwd().resolve() / "params.yaml"
    custom_params = tmp_path / "custom_params.yaml"
    custom_params.write_text(
        root_params.read_text(encoding="utf-8").replace("seed: 42", "seed: 99"),
        encoding="utf-8",
    )

    monkeypatch.setenv("ROADSCAN_PARAMS_PATH", str(custom_params))
    loaded = load_params()
    assert loaded.project.seed == 99

    missing_path = tmp_path / "does_not_exist.yaml"
    monkeypatch.setenv("ROADSCAN_PARAMS_PATH", str(missing_path))
    with pytest.raises(FileNotFoundError, match="ROADSCAN_PARAMS_PATH"):
        load_params()
