"""Configuration management for RoadScan (params.yaml + environment settings)."""

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path.cwd().resolve()
DEFAULT_PARAMS_PATH = REPO_ROOT / "params.yaml"


class ProjectConfig(BaseModel):
    """Top-level project metadata and reproducibility seed."""

    name: str
    seed: int = Field(ge=0)


class ClassSpec(BaseModel):
    """Mapping from RDD2022 damage code to YOLO class ID and human-readable label."""

    id: int = Field(ge=0)
    name: str


class PathsConfig(BaseModel):
    """Project directory paths relative to repository root."""

    raw_dir: Path
    processed_dir: Path
    reports_dir: Path
    models_dir: Path


class SplitConfig(BaseModel):
    """Dataset split ratios."""

    train: float = Field(gt=0.0, lt=1.0)
    val: float = Field(gt=0.0, lt=1.0)
    test: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_sum(self) -> "SplitConfig":
        """Ensure train, val, and test split ratios sum to 1.0."""
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Data splits must sum to 1.0, got {total:.6f}")
        return self


class DataConfig(BaseModel):
    """Dataset subsets and preprocessing settings."""

    figshare_zip_url: str
    subsets: list[str]
    splits: SplitConfig
    image_extensions: list[str]
    stratify_min_count: int = Field(ge=2)
    smoke_subset_size: int = Field(gt=0)
    report_sample_count: int = Field(gt=0)


class TrainConfig(BaseModel):
    """YOLOv8 training hyperparameters."""

    model_variant: str
    allowed_variants: list[str]
    epochs: int = Field(gt=0)
    imgsz: int = Field(gt=0)
    batch: int = Field(gt=0)
    device: str
    patience: int = Field(ge=0)
    lr0: float = Field(gt=0.0)
    optimizer: str
    workers: int = Field(ge=0)
    runs_dir: Path
    smoke_epochs: int = Field(gt=0)
    smoke_imgsz: int = Field(gt=0)
    smoke_batch: int = Field(gt=0)
    smoke_workers: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_variant(self) -> "TrainConfig":
        """Ensure default model_variant is in allowed_variants."""
        if self.model_variant not in self.allowed_variants:
            raise ValueError(
                f"model_variant {self.model_variant!r} must be one of {self.allowed_variants}"
            )
        return self


class EvalConfig(BaseModel):
    """Evaluation thresholds, ONNX export, and model promotion gate criteria."""

    conf_threshold: float = Field(gt=0.0, le=1.0)
    iou_threshold: float = Field(gt=0.0, le=1.0)
    min_map50: float = Field(ge=0.0, le=1.0)
    registered_model_name: str
    onnx_opset: int = Field(ge=11, le=21)
    parity_sample_count: int = Field(gt=0)
    parity_atol: float = Field(gt=0.0)
    parity_rtol: float = Field(gt=0.0)


class ServeConfig(BaseModel):
    """API serving limits and validation settings."""

    max_image_mb: int = Field(gt=0)
    allowed_mime_types: list[str]
    default_imgsz: int = Field(gt=0)


class MonitoringConfig(BaseModel):
    """Drift reporting and active-learning relabel export configuration."""

    reference_baseline_path: Path
    drift_html_path: Path
    drift_summary_path: Path
    baseline_sample_limit: int = Field(gt=0)
    low_conf_threshold: float = Field(gt=0.0, le=1.0)
    low_conf_export_dir: Path


class ParamsConfig(BaseModel):
    """Full schema for params.yaml."""

    project: ProjectConfig
    classes: dict[str, ClassSpec]
    paths: PathsConfig
    data: DataConfig
    train: TrainConfig
    eval: EvalConfig
    serve: ServeConfig
    monitoring: MonitoringConfig

    @model_validator(mode="after")
    def validate_class_ids(self) -> "ParamsConfig":
        """Ensure class IDs are contiguous starting from 0."""
        ids = sorted(spec.id for spec in self.classes.values())
        expected = list(range(len(ids)))
        if ids != expected:
            raise ValueError(f"Class IDs must be contiguous 0..{len(ids) - 1}, got {ids}")
        return self


class Settings(BaseSettings):
    """Environment-based runtime settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    roadscan_env: str = "development"
    roadscan_log_level: str = "INFO"
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment_name: str = "roadscan-yolov8"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    model_path: Path = Path("models/best.onnx")
    model_download_url: str | None = None
    model_version: str = "dev"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    cors_origins: list[str] = [
        "https://roaddamage.netlify.app",
        "https://roadscan-ygp6.onrender.com",
        "http://localhost:3000",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8000",
        "http://127.0.0.1:8001",
    ]
    prediction_log_path: Path = Path("logs/predictions.jsonl")
    save_raw_prediction_images: bool = False
    raw_capture_dir: Path = Path("logs/captured_images")


def resolve_params_path(params_path: Path | None = None) -> Path:
    """Resolve the configuration file path from argument, ROADSCAN_PARAMS_PATH, or cwd."""
    if params_path is not None:
        return params_path.expanduser().resolve()
    env_override = os.getenv("ROADSCAN_PARAMS_PATH")
    if env_override:
        return Path(env_override).expanduser().resolve()
    cwd_params = Path.cwd().resolve() / "params.yaml"
    if cwd_params.is_file():
        return cwd_params
    return DEFAULT_PARAMS_PATH


def load_params(params_path: Path | None = None) -> ParamsConfig:
    """Load and validate project configuration from params.yaml."""
    path = resolve_params_path(params_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"RoadScan configuration file not found at '{path}'. "
            "Run from the project root directory or set the ROADSCAN_PARAMS_PATH "
            "environment variable."
        )
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return ParamsConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings loaded from environment and .env."""
    return Settings()
