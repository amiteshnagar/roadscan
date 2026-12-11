"""Config-driven YOLOv8 training script with MLflow tracking."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import yaml

from roadscan.config import REPO_ROOT, ClassSpec, ParamsConfig, get_settings, load_params
from roadscan.utils.seed import set_seed

VARIANT_ALIASES = {
    "n": "yolov8n.pt",
    "s": "yolov8s.pt",
    "m": "yolov8m.pt",
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
}


def resolve_model_variant(variant: str | None, params: ParamsConfig) -> str:
    """Normalize and validate the requested YOLOv8 model variant."""
    raw = variant or params.train.model_variant
    normalized = VARIANT_ALIASES.get(raw.lower(), raw)
    if normalized not in params.train.allowed_variants:
        raise ValueError(
            f"Unsupported model variant {raw!r}. Allowed: {params.train.allowed_variants}"
        )
    return normalized


def get_git_commit(repo_root: Path = REPO_ROOT) -> str:
    """Return short git commit hash for reproducibility tags."""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return output.strip() or "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def get_dvc_data_hash(dvc_lock_path: Path | None = None) -> str:
    """Extract the processed dataset MD5 hash from dvc.lock if present."""
    lock_path = dvc_lock_path or (REPO_ROOT / "dvc.lock")
    if not lock_path.exists():
        return "unknown"
    try:
        lock_data = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
        outs = lock_data.get("stages", {}).get("prepare", {}).get("outs", [])
        for out in outs:
            if isinstance(out, dict) and str(out.get("path", "")).endswith("data/processed"):
                return str(out.get("md5", "unknown"))
    except (OSError, yaml.YAMLError):
        return "unknown"
    return "unknown"


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
        return num if num == num else default  # guard against NaN
    except (TypeError, ValueError):
        return default


def extract_yolo_metrics(
    results: Any,
    classes: dict[str, ClassSpec],
) -> dict[str, float]:
    """Extract overall and per-class detection metrics from Ultralytics results."""
    metrics: dict[str, float] = {
        "precision": 0.0,
        "recall": 0.0,
        "map50": 0.0,
        "map50_95": 0.0,
        "fitness": 0.0,
    }
    if results is None:
        for code in sorted(classes.keys()):
            metrics[f"class_{code}_precision"] = 0.0
            metrics[f"class_{code}_recall"] = 0.0
            metrics[f"class_{code}_map50"] = 0.0
            metrics[f"class_{code}_map50_95"] = 0.0
        return metrics

    results_dict = getattr(results, "results_dict", None) or {}
    box = getattr(results, "box", None)

    metrics["precision"] = _safe_float(
        getattr(box, "mp", results_dict.get("metrics/precision(B)", 0.0))
    )
    metrics["recall"] = _safe_float(getattr(box, "mr", results_dict.get("metrics/recall(B)", 0.0)))
    metrics["map50"] = _safe_float(getattr(box, "map50", results_dict.get("metrics/mAP50(B)", 0.0)))
    metrics["map50_95"] = _safe_float(
        getattr(box, "map", results_dict.get("metrics/mAP50-95(B)", 0.0))
    )
    metrics["fitness"] = _safe_float(results_dict.get("fitness", getattr(results, "fitness", 0.0)))

    id_to_code = {spec.id: code for code, spec in classes.items()}
    for code in sorted(classes.keys()):
        metrics[f"class_{code}_precision"] = 0.0
        metrics[f"class_{code}_recall"] = 0.0
        metrics[f"class_{code}_map50"] = 0.0
        metrics[f"class_{code}_map50_95"] = 0.0

    if box is not None and hasattr(box, "ap_class_index") and hasattr(box, "class_result"):
        ap_indices = list(getattr(box, "ap_class_index", []))
        for pos, cls_idx in enumerate(ap_indices):
            code = id_to_code.get(int(cls_idx))
            if code is None:
                continue
            p, r, ap50, ap = box.class_result(pos)
            metrics[f"class_{code}_precision"] = _safe_float(p)
            metrics[f"class_{code}_recall"] = _safe_float(r)
            metrics[f"class_{code}_map50"] = _safe_float(ap50)
            metrics[f"class_{code}_map50_95"] = _safe_float(ap)

    return metrics


def _log_training_artifacts(save_dir: Path, best_copy_path: Path) -> None:
    """Log weights, PR curves, confusion matrix, and training plots to MLflow."""
    if best_copy_path.exists():
        mlflow.log_artifact(str(best_copy_path), artifact_path="weights")

    if not save_dir.exists():
        return

    for artifact in sorted(save_dir.iterdir()):
        if artifact.is_file() and artifact.suffix.lower() in {".png", ".jpg", ".csv", ".yaml"}:
            mlflow.log_artifact(str(artifact), artifact_path="plots")


def run_training(
    params: ParamsConfig,
    smoke: bool = False,
    variant: str | None = None,
    device: str | None = None,
    epochs: int | None = None,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    """Train YOLOv8 on RDD2022 YOLO dataset and log run metadata, metrics, and weights."""
    from ultralytics import YOLO
    from ultralytics import settings as yolo_settings

    yolo_settings.update({"mlflow": False})
    set_seed(params.project.seed)

    settings = get_settings()
    resolved_variant = resolve_model_variant(variant, params)
    processed_dir = REPO_ROOT / params.paths.processed_dir
    data_yaml = (
        processed_dir / "smoke" / "data.yaml" if smoke else processed_dir / "data.yaml"
    ).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found at {data_yaml}. Run Phase 1 pipeline (`dvc repro`) first."
        )

    run_epochs = (
        epochs
        if epochs is not None
        else (params.train.smoke_epochs if smoke else params.train.epochs)
    )
    run_imgsz = params.train.smoke_imgsz if smoke else params.train.imgsz
    run_batch = params.train.smoke_batch if smoke else params.train.batch
    run_workers = params.train.smoke_workers if smoke else params.train.workers
    run_device = device if device is not None else ("cpu" if smoke else params.train.device)
    run_name = f"{Path(resolved_variant).stem}_{'smoke' if smoke else 'full'}"

    mlflow.set_tracking_uri(tracking_uri or settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    git_commit = get_git_commit()
    dvc_data_md5 = get_dvc_data_hash()
    runs_project = (REPO_ROOT / params.train.runs_dir).resolve()
    models_out_dir = (REPO_ROOT / params.paths.models_dir / ("smoke" if smoke else "")).resolve()
    models_out_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow.set_tags(
            {
                "mode": "smoke" if smoke else "full",
                "model_variant": resolved_variant,
                "git_commit": git_commit,
                "dvc_data_md5": dvc_data_md5,
            }
        )
        mlflow.log_params(
            {
                "seed": params.project.seed,
                "model_variant": resolved_variant,
                "data_yaml": str(data_yaml.relative_to(REPO_ROOT).as_posix()),
                "epochs": run_epochs,
                "imgsz": run_imgsz,
                "batch": run_batch,
                "device": run_device,
                "patience": params.train.patience,
                "lr0": params.train.lr0,
                "optimizer": params.train.optimizer,
                "workers": run_workers,
                "smoke": smoke,
            }
        )

        model = YOLO(resolved_variant)
        results = model.train(
            data=str(data_yaml),
            epochs=run_epochs,
            imgsz=run_imgsz,
            batch=run_batch,
            device=run_device,
            patience=params.train.patience,
            lr0=params.train.lr0,
            optimizer=params.train.optimizer,
            workers=run_workers,
            seed=params.project.seed,
            deterministic=True,
            project=str(runs_project),
            name=run_name,
            exist_ok=True,
            plots=True,
            verbose=True,
        )

        save_dir = Path(getattr(model.trainer, "save_dir", runs_project / run_name))
        best_pt = save_dir / "weights" / "best.pt"
        if not best_pt.exists():
            best_pt = save_dir / "weights" / "last.pt"

        best_copy_path = models_out_dir / "best.pt"
        if best_pt.exists():
            shutil.copy2(best_pt, best_copy_path)

        metrics = extract_yolo_metrics(results, params.classes)
        mlflow.log_metrics(metrics)
        _log_training_artifacts(save_dir=save_dir, best_copy_path=best_copy_path)

        summary = {
            "mlflow_run_id": active_run.info.run_id,
            "run_name": run_name,
            "mode": "smoke" if smoke else "full",
            "model_variant": resolved_variant,
            "git_commit": git_commit,
            "dvc_data_md5": dvc_data_md5,
            "best_weights": str(best_copy_path),
            "save_dir": str(save_dir),
            "metrics": metrics,
        }
        summary_path = models_out_dir / "train_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        mlflow.log_artifact(str(summary_path), artifact_path="metadata")

    return summary


def main() -> None:
    """CLI entrypoint for YOLOv8 training."""
    parser = argparse.ArgumentParser(description="Train YOLOv8 on RoadScan dataset")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run 1-epoch CPU smoke test on the 50-image subset",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="YOLOv8 variant: yolov8n.pt, yolov8s.pt, yolov8m.pt (or n/s/m)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override training device (e.g. 'cpu', '0')",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    args = parser.parse_args()

    params = load_params()
    summary = run_training(
        params=params,
        smoke=args.smoke,
        variant=args.variant,
        device=args.device,
        epochs=args.epochs,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
