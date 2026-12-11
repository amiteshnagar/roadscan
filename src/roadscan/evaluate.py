"""Evaluate a trained YOLOv8 checkpoint on the held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow

from roadscan.config import REPO_ROOT, ParamsConfig, get_settings, load_params
from roadscan.train import extract_yolo_metrics, get_dvc_data_hash, get_git_commit
from roadscan.utils.seed import set_seed


def build_eval_report(
    flat_metrics: dict[str, float],
    params: ParamsConfig,
    weights_path: Path,
    split: str,
) -> dict[str, Any]:
    """Structure flat YOLO metrics into an evaluation summary report."""
    per_class: dict[str, dict[str, float]] = {}
    for code, spec in sorted(params.classes.items(), key=lambda item: item[1].id):
        per_class[code] = {
            "name": spec.name,
            "precision": flat_metrics.get(f"class_{code}_precision", 0.0),
            "recall": flat_metrics.get(f"class_{code}_recall", 0.0),
            "map50": flat_metrics.get(f"class_{code}_map50", 0.0),
            "map50_95": flat_metrics.get(f"class_{code}_map50_95", 0.0),
        }

    return {
        "weights": str(weights_path),
        "split": split,
        "git_commit": get_git_commit(),
        "dvc_data_md5": get_dvc_data_hash(),
        "overall": {
            "precision": flat_metrics.get("precision", 0.0),
            "recall": flat_metrics.get("recall", 0.0),
            "map50": flat_metrics.get("map50", 0.0),
            "map50_95": flat_metrics.get("map50_95", 0.0),
            "fitness": flat_metrics.get("fitness", 0.0),
        },
        "per_class": per_class,
        "flat_metrics": flat_metrics,
    }


def evaluate_model(
    params: ParamsConfig,
    weights_path: Path,
    smoke: bool = False,
    device: str = "cpu",
    tracking_uri: str | None = None,
    log_to_mlflow: bool = True,
) -> dict[str, Any]:
    """Run Ultralytics validation on the held-out test split and save metrics JSON."""
    from ultralytics import YOLO
    from ultralytics import settings as yolo_settings

    yolo_settings.update({"mlflow": False})
    set_seed(params.project.seed)

    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found at {weights_path}")

    processed_dir = REPO_ROOT / params.paths.processed_dir
    data_yaml = (
        processed_dir / "smoke" / "data.yaml" if smoke else processed_dir / "data.yaml"
    ).resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found at {data_yaml}")

    imgsz = params.train.smoke_imgsz if smoke else params.train.imgsz
    eval_name = "eval_smoke" if smoke else "eval_test"
    runs_project = (REPO_ROOT / "runs" / "eval").resolve()

    model = YOLO(str(weights_path))
    results = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        conf=params.eval.conf_threshold,
        iou=params.eval.iou_threshold,
        device=device,
        workers=0 if smoke else params.train.workers,
        project=str(runs_project),
        name=eval_name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    flat_metrics = extract_yolo_metrics(results, params.classes)
    report = build_eval_report(
        flat_metrics=flat_metrics,
        params=params,
        weights_path=weights_path,
        split="smoke_test" if smoke else "test",
    )

    reports_dir = (REPO_ROOT / params.paths.reports_dir).resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_filename = "smoke_eval_metrics.json" if smoke else "eval_metrics.json"
    report_path = reports_dir / report_filename
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)

    if log_to_mlflow:
        settings = get_settings()
        mlflow.set_tracking_uri(tracking_uri or settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)
        with mlflow.start_run(run_name=eval_name) as run:
            mlflow.set_tags(
                {
                    "stage": "evaluation",
                    "mode": "smoke" if smoke else "full",
                    "git_commit": report["git_commit"],
                    "dvc_data_md5": report["dvc_data_md5"],
                }
            )
            test_metrics = {f"test_{k}": v for k, v in flat_metrics.items()}
            mlflow.log_metrics(test_metrics)
            mlflow.log_artifact(str(report_path), artifact_path="evaluation")
            report["mlflow_run_id"] = run.info.run_id

    return report


def main() -> None:
    """CLI entrypoint for held-out test set evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 on held-out test split")
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to PyTorch .pt checkpoint (defaults to models/best.pt or models/smoke/best.pt)",
    )
    parser.add_argument("--smoke", action="store_true", help="Evaluate on smoke test split")
    parser.add_argument("--device", type=str, default="cpu", help="Device ('cpu', '0')")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip logging to MLflow")
    args = parser.parse_args()

    params = load_params()
    default_weights = (
        REPO_ROOT / params.paths.models_dir / ("smoke/best.pt" if args.smoke else "best.pt")
    )
    weights = args.weights or default_weights

    report = evaluate_model(
        params=params,
        weights_path=weights,
        smoke=args.smoke,
        device=args.device,
        log_to_mlflow=not args.no_mlflow,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
