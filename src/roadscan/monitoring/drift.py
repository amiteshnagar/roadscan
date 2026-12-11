"""Evidently data & confidence drift reporting against the training baseline."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from PIL import Image

from roadscan.api.predictor import OnnxRoadDamagePredictor
from roadscan.config import REPO_ROOT, ParamsConfig, get_settings, load_params
from roadscan.monitoring.logger import compute_image_stats

DRIFT_COLUMNS = (
    "width",
    "height",
    "aspect_ratio",
    "brightness",
    "contrast",
    "detections_count",
    "mean_confidence",
)


def _count_yolo_boxes(label_path: Path) -> int:
    if not label_path.exists():
        return 0
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip())


def build_training_baseline(
    params: ParamsConfig,
    images_dir: Path,
    labels_dir: Path | None = None,
    onnx_model_path: Path | None = None,
    sample_limit: int | None = None,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    """Compute reference feature and confidence statistics from training images."""
    allowed = {ext.lower() for ext in params.data.image_extensions}
    all_images = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed
    )
    if not all_images:
        raise FileNotFoundError(f"No images found in {images_dir}")

    limit = sample_limit or params.monitoring.baseline_sample_limit
    rng = random.Random(params.project.seed)
    sampled = sorted(rng.sample(all_images, limit)) if len(all_images) > limit else all_images

    predictor: OnnxRoadDamagePredictor | None = None
    if onnx_model_path is not None and onnx_model_path.exists():
        settings = get_settings()
        predictor = OnnxRoadDamagePredictor(
            model_path=onnx_model_path,
            classes=params.classes,
            conf_threshold=settings.confidence_threshold,
            iou_threshold=settings.iou_threshold,
            default_imgsz=params.serve.default_imgsz,
            model_version=settings.model_version,
        )

    rows: list[dict[str, float | int | str]] = []
    for img_path in sampled:
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            stats = compute_image_stats(rgb)
            if predictor is not None:
                dets, _ = predictor.predict(rgb)
                confs = [float(d["confidence"]) for d in dets]
                det_count = len(dets)
                mean_conf = (sum(confs) / len(confs)) if confs else 0.0
            else:
                lbl_path = (labels_dir / f"{img_path.stem}.txt") if labels_dir else None
                det_count = _count_yolo_boxes(lbl_path) if lbl_path else 0
                mean_conf = 1.0 if det_count > 0 else 0.0

        rows.append(
            {
                "filename": img_path.name,
                "width": stats["width"],
                "height": stats["height"],
                "aspect_ratio": stats["aspect_ratio"],
                "brightness": stats["brightness"],
                "contrast": stats["contrast"],
                "detections_count": det_count,
                "mean_confidence": round(mean_conf, 4),
            }
        )

    df = pd.DataFrame(rows)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df


def load_recent_predictions_df(log_path: Path) -> pd.DataFrame:
    """Load recent prediction metadata JSONL entries into a DataFrame."""
    if not log_path.exists():
        raise FileNotFoundError(f"Prediction metadata log not found: {log_path}")

    rows: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Prediction metadata log is empty: {log_path}")

    df = pd.DataFrame(rows)
    cols = [col for col in DRIFT_COLUMNS if col in df.columns]
    return df[cols]


def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    html_path: Path,
    summary_path: Path,
) -> dict[str, Any]:
    """Run Evidently DataDriftPreset and save HTML + JSON summary reports."""
    shared_cols = [
        col for col in DRIFT_COLUMNS if col in reference_df.columns and col in current_df.columns
    ]
    if not shared_cols:
        raise ValueError("No overlapping drift feature columns between reference and current data")

    ref_sub = reference_df[shared_cols].copy()
    cur_sub = current_df[shared_cols].copy()

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_sub, current_data=cur_sub)

    html_path.parent.mkdir(parents=True, exist_ok=True)
    report.save_html(str(html_path))

    raw_dict = report.as_dict()
    dataset_result = raw_dict["metrics"][0]["result"]
    table_result = raw_dict["metrics"][1]["result"] if len(raw_dict["metrics"]) > 1 else {}
    by_col_raw = table_result.get("drift_by_columns", {})

    per_column: dict[str, dict[str, Any]] = {}
    for col, info in by_col_raw.items():
        per_column[col] = {
            "drift_detected": bool(info.get("drift_detected", False)),
            "drift_score": float(info.get("drift_score", 0.0)),
            "stattest_name": str(info.get("stattest_name", "")),
        }

    summary = {
        "reference_rows": len(ref_sub),
        "current_rows": len(cur_sub),
        "columns_evaluated": shared_cols,
        "dataset_drift": bool(dataset_result.get("dataset_drift", False)),
        "number_of_columns": int(dataset_result.get("number_of_columns", len(shared_cols))),
        "number_of_drifted_columns": int(dataset_result.get("number_of_drifted_columns", 0)),
        "share_of_drifted_columns": float(dataset_result.get("share_of_drifted_columns", 0.0)),
        "per_column": per_column,
        "html_report": str(html_path),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    """CLI entrypoint for building baseline and generating Evidently drift reports."""
    parser = argparse.ArgumentParser(
        description="Generate Evidently data & confidence drift report"
    )
    parser.add_argument("--build-baseline", action="store_true", help="Rebuild baseline CSV first")
    parser.add_argument("--smoke", action="store_true", help="Use smoke dataset and smoke ONNX")
    parser.add_argument("--onnx-model", type=Path, default=None, help="Optional ONNX model path")
    parser.add_argument("--log-file", type=Path, default=None, help="Prediction JSONL log file")
    parser.add_argument(
        "--current-images-dir",
        type=Path,
        default=None,
        help="Optional directory of recent images to compare instead of prediction JSONL",
    )
    args = parser.parse_args()

    params = load_params()
    settings = get_settings()

    processed_dir = REPO_ROOT / params.paths.processed_dir
    sub_root = processed_dir / ("smoke" if args.smoke else "")
    train_images_dir = sub_root / "images" / "train"
    train_labels_dir = sub_root / "labels" / "train"
    baseline_csv = REPO_ROOT / params.monitoring.reference_baseline_path

    default_onnx = (
        REPO_ROOT / params.paths.models_dir / ("smoke/best.onnx" if args.smoke else "best.onnx")
    )
    onnx_path = args.onnx_model or (default_onnx if default_onnx.exists() else None)

    if args.build_baseline or not baseline_csv.exists():
        reference_df = build_training_baseline(
            params=params,
            images_dir=train_images_dir,
            labels_dir=train_labels_dir,
            onnx_model_path=onnx_path,
            output_csv=baseline_csv,
        )
    else:
        reference_df = pd.read_csv(baseline_csv)

    if args.current_images_dir is not None:
        current_df = build_training_baseline(
            params=params,
            images_dir=args.current_images_dir,
            onnx_model_path=onnx_path,
        )
    elif args.smoke and not (REPO_ROOT / settings.prediction_log_path).exists():
        current_df = build_training_baseline(
            params=params,
            images_dir=sub_root / "images" / "test",
            labels_dir=sub_root / "labels" / "test",
            onnx_model_path=onnx_path,
        )
    else:
        log_path = args.log_file or (REPO_ROOT / settings.prediction_log_path)
        current_df = load_recent_predictions_df(log_path)

    summary = generate_drift_report(
        reference_df=reference_df,
        current_df=current_df,
        html_path=REPO_ROOT / params.monitoring.drift_html_path,
        summary_path=REPO_ROOT / params.monitoring.drift_summary_path,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
