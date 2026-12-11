"""Export low-confidence or zero-detection images into a relabeling queue."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from roadscan.api.predictor import OnnxRoadDamagePredictor
from roadscan.config import REPO_ROOT, ParamsConfig, get_settings, load_params


def _detections_to_yolo_lines(
    detections: list[dict[str, Any]],
    img_width: int,
    img_height: int,
    code_to_id: dict[str, int],
) -> str:
    """Convert pixel xyxy detections into normalized YOLO pre-label lines."""
    lines: list[str] = []
    for det in detections:
        cls_id = code_to_id.get(str(det["code"]))
        if cls_id is None or img_width <= 0 or img_height <= 0:
            continue
        x1, y1, x2, y2 = det["bbox"]
        xc = ((x1 + x2) / 2.0) / img_width
        yc = ((y1 + y2) / 2.0) / img_height
        bw = max(0.0, (x2 - x1) / img_width)
        bh = max(0.0, (y2 - y1) / img_height)
        lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return ("\n".join(lines) + "\n") if lines else ""


def export_low_confidence_from_dir(
    images_dir: Path,
    model_path: Path,
    export_dir: Path,
    params: ParamsConfig,
    threshold: float | None = None,
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
    limit: int | None = None,
) -> Path:
    """Score images with ONNX Runtime and export low-confidence samples for relabeling."""
    resolved_threshold = (
        threshold if threshold is not None else params.monitoring.low_conf_threshold
    )
    settings = get_settings()
    predictor = OnnxRoadDamagePredictor(
        model_path=model_path,
        classes=params.classes,
        conf_threshold=conf_threshold
        if conf_threshold is not None
        else settings.confidence_threshold,
        iou_threshold=iou_threshold if iou_threshold is not None else settings.iou_threshold,
        default_imgsz=params.serve.default_imgsz,
        model_version=settings.model_version,
    )

    allowed = {ext.lower() for ext in params.data.image_extensions}
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed
    )
    if limit is not None:
        image_paths = image_paths[:limit]

    images_out = export_dir / "images"
    labels_out = export_dir / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    code_to_id = {code: spec.id for code, spec in params.classes.items()}
    flagged: list[dict[str, Any]] = []

    for img_path in image_paths:
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            img_w, img_h = rgb.size
            detections, _ = predictor.predict(rgb)

        confs = [float(d["confidence"]) for d in detections]
        min_conf = min(confs) if confs else 0.0
        mean_conf = (sum(confs) / len(confs)) if confs else 0.0
        reason: str | None = None
        if not detections:
            reason = "zero_detections"
        elif min_conf < resolved_threshold:
            reason = f"min_confidence<{resolved_threshold:.2f}"

        if reason is None:
            continue

        shutil.copy2(img_path, images_out / img_path.name)
        label_file = labels_out / f"{img_path.stem}.txt"
        label_file.write_text(
            _detections_to_yolo_lines(detections, img_w, img_h, code_to_id),
            encoding="utf-8",
        )
        flagged.append(
            {
                "image": img_path.name,
                "reason": reason,
                "detections_count": len(detections),
                "min_confidence": round(min_conf, 4),
                "mean_confidence": round(mean_conf, 4),
                "prelabel_file": str(label_file.relative_to(export_dir).as_posix()),
            }
        )

    manifest_path = export_dir / "relabel_manifest.json"
    manifest = {
        "source": str(images_dir),
        "threshold": resolved_threshold,
        "scanned_images": len(image_paths),
        "flagged_count": len(flagged),
        "items": flagged,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def export_low_confidence_from_logs(
    log_path: Path,
    export_dir: Path,
    threshold: float,
) -> Path:
    """Filter prediction JSONL logs for low-confidence or zero-detection requests."""
    export_dir.mkdir(parents=True, exist_ok=True)
    flagged: list[dict[str, Any]] = []
    scanned = 0

    if log_path.exists():
        for raw_line in log_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            scanned += 1
            entry = json.loads(raw_line)
            det_count = int(entry.get("detections_count", 0))
            min_conf = float(entry.get("min_confidence", 0.0))
            mean_conf = float(entry.get("mean_confidence", 0.0))

            if det_count == 0 or min_conf < threshold or mean_conf < threshold:
                saved = entry.get("saved_image_path")
                copied_to: str | None = None
                if saved and Path(saved).exists():
                    images_out = export_dir / "images"
                    images_out.mkdir(parents=True, exist_ok=True)
                    dest = images_out / Path(saved).name
                    shutil.copy2(saved, dest)
                    copied_to = str(dest.relative_to(export_dir).as_posix())

                flagged.append(
                    {
                        "timestamp": entry.get("timestamp"),
                        "request_id": entry.get("request_id"),
                        "filename": entry.get("filename"),
                        "detections_count": det_count,
                        "min_confidence": min_conf,
                        "mean_confidence": mean_conf,
                        "copied_image": copied_to,
                    }
                )

    manifest_path = export_dir / "relabel_manifest.json"
    manifest = {
        "source": str(log_path),
        "threshold": threshold,
        "scanned_records": scanned,
        "flagged_count": len(flagged),
        "items": flagged,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main() -> None:
    """CLI entrypoint for exporting low-confidence images for relabeling."""
    parser = argparse.ArgumentParser(description="Export low-confidence images for relabeling")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Directory of images to score with ONNX model",
    )
    parser.add_argument("--model", type=Path, default=None, help="ONNX model path")
    parser.add_argument("--log-file", type=Path, default=None, help="Prediction JSONL log path")
    parser.add_argument("--output-dir", type=Path, default=None, help="Relabel queue directory")
    parser.add_argument("--threshold", type=float, default=None, help="Confidence cutoff")
    parser.add_argument("--limit", type=int, default=None, help="Max images to scan")
    parser.add_argument("--smoke", action="store_true", help="Use smoke ONNX and smoke test dir")
    args = parser.parse_args()

    params = load_params()
    settings = get_settings()
    threshold = (
        args.threshold if args.threshold is not None else params.monitoring.low_conf_threshold
    )
    export_dir = args.output_dir or (REPO_ROOT / params.monitoring.low_conf_export_dir)

    if args.smoke or args.images_dir is not None:
        images_dir = args.images_dir or (
            REPO_ROOT / params.paths.processed_dir / "smoke" / "images" / "test"
        )
        model_path = args.model or (
            REPO_ROOT / params.paths.models_dir / ("smoke/best.onnx" if args.smoke else "best.onnx")
        )
        manifest = export_low_confidence_from_dir(
            images_dir=images_dir,
            model_path=model_path,
            export_dir=export_dir,
            params=params,
            threshold=threshold,
            limit=args.limit,
        )
    else:
        log_file = args.log_file or (REPO_ROOT / settings.prediction_log_path)
        manifest = export_low_confidence_from_logs(
            log_path=log_file,
            export_dir=export_dir,
            threshold=threshold,
        )

    print(f"Relabel manifest written to {manifest}")


if __name__ == "__main__":
    main()
