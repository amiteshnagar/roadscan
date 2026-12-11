"""Export YOLOv8 checkpoint to ONNX and verify parity against PyTorch."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import yaml

from roadscan.config import REPO_ROOT, ParamsConfig, load_params
from roadscan.onnx_utils import decode_yolov8_output, preprocess_image_path


def collect_sample_images(
    data_yaml_path: Path,
    sample_count: int,
    image_extensions: list[str],
) -> list[Path]:
    """Collect up to ``sample_count`` images starting from the test split."""
    data_cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    base_dir = Path(data_cfg.get("path", data_yaml_path.parent))
    if not base_dir.is_absolute():
        base_dir = (data_yaml_path.parent / base_dir).resolve()

    allowed = {ext.lower() for ext in image_extensions}
    collected: list[Path] = []
    seen: set[Path] = set()

    for split_key in ("test", "val", "train"):
        rel = data_cfg.get(split_key)
        if not rel:
            continue
        split_dir = (base_dir / rel).resolve()
        if not split_dir.exists():
            continue
        for img_path in sorted(split_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in allowed and img_path not in seen:
                collected.append(img_path)
                seen.add(img_path)
                if len(collected) >= sample_count:
                    return collected

    return collected


def export_pt_to_onnx(
    weights_path: Path,
    output_path: Path,
    imgsz: int,
    opset: int = 17,
) -> Path:
    """Export a PyTorch YOLOv8 checkpoint to ONNX format."""
    from ultralytics import YOLO

    if not weights_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")

    model = YOLO(str(weights_path))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=True,
            dynamic=False,
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if exported.resolve() != output_path.resolve():
        shutil.copy2(exported, output_path)
    return output_path


def verify_onnx_parity(
    weights_path: Path,
    onnx_path: Path,
    image_paths: list[Path],
    imgsz: int,
    conf_threshold: float,
    iou_threshold: float,
    atol: float = 1e-3,
    rtol: float = 1e-2,
) -> dict[str, Any]:
    """Verify ONNX Runtime outputs match PyTorch across ``image_paths``."""
    from ultralytics import YOLO

    if not image_paths:
        raise ValueError("image_paths must contain at least one image for parity verification")

    yolo_model = YOLO(str(weights_path))
    pt_model = yolo_model.model.eval().cpu()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    max_abs_diff = 0.0
    max_rel_diff = 0.0
    all_raw_close = True
    all_decoded_match = True
    per_image: list[dict[str, Any]] = []

    with torch.no_grad():
        for img_path in image_paths:
            inp, meta = preprocess_image_path(img_path, imgsz=imgsz)
            pt_out_raw = pt_model(torch.from_numpy(inp))
            pt_tensor = pt_out_raw[0] if isinstance(pt_out_raw, tuple | list) else pt_out_raw
            pt_np = pt_tensor.detach().cpu().numpy()

            ort_np = session.run(None, {input_name: inp})[0]

            abs_diff = float(np.max(np.abs(pt_np - ort_np)))
            denom = np.maximum(np.abs(pt_np), 1e-8)
            rel_diff = float(np.max(np.abs(pt_np - ort_np) / denom))
            raw_close = bool(np.allclose(pt_np, ort_np, atol=atol, rtol=rtol))

            pt_dets = decode_yolov8_output(pt_np, meta, conf_threshold, iou_threshold)
            ort_dets = decode_yolov8_output(ort_np, meta, conf_threshold, iou_threshold)

            decoded_match = len(pt_dets) == len(ort_dets) and all(
                a.class_id == b.class_id
                and abs(a.confidence - b.confidence) <= 1e-3
                and max(abs(a.x1 - b.x1), abs(a.y1 - b.y1), abs(a.x2 - b.x2), abs(a.y2 - b.y2))
                <= 1.0
                for a, b in zip(pt_dets, ort_dets, strict=True)
            )

            max_abs_diff = max(max_abs_diff, abs_diff)
            max_rel_diff = max(max_rel_diff, rel_diff)
            all_raw_close = all_raw_close and raw_close
            all_decoded_match = all_decoded_match and decoded_match

            per_image.append(
                {
                    "image": img_path.name,
                    "max_abs_diff": abs_diff,
                    "raw_close": raw_close,
                    "pt_detections": len(pt_dets),
                    "ort_detections": len(ort_dets),
                    "decoded_match": decoded_match,
                }
            )

    return {
        "weights": str(weights_path),
        "onnx_model": str(onnx_path),
        "imgsz": imgsz,
        "samples_checked": len(image_paths),
        "atol": atol,
        "rtol": rtol,
        "max_abs_diff": max_abs_diff,
        "max_rel_diff": max_rel_diff,
        "all_raw_close": all_raw_close,
        "all_decoded_match": all_decoded_match,
        "passed": all_raw_close and all_decoded_match,
        "per_image": per_image,
    }


def export_and_verify(
    params: ParamsConfig,
    weights_path: Path,
    output_path: Path,
    data_yaml_path: Path,
    imgsz: int,
    sample_count: int | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Export weights to ONNX, run parity check on sample images, and write report."""
    onnx_path = export_pt_to_onnx(
        weights_path=weights_path,
        output_path=output_path,
        imgsz=imgsz,
        opset=params.eval.onnx_opset,
    )
    count = sample_count or params.eval.parity_sample_count
    images = collect_sample_images(
        data_yaml_path=data_yaml_path,
        sample_count=count,
        image_extensions=params.data.image_extensions,
    )
    report = verify_onnx_parity(
        weights_path=weights_path,
        onnx_path=onnx_path,
        image_paths=images,
        imgsz=imgsz,
        conf_threshold=params.eval.conf_threshold,
        iou_threshold=params.eval.iou_threshold,
        atol=params.eval.parity_atol,
        rtol=params.eval.parity_rtol,
    )

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """CLI entrypoint for ONNX export and PyTorch parity verification."""
    parser = argparse.ArgumentParser(description="Export YOLOv8 weights to ONNX and verify parity")
    parser.add_argument("--weights", type=Path, default=None, help="Path to .pt checkpoint")
    parser.add_argument("--output", type=Path, default=None, help="Output .onnx path")
    parser.add_argument(
        "--data-yaml", type=Path, default=None, help="Dataset YAML for sample images"
    )
    parser.add_argument("--samples", type=int, default=None, help="Number of parity check images")
    parser.add_argument("--smoke", action="store_true", help="Use smoke model/imgsz/data defaults")
    args = parser.parse_args()

    params = load_params()
    models_dir = REPO_ROOT / params.paths.models_dir
    processed_dir = REPO_ROOT / params.paths.processed_dir
    reports_dir = REPO_ROOT / params.paths.reports_dir

    weights = args.weights or (models_dir / ("smoke/best.pt" if args.smoke else "best.pt"))
    output = args.output or (models_dir / ("smoke/best.onnx" if args.smoke else "best.onnx"))
    data_yaml = args.data_yaml or (
        processed_dir / ("smoke/data.yaml" if args.smoke else "data.yaml")
    )
    imgsz = params.train.smoke_imgsz if args.smoke else params.train.imgsz
    report_file = reports_dir / ("smoke_onnx_parity.json" if args.smoke else "onnx_parity.json")

    report = export_and_verify(
        params=params,
        weights_path=weights,
        output_path=output,
        data_yaml_path=data_yaml,
        imgsz=imgsz,
        sample_count=args.samples,
        report_path=report_file,
    )
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
