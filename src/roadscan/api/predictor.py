"""ONNX Runtime inference wrapper for YOLOv8 road damage detection."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import onnxruntime as ort
from PIL import Image

from roadscan.config import ClassSpec
from roadscan.onnx_utils import decode_yolov8_output, letterbox_image


class OnnxRoadDamagePredictor:
    """Thread-safe ONNX Runtime predictor for YOLOv8 road damage models."""

    def __init__(
        self,
        model_path: Path,
        classes: dict[str, ClassSpec],
        conf_threshold: float,
        iou_threshold: float,
        default_imgsz: int = 640,
        model_version: str = "dev",
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {model_path}")

        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.model_version = model_version
        self.id_to_spec = {spec.id: (code, spec.name) for code, spec in classes.items()}

        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        input_meta = self.session.get_inputs()[0]
        self.input_name = input_meta.name
        shape = input_meta.shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self.imgsz = int(shape[2])
        else:
            self.imgsz = default_imgsz

    def predict(self, image: Image.Image) -> tuple[list[dict[str, Any]], float]:
        """Run inference on a PIL image and return detections and latency in ms."""
        start = time.perf_counter()
        tensor, meta = letterbox_image(image, imgsz=self.imgsz)
        raw_output = self.session.run(None, {self.input_name: tensor})[0]
        decoded = decode_yolov8_output(
            raw_output=raw_output,
            meta=meta,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        detections: list[dict[str, Any]] = []
        for det in decoded:
            code, name = self.id_to_spec.get(det.class_id, (f"D{det.class_id}", "unknown"))
            detections.append(
                {
                    "class": name,
                    "code": code,
                    "confidence": round(det.confidence, 4),
                    "bbox": [
                        round(det.x1, 2),
                        round(det.y1, 2),
                        round(det.x2, 2),
                        round(det.y2, 2),
                    ],
                }
            )
        return detections, latency_ms
