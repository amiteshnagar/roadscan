"""Lightweight prediction metadata logger (raw images are NOT saved by default)."""

from __future__ import annotations

import json
import threading
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def compute_image_stats(image: Image.Image) -> dict[str, float | int]:
    """Compute size, aspect ratio, brightness, and contrast from a PIL image."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    return {
        "width": int(width),
        "height": int(height),
        "aspect_ratio": round(width / height, 4) if height > 0 else 0.0,
        "brightness": round(float(np.mean(gray)), 4),
        "contrast": round(float(np.std(gray)), 4),
    }


class PredictionMetadataLogger:
    """Thread-safe JSONL logger recording image statistics and prediction summaries."""

    def __init__(
        self,
        log_path: Path,
        save_raw_images: bool = False,
        raw_capture_dir: Path | None = None,
    ) -> None:
        self.log_path = log_path
        self.save_raw_images = save_raw_images
        self.raw_capture_dir = raw_capture_dir
        self._lock = threading.Lock()

    def log_prediction(
        self,
        request_id: str,
        filename: str | None,
        image: Image.Image,
        detections: list[dict[str, Any]],
        latency_ms: float,
        model_version: str,
        raw_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        """Append one prediction metadata record to JSONL (optionally saving raw image)."""
        stats = compute_image_stats(image)
        confidences = [float(d["confidence"]) for d in detections]
        code_counts = Counter(str(d["code"]) for d in detections)

        saved_image_path: str | None = None
        if self.save_raw_images and raw_bytes is not None and self.raw_capture_dir is not None:
            self.raw_capture_dir.mkdir(parents=True, exist_ok=True)
            ext = Path(filename or "capture.jpg").suffix.lower() or ".jpg"
            capture_file = self.raw_capture_dir / f"{request_id}{ext}"
            capture_file.write_bytes(raw_bytes)
            saved_image_path = str(capture_file)

        record: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "request_id": request_id,
            "filename": filename or "",
            "model_version": model_version,
            "latency_ms": round(latency_ms, 2),
            "width": stats["width"],
            "height": stats["height"],
            "aspect_ratio": stats["aspect_ratio"],
            "brightness": stats["brightness"],
            "contrast": stats["contrast"],
            "detections_count": len(detections),
            "mean_confidence": round(sum(confidences) / len(confidences), 4)
            if confidences
            else 0.0,
            "min_confidence": round(min(confidences), 4) if confidences else 0.0,
            "max_confidence": round(max(confidences), 4) if confidences else 0.0,
            "class_counts": dict(sorted(code_counts.items())),
            "saved_image_path": saved_image_path,
        }

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record) + "\n"
        with self._lock, self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line)

        return record
