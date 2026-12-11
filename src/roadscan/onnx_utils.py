"""Shared letterbox preprocessing and YOLOv8 ONNX output decoding utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class LetterboxMetadata:
    """Geometry needed to map letterboxed YOLO boxes back to original image pixels."""

    orig_width: int
    orig_height: int
    ratio: float
    pad_x: float
    pad_y: float


@dataclass(frozen=True)
class DecodedBox:
    """Single decoded detection in original image pixel coordinates."""

    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def letterbox_image(
    image: Image.Image,
    imgsz: int,
    pad_value: int = 114,
) -> tuple[np.ndarray, LetterboxMetadata]:
    """Resize and pad an image to (imgsz, imgsz) preserving aspect ratio.

    Returns an NCHW float32 array scaled to [0, 1] and metadata for unscaling boxes.
    """
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    ratio = min(imgsz / orig_w, imgsz / orig_h)
    new_w = int(round(orig_w * ratio))
    new_h = int(round(orig_h * ratio))

    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    pad_w = (imgsz - new_w) / 2.0
    pad_h = (imgsz - new_h) / 2.0

    canvas = Image.new("RGB", (imgsz, imgsz), color=(pad_value, pad_value, pad_value))
    left = int(round(pad_w - 0.1))
    top = int(round(pad_h - 0.1))
    canvas.paste(resized, (left, top))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    nchw = np.transpose(arr, (2, 0, 1))[None, ...]  # (1, 3, imgsz, imgsz)
    meta = LetterboxMetadata(
        orig_width=orig_w,
        orig_height=orig_h,
        ratio=ratio,
        pad_x=float(left),
        pad_y=float(top),
    )
    return np.ascontiguousarray(nchw), meta


def preprocess_image_path(
    image_path: Path,
    imgsz: int,
) -> tuple[np.ndarray, LetterboxMetadata]:
    """Load an image from disk and preprocess it for YOLOv8 inference."""
    with Image.open(image_path) as img:
        return letterbox_image(img, imgsz=imgsz)


def _compute_iou_matrix(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between one [x1, y1, x2, y2] box and an array of boxes."""
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area_box = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
    area_boxes = np.maximum(0.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    union = area_box + area_boxes - inter
    return np.where(union > 0.0, inter / union, 0.0)


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Run greedy Non-Maximum Suppression and return kept indices."""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        idx = int(order[0])
        keep.append(idx)
        if order.size == 1:
            break
        ious = _compute_iou_matrix(boxes[idx], boxes[order[1:]])
        remaining = np.where(ious <= iou_threshold)[0]
        order = order[remaining + 1]
    return keep


def decode_yolov8_output(
    raw_output: np.ndarray,
    meta: LetterboxMetadata,
    conf_threshold: float,
    iou_threshold: float,
) -> list[DecodedBox]:
    """Decode raw YOLOv8 head output (1, 4+nc, N) into original-image detections."""
    preds = np.squeeze(raw_output, axis=0)  # (4+nc, N)
    if preds.ndim != 2 or preds.shape[0] < 5:
        raise ValueError(f"Expected YOLOv8 output shape (1, 4+nc, N), got {raw_output.shape}")

    preds = preds.T  # (N, 4+nc)
    xywh = preds[:, :4]
    class_scores = preds[:, 4:]

    class_ids = np.argmax(class_scores, axis=1)
    confidences = class_scores[np.arange(len(class_scores)), class_ids]

    mask = confidences >= conf_threshold
    if not np.any(mask):
        return []

    xywh = xywh[mask]
    class_ids = class_ids[mask]
    confidences = confidences[mask]

    # Convert center xywh in letterbox coords -> xyxy in original image coords
    x1 = (xywh[:, 0] - xywh[:, 2] / 2.0 - meta.pad_x) / meta.ratio
    y1 = (xywh[:, 1] - xywh[:, 3] / 2.0 - meta.pad_y) / meta.ratio
    x2 = (xywh[:, 0] + xywh[:, 2] / 2.0 - meta.pad_x) / meta.ratio
    y2 = (xywh[:, 1] + xywh[:, 3] / 2.0 - meta.pad_y) / meta.ratio

    x1 = np.clip(x1, 0.0, float(meta.orig_width))
    y1 = np.clip(y1, 0.0, float(meta.orig_height))
    x2 = np.clip(x2, 0.0, float(meta.orig_width))
    y2 = np.clip(y2, 0.0, float(meta.orig_height))

    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    decoded: list[DecodedBox] = []
    for cls_id in np.unique(class_ids):
        cls_mask = class_ids == cls_id
        cls_boxes = boxes_xyxy[cls_mask]
        cls_scores = confidences[cls_mask]
        kept = nms_boxes(cls_boxes, cls_scores, iou_threshold=iou_threshold)
        for idx in kept:
            bx = cls_boxes[idx]
            decoded.append(
                DecodedBox(
                    class_id=int(cls_id),
                    confidence=float(cls_scores[idx]),
                    x1=float(bx[0]),
                    y1=float(bx[1]),
                    x2=float(bx[2]),
                    y2=float(bx[3]),
                )
            )

    decoded.sort(key=lambda det: det.confidence, reverse=True)
    return decoded
