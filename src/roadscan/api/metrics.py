"""Prometheus metrics definitions for the RoadScan inference service."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNT = Counter(
    "roadscan_requests_total",
    "Total HTTP requests handled by RoadScan API",
    labelnames=["endpoint", "method", "status"],
)

INFERENCE_LATENCY_SECONDS = Histogram(
    "roadscan_inference_latency_seconds",
    "ONNX inference latency in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

DETECTIONS_PER_IMAGE = Histogram(
    "roadscan_detections_per_image",
    "Number of road damage detections per image",
    buckets=(0, 1, 2, 3, 5, 10, 20, 50),
)

DETECTION_MEAN_CONFIDENCE = Histogram(
    "roadscan_detection_mean_confidence",
    "Mean detection confidence score per non-empty prediction",
    buckets=(0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

LAST_MEAN_CONFIDENCE = Gauge(
    "roadscan_last_mean_confidence",
    "Most recent prediction mean detection confidence",
)


def record_prediction_metrics(
    latency_seconds: float,
    confidences: list[float],
) -> None:
    """Record latency, detection count, and mean confidence metrics for one prediction."""
    INFERENCE_LATENCY_SECONDS.observe(latency_seconds)
    DETECTIONS_PER_IMAGE.observe(len(confidences))
    if confidences:
        mean_conf = sum(confidences) / len(confidences)
        DETECTION_MEAN_CONFIDENCE.observe(mean_conf)
        LAST_MEAN_CONFIDENCE.set(mean_conf)
    else:
        LAST_MEAN_CONFIDENCE.set(0.0)
