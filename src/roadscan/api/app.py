"""FastAPI application for RoadScan road damage detection."""

from __future__ import annotations

import io
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from roadscan.api.logging import configure_logging
from roadscan.api.metrics import REQUEST_COUNT, record_prediction_metrics
from roadscan.api.predictor import OnnxRoadDamagePredictor
from roadscan.api.schemas import (
    HealthResponse,
    ImageMetadata,
    ModelInfoResponse,
    PredictResponse,
)
from roadscan.config import REPO_ROOT, ParamsConfig, Settings, get_settings, load_params
from roadscan.monitoring.logger import PredictionMetadataLogger


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (REPO_ROOT / path)


def create_app(
    predictor: Any | None = None,
    settings: Settings | None = None,
    params: ParamsConfig | None = None,
) -> FastAPI:
    """Create and configure the FastAPI inference application."""
    resolved_settings = settings or get_settings()
    resolved_params = params or load_params()
    logger = configure_logging(resolved_settings.roadscan_log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):  # type: ignore[no-untyped-def]
        application.state.settings = resolved_settings
        application.state.params = resolved_params
        application.state.logger = logger
        application.state.metadata_logger = PredictionMetadataLogger(
            log_path=_resolve_path(resolved_settings.prediction_log_path),
            save_raw_images=resolved_settings.save_raw_prediction_images,
            raw_capture_dir=_resolve_path(resolved_settings.raw_capture_dir),
        )

        if predictor is not None:
            application.state.predictor = predictor
        else:
            model_file = _resolve_path(resolved_settings.model_path)
            if model_file.exists():
                application.state.predictor = OnnxRoadDamagePredictor(
                    model_path=model_file,
                    classes=resolved_params.classes,
                    conf_threshold=resolved_settings.confidence_threshold,
                    iou_threshold=resolved_settings.iou_threshold,
                    default_imgsz=resolved_params.serve.default_imgsz,
                    model_version=resolved_settings.model_version,
                )
                logger.info(
                    "Loaded ONNX model",
                    extra={
                        "extra_fields": {
                            "model_path": str(model_file),
                            "imgsz": application.state.predictor.imgsz,
                            "model_version": resolved_settings.model_version,
                        }
                    },
                )
            else:
                application.state.predictor = None
                logger.warning(
                    "ONNX model not found at startup; /predict will return 503 until available",
                    extra={"extra_fields": {"model_path": str(model_file)}},
                )
        yield

    application = FastAPI(
        title="RoadScan Inference API",
        version="0.1.0",
        description="ONNX Runtime serving API for YOLOv8 road damage detection",
        lifespan=lifespan,
    )

    allow_creds = "*" not in resolved_settings.cors_origins
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origins,
        allow_credentials=allow_creds,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/", include_in_schema=False)
    def serve_frontend() -> FileResponse:
        frontend_file = REPO_ROOT / "frontend" / "index.html"
        if not frontend_file.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Frontend index.html not found.",
            )
        return FileResponse(frontend_file)

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        active_predictor = application.state.predictor
        loaded = active_predictor is not None
        REQUEST_COUNT.labels(endpoint="/health", method="GET", status="200").inc()
        return HealthResponse(
            status="ok" if loaded else "degraded",
            model_loaded=loaded,
            model_version=resolved_settings.model_version,
        )

    @application.get("/model-info", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        active_predictor = application.state.predictor
        imgsz = (
            getattr(active_predictor, "imgsz", resolved_params.serve.default_imgsz)
            if active_predictor is not None
            else resolved_params.serve.default_imgsz
        )
        REQUEST_COUNT.labels(endpoint="/model-info", method="GET", status="200").inc()
        return ModelInfoResponse(
            model_version=resolved_settings.model_version,
            model_path=str(resolved_settings.model_path),
            imgsz=imgsz,
            confidence_threshold=resolved_settings.confidence_threshold,
            iou_threshold=resolved_settings.iou_threshold,
            classes={
                code: {"id": spec.id, "name": spec.name}
                for code, spec in resolved_params.classes.items()
            },
        )

    @application.get("/metrics")
    def metrics() -> Response:
        REQUEST_COUNT.labels(endpoint="/metrics", method="GET", status="200").inc()
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @application.post(
        "/predict",
        response_model=PredictResponse,
        response_model_by_alias=True,
    )
    async def predict(file: Annotated[UploadFile, File(...)]) -> PredictResponse:
        request_id = str(uuid.uuid4())[:8]
        t_start = time.perf_counter()
        active_predictor = application.state.predictor

        if active_predictor is None:
            REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="503").inc()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not loaded on the server.",
            )

        content_type = (file.content_type or "").lower()
        allowed_mimes = {m.lower() for m in resolved_params.serve.allowed_mime_types}
        if (
            content_type
            and content_type != "application/octet-stream"
            and (content_type not in allowed_mimes)
        ):
            REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="415").inc()
            logger.warning(
                "Rejected unsupported media type",
                extra={"extra_fields": {"request_id": request_id, "content_type": content_type}},
            )
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported media type {content_type!r}. Allowed: {sorted(allowed_mimes)}",
            )

        max_bytes = resolved_params.serve.max_image_mb * 1024 * 1024
        raw_bytes = await file.read(max_bytes + 1)
        if not raw_bytes:
            REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="400").inc()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image file is empty.",
            )
        if len(raw_bytes) > max_bytes:
            REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="413").inc()
            logger.warning(
                "Rejected oversized upload",
                extra={"extra_fields": {"request_id": request_id, "bytes": len(raw_bytes)}},
            )
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Image exceeds max size of {resolved_params.serve.max_image_mb} MB.",
            )

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                rgb_image = img.convert("RGB")
                orig_w, orig_h = rgb_image.size
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="400").inc()
            logger.warning(
                "Rejected invalid image payload",
                extra={"extra_fields": {"request_id": request_id, "error": str(exc)}},
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or corrupted image file.",
            ) from exc

        detections, infer_ms = active_predictor.predict(rgb_image)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        confidences = [float(det["confidence"]) for det in detections]
        record_prediction_metrics(latency_seconds=infer_ms / 1000.0, confidences=confidences)
        REQUEST_COUNT.labels(endpoint="/predict", method="POST", status="200").inc()

        metadata_logger = getattr(application.state, "metadata_logger", None)
        if metadata_logger is not None:
            metadata_logger.log_prediction(
                request_id=request_id,
                filename=file.filename,
                image=rgb_image,
                detections=detections,
                latency_ms=infer_ms,
                model_version=active_predictor.model_version,
                raw_bytes=raw_bytes,
            )

        logger.info(
            "Processed prediction request",
            extra={
                "extra_fields": {
                    "request_id": request_id,
                    "filename": file.filename,
                    "image_width": orig_w,
                    "image_height": orig_h,
                    "detections_count": len(detections),
                    "inference_ms": round(infer_ms, 2),
                    "total_ms": round(total_ms, 2),
                    "model_version": active_predictor.model_version,
                }
            },
        )

        return PredictResponse(
            detections=detections,
            image=ImageMetadata(width=orig_w, height=orig_h),
            model_version=active_predictor.model_version,
            latency_ms=round(infer_ms, 2),
        )

    return application


app = create_app()
