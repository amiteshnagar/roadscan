"""Pydantic schemas defining the fixed RoadScan inference API contract."""

from pydantic import BaseModel, ConfigDict, Field


class DetectionSchema(BaseModel):
    """Single road damage detection bounding box."""

    model_config = ConfigDict(populate_by_name=True)

    damage_class: str = Field(alias="class", description="Human-readable damage class name")
    code: str = Field(description="RDD2022 damage code (D00, D10, D20, D40)")
    confidence: float = Field(ge=0.0, le=1.0, description="Detection confidence score")
    bbox: list[float] = Field(
        min_length=4,
        max_length=4,
        description="Bounding box [x1, y1, x2, y2] in original image pixels",
    )


class ImageMetadata(BaseModel):
    """Original input image dimensions."""

    width: int = Field(gt=0)
    height: int = Field(gt=0)


class PredictResponse(BaseModel):
    """Response payload for POST /predict."""

    detections: list[DetectionSchema]
    image: ImageMetadata
    model_version: str
    latency_ms: float = Field(ge=0.0)


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    """Response payload for GET /model-info."""

    model_version: str
    model_path: str
    imgsz: int
    confidence_threshold: float
    iou_threshold: float
    classes: dict[str, dict[str, int | str]]
