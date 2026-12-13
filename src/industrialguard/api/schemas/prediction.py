"""Prediction and anomaly-map response schemas."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AnomalyMapResponse(BaseModel):
    values: list[list[float]]
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    metadata: dict[str, Any]


class PredictionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    prediction_id: str = Field(validation_alias="id")
    filename: str
    predicted_class: str | None
    anomaly_score: float | None
    threshold: float | None
    is_anomaly: bool | None
    inference_time_ms: float | None
    model_name: str
    model_version: str
    inference_provider: str
    timestamp: datetime = Field(validation_alias="created_at")
    status: str
    synthetic: bool
    anomaly_map: AnomalyMapResponse | None = None


class BatchPredictionItem(BaseModel):
    filename: str
    prediction: PredictionResponse | None = None
    error: dict[str, str] | None = None


class BatchPredictionResponse(BaseModel):
    results: list[BatchPredictionItem]
    total: int
    successful: int
    failed: int


class PredictionListResponse(BaseModel):
    items: list[PredictionResponse]
    total: int
    offset: int
    limit: int


class MetricsResponse(BaseModel):
    total_requests: int = 0
    total_predictions: int
    successful_predictions: int
    anomalies_detected: int
    anomaly_rate: float
    average_inference_time_ms: float | None
    errors: int
    inspections_total: int = 0
    inspections_completed: int = 0
    inspections_failed: int = 0
    average_inspection_latency_ms: float | None = None
    active_provider: str = "unknown"
    registered_models: int = 0
    storage_status: str = "unknown"
