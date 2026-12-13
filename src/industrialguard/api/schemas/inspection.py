"""Request and response contracts for inspection workflows."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class InspectionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    inspection_id: str = Field(validation_alias="id")
    batch_id: str | None
    timestamp: datetime = Field(validation_alias="created_at")
    filename: str
    category: str
    model_name: str
    model_version: str
    inference_profile: str
    decision: Literal["normal", "anomalous", "uncertain"] | None
    anomaly_score: float | None
    score_semantics: str = "anomaly score; not a probability"
    threshold: float | None
    uncertainty: dict[str, Any] | None
    latency_ms: float | None
    image_url: str | None = None
    anomaly_map_url: str | None = None
    anomaly_map: dict[str, Any] | None
    defect_regions: list[dict[str, Any]] | None
    checkpoint_sha256: list[str] | None
    calibration_sha256: str | None
    synthetic: bool
    metadata: dict[str, Any] = Field(validation_alias="metadata_json")
    status: str
    error_code: str | None


class InspectionListResponse(BaseModel):
    items: list[InspectionResponse]
    total: int
    offset: int
    limit: int


class BatchInspectionItem(BaseModel):
    filename: str
    inspection: InspectionResponse | None = None
    error: dict[str, str] | None = None


class BatchInspectionResponse(BaseModel):
    batch_id: str
    status: Literal["completed", "partially_completed", "failed"]
    total: int
    succeeded: int
    failed: int
    items: list[BatchInspectionItem]


class InspectionReport(BaseModel):
    inspection: InspectionResponse
    image_available: bool
    anomaly_map_available: bool
    notes: list[str]
