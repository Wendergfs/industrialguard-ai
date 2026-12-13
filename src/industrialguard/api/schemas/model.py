"""Available model/provider response schemas."""

from pydantic import BaseModel, ConfigDict


class ModelResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model_id: str
    name: str
    version: str
    provider: str
    available: bool
    synthetic: bool
    metadata: dict[str, str | int | float]


class ModelListResponse(BaseModel):
    items: list[ModelResponse]
    total: int


class LifecycleVersionResponse(BaseModel):
    model_name: str
    version: str
    category: str
    profile: str
    device: str
    lifecycle_status: str
    checkpoint_sha256: list[str]
    calibration_sha256: str
    configuration_fingerprint: str
    source_execution_run_id: str
    source_mlflow_run_id: str | None
    evaluation_designation: str


class LifecycleVersionListResponse(BaseModel):
    items: list[LifecycleVersionResponse]
    total: int


class MLOpsHealthResponse(BaseModel):
    status: str
    tracking_backend: str
    tracking_enabled: bool
    tracking_store_available: bool
    registry_available: bool
    registry_version_count: int
