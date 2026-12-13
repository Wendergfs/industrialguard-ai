"""Common error and health response schemas."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict


class APIError(BaseModel):
    error: str
    message: str
    request_id: str | None = None
    prediction_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    database_status: str
    inference_provider: str
    timestamp: datetime


class ReadyResponse(BaseModel):
    status: str
    checks: dict[str, str]
    timestamp: datetime


class ORMResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
