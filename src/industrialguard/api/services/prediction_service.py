"""Application service for image preparation, inference, and persistence."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import replace

from sqlalchemy.orm import Session

from industrialguard.api.database.models import Prediction
from industrialguard.api.inference.base import InferenceProvider, InferenceResult
from industrialguard.api.repositories.prediction_repository import PredictionRepository
from industrialguard.api.services.image_service import (
    ImageService,
    ImageValidationError,
)


class PredictionServiceError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int,
        prediction_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.prediction_id = prediction_id


class PredictionService:
    def __init__(
        self,
        provider: InferenceProvider,
        image_service: ImageService,
        session: Session,
    ) -> None:
        self.provider = provider
        self.image_service = image_service
        self.repository = PredictionRepository(session)

    async def predict_upload(
        self, upload, *, category: str | None = None
    ) -> Prediction:
        filename = _safe_filename(upload.filename)
        if not self.provider.is_available():
            raise PredictionServiceError(
                "inference_provider_unavailable",
                "The configured inference provider is unavailable",
                503,
            )
        try:
            prepared = await self.image_service.prepare(upload, category=category)
        except ImageValidationError as exc:
            row = self._record_failure(filename, exc.code)
            raise PredictionServiceError(
                exc.code, str(exc), exc.status_code, row.id
            ) from exc

        try:
            started = time.perf_counter()
            result = self.provider.predict(prepared.inference_input)
            elapsed_ms = (time.perf_counter() - started) * 1000
            _validate_result(result)
            result = replace(result, inference_time_ms=elapsed_ms)
        except Exception as exc:
            row = self._record_failure(filename, "inference_failed")
            raise PredictionServiceError(
                "inference_failed",
                "Inference provider failed to produce a valid result",
                503,
                row.id,
            ) from exc

        anomaly_map = None
        if result.anomaly_map is not None:
            values = [list(row) for row in result.anomaly_map]
            height = len(values)
            width = len(values[0]) if height else 0
            if (
                not height
                or not width
                or width * height > 65_536
                or any(len(row) != width for row in values)
            ):
                row = self._record_failure(filename, "invalid_anomaly_map")
                raise PredictionServiceError(
                    "invalid_inference_result",
                    "Inference provider returned an invalid anomaly map",
                    503,
                    row.id,
                )
            anomaly_map = {
                "values": values,
                "width": width,
                "height": height,
                "metadata": result.anomaly_map_metadata or {},
            }

        return self.repository.add(
            Prediction(
                id=str(uuid.uuid4()),
                filename=filename,
                predicted_class=result.predicted_class,
                anomaly_score=float(result.anomaly_score),
                threshold=float(result.threshold),
                is_anomaly=bool(result.is_anomaly),
                model_name=result.model_name,
                model_version=result.model_version,
                inference_provider=self.provider.provider_name,
                inference_time_ms=float(result.inference_time_ms),
                status="success",
                synthetic=bool(result.synthetic),
                anomaly_map=anomaly_map,
            )
        )

    def record_invalid_upload(self, filename: str, code: str) -> Prediction:
        """Persist a batch item's already-sanitized input failure."""
        return self._record_failure(_safe_filename(filename), code)

    def _record_failure(self, filename: str, code: str) -> Prediction:
        return self.repository.add(
            Prediction(
                id=str(uuid.uuid4()),
                filename=filename,
                predicted_class=None,
                anomaly_score=None,
                threshold=None,
                is_anomaly=None,
                model_name=getattr(
                    self.provider, "model_name", self.provider.provider_name
                ),
                model_version=str(
                    getattr(self.provider, "model_version", "unavailable")
                ),
                inference_provider=self.provider.provider_name,
                inference_time_ms=None,
                status="error",
                error_message=code,
                synthetic=self.provider.provider_name == "mock",
                anomaly_map=None,
            )
        )


def _validate_result(result: InferenceResult) -> None:
    if not isinstance(result, InferenceResult):
        raise TypeError("Provider must return InferenceResult")
    values = (result.anomaly_score, result.threshold, result.inference_time_ms)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Provider returned non-finite numeric values")
    if result.inference_time_ms < 0:
        raise ValueError("Provider returned negative inference duration")
    if result.is_anomaly != (result.anomaly_score >= result.threshold):
        raise ValueError("Provider result conflicts with the configured threshold")
    if not result.predicted_class or not result.model_name or not result.model_version:
        raise ValueError("Provider omitted required result identity")
    if result.anomaly_map is not None and any(
        not math.isfinite(float(value)) for row in result.anomaly_map for value in row
    ):
        raise ValueError("Provider returned non-finite anomaly-map values")


def _safe_filename(filename: str | None) -> str:
    value = (filename or "upload").replace("\\", "/").split("/")[-1]
    value = "".join(char for char in value if char.isprintable() and char not in "\r\n")
    return value[:255] or "upload"
