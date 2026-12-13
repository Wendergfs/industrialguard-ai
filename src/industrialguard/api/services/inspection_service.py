"""Inspection workflow, bounded inference, persistence, and artifact storage."""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from industrialguard.api.categories import MPDD_CATEGORIES
from industrialguard.api.config import APISettings
from industrialguard.api.database.models import Inspection, InspectionBatch
from industrialguard.api.inference.base import InferenceProvider, InferenceResult
from industrialguard.api.services.artifact_store import (
    ArtifactStore,
    LocalArtifactStore,
)
from industrialguard.api.services.image_service import (
    ImageService,
    ImageValidationError,
)


class InspectionError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int,
        inspection_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.inspection_id = inspection_id


class InspectionService:
    def __init__(
        self,
        *,
        settings: APISettings,
        provider: InferenceProvider,
        image_service: ImageService,
        session: Session,
        project_root: Path,
        semaphore: threading.BoundedSemaphore,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.image_service = image_service
        self.session = session
        self.storage_root = (project_root / settings.storage_path).resolve()
        self.artifact_store = artifact_store or LocalArtifactStore(self.storage_root)
        self.semaphore = semaphore

    async def inspect_upload(
        self,
        upload: UploadFile,
        *,
        category: str,
        model_name: str | None,
        model_version: str | None,
        inference_profile: str | None,
        metadata: dict[str, Any] | None = None,
        batch_id: str | None = None,
    ) -> Inspection:
        category = self._validate_selection(
            category, model_name, model_version, inference_profile
        )
        safe_metadata = _validate_metadata(metadata or {})
        inspection_id = str(uuid.uuid4())
        try:
            prepared = await self.image_service.prepare(upload, category=category)
        except ImageValidationError as exc:
            row = self._failed_record(
                inspection_id,
                upload.filename or "upload",
                category,
                batch_id,
                safe_metadata,
                exc.code,
            )
            raise InspectionError(
                exc.code, str(exc), exc.status_code, inspection_id
            ) from exc

        if not self.provider.is_available():
            self._failed_record(
                inspection_id,
                prepared.safe_filename,
                category,
                batch_id,
                safe_metadata,
                "provider_unavailable",
            )
            raise InspectionError(
                "inference_provider_unavailable",
                "The configured inference provider is unavailable",
                503,
                inspection_id,
            )

        started = time.perf_counter()
        try:
            result = await asyncio.to_thread(
                self._predict_bounded, prepared.inference_input
            )
        except TimeoutError as exc:
            self._failed_record(
                inspection_id,
                prepared.safe_filename,
                category,
                batch_id,
                safe_metadata,
                "inference_capacity_timeout",
            )
            raise InspectionError(
                "inference_capacity_timeout",
                "Inference capacity is temporarily full",
                503,
                inspection_id,
            ) from exc
        except Exception as exc:
            self._failed_record(
                inspection_id,
                prepared.safe_filename,
                category,
                batch_id,
                safe_metadata,
                "inference_failed",
            )
            raise InspectionError(
                "inference_failed",
                "Inference provider failed to produce a result",
                503,
                inspection_id,
            ) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        try:
            _validate_result(result)
            model_info = self._matching_model(category)
            if model_info is None or result.model_name != model_info.name:
                raise ValueError(
                    "Inference result does not match selected model identity"
                )
            accepted_versions = {model_info.version}
            if model_info.version.startswith("phase12:"):
                accepted_versions.add(model_info.version.removeprefix("phase12:"))
            if result.model_version not in accepted_versions:
                raise ValueError(
                    "Inference result does not match selected model version"
                )
            map_payload = _map_payload(result)
        except Exception as exc:
            self._failed_record(
                inspection_id,
                prepared.safe_filename,
                category,
                batch_id,
                safe_metadata,
                "invalid_inference_result",
            )
            raise InspectionError(
                "invalid_inference_result",
                "Inference provider returned an invalid result",
                503,
                inspection_id,
            ) from exc
        image_rel: str | None = None
        map_rel: str | None = None
        created: list[str] = []
        try:
            image_rel = self.artifact_store.save(
                inspection_id,
                f"original{_extension(prepared.content_format)}",
                prepared.source_bytes,
            )
            created.append(image_rel)
            if map_payload is not None:
                encoded = json.dumps(
                    map_payload, sort_keys=True, separators=(",", ":"), allow_nan=False
                ).encode("utf-8")
                map_rel = self.artifact_store.save(
                    inspection_id, "anomaly-map.json", encoded
                )
                created.append(map_rel)

            decision = _decision(result)
            model_meta = model_info.metadata if model_info is not None else {}
            row = Inspection(
                id=inspection_id,
                batch_id=batch_id,
                created_at=datetime.now(UTC),
                filename=prepared.safe_filename,
                category=category,
                model_name=result.model_name,
                model_version=result.model_version,
                inference_profile=_effective_profile(self.settings),
                decision=decision,
                anomaly_score=float(result.anomaly_score),
                threshold=float(result.threshold),
                uncertainty=dict(
                    (result.anomaly_map_metadata or {}).get("uncertainty", {})
                ),
                latency_ms=float(elapsed_ms),
                image_path=image_rel,
                anomaly_map_path=map_rel,
                anomaly_map=(
                    {key: map_payload[key] for key in ("width", "height", "metadata")}
                    if map_payload is not None
                    else None
                ),
                defect_regions=list(
                    (result.anomaly_map_metadata or {}).get("regions", [])
                ),
                checkpoint_sha256=_fingerprints(model_meta, "checkpoint_sha256"),
                calibration_sha256=_fingerprint(model_meta, "calibration_sha256"),
                synthetic=bool(result.synthetic),
                metadata_json=safe_metadata,
                status="completed",
            )
            self.session.add(row)
            self.session.commit()
            self.session.refresh(row)
            return row
        except Exception as exc:
            self.session.rollback()
            for relative in created:
                self.artifact_store.delete(relative)
            self._failed_record(
                inspection_id,
                prepared.safe_filename,
                category,
                batch_id,
                safe_metadata,
                "persistence_failed",
            )
            raise InspectionError(
                "inspection_persistence_failed",
                "Inspection result could not be stored",
                503,
                inspection_id,
            ) from exc

    async def inspect_batch(
        self,
        uploads: list[UploadFile],
        *,
        category: str,
        model_name: str | None,
        model_version: str | None,
        inference_profile: str | None,
        item_metadata: list[dict[str, Any]] | None = None,
    ) -> tuple[InspectionBatch, list[tuple[Inspection | None, str, str | None]]]:
        if not uploads:
            raise InspectionError("empty_batch", "At least one image is required", 422)
        if len(uploads) > self.settings.max_batch_size:
            raise InspectionError(
                "batch_too_large", "Batch exceeds the configured limit", 413
            )
        self._validate_selection(category, model_name, model_version, inference_profile)
        if item_metadata is not None and len(item_metadata) != len(uploads):
            raise InspectionError(
                "invalid_item_metadata", "item_metadata length must match files", 422
            )
        batch = InspectionBatch(
            id=str(uuid.uuid4()),
            created_at=datetime.now(UTC),
            status="processing",
            total=len(uploads),
            succeeded=0,
            failed=0,
        )
        self.session.add(batch)
        self.session.commit()
        results: list[tuple[Inspection | None, str, str | None]] = []
        for index, upload in enumerate(uploads):
            try:
                row = await self.inspect_upload(
                    upload,
                    category=category,
                    model_name=model_name,
                    model_version=model_version,
                    inference_profile=inference_profile,
                    metadata=(item_metadata[index] if item_metadata else None),
                    batch_id=batch.id,
                )
                results.append((row, row.filename, None))
            except InspectionError as exc:
                failed = (
                    self.session.get(Inspection, exc.inspection_id)
                    if exc.inspection_id
                    else None
                )
                results.append((failed, _safe_name(upload.filename), exc.code))
        batch.succeeded = sum(
            row is not None and row.status == "completed" for row, _, _ in results
        )
        batch.failed = len(results) - batch.succeeded
        batch.status = (
            "completed"
            if batch.failed == 0
            else "failed"
            if batch.succeeded == 0
            else "partially_completed"
        )
        self.session.commit()
        self.session.refresh(batch)
        return batch, results

    def _predict_bounded(self, image) -> InferenceResult:
        if not self.semaphore.acquire(timeout=30):
            raise TimeoutError("Inference concurrency limit reached")
        try:
            return self.provider.predict(image)
        finally:
            self.semaphore.release()

    def _validate_selection(
        self,
        category: str,
        model_name: str | None,
        model_version: str | None,
        inference_profile: str | None,
    ) -> str:
        if category not in MPDD_CATEGORIES:
            raise InspectionError(
                "unsupported_category", "Unsupported inspection category", 422
            )
        if not self.provider.is_available():
            raise InspectionError(
                "inference_provider_unavailable",
                "Configured inference provider is unavailable",
                503,
            )
        profile = _effective_profile(self.settings)
        if inference_profile is not None and inference_profile != profile:
            raise InspectionError(
                "unknown_inference_profile", "Requested profile is not configured", 422
            )
        model = self._matching_model(category)
        if model is None:
            raise InspectionError(
                "model_unavailable",
                "No configured model is available for this category",
                503,
            )
        if model_name is not None and model_name not in {model.name, model.model_id}:
            raise InspectionError(
                "unknown_model", "Requested model is not the active provider model", 404
            )
        if model_version is not None and model_version != model.version:
            raise InspectionError(
                "unknown_model_version", "Requested model version is not active", 404
            )
        return category

    def _matching_model(self, category: str):
        for item in self.provider.list_models():
            if not item.available:
                continue
            if item.metadata.get("category", category) == category:
                return item
        return None

    def _failed_record(
        self,
        inspection_id: str,
        filename: str,
        category: str,
        batch_id: str | None,
        metadata: dict[str, Any],
        error_code: str,
    ) -> Inspection:
        existing = self.session.get(Inspection, inspection_id)
        if existing is not None:
            return existing
        model = self.provider.list_models()
        selected = next((item for item in model if item.available), None)
        row = Inspection(
            id=inspection_id,
            batch_id=batch_id,
            created_at=datetime.now(UTC),
            filename=_safe_name(filename),
            category=category if category in MPDD_CATEGORIES else "unknown",
            model_name=selected.name if selected else self.provider.provider_name,
            model_version=selected.version if selected else "unavailable",
            inference_profile=_effective_profile(self.settings),
            decision=None,
            anomaly_score=None,
            threshold=None,
            uncertainty=None,
            latency_ms=None,
            image_path=None,
            anomaly_map_path=None,
            anomaly_map=None,
            defect_regions=None,
            checkpoint_sha256=None,
            calibration_sha256=None,
            synthetic=self.provider.provider_name == "mock",
            metadata_json=metadata,
            status="failed",
            error_code=error_code,
        )
        self.session.add(row)
        self.session.commit()
        return row


def _validate_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, dict) or len(metadata) > 16:
        raise InspectionError(
            "invalid_metadata", "Metadata must be an object with at most 16 fields", 422
        )
    safe: dict[str, Any] = {}
    allowed = {"product_id", "operator_id", "production_line", "work_order_id"}
    for key, value in metadata.items():
        if not isinstance(key, str) or key not in allowed:
            raise InspectionError(
                "invalid_metadata",
                "Metadata key is not an approved inspection field",
                422,
            )
        if isinstance(value, str):
            if len(value) > 256 or any(ord(char) < 32 for char in value):
                raise InspectionError(
                    "invalid_metadata", "Metadata string values are invalid", 422
                )
        elif not isinstance(value, (int, float, bool)) or (
            isinstance(value, float) and not math.isfinite(value)
        ):
            raise InspectionError(
                "invalid_metadata", "Metadata values must be scalar JSON values", 422
            )
        safe[key] = value
    return safe


def _map_payload(result: InferenceResult) -> dict[str, Any] | None:
    if result.anomaly_map is None:
        return None
    values = [[float(value) for value in row] for row in result.anomaly_map]
    if not values or not values[0] or len(values) * len(values[0]) > 65_536:
        raise ValueError("Invalid anomaly map dimensions")
    if any(len(row) != len(values[0]) for row in values) or not all(
        math.isfinite(value) for row in values for value in row
    ):
        raise ValueError("Anomaly map must be rectangular and finite")
    return {
        "width": len(values[0]),
        "height": len(values),
        "values": values,
        "metadata": result.anomaly_map_metadata or {},
    }


def _validate_result(result: InferenceResult) -> None:
    if not isinstance(result, InferenceResult):
        raise TypeError("Provider must return InferenceResult")
    if not all(
        math.isfinite(float(v))
        for v in (result.anomaly_score, result.threshold, result.inference_time_ms)
    ):
        raise ValueError("Inference result contains non-finite values")
    if result.is_anomaly != (result.anomaly_score >= result.threshold):
        raise ValueError("Inference decision conflicts with its threshold")
    if not result.model_name or not result.model_version:
        raise ValueError("Inference result identity is missing")


def _decision(result: InferenceResult) -> str:
    if result.predicted_class.strip().lower() == "uncertain":
        return "uncertain"
    return "anomalous" if result.is_anomaly else "normal"


def _effective_profile(settings: APISettings) -> str:
    return "single" if settings.phase11_scales == (1.0,) else "multiscale"


def _fingerprints(metadata: dict[str, Any], key: str) -> list[str] | None:
    value = metadata.get(key)
    if not isinstance(value, str):
        return None
    return [item for item in value.split(",") if item] or None


def _fingerprint(metadata: dict[str, Any], key: str) -> str | None:
    value = metadata.get(key)
    return value if isinstance(value, str) else None


def _extension(image_format: str) -> str:
    return {
        "JPEG": ".jpg",
        "PNG": ".png",
        "BMP": ".bmp",
        "TIFF": ".tiff",
        "WEBP": ".webp",
    }.get(image_format, ".bin")


def _safe_name(filename: str | None) -> str:
    value = (filename or "upload").replace("\\", "/").split("/")[-1]
    return (
        "".join(char for char in value if char.isprintable() and char not in "\r\n")[
            :255
        ]
        or "upload"
    )


def list_inspections(session: Session, **filters):
    query = select(Inspection)
    conditions = []
    for field in ("category", "decision", "model_name", "batch_id", "status"):
        value = filters.get(field)
        if value is not None:
            conditions.append(getattr(Inspection, field) == value)
    if filters.get("start_date"):
        conditions.append(Inspection.created_at >= filters["start_date"])
    if filters.get("end_date"):
        conditions.append(Inspection.created_at <= filters["end_date"])
    query = query.where(*conditions)
    order = getattr(Inspection, filters.get("sort_by", "created_at"))
    query = query.order_by(
        order.asc() if filters.get("sort_order") == "asc" else order.desc()
    )
    items = list(
        session.scalars(query.offset(filters["offset"]).limit(filters["limit"]))
    )
    total = int(
        session.scalar(select(func.count()).select_from(Inspection).where(*conditions))
        or 0
    )
    return items, total
