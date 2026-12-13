"""Application-level prediction statistics."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from industrialguard.api.database.models import Inspection
from industrialguard.api.dependencies import get_session
from industrialguard.api.repositories.prediction_repository import PredictionRepository
from industrialguard.api.schemas.prediction import MetricsResponse

router = APIRouter(tags=["metrics"])


@router.get("/metrics", response_model=MetricsResponse)
def metrics(
    request: Request, session: Annotated[Session, Depends(get_session)]
) -> MetricsResponse:
    values = PredictionRepository(session).metrics()
    inspections_total = int(
        session.scalar(select(func.count()).select_from(Inspection)) or 0
    )
    inspections_completed = int(
        session.scalar(
            select(func.count())
            .select_from(Inspection)
            .where(Inspection.status == "completed")
        )
        or 0
    )
    inspections_failed = int(
        session.scalar(
            select(func.count())
            .select_from(Inspection)
            .where(Inspection.status == "failed")
        )
        or 0
    )
    average_inspection_latency = session.scalar(
        select(func.avg(Inspection.latency_ms)).where(Inspection.status == "completed")
    )
    provider = request.app.state.inference_provider
    registered_models = (
        sum(item.available for item in provider.list_models())
        if provider.provider_name in {"padim", "patchcore", "ensemble"}
        else 0
    )
    storage_root = (
        request.app.state.project_root / request.app.state.settings.storage_path
    ).resolve()
    storage_status = "ok" if storage_root.is_dir() else "unavailable"
    values["errors"] = int(values["errors"] or 0) + int(
        request.app.state.unpersisted_error_count
    )
    return MetricsResponse(
        total_requests=int(request.app.state.total_requests),
        total_predictions=int(values["total_predictions"] or 0),
        successful_predictions=int(values["successful_predictions"] or 0),
        anomalies_detected=int(values["anomalies_detected"] or 0),
        anomaly_rate=float(values["anomaly_rate"] or 0.0),
        average_inference_time_ms=(
            float(values["average_inference_time_ms"])
            if values["average_inference_time_ms"] is not None
            else None
        ),
        errors=int(values["errors"] or 0),
        inspections_total=inspections_total,
        inspections_completed=inspections_completed,
        inspections_failed=inspections_failed,
        average_inspection_latency_ms=(
            float(average_inspection_latency)
            if average_inspection_latency is not None
            else None
        ),
        active_provider=provider.provider_name,
        registered_models=registered_models,
        storage_status=storage_status,
    )
