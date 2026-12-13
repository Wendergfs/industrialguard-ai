"""Prediction result retrieval and pagination."""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from industrialguard.api.dependencies import get_session
from industrialguard.api.repositories.prediction_repository import PredictionRepository
from industrialguard.api.schemas.prediction import (
    PredictionListResponse,
    PredictionResponse,
)

router = APIRouter(tags=["results"])


@router.get("/results/{prediction_id}", response_model=PredictionResponse)
def get_result(
    prediction_id: str, session: Annotated[Session, Depends(get_session)]
) -> PredictionResponse:
    row = PredictionRepository(session).get(prediction_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Prediction result not found")
    return PredictionResponse.model_validate(row)


@router.get("/results", response_model=PredictionListResponse)
def list_results(
    session: Annotated[Session, Depends(get_session)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    status: Literal["success", "error"] | None = None,
    is_anomaly: bool | None = None,
    model_name: Annotated[str | None, Query(max_length=128)] = None,
    sort_by: Literal["created_at", "anomaly_score", "inference_time_ms"] = "created_at",
    sort_order: Literal["asc", "desc"] = "desc",
) -> PredictionListResponse:
    rows, total = PredictionRepository(session).list(
        offset=offset,
        limit=limit,
        status=status,
        is_anomaly=is_anomaly,
        model_name=model_name,
        sort_by=sort_by,
        sort_order=sort_order,
    )
    return PredictionListResponse(
        items=[PredictionResponse.model_validate(row) for row in rows],
        total=total,
        offset=offset,
        limit=limit,
    )
