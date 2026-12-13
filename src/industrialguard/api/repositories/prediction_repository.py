"""Persistence queries for prediction records."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from industrialguard.api.database.models import Prediction


class PredictionRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, prediction: Prediction) -> Prediction:
        self.session.add(prediction)
        self.session.commit()
        self.session.refresh(prediction)
        return prediction

    def get(self, prediction_id: str) -> Prediction | None:
        return self.session.get(Prediction, prediction_id)

    def list(
        self,
        *,
        offset: int,
        limit: int,
        status: str | None = None,
        is_anomaly: bool | None = None,
        model_name: str | None = None,
        sort_by: str = "created_at",
        sort_order: str = "desc",
    ) -> tuple[list[Prediction], int]:
        filters = []
        if status is not None:
            filters.append(Prediction.status == status)
        if is_anomaly is not None:
            filters.append(Prediction.is_anomaly == is_anomaly)
        if model_name is not None:
            filters.append(Prediction.model_name == model_name)
        columns = {
            "created_at": Prediction.created_at,
            "anomaly_score": Prediction.anomaly_score,
            "inference_time_ms": Prediction.inference_time_ms,
        }
        ordering = (
            columns[sort_by].asc() if sort_order == "asc" else columns[sort_by].desc()
        )
        statement = (
            select(Prediction)
            .where(*filters)
            .order_by(ordering)
            .offset(offset)
            .limit(limit)
        )
        rows = list(self.session.scalars(statement))
        total = int(
            self.session.scalar(
                select(func.count()).select_from(Prediction).where(*filters)
            )
            or 0
        )
        return rows, total

    def metrics(self) -> dict[str, int | float | None]:
        total = int(
            self.session.scalar(select(func.count()).select_from(Prediction)) or 0
        )
        successful = int(
            self.session.scalar(
                select(func.count())
                .select_from(Prediction)
                .where(Prediction.status == "success")
            )
            or 0
        )
        errors = int(
            self.session.scalar(
                select(func.count())
                .select_from(Prediction)
                .where(Prediction.status == "error")
            )
            or 0
        )
        anomalies = int(
            self.session.scalar(
                select(func.count())
                .select_from(Prediction)
                .where(Prediction.status == "success", Prediction.is_anomaly.is_(True))
            )
            or 0
        )
        average = self.session.scalar(
            select(func.avg(Prediction.inference_time_ms)).where(
                Prediction.status == "success"
            )
        )
        return {
            "total_predictions": total,
            "successful_predictions": successful,
            "anomalies_detected": anomalies,
            "anomaly_rate": anomalies / successful if successful else 0.0,
            "average_inference_time_ms": float(average)
            if average is not None
            else None,
            "errors": errors,
        }
