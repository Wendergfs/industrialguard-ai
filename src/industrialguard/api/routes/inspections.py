"""Inspection endpoints, isolated from the legacy prediction API."""

from __future__ import annotations

import json
import mimetypes
from datetime import datetime
from typing import Annotated, Literal, cast

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.orm import Session

from industrialguard.api.dependencies import (
    get_image_service,
    get_provider,
    get_session,
)
from industrialguard.api.inference.base import InferenceProvider
from industrialguard.api.schemas.inspection import (
    BatchInspectionItem,
    BatchInspectionResponse,
    InspectionListResponse,
    InspectionReport,
    InspectionResponse,
)
from industrialguard.api.services.image_service import ImageService
from industrialguard.api.services.inspection_service import (
    InspectionError,
    InspectionService,
    list_inspections,
)

router = APIRouter(tags=["inspections"])


def _service(request: Request, provider, image_service, session) -> InspectionService:
    return InspectionService(
        settings=request.app.state.settings,
        provider=provider,
        image_service=image_service,
        session=session,
        project_root=request.app.state.project_root,
        semaphore=request.app.state.inference_semaphore,
        artifact_store=request.app.state.artifact_store,
    )


def _response(request: Request, row) -> InspectionResponse:
    value = InspectionResponse.model_validate(row)
    prefix = f"/api/v1/inspections/{row.id}"
    return value.model_copy(
        update={
            "image_url": f"{prefix}/image" if row.image_path else None,
            "anomaly_map_url": f"{prefix}/anomaly-map"
            if row.anomaly_map_path
            else None,
        }
    )


def _metadata(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InspectionError(
            "invalid_metadata", "metadata must be valid JSON", 422
        ) from exc
    if not isinstance(value, dict):
        raise InspectionError("invalid_metadata", "metadata must be a JSON object", 422)
    return value


@router.post("/inspections", response_model=InspectionResponse, status_code=201)
async def create_inspection(
    request: Request,
    file: Annotated[UploadFile, File(description="JPEG or PNG industrial image")],
    category: Annotated[str, Form()],
    provider: Annotated[InferenceProvider, Depends(get_provider)],
    image_service: Annotated[ImageService, Depends(get_image_service)],
    session: Annotated[Session, Depends(get_session)],
    model_name: Annotated[str | None, Form()] = None,
    model_version: Annotated[str | None, Form()] = None,
    inference_profile: Annotated[str | None, Form()] = None,
    metadata: Annotated[str | None, Form()] = None,
) -> InspectionResponse:
    try:
        row = await _service(request, provider, image_service, session).inspect_upload(
            file,
            category=category,
            model_name=model_name,
            model_version=model_version,
            inference_profile=inference_profile,
            metadata=_metadata(metadata),
        )
        return _response(request, row)
    finally:
        await file.close()


@router.post(
    "/inspections/batch", response_model=BatchInspectionResponse, status_code=201
)
async def create_inspection_batch(
    request: Request,
    files: Annotated[list[UploadFile], File(description="Images to inspect")],
    category: Annotated[str, Form()],
    provider: Annotated[InferenceProvider, Depends(get_provider)],
    image_service: Annotated[ImageService, Depends(get_image_service)],
    session: Annotated[Session, Depends(get_session)],
    model_name: Annotated[str | None, Form()] = None,
    model_version: Annotated[str | None, Form()] = None,
    inference_profile: Annotated[str | None, Form()] = None,
    item_metadata: Annotated[str | None, Form()] = None,
) -> BatchInspectionResponse:
    try:
        metadata_values = None
        if item_metadata:
            try:
                metadata_values = json.loads(item_metadata)
            except json.JSONDecodeError as exc:
                raise InspectionError(
                    "invalid_item_metadata", "item_metadata must be valid JSON", 422
                ) from exc
            if not isinstance(metadata_values, list) or any(
                not isinstance(item, dict) for item in metadata_values
            ):
                raise InspectionError(
                    "invalid_item_metadata",
                    "item_metadata must be a list of JSON objects",
                    422,
                )
        batch, rows = await _service(
            request, provider, image_service, session
        ).inspect_batch(
            files,
            category=category,
            model_name=model_name,
            model_version=model_version,
            inference_profile=inference_profile,
            item_metadata=metadata_values,
        )
        items = [
            BatchInspectionItem(
                filename=filename,
                inspection=_response(request, row)
                if row is not None and row.status == "completed"
                else None,
                error=(
                    {
                        "code": row.error_code or "inspection_failed",
                        "message": "Inspection failed",
                        "inspection_id": row.id,
                    }
                    if row is not None and row.status != "completed"
                    else (
                        {"code": error, "message": "Inspection failed"}
                        if error
                        else None
                    )
                ),
            )
            for row, filename, error in rows
        ]
        return BatchInspectionResponse(
            batch_id=batch.id,
            status=cast(
                Literal["completed", "partially_completed", "failed"], batch.status
            ),
            total=batch.total,
            succeeded=batch.succeeded,
            failed=batch.failed,
            items=items,
        )
    finally:
        for upload in files:
            await upload.close()


@router.get("/inspections", response_model=InspectionListResponse)
def get_inspections(
    request: Request,
    session: Annotated[Session, Depends(get_session)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    category: str | None = None,
    decision: Literal["normal", "anomalous", "uncertain"] | None = None,
    model_name: str | None = None,
    batch_id: str | None = None,
    status: Literal["completed", "failed"] | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    sort_by: Literal["created_at", "anomaly_score", "latency_ms"] = "created_at",
    sort_order: Literal["asc", "desc"] = "desc",
) -> InspectionListResponse:
    if start_date and end_date and start_date > end_date:
        raise HTTPException(
            status_code=422, detail="start_date must not exceed end_date"
        )
    rows, total = list_inspections(
        session,
        offset=offset,
        limit=limit,
        category=category,
        decision=decision,
        model_name=model_name,
        batch_id=batch_id,
        status=status,
        start_date=start_date,
        end_date=end_date,
        sort_by=sort_by,
        sort_order=sort_order,
    )
    return InspectionListResponse(
        items=[_response(request, row) for row in rows],
        total=total,
        offset=offset,
        limit=limit,
    )


@router.get("/inspections/{inspection_id}", response_model=InspectionResponse)
def get_inspection(
    inspection_id: str,
    request: Request,
    session: Annotated[Session, Depends(get_session)],
) -> InspectionResponse:
    from industrialguard.api.database.models import Inspection

    row = session.get(Inspection, inspection_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Inspection not found")
    return _response(request, row)


@router.get("/inspections/{inspection_id}/image")
def get_inspection_image(
    inspection_id: str,
    request: Request,
    session: Annotated[Session, Depends(get_session)],
):
    row = _get_row(session, inspection_id)
    path = request.app.state.artifact_store.resolve(row.image_path)
    if path is None:
        raise HTTPException(status_code=404, detail="Inspection image not found")
    return FileResponse(
        path,
        media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
    )


@router.get("/inspections/{inspection_id}/anomaly-map")
def get_inspection_map(
    inspection_id: str,
    request: Request,
    session: Annotated[Session, Depends(get_session)],
):
    row = _get_row(session, inspection_id)
    path = request.app.state.artifact_store.resolve(row.anomaly_map_path)
    if path is None or row.anomaly_map is None:
        raise HTTPException(status_code=404, detail="Anomaly map not found")
    try:
        return JSONResponse(content=json.loads(path.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=404, detail="Anomaly map not found") from exc


@router.get("/inspections/{inspection_id}/report", response_model=InspectionReport)
def get_inspection_report(
    inspection_id: str,
    request: Request,
    session: Annotated[Session, Depends(get_session)],
):
    row = _get_row(session, inspection_id)
    return InspectionReport(
        inspection=_response(request, row),
        image_available=request.app.state.artifact_store.resolve(row.image_path)
        is not None,
        anomaly_map_available=request.app.state.artifact_store.resolve(
            row.anomaly_map_path
        )
        is not None,
        notes=["Synthetic provider output is not a model prediction."]
        if row.synthetic
        else [],
    )


def _get_row(session: Session, inspection_id: str):
    from industrialguard.api.database.models import Inspection

    row = session.get(Inspection, inspection_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Inspection not found")
    return row
