"""Single and batch image prediction endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from sqlalchemy.orm import Session

from industrialguard.api.dependencies import (
    get_image_service,
    get_provider,
    get_session,
)
from industrialguard.api.inference.base import InferenceProvider
from industrialguard.api.schemas.prediction import (
    BatchPredictionItem,
    BatchPredictionResponse,
    PredictionResponse,
)
from industrialguard.api.services.image_service import ImageService
from industrialguard.api.services.prediction_service import (
    PredictionService,
    PredictionServiceError,
)

router = APIRouter(tags=["predictions"])


def _service(
    provider: InferenceProvider, image_service: ImageService, session: Session
) -> PredictionService:
    return PredictionService(provider, image_service, session)


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    file: Annotated[UploadFile, File(description="Industrial image file")],
    provider: Annotated[InferenceProvider, Depends(get_provider)],
    image_service: Annotated[ImageService, Depends(get_image_service)],
    session: Annotated[Session, Depends(get_session)],
    category: Annotated[str | None, Form()] = None,
) -> PredictionResponse:
    try:
        row = await _service(provider, image_service, session).predict_upload(
            file, category=category
        )
        return PredictionResponse.model_validate(row)
    finally:
        await file.close()


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    request: Request,
    files: Annotated[list[UploadFile], File(description="Images to process")],
    provider: Annotated[InferenceProvider, Depends(get_provider)],
    image_service: Annotated[ImageService, Depends(get_image_service)],
    session: Annotated[Session, Depends(get_session)],
    category: Annotated[str | None, Form()] = None,
) -> BatchPredictionResponse:
    settings = image_service.settings
    if not files:
        raise PredictionServiceError(
            "empty_batch", "At least one image is required", 422
        )
    if len(files) > settings.max_batch_size:
        raise PredictionServiceError(
            "batch_too_large",
            f"Batch exceeds the configured limit of {settings.max_batch_size}",
            413,
        )
    service = _service(provider, image_service, session)
    results: list[BatchPredictionItem] = []
    for upload in files:
        try:
            row = await service.predict_upload(upload, category=category)
            results.append(
                BatchPredictionItem(
                    filename=row.filename,
                    prediction=PredictionResponse.model_validate(row),
                )
            )
        except PredictionServiceError as exc:
            if exc.prediction_id is None:
                request.app.state.unpersisted_error_count += 1
            results.append(
                BatchPredictionItem(
                    filename=(upload.filename or "upload")
                    .replace("\\", "/")
                    .split("/")[-1][:255],
                    error={
                        "code": exc.code,
                        "message": exc.message,
                        **(
                            {"prediction_id": exc.prediction_id}
                            if exc.prediction_id
                            else {}
                        ),
                    },
                )
            )
        finally:
            await upload.close()
    successful = sum(item.prediction is not None for item in results)
    return BatchPredictionResponse(
        results=results,
        total=len(results),
        successful=successful,
        failed=len(results) - successful,
    )
