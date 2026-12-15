"""FastAPI application factory and centralized error handling."""

from __future__ import annotations

import logging
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from industrialguard.api.auth import get_current_principal
from industrialguard.api.config import APISettings
from industrialguard.api.database.session import (
    create_database_engine,
    create_session_factory,
    initialize_development_schema,
)
from industrialguard.api.inference.base import InferenceProvider
from industrialguard.api.inference.lifecycle_guard import RegisteredInferenceProvider
from industrialguard.api.inference.registry import create_provider
from industrialguard.api.routes import (
    health,
    inspections,
    metrics,
    models,
    predictions,
    results,
)
from industrialguard.api.schemas.common import APIError
from industrialguard.api.services.artifact_store import LocalArtifactStore
from industrialguard.api.services.image_service import ImageService
from industrialguard.api.services.inspection_service import InspectionError
from industrialguard.api.services.prediction_service import PredictionServiceError
from industrialguard.api.services.request_size_limit import RequestBodyLimitMiddleware
from industrialguard.mlops.dagshub_registry import DagsHubModelRegistry
from industrialguard.mlops.model_lifecycle import FilesystemModelRegistry

logger = logging.getLogger(__name__)


def create_app(
    *,
    settings: APISettings | None = None,
    inference_provider: InferenceProvider | None = None,
    engine: Engine | None = None,
) -> FastAPI:
    resolved_settings = settings or APISettings.from_env()
    resolved_settings.validate()
    logger.setLevel(getattr(logging, resolved_settings.log_level))
    project_root = Path.cwd().resolve()
    model_registry: DagsHubModelRegistry | FilesystemModelRegistry | None = (
        FilesystemModelRegistry(
            project_root,
            (project_root / resolved_settings.phase12_registry_dir).resolve(),
        )
        if resolved_settings.app_env == "test"
        else None
    )
    provider = inference_provider or create_provider(resolved_settings)
    if (
        inference_provider is None
        and resolved_settings.require_registered_model_for_real_inference
        and resolved_settings.inference_provider in {"padim", "patchcore", "ensemble"}
    ):
        if model_registry is None:
            model_registry = DagsHubModelRegistry(project_root)
        provider = RegisteredInferenceProvider(
            provider,
            project_root,
            registry=model_registry,
        )
    if resolved_settings.app_env == "production" and provider.provider_name == "mock":
        raise ValueError("Synthetic mock inference is not permitted in production")
    if provider.provider_name != resolved_settings.inference_provider:
        raise ValueError(
            "Injected inference provider does not match INFERENCE_PROVIDER"
        )
    resolved_engine = engine or create_database_engine(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        initialize_development_schema(resolved_engine, resolved_settings)
        yield
        resolved_engine.dispose()

    app = FastAPI(
        title="IndustrialGuard AI API",
        description=(
            "Industrial anomaly inference API. The development mock provider "
            "returns synthetic results and is not an AI model."
        ),
        version=resolved_settings.api_version,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.project_root = project_root
    app.state.engine = resolved_engine
    app.state.session_factory = create_session_factory(resolved_engine)
    app.state.inference_provider = provider
    # Filesystem registry is retained only for isolated API test fixtures. Runtime
    # development/production routes resolve the authoritative DagsHub registry.
    app.state.model_registry = model_registry
    app.state.image_service = ImageService(resolved_settings)
    app.state.artifact_store = LocalArtifactStore(
        (Path.cwd() / resolved_settings.storage_path).resolve()
    )
    app.state.unpersisted_error_count = 0
    app.state.inference_semaphore = threading.BoundedSemaphore(
        resolved_settings.max_inference_concurrency
    )
    app.state.total_requests = 0

    request_limit = (
        resolved_settings.max_image_size_mb
        * 1024
        * 1024
        * resolved_settings.max_batch_size
        + 1024 * 1024
    )
    app.add_middleware(RequestBodyLimitMiddleware, max_bytes=request_limit)

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        request.app.state.total_requests += 1
        request.state.request_id = str(uuid.uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(PredictionServiceError)
    async def prediction_error_handler(
        request: Request, exc: PredictionServiceError
    ) -> JSONResponse:
        if exc.prediction_id is None:
            request.app.state.unpersisted_error_count += 1
        body = APIError(
            error=exc.code,
            message=exc.message,
            request_id=getattr(request.state, "request_id", None),
            prediction_id=exc.prediction_id,
        )
        return JSONResponse(
            status_code=exc.status_code, content=body.model_dump(mode="json")
        )

    @app.exception_handler(InspectionError)
    async def inspection_error_handler(
        request: Request, exc: InspectionError
    ) -> JSONResponse:
        logger.warning(
            "inspection_request_failed request_id=%s inspection_id=%s code=%s",
            getattr(request.state, "request_id", "unknown"),
            exc.inspection_id or "unpersisted",
            exc.code,
        )
        if exc.inspection_id is None:
            request.app.state.unpersisted_error_count += 1
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.code,
                "message": exc.message,
                "request_id": getattr(request.state, "request_id", None),
                "inspection_id": exc.inspection_id,
            },
        )

    @app.exception_handler(SQLAlchemyError)
    async def database_error_handler(
        request: Request, exc: SQLAlchemyError
    ) -> JSONResponse:
        del exc
        request.app.state.unpersisted_error_count += 1
        logger.error(
            "database_operation_failed request_id=%s",
            getattr(request.state, "request_id", "unknown"),
        )
        body = APIError(
            error="database_unavailable",
            message="Database operation failed",
            request_id=getattr(request.state, "request_id", None),
        )
        return JSONResponse(status_code=503, content=body.model_dump(mode="json"))

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        del exc
        request.app.state.unpersisted_error_count += 1
        body = APIError(
            error="invalid_request",
            message="Request parameters or body are invalid",
            request_id=getattr(request.state, "request_id", None),
        )
        return JSONResponse(status_code=422, content=body.model_dump(mode="json"))

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "Request failed"
        body = APIError(
            error=f"http_{exc.status_code}",
            message=message,
            request_id=getattr(request.state, "request_id", None),
        )
        return JSONResponse(
            status_code=exc.status_code, content=body.model_dump(mode="json")
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        request.app.state.unpersisted_error_count += 1
        logger.error(
            "unhandled_api_error request_id=%s error_type=%s",
            getattr(request.state, "request_id", "unknown"),
            type(exc).__name__,
        )
        body = APIError(
            error="internal_server_error",
            message="An unexpected server error occurred",
            request_id=getattr(request.state, "request_id", None),
        )
        return JSONResponse(status_code=500, content=body.model_dump(mode="json"))

    router = APIRouter(prefix="/api/v1")
    router.include_router(health.router)
    router.include_router(predictions.router)
    router.include_router(results.router)
    router.include_router(models.router)
    router.include_router(metrics.router)
    router.include_router(inspections.router)
    app.include_router(router, dependencies=[Depends(get_current_principal)])
    app.include_router(health.router)
    return app


app = create_app()
