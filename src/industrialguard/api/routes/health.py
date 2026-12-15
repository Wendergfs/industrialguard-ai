"""Liveness and readiness routes."""

from datetime import UTC, datetime

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from industrialguard.api.database.session import check_database
from industrialguard.api.schemas.common import HealthResponse, ReadyResponse
from industrialguard.api.schemas.model import MLOpsHealthResponse
from industrialguard.mlops.dagshub_registry import DagsHubModelRegistry
from industrialguard.mlops.model_lifecycle import RegistryError

router = APIRouter(tags=["health"])


@router.get("/mlops/health", response_model=MLOpsHealthResponse)
def mlops_health(request: Request):
    settings = request.app.state.settings
    try:
        registry = request.app.state.model_registry
        if settings.app_env == "test":
            available = registry is not None
            count = (
                sum(
                    len(registry.list_versions(name, verify=False))
                    for name in ("padim", "patchcore", "ensemble")
                )
                if registry is not None
                else 0
            )
            tracking_store_available = False
        else:
            if registry is None:
                registry = DagsHubModelRegistry(request.app.state.project_root)
                request.app.state.model_registry = registry
            count = sum(
                len(registry.list_versions(name, verify=False))
                for name in ("padim", "patchcore", "ensemble")
            )
            available = True
            tracking_store_available = True
    except (RegistryError, OSError):
        count = 0
        available = False
        tracking_store_available = False
    return MLOpsHealthResponse(
        status=(
            "ok"
            if available
            and tracking_store_available
            and settings.mlflow_tracking_enabled
            else "degraded"
        ),
        tracking_backend=settings.mlflow_backend,
        tracking_enabled=settings.mlflow_tracking_enabled,
        tracking_store_available=tracking_store_available,
        registry_available=available,
        registry_version_count=count,
    )


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    database_ok = check_database(request.app.state.engine)
    provider_ok = bool(request.app.state.inference_provider.is_available())
    status = "ok" if database_ok and provider_ok else "degraded"
    return HealthResponse(
        status=status,
        version=request.app.state.settings.api_version,
        database_status="ok" if database_ok else "unavailable",
        inference_provider=request.app.state.inference_provider.provider_name,
        timestamp=datetime.now(UTC),
    )


@router.get("/ready", response_model=ReadyResponse)
def ready(request: Request):
    database_ok = check_database(request.app.state.engine)
    provider_ok = bool(request.app.state.inference_provider.is_available())
    checks = {
        "database": "ok" if database_ok else "unavailable",
        "inference_provider": "ok" if provider_ok else "unavailable",
    }
    if not database_ok or not provider_ok:
        return JSONResponse(
            status_code=503,
            content=ReadyResponse(
                status="not_ready",
                checks=checks,
                timestamp=datetime.now(UTC),
            ).model_dump(mode="json"),
        )
    return ReadyResponse(status="ready", checks=checks, timestamp=datetime.now(UTC))
