"""Available inference models."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from industrialguard.api.dependencies import get_provider
from industrialguard.api.inference.base import InferenceProvider
from industrialguard.api.schemas.model import (
    LifecycleVersionListResponse,
    LifecycleVersionResponse,
    ModelListResponse,
    ModelResponse,
)
from industrialguard.mlops.dagshub_registry import DagsHubModelRegistry
from industrialguard.mlops.model_lifecycle import RegistryError

router = APIRouter(tags=["models"])


def _registry(request: Request):
    registry = request.app.state.model_registry
    if registry is None:
        registry = DagsHubModelRegistry(request.app.state.project_root)
        request.app.state.model_registry = registry
    return registry


def _public_version(entry):
    value = entry.manifest
    return LifecycleVersionResponse(
        model_name=value["model_name"],
        version=value["model_version"],
        category=value["category"],
        profile=value["profile"],
        device=value["device"],
        lifecycle_status=value["lifecycle_status"],
        checkpoint_sha256=[item["sha256"] for item in value["checkpoint_artifacts"]],
        calibration_sha256=value["calibration_artifact"]["sha256"],
        configuration_fingerprint=value["configuration_fingerprint"],
        source_execution_run_id=value["source_execution_run_id"],
        source_mlflow_run_id=value["source_mlflow_run_id"],
        evaluation_designation=value["evaluation_designation"],
    )


@router.get("/models", response_model=ModelListResponse)
def list_models(
    provider: Annotated[InferenceProvider, Depends(get_provider)],
) -> ModelListResponse:
    models = [
        ModelResponse.model_validate(item)
        for item in provider.list_models()
        if item.available
    ]
    return ModelListResponse(items=models, total=len(models))


@router.get("/models/{model_id}", response_model=ModelResponse)
def get_model(
    model_id: str, provider: Annotated[InferenceProvider, Depends(get_provider)]
) -> ModelResponse:
    for model in provider.list_models():
        if model.model_id == model_id and model.available:
            return ModelResponse.model_validate(model)
    raise HTTPException(status_code=404, detail="Available model not found")


@router.get(
    "/models/{model_name}/versions", response_model=LifecycleVersionListResponse
)
def list_model_versions(model_name: str, request: Request):
    try:
        items = [
            _public_version(item)
            for item in _registry(request).list_versions(model_name, verify=False)
        ]
    except RegistryError as exc:
        del exc
        raise HTTPException(
            status_code=503, detail="Model registry unavailable"
        ) from None
    return LifecycleVersionListResponse(items=items, total=len(items))


@router.get(
    "/models/{model_name}/versions/{version}", response_model=LifecycleVersionResponse
)
def get_model_version(model_name: str, version: str, request: Request):
    try:
        entry = _registry(request).resolve(model_name, version, verify=True)
    except RegistryError as exc:
        if "unavailable or invalid" in str(exc):
            raise HTTPException(
                status_code=404, detail="Model version not found"
            ) from exc
        raise HTTPException(
            status_code=503, detail="Model version integrity verification failed"
        ) from exc
    return _public_version(entry)
