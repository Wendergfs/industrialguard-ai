"""Environment-backed API configuration with explicit database modes."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class APISettings:
    app_env: str = "development"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    database_url: str | None = None
    inference_provider: str = "mock"
    authentication_enabled: bool = False
    max_image_size_mb: int = 10
    max_batch_size: int = 8
    max_inference_concurrency: int = 1
    max_image_dimension: int = 4096
    image_size: int = 256
    storage_path: Path = Path(".cache/industrialguard/api")
    upload_retention_hours: int = 0
    log_level: str = "INFO"
    api_version: str = "0.1.0"
    phase11_artifact_root: Path = Path(
        "reports/phase10/phase10_8/runs/phase10-8-20261213T150230Z-707415a8"
    )
    phase11_calibration_root: Path = Path("reports/phase11/calibration/v2")
    phase11_ensemble_config: Path = Path("configs/inference/phase11_ensemble.json")
    phase11_scales: tuple[float, ...] = (1.0,)
    phase11_uncertainty_margin: float = 0.5
    phase11_minimum_region_area: int = 1
    phase11_max_loaded_models: int = 2
    phase12_registry_dir: Path = Path("reports/phase12/model_registry")
    mlflow_backend: str = "dagshub"
    mlflow_tracking_uri: str = "https://dagshub.com/Wendergfs/industrialguard-ai.mlflow"
    mlflow_credentials_configured: bool = False
    mlflow_tracking_enabled: bool = True
    require_registered_model_for_real_inference: bool = True

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> APISettings:
        env = os.environ if environ is None else environ
        settings = cls(
            app_env=env.get("APP_ENV", "development").strip().lower(),
            api_host=env.get("API_HOST", "127.0.0.1").strip(),
            api_port=_int_env(env, "API_PORT", 8000),
            database_url=env.get("DATABASE_URL") or None,
            inference_provider=env.get("INFERENCE_PROVIDER", "mock").strip().lower(),
            authentication_enabled=env.get("AUTHENTICATION_ENABLED", "false")
            .strip()
            .lower()
            in {"1", "true", "yes"},
            max_image_size_mb=_int_env(env, "MAX_IMAGE_SIZE_MB", 10),
            max_batch_size=_int_env(env, "MAX_BATCH_SIZE", 8),
            max_inference_concurrency=_int_env(env, "MAX_INFERENCE_CONCURRENCY", 1),
            max_image_dimension=_int_env(env, "MAX_IMAGE_DIMENSION", 4096),
            image_size=_int_env(env, "IMAGE_SIZE", 256),
            storage_path=Path(env.get("STORAGE_PATH", ".cache/industrialguard/api")),
            upload_retention_hours=_int_env(env, "UPLOAD_RETENTION_HOURS", 0),
            log_level=env.get("LOG_LEVEL", "INFO").strip().upper(),
            api_version=env.get("API_VERSION", "0.1.0").strip(),
            phase11_artifact_root=Path(
                env.get(
                    "PHASE11_ARTIFACT_ROOT",
                    "reports/phase10/phase10_8/runs/phase10-8-20261213T150230Z-707415a8",
                )
            ),
            phase11_calibration_root=Path(
                env.get("PHASE11_CALIBRATION_ROOT", "reports/phase11/calibration/v2")
            ),
            phase11_ensemble_config=Path(
                env.get(
                    "PHASE11_ENSEMBLE_CONFIG", "configs/inference/phase11_ensemble.json"
                )
            ),
            phase11_scales=_scale_env(env.get("PHASE11_INFERENCE_SCALES", "1.0")),
            phase11_uncertainty_margin=_float_env(
                env, "PHASE11_UNCERTAINTY_MARGIN", 0.5
            ),
            phase11_minimum_region_area=_int_env(env, "PHASE11_MINIMUM_REGION_AREA", 1),
            phase11_max_loaded_models=_int_env(env, "PHASE11_MAX_LOADED_MODELS", 2),
            phase12_registry_dir=Path(
                env.get("PHASE12_MODEL_REGISTRY", "reports/phase12/model_registry")
            ),
            mlflow_backend=env.get("INDUSTRIALGUARD_MLFLOW_BACKEND", "dagshub")
            .strip()
            .lower(),
            # API tests may run beside a separate MLflow SQLite fixture; never
            # inherit that test client's process-global URI into API settings.
            mlflow_tracking_uri=(
                "https://dagshub.com/Wendergfs/industrialguard-ai.mlflow"
                if env.get("APP_ENV", "development").strip().lower() == "test"
                else env.get(
                    "MLFLOW_TRACKING_URI",
                    "https://dagshub.com/Wendergfs/industrialguard-ai.mlflow",
                ).strip()
            ),
            mlflow_credentials_configured=bool(
                env.get("MLFLOW_TRACKING_USERNAME", "").strip()
                and env.get("MLFLOW_TRACKING_PASSWORD", "").strip()
            ),
            mlflow_tracking_enabled=env.get("PHASE12_MLFLOW_TRACKING_ENABLED", "true")
            .strip()
            .lower()
            in {"1", "true", "yes"},
            require_registered_model_for_real_inference=env.get(
                "PHASE12_REQUIRE_REGISTERED_MODEL", "true"
            )
            .strip()
            .lower()
            in {"1", "true", "yes"},
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.app_env not in {"development", "test", "production"}:
            raise ValueError("APP_ENV must be development, test, or production")
        if not self.api_host or not 1 <= self.api_port <= 65535:
            raise ValueError("API_HOST and API_PORT are invalid")
        if self.mlflow_backend != "dagshub":
            raise ValueError("DagsHub is the only supported MLflow backend")
        if (
            self.mlflow_tracking_uri
            != "https://dagshub.com/Wendergfs/industrialguard-ai.mlflow"
        ):
            raise ValueError(
                "MLFLOW_TRACKING_URI must use the configured DagsHub endpoint"
            )
        if not self.mlflow_tracking_enabled:
            raise ValueError("MLflow tracking cannot be disabled; DagsHub is required")
        for name in (
            "max_image_size_mb",
            "max_batch_size",
            "max_inference_concurrency",
            "max_image_dimension",
            "image_size",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.upload_retention_hours != 0:
            raise ValueError(
                "Uploads are processed in memory and not retained; "
                "UPLOAD_RETENTION_HOURS must remain 0"
            )
        if self.log_level not in {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}:
            raise ValueError("LOG_LEVEL is invalid")
        if self.inference_provider not in {
            "mock",
            "pytorch",
            "onnx",
            "padim",
            "patchcore",
            "ensemble",
        }:
            raise ValueError(
                "INFERENCE_PROVIDER must be mock, pytorch, onnx, padim, patchcore, or ensemble"
            )
        if (
            self.inference_provider in {"padim", "patchcore", "ensemble"}
            and not self.require_registered_model_for_real_inference
        ):
            raise ValueError(
                "Real Phase 11 inference requires Phase 12 registered-model verification"
            )
        if (
            self.phase11_uncertainty_margin < 0
            or self.phase11_minimum_region_area < 1
            or self.phase11_max_loaded_models < 2
        ):
            raise ValueError(
                "Phase 11 inference limits and uncertainty margin are invalid"
            )
        if self.app_env == "production":
            if not self.database_url:
                raise ValueError("DATABASE_URL is required in production")
            if not self.database_url.startswith(
                ("postgresql://", "postgresql+psycopg://")
            ):
                raise ValueError("Production DATABASE_URL must use PostgreSQL")
            if self.inference_provider == "mock":
                raise ValueError(
                    "The synthetic mock provider is disabled in production"
                )
            if not self.mlflow_credentials_configured:
                raise ValueError(
                    "DagsHub MLflow credentials are required in production"
                )

    @property
    def effective_database_url(self) -> str:
        """Resolve SQLite only for explicit development/test modes."""
        self.validate()
        if self.database_url:
            if self.database_url.startswith("postgresql://"):
                return self.database_url.replace(
                    "postgresql://", "postgresql+psycopg://", 1
                )
            return self.database_url
        if self.app_env == "production":
            raise ValueError("DATABASE_URL is required in production")
        path = (self.storage_path / "predictions.sqlite3").resolve().as_posix()
        return f"sqlite:///{path}"


def _int_env(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _float_env(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _scale_env(raw: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in raw.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError(
            "PHASE11_INFERENCE_SCALES must be comma-separated numbers"
        ) from exc
    if not values or any(value <= 0 or not math.isfinite(value) for value in values):
        raise ValueError("PHASE11_INFERENCE_SCALES must contain finite positive values")
    if len(set(values)) != len(values):
        raise ValueError("PHASE11_INFERENCE_SCALES cannot contain duplicates")
    return values
