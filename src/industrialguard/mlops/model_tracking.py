"""Explicit local MLflow tracking for imported model versions."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

from industrialguard.mlops.tracking import configure_mlflow_backend, metric_scalars

PHASE12_EXPERIMENT = "IndustrialGuard-Phase12-Model-Lifecycle"


def configure_phase12_tracking(project_root: Path, mlflow_module=None) -> str:
    """Configure the isolated Phase 12 SQLite store; never selects remote tracking."""
    if mlflow_module is None:
        mlflow_module = importlib.import_module("mlflow")
    return configure_mlflow_backend(
        project_root / "reports" / "phase12" / "mlflow_store",
        mlflow_module,
        experiment_name=PHASE12_EXPERIMENT,
        backend="local",
    )


def log_imported_version(
    mlflow_module: Any,
    *,
    manifest: dict[str, Any],
    metrics: dict[str, Any],
    manifest_path: Path,
) -> str:
    """Log a model-version metadata run without copying large checkpoints."""
    experiment = mlflow_module.get_experiment_by_name(PHASE12_EXPERIMENT)
    if experiment is None:
        raise RuntimeError("Phase 12 local MLflow experiment is not configured")
    client = mlflow_module.tracking.MlflowClient()
    existing = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.model_registry_key = '{manifest['registry_key']}'",
        max_results=2,
    )
    if existing:
        run_id = existing[0].info.run_id
        _log_version_parameters(mlflow_module, manifest, existing_run=existing[0])
        client.log_artifact(run_id, str(manifest_path), artifact_path="model_version")
        return run_id
    with mlflow_module.start_run(
        experiment_id=experiment.experiment_id,
        run_name=manifest["registry_key"],
    ) as run:
        _log_version_parameters(mlflow_module, manifest)
        mlflow_module.set_tags(
            {
                "model_registry_key": manifest["registry_key"],
                "lifecycle_status": manifest["lifecycle_status"],
                "source_mlflow_run_id": "unknown",
                "checkpoint_in_mlflow_artifacts": "false",
                "metrics_are_historical_exploratory_test_results": "true",
            }
        )
        values = metric_scalars(metrics)
        if values:
            mlflow_module.log_metrics(values)
        mlflow_module.log_artifact(str(manifest_path), artifact_path="model_version")
        mlflow_module.log_text(
            json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n",
            artifact_file="historical/metrics.json",
        )
        return run.info.run_id


def _log_version_parameters(
    mlflow_module: Any, manifest: dict[str, Any], existing_run=None
) -> None:
    configuration = manifest.get("configuration", {})
    model_configs = configuration.get("model_config", {})
    params = {
        "model_name": manifest["model_name"],
        "model_version": manifest["model_version"],
        "model_architecture": manifest["model_name"],
        "category": manifest["category"],
        "inference_profile": manifest["profile"],
        "image_size": manifest["image_size"],
        "calibration_quantile": manifest["calibration_quantile"],
        "calibration_sample_count": manifest["calibration_sample_count"],
        "random_seed": manifest["random_seed"],
        "device": manifest.get("device", "unknown"),
        "checkpoint_sha256": ",".join(
            item["sha256"] for item in manifest["checkpoint_artifacts"]
        ),
        "calibration_sha256": manifest["calibration_artifact"]["sha256"],
        "configuration_fingerprint": manifest["configuration_fingerprint"],
        "source_execution_run_id": manifest["source_execution_run_id"],
        "evaluation_designation": manifest["evaluation_designation"],
        "inference_scales": json.dumps(
            manifest["inference_scales"], separators=(",", ":")
        ),
        "dataset_fingerprint": configuration.get("dataset_fingerprint", "unknown"),
    }
    for model_name, config in model_configs.items():
        if not isinstance(config, dict):
            continue
        for key in (
            "backbone",
            "feature_dim",
            "patch_batch_size",
            "smoothing_sigma",
            "covariance_epsilon",
            "pretrained",
            "pretrained_weights",
        ):
            if key in config:
                value = config[key]
                params[f"{model_name}_{key}"] = (
                    str(value) if isinstance(value, (dict, list)) else value
                )
    if existing_run is not None:
        for key, value in params.items():
            if key in existing_run.data.params and existing_run.data.params[key] != str(
                value
            ):
                raise RuntimeError(
                    f"Existing MLflow run has conflicting parameter {key}"
                )
        missing = {
            key: value
            for key, value in params.items()
            if key not in existing_run.data.params
        }
        if missing:
            client = mlflow_module.tracking.MlflowClient()
            for key, value in missing.items():
                client.log_param(existing_run.info.run_id, key, value)
    else:
        mlflow_module.log_params(params)
