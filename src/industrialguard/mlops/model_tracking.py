"""DagsHub MLflow tracking helpers for imported model versions."""

from __future__ import annotations

import importlib
import json
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from industrialguard.mlops.tracking import configure_mlflow_backend, metric_scalars

PHASE12_EXPERIMENT = "IndustrialGuard-Phase12-Model-Lifecycle"


def configure_phase12_tracking(
    project_root: Path,
    mlflow_module=None,
    *,
    initialize_remote_experiment: bool = False,
) -> str:
    """Configure Phase 12 against the shared DagsHub tracking server."""
    if mlflow_module is None:
        mlflow_module = importlib.import_module("mlflow")
    return configure_mlflow_backend(
        project_root,
        mlflow_module,
        experiment_name=PHASE12_EXPERIMENT,
        backend="dagshub",
        initialize_remote_experiment=initialize_remote_experiment,
    )


def log_imported_version(
    mlflow_module: Any,
    *,
    manifest: dict[str, Any],
    metrics: dict[str, Any],
    manifest_path: Path,
    project_root: Path | None = None,
) -> str:
    """Log an explicitly historical import run and its verified model artifacts."""
    experiment = mlflow_module.get_experiment_by_name(PHASE12_EXPERIMENT)
    if experiment is None:
        raise RuntimeError("Phase 12 DagsHub MLflow experiment is not configured")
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
        if project_root is not None:
            _log_model_package(client, run_id, project_root, manifest)
            _verify_remote_model_package(client, run_id, manifest, manifest_path)
        client.set_tag(
            run_id,
            "industrialguard.manifest_artifact_path",
            "model_version/manifest.json",
        )
        return run_id
    with mlflow_module.start_run(
        experiment_id=experiment.experiment_id,
        run_name=manifest["registry_key"],
    ) as run:
        _log_version_parameters(mlflow_module, manifest)
        mlflow_module.set_tags(
            {
                "model_registry_key": manifest["registry_key"],
                "industrialguard.registry_key": manifest["registry_key"],
                "industrialguard.manifest_artifact_path": "model_version/manifest.json",
                "industrialguard.operation": "historical_model_import",
                "industrialguard.training_executed": "false",
                "lifecycle_status": manifest["lifecycle_status"],
                "source_mlflow_run_id": "unknown",
                "checkpoint_in_mlflow_artifacts": "false",
                "metrics_are_historical_exploratory_test_results": "true",
            }
        )
        values = metric_scalars(metrics)
        if values:
            mlflow_module.log_metrics(values)
        client.log_artifact(
            run.info.run_id, str(manifest_path), artifact_path="model_version"
        )
        if project_root is not None:
            _log_model_package(client, run.info.run_id, project_root, manifest)
            _verify_remote_model_package(
                client, run.info.run_id, manifest, manifest_path
            )
        mlflow_module.log_text(
            json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False) + "\n",
            artifact_file="historical/metrics.json",
        )
        return run.info.run_id


def _log_model_package(
    client: Any, run_id: str, project_root: Path, manifest: dict[str, Any]
) -> None:
    """Upload only manifest-referenced files after their declared hashes match."""
    root = project_root.resolve()
    artifacts = [*manifest["checkpoint_artifacts"], manifest["calibration_artifact"]]
    for artifact in artifacts:
        relative = PurePosixPath(artifact["path"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("Model artifact path is unsafe")
        source = (root / Path(*relative.parts)).resolve()
        if not source.is_relative_to(root) or not source.is_file():
            raise ValueError("A required historical model artifact is unavailable")
        from industrialguard.mlops.model_lifecycle import sha256_file

        if sha256_file(source) != artifact["sha256"]:
            raise ValueError("A historical model artifact failed SHA-256 verification")
        client.log_artifact(
            run_id,
            str(source),
            artifact_path=f"model_package/{relative.parent.as_posix()}",
        )


def _verify_remote_model_package(
    client: Any, run_id: str, manifest: dict[str, Any], manifest_path: Path
) -> None:
    """Download each uploaded file to temporary storage and verify its SHA-256."""
    from industrialguard.mlops.model_lifecycle import sha256_file

    expected = {
        f"model_package/{artifact['path']}": artifact["sha256"]
        for artifact in [
            *manifest["checkpoint_artifacts"],
            manifest["calibration_artifact"],
        ]
    }
    expected["model_version/manifest.json"] = sha256_file(manifest_path)
    with tempfile.TemporaryDirectory(
        prefix="industrialguard-remote-registry-verify-"
    ) as tmp:
        root = Path(tmp).resolve()
        for remote_path, expected_hash in expected.items():
            try:
                local = Path(
                    client.download_artifacts(run_id, remote_path, dst_path=tmp)
                )
            except Exception as exc:  # noqa: BLE001 - backend-specific SDK exception.
                raise RuntimeError(
                    "Unable to retrieve an uploaded DagsHub model artifact "
                    f"({type(exc).__name__}); credentials were omitted."
                ) from None
            if not local.resolve().is_relative_to(root) or not local.is_file():
                raise RuntimeError(
                    "Remote model artifact download returned an unsafe path"
                )
            if sha256_file(local) != expected_hash:
                raise RuntimeError("DagsHub model artifact SHA-256 verification failed")


def register_dagshub_model_version(
    mlflow_module: Any, *, manifest: dict[str, Any], run_id: str
) -> str:
    """Create or reuse a remote version while preserving historical numbering."""
    client = mlflow_module.tracking.MlflowClient()
    model_name = manifest["model_name"]
    expected_version = str(manifest["model_version"])
    hashes = ",".join(
        [item["sha256"] for item in manifest["checkpoint_artifacts"]]
        + [manifest["calibration_artifact"]["sha256"]]
    )
    versions = list(client.search_model_versions(f"name='{model_name}'"))
    for item in versions:
        tags = getattr(item, "tags", {}) or {}
        if tags.get("industrialguard.registry_key") == manifest["registry_key"]:
            if (
                str(getattr(item, "version", "")) != expected_version
                or tags.get("industrialguard.artifact_sha256") != hashes
            ):
                raise RuntimeError(
                    "Existing remote registry entry conflicts with historical artifacts"
                )
            return expected_version
    next_version = str(max((int(item.version) for item in versions), default=0) + 1)
    if next_version != expected_version:
        raise RuntimeError(
            f"Remote {model_name} next version is {next_version}; expected "
            f"{expected_version}. Refusing to renumber historical models."
        )
    if not versions:
        try:
            client.create_registered_model(model_name)
        except Exception:  # noqa: BLE001 - MLflow client uses backend-specific errors.
            # Existing model names are okay; other failures surface when creation fails.
            client.get_registered_model(model_name)
    try:
        created = client.create_model_version(
            name=model_name,
            source=f"runs:/{run_id}/model_package",
            run_id=run_id,
            tags={
                "industrialguard.registry_key": manifest["registry_key"],
                "industrialguard.artifact_sha256": hashes,
                "industrialguard.manifest_artifact_path": "model_version/manifest.json",
                "industrialguard.operation": "historical_model_import",
                "industrialguard.training_executed": "false",
            },
        )
    except Exception:  # noqa: BLE001 - redact varying MLflow backend exceptions.
        raise RuntimeError(
            "DagsHub model-version registration failed; no local fallback was attempted"
        ) from None
    if str(created.version) != expected_version:
        raise RuntimeError("DagsHub assigned an unexpected historical model version")
    wait = getattr(client, "wait_until_model_version_ready", None)
    if callable(wait):
        wait(model_name, expected_version)
    return expected_version


def preflight_dagshub_registry_migration(
    mlflow_module: Any, manifests: list[dict[str, Any]]
) -> None:
    """Verify all remote version slots before creating any migration runs."""
    client = mlflow_module.tracking.MlflowClient()
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for manifest in manifests:
        hashes = ",".join(
            [item["sha256"] for item in manifest["checkpoint_artifacts"]]
            + [manifest["calibration_artifact"]["sha256"]]
        )
        by_model.setdefault(manifest["model_name"], {})[manifest["model_version"]] = {
            "key": manifest["registry_key"],
            "hashes": hashes,
        }
    for model_name, expected in by_model.items():
        remote = list(client.search_model_versions(f"name='{model_name}'"))
        indexed = {str(item.version): item for item in remote}
        if len(indexed) != len(remote):
            raise RuntimeError(f"Remote registry has duplicate {model_name} versions")
        for version, item in indexed.items():
            wanted = expected.get(version)
            tags = getattr(item, "tags", {}) or {}
            if (
                wanted is None
                or tags.get("industrialguard.registry_key") != wanted["key"]
            ):
                raise RuntimeError(
                    f"Remote {model_name} version {version} conflicts with the historical catalog"
                )
            if tags.get("industrialguard.artifact_sha256") != wanted["hashes"]:
                raise RuntimeError(
                    f"Remote {model_name} version {version} has different artifact hashes"
                )
        highest = max((int(version) for version in indexed), default=0)
        missing = sorted(int(version) for version in expected if version not in indexed)
        if missing and missing != list(range(highest + 1, max(missing) + 1)):
            raise RuntimeError(
                f"Remote {model_name} has a version gap; migration cannot preserve numbering"
            )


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
