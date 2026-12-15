"""Explicit MLflow helpers for Phase 3 synthetic-only experiments.

This module intentionally does not use or mutate the historical model registry
adapters. Remote access is opt-in and always goes through the project's
DagsHub-only backend configuration.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from industrialguard.mlops.tracking import configure_mlflow_backend

PHASE3_EXPERIMENT = "IndustrialGuard-Phase3-Synthetic-Baselines"
REGISTRY_NAMES = {
    "padim": "industrialguard-padim-synthetic-phase3",
    "patchcore": "industrialguard-patchcore-synthetic-phase3",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_synthetic_record(record: dict[str, Any]) -> None:
    if record.get("data_designation") != "SYNTHETIC":
        raise ValueError("Phase 3 tracking accepts SYNTHETIC records only")
    if not str(record.get("dataset_id", "")).startswith("synthetic-"):
        raise ValueError("Phase 3 tracking requires a synthetic dataset ID")
    if record.get("model_name") not in REGISTRY_NAMES:
        raise ValueError("Unsupported Phase 3 model identity")
    for field in (
        "dataset_fingerprint",
        "configuration_fingerprint",
        "checkpoint_sha256",
    ):
        digest = record.get(field)
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError(f"{field} must be a lowercase SHA-256 digest")
    if not isinstance(record.get("params"), dict):
        raise TypeError("Synthetic parameters must be a mapping")
    for key, value in record["params"].items():
        lowered = str(key).lower()
        if any(
            marker in lowered
            for marker in ("password", "token", "secret", "credential", "api_key")
        ):
            raise ValueError("Sensitive values cannot be MLflow parameters")
        if not isinstance(value, (str, int, float, bool)):
            raise TypeError("MLflow parameters must be scalar values")
        if isinstance(value, str) and (
            PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute()
        ):
            raise ValueError(
                "Personal or absolute local paths cannot be MLflow parameters"
            )
    if not isinstance(record.get("metrics"), dict):
        raise TypeError("Synthetic metrics must be a mapping")
    for key, value in record["metrics"].items():
        if not isinstance(key, str) or isinstance(value, bool):
            raise TypeError("Metric names and values must be numeric scalars")
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"Metric {key!r} must be finite")


def log_synthetic_run(
    mlflow_module: Any,
    *,
    experiment_id: str,
    record: dict[str, Any],
    artifact_files: dict[str, Path],
) -> str:
    """Log one already completed synthetic experiment and verify retrieval."""
    validate_synthetic_record(record)
    if not experiment_id:
        raise ValueError("An existing experiment ID is required")
    for name, path in artifact_files.items():
        pure = Path(name)
        if pure.is_absolute() or ".." in pure.parts or not pure.parts:
            raise ValueError("Artifact names must be safe relative paths")
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Required synthetic artifact is missing: {name}")

    params = {str(key): str(value) for key, value in record["params"].items()}
    params.update(
        {
            "data_designation": "SYNTHETIC",
            "dataset_id": record["dataset_id"],
            "dataset_fingerprint": record["dataset_fingerprint"],
            "configuration_fingerprint": record["configuration_fingerprint"],
            "dvc_lock_sha256": record["dvc_lock_sha256"],
            "model_architecture": record["model_name"],
        }
    )
    tags = {
        "industrialguard.data_designation": "SYNTHETIC",
        "industrialguard.lifecycle": "experimental_synthetic",
        "industrialguard.model_name": record["model_name"],
        "industrialguard.dataset_fingerprint": record["dataset_fingerprint"],
        "industrialguard.configuration_fingerprint": record[
            "configuration_fingerprint"
        ],
        "industrialguard.dvc_lock_sha256": record["dvc_lock_sha256"],
        "industrialguard.training_authorized_for_production": "false",
        "industrialguard.source_commit_sha": record.get("source_commit_sha")
        or "unknown",
        "industrialguard.source_worktree_dirty": (
            str(record.get("source_worktree_dirty")).lower()
            if isinstance(record.get("source_worktree_dirty"), bool)
            else "unknown"
        ),
    }
    with mlflow_module.start_run(
        experiment_id=str(experiment_id),
        run_name=f"phase3-{record['model_name']}-synthetic",
    ) as run:
        run_id = run.info.run_id
        mlflow_module.log_params(params)
        mlflow_module.log_metrics(
            {key: float(value) for key, value in record["metrics"].items()}
        )
        mlflow_module.set_tags(tags)
        client = mlflow_module.tracking.MlflowClient()
        for artifact_name, path in sorted(artifact_files.items()):
            parent = Path(artifact_name).parent.as_posix()
            client.log_artifact(
                run_id, str(path), artifact_path=None if parent == "." else parent
            )
        manifest = {
            "schema_version": 1,
            "data_designation": "SYNTHETIC",
            "model_name": record["model_name"],
            "dataset_id": record["dataset_id"],
            "dataset_fingerprint": record["dataset_fingerprint"],
            "configuration_fingerprint": record["configuration_fingerprint"],
            "dvc_lock_sha256": record["dvc_lock_sha256"],
            "source_commit_sha": record.get("source_commit_sha") or "unknown",
            "source_worktree_dirty": tags["industrialguard.source_worktree_dirty"],
            "package_sha256": record.get("package_sha256") or "unknown",
            "source_run_id": run_id,
            "checkpoint_sha256": record["checkpoint_sha256"],
            "artifact_sha256": {
                name: sha256_file(path) for name, path in sorted(artifact_files.items())
            },
        }
        mlflow_module.log_text(
            json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False),
            artifact_file="phase3_manifest.json",
        )

    client = mlflow_module.tracking.MlflowClient()
    retrieved = client.get_run(run_id)
    if retrieved.info.run_id != run_id:
        raise RuntimeError("MLflow run retrieval returned a different run")
    if retrieved.data.tags.get("industrialguard.data_designation") != "SYNTHETIC":
        raise RuntimeError("Retrieved MLflow run lost its synthetic designation")
    for key, value in params.items():
        if retrieved.data.params.get(key) != value:
            raise RuntimeError(f"Retrieved MLflow run parameter {key!r} differs")
    for key, value in record["metrics"].items():
        if retrieved.data.metrics.get(key) != float(value):
            raise RuntimeError(f"Retrieved MLflow run metric {key!r} differs")
    expected_hashes = {
        name: sha256_file(path) for name, path in sorted(artifact_files.items())
    }
    with tempfile.TemporaryDirectory(prefix="industrialguard-phase3-verify-") as tmp:
        root = Path(tmp).resolve()
        for name, expected in expected_hashes.items():
            try:
                downloaded = Path(client.download_artifacts(run_id, name, dst_path=tmp))
            except Exception as exc:  # noqa: BLE001 - redact backend-specific errors.
                raise RuntimeError(
                    f"MLflow artifact retrieval failed ({type(exc).__name__})"
                ) from None
            if (
                not downloaded.resolve().is_relative_to(root)
                or not downloaded.is_file()
            ):
                raise RuntimeError("MLflow artifact download returned an unsafe path")
            if sha256_file(downloaded) != expected:
                raise RuntimeError(
                    f"MLflow artifact {name!r} failed SHA-256 verification"
                )
    return run_id


def configure_phase3_remote(
    project_root: Path,
    mlflow_module: Any,
    *,
    initialize_experiment: bool = False,
) -> str:
    """Configure the explicit shared DagsHub experiment; never fall back local."""
    return configure_mlflow_backend(
        project_root,
        mlflow_module,
        experiment_name=PHASE3_EXPERIMENT,
        initialize_remote_experiment=initialize_experiment,
    )


def register_synthetic_model(
    client: Any, *, model_name: str, run_id: str, checkpoint_sha256: str
) -> str:
    """Create a Phase 3-only registry version without touching historic names."""
    if model_name not in REGISTRY_NAMES.values():
        raise ValueError("Refusing to register outside the Phase 3 synthetic namespace")
    if len(checkpoint_sha256) != 64 or any(
        c not in "0123456789abcdef" for c in checkpoint_sha256
    ):
        raise ValueError("checkpoint_sha256 must be a lowercase SHA-256 digest")
    matches = list(
        client.search_registered_models(filter_string=f"name = '{model_name}'")
    )
    if len(matches) > 1:
        raise RuntimeError("Phase 3 registry lookup returned duplicate model names")
    if not matches:
        client.create_registered_model(
            model_name,
            tags={
                "industrialguard.data_designation": "SYNTHETIC",
                "industrialguard.lifecycle": "experimental_synthetic",
            },
        )
    elif (getattr(matches[0], "tags", {}) or {}).get(
        "industrialguard.data_designation"
    ) != "SYNTHETIC":
        raise RuntimeError("Existing registry name is not verified as synthetic-only")
    existing_versions = list(client.search_model_versions(f"name='{model_name}'"))
    for existing in existing_versions:
        if (getattr(existing, "tags", {}) or {}).get(
            "industrialguard.data_designation"
        ) != "SYNTHETIC":
            raise RuntimeError(
                "Existing registry namespace contains a non-synthetic version"
            )
    version = client.create_model_version(
        name=model_name,
        source=f"runs:/{run_id}/model",
        run_id=run_id,
        tags={
            "industrialguard.data_designation": "SYNTHETIC",
            "industrialguard.lifecycle": "experimental_synthetic",
            "industrialguard.checkpoint_sha256": checkpoint_sha256,
            "industrialguard.production_candidate": "false",
        },
        description="Synthetic-only Phase 3 experimental model; not production approved.",
    )
    if str(getattr(version, "run_id", run_id)) != run_id:
        raise RuntimeError("Registry version is not linked to the requested source run")
    version_tags = getattr(version, "tags", {}) or {}
    if version_tags.get("industrialguard.data_designation") != "SYNTHETIC":
        raise RuntimeError(
            "Registry version did not preserve its synthetic designation"
        )
    return str(version.version)


def verify_downloaded_checkpoint(
    client: Any,
    *,
    run_id: str,
    artifact_path: str,
    expected_sha256: str,
    destination: Path,
) -> Path:
    """Download through MLflow and verify bytes before any model loader is called."""
    if Path(artifact_path).is_absolute() or ".." in Path(artifact_path).parts:
        raise ValueError("Unsafe registry artifact path")
    destination.mkdir(parents=True, exist_ok=True)
    path = Path(
        client.download_artifacts(run_id, artifact_path, dst_path=str(destination))
    )
    if not path.resolve().is_relative_to(destination.resolve()) or not path.is_file():
        raise RuntimeError("Downloaded model artifact escaped its destination")
    if sha256_file(path) != expected_sha256:
        raise RuntimeError("Downloaded synthetic checkpoint SHA-256 mismatch")
    return path


def load_verified_model_state(
    client: Any,
    model: Any,
    *,
    run_id: str,
    artifact_path: str,
    expected_sha256: str,
    destination: Path,
    map_location: str = "cpu",
) -> dict[str, Any]:
    """Verify remote checkpoint bytes before calling the model's safe loader."""
    checkpoint = verify_downloaded_checkpoint(
        client,
        run_id=run_id,
        artifact_path=artifact_path,
        expected_sha256=expected_sha256,
        destination=destination,
    )
    load_state = getattr(model, "load_state", None)
    if not callable(load_state):
        raise TypeError("Model does not implement the validated load_state contract")
    metadata = load_state(checkpoint, map_location=map_location)
    if not bool(getattr(model, "fitted", False)):
        raise RuntimeError("Loaded registry checkpoint is not in a fitted state")
    return metadata
