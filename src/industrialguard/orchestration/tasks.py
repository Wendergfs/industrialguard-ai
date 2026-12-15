"""Prefect tasks coordinating existing dataset, DVC, and MLflow modules."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml
from prefect import task

from industrialguard.benchmarking.synthetic_scope import SyntheticExperimentScope
from industrialguard.experiments.phase2_synthetic_pipeline import SYNTHETIC_ID
from industrialguard.mlops.synthetic_tracking import sha256_file

LOGGER = logging.getLogger("industrialguard.orchestration")
TARGETS = {
    "phase2": ("export",),
    "phase3": ("phase3_synthetic_baselines",),
    "full": ("export", "phase3_synthetic_baselines"),
}


class DvcExecutionError(RuntimeError):
    """A failed DVC invocation retaining its command result for the flow report."""

    def __init__(self, result: dict[str, Any]):
        self.result = result
        super().__init__(
            f"DVC repro failed with exit code {result['exit_code']}: "
            f"{result['stderr'] or result['stdout']}"
        )


def _load_params(project_root: Path, params_file: Path) -> dict[str, Any]:
    path = params_file if params_file.is_absolute() else project_root / params_file
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("Workflow params must be a YAML mapping")
    return payload


@task(name="validate-synthetic-configuration", retries=0, timeout_seconds=60)
def validate_synthetic_configuration(
    project_root: Path, params_file: Path, mode: str
) -> dict[str, Any]:
    """Validate the only permitted workflow scopes before invoking DVC."""
    root = project_root.resolve()
    if mode not in TARGETS:
        raise ValueError("mode must be phase2, phase3, or full")
    params = _load_params(root, params_file)
    if params.get("evaluation", {}).get("designation") != "SYNTHETIC":
        raise PermissionError("Only SYNTHETIC evaluation designation is allowed")
    dataset_id = SYNTHETIC_ID
    if not dataset_id.startswith("synthetic-"):
        raise PermissionError("The configured dataset identity is not synthetic")
    if any(word in dataset_id.lower() for word in ("mpdd", "mvtec")):
        raise PermissionError("MPDD and MVTec are prohibited by this flow")
    tracking = params.get("phase3", {}).get("tracking", {})
    if not isinstance(tracking.get("enabled", False), bool):
        raise TypeError("phase3.tracking.enabled must be a YAML boolean")
    if not isinstance(tracking.get("initialize_remote_experiment", False), bool):
        raise TypeError(
            "phase3.tracking.initialize_remote_experiment must be a YAML boolean"
        )
    forbidden_key_markers = (
        "bypass",
        "skip_governance",
        "unsafe",
        "allow_real_data",
        "authorization_override",
        "disable_governance",
    )

    def reject_bypass_flags(value: Any, prefix: str = "") -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                name = str(key).lower()
                if any(marker in name for marker in forbidden_key_markers):
                    raise PermissionError(
                        f"Legacy authorization bypass option is forbidden: {prefix}{key}"
                    )
                reject_bypass_flags(child, f"{prefix}{key}.")
        elif isinstance(value, list):
            for child in value:
                reject_bypass_flags(child, prefix)

    reject_bypass_flags(params)
    configured_dataset = params.get("dataset_id")
    if configured_dataset is not None and configured_dataset != SYNTHETIC_ID:
        raise PermissionError("Configured dataset ID is not the synthetic fixture")
    forbidden_dataset_values = ("mpdd", "mvtec")

    def reject_real_dataset_names(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if any(name in str(key).lower() for name in forbidden_dataset_values):
                    raise PermissionError("MPDD and MVTec are prohibited by this flow")
                reject_real_dataset_names(child)
        elif isinstance(value, list):
            for child in value:
                reject_real_dataset_names(child)
        elif isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in forbidden_dataset_values or normalized.startswith(
                ("mpdd-", "mvtec-")
            ):
                raise PermissionError("MPDD and MVTec are prohibited by this flow")

    reject_real_dataset_names(params)
    LOGGER.info("Validated synthetic workflow configuration for mode=%s", mode)
    return {
        "mode": mode,
        "dataset_id": dataset_id,
        "data_designation": "SYNTHETIC",
        "tracking_enabled": tracking.get("enabled", False),
        "targets": list(TARGETS[mode]),
    }


@task(name="validate-synthetic-dataset-scope", retries=0, timeout_seconds=60)
def validate_synthetic_dataset_scope(
    project_root: Path, *, required: bool
) -> dict[str, Any]:
    """Bind the generated manifests with the existing synthetic scope validator."""
    root = project_root.resolve()
    source = root / ".cache/phase2_synthetic/raw/dataset_manifest.json"
    prepared = root / ".cache/phase2_synthetic/prepared/prepared_manifest.json"
    if not source.is_file() or not prepared.is_file():
        if required:
            raise FileNotFoundError(
                "Generated synthetic source/prepared manifests are missing"
            )
        return {"status": "not_materialized_yet", "dataset_id": SYNTHETIC_ID}
    source_manifest = json.loads(source.read_text(encoding="utf-8"))
    if source_manifest.get("data_designation") != "SYNTHETIC":
        raise PermissionError("Source manifest is not explicitly designated SYNTHETIC")
    if source_manifest.get("dataset_id") != SYNTHETIC_ID:
        raise PermissionError("Source manifest has an unauthorized dataset identity")
    scope = SyntheticExperimentScope.from_manifests(source, prepared)
    scope.verify_current()
    split_counts = {
        split: len(scope.records_by_split.get(split, []))
        for split in ("train", "calibration", "test")
    }
    if not split_counts["train"] or not split_counts["calibration"]:
        raise PermissionError(
            "Synthetic TRAIN and CALIBRATION scopes must be non-empty"
        )
    return {
        "status": "validated",
        "dataset_id": scope.dataset_id,
        "dataset_fingerprint": scope.source_fingerprint,
        "split_counts": split_counts,
        "data_designation": "SYNTHETIC",
    }


@task(name="run-local-dvc-pipeline", retries=0, timeout_seconds=7200)
def run_dvc_pipeline(project_root: Path, targets: list[str]) -> dict[str, Any]:
    """Run only allow-listed local `dvc repro` targets; never remote DVC commands."""
    root = project_root.resolve()
    allowed = set(TARGETS["phase2"] + TARGETS["phase3"])
    if not targets or any(target not in allowed for target in targets):
        raise ValueError("DVC targets are not in the synthetic allow-list")
    command = [sys.executable, "-m", "dvc", "repro", *targets]
    # Keep the actual invocation private to this process. Reports should be
    # portable and must not capture a machine-specific interpreter path.
    reported_command = ["python", "-m", "dvc", "repro", *targets]
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            timeout=7100,
            check=False,
        )
        result = {
            "command": reported_command,
            "exit_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "duration_seconds": time.perf_counter() - started,
        }
    except subprocess.TimeoutExpired as exc:
        result = {
            "command": reported_command,
            "exit_code": None,
            "stdout": _text(exc.stdout),
            "stderr": _text(exc.stderr) + "\nDVC command timed out.",
            "duration_seconds": time.perf_counter() - started,
            "timed_out": True,
        }
        raise DvcExecutionError(result) from exc
    LOGGER.info("DVC repro finished with exit_code=%s", result["exit_code"])
    if result["exit_code"] != 0:
        raise DvcExecutionError(result)
    return result


def _text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def _verify_checksum_manifest(directory: Path, manifest_path: Path) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("data_designation") != "SYNTHETIC":
        raise PermissionError(f"Artifact manifest is not synthetic: {manifest_path}")
    if manifest.get("algorithm") != "SHA-256" or not isinstance(
        manifest.get("files"), dict
    ):
        raise ValueError(f"Artifact checksum manifest is malformed: {manifest_path}")
    for relative, expected in manifest["files"].items():
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise FileNotFoundError(
                f"Required workflow artifact is missing: {relative}"
            )
        digest = sha256_file(path)
        if digest != expected:
            raise ValueError(f"SHA-256 mismatch for workflow artifact: {relative}")
    return len(manifest["files"])


@task(name="verify-workflow-artifacts", retries=0, timeout_seconds=300)
def verify_workflow_artifacts(
    project_root: Path, mode: str, tracking_enabled: bool = False
) -> dict[str, Any]:
    """Validate DVC-generated manifests and checkpoints without mutating outputs."""
    root = project_root.resolve()
    verified: dict[str, Any] = {"data_designation": "SYNTHETIC", "artifacts": {}}
    if mode in {"phase2", "full"}:
        directory = root / ".cache/phase2_synthetic/export"
        manifest_path = directory / "checksums.json"
        verified["artifacts"]["phase2"] = {
            "directory": directory.relative_to(root).as_posix(),
            "verified_file_count": _verify_checksum_manifest(directory, manifest_path),
        }
    if mode in {"phase3", "full"}:
        base = root / ".cache/phase3_synthetic"
        status_path = base / "phase3_status.json"
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("data_designation") != "SYNTHETIC":
            raise PermissionError("Phase 3 output is not SYNTHETIC")
        if status.get("tracking_enabled") is not tracking_enabled:
            raise RuntimeError("Phase 3 tracking state differs from effective config")
        for model in ("padim", "patchcore"):
            directory = base / model
            count = _verify_checksum_manifest(directory, directory / "checksums.json")
            reproducibility = json.loads(
                (directory / "reproducibility.json").read_text(encoding="utf-8")
            )
            if reproducibility.get("data_designation") != "SYNTHETIC":
                raise PermissionError(f"{model} checkpoint metadata is not synthetic")
            checkpoint = directory / "model.pt"
            checkpoint_hash = sha256_file(checkpoint)
            if checkpoint_hash != reproducibility.get("checkpoint_sha256"):
                raise ValueError(f"{model} checkpoint fingerprint mismatch")
            verified["artifacts"][model] = {
                "directory": directory.relative_to(root).as_posix(),
                "verified_file_count": count,
                "checkpoint_sha256": checkpoint_hash,
                "checkpoint_round_trip_prediction_equal": reproducibility.get(
                    "checkpoint_round_trip_prediction_equal"
                ),
            }
    return verified


@task(name="verify-local-dvc-state", retries=0, timeout_seconds=120)
def verify_local_dvc_state(project_root: Path) -> dict[str, Any]:
    """Run local `dvc status`; this does not query or contact a DVC remote."""
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-m", "dvc", "status"],
        cwd=project_root.resolve(),
        capture_output=True,
        text=True,
        timeout=110,
        check=False,
    )
    result = {
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "duration_seconds": time.perf_counter() - started,
    }
    if completed.returncode != 0:
        raise RuntimeError(
            f"Local DVC status failed ({completed.returncode}): "
            f"{completed.stderr or completed.stdout}"
        )
    if "up to date" not in completed.stdout.lower():
        raise RuntimeError(
            "Local DVC status reports changed or untracked pipeline state: "
            f"{completed.stdout or completed.stderr}"
        )
    return result


@task(name="verify-mlflow-outcome", retries=0, timeout_seconds=60)
def verify_mlflow_outcome(project_root: Path, tracking_enabled: bool) -> dict[str, Any]:
    """Consume the existing Phase 3 stage result; never create a second MLflow run."""
    if not tracking_enabled:
        return {"status": "disabled", "runs": 0, "registry_versions": 0}
    path = project_root / ".cache/phase3_synthetic/phase3_status.json"
    if not path.is_file():
        raise FileNotFoundError("Phase 3 MLflow status artifact is missing")
    status = json.loads(path.read_text(encoding="utf-8"))
    if (
        status.get("tracking_enabled") is not True
        or status.get("tracking_status") != "completed"
    ):
        raise RuntimeError("Phase 3 tracking was requested but did not complete")
    models = status.get("models", [])
    if len(models) != 2 or any(
        not item.get("mlflow_run_id") or not item.get("registry_version")
        for item in models
    ):
        raise RuntimeError("Phase 3 run/registry retrieval was incomplete")
    return {
        "status": "completed_and_verified_by_phase3_stage",
        "runs": len(models),
        "registry_versions": len(models),
        "run_ids": [item["mlflow_run_id"] for item in models],
    }


@task(name="write-workflow-report", retries=0, timeout_seconds=60)
def write_workflow_report(
    project_root: Path, report: dict[str, Any], report_name: str
) -> str:
    """Write an append-only, unique workflow report; existing reports are retained."""
    root = project_root.resolve()
    configured_directory = Path(
        os.environ.get("INDUSTRIALGUARD_REPORT_DIR", "reports/experiments/phase4")
    )
    directory = (
        configured_directory
        if configured_directory.is_absolute()
        else root / configured_directory
    ).resolve()
    if not directory.is_relative_to(root):
        raise ValueError("Workflow report directory must remain inside project root")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / report_name
    if path.exists():
        raise FileExistsError("Refusing to overwrite an existing Phase 4 report")
    path.write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Workflow report written: %s", path.relative_to(root).as_posix())
    return path.relative_to(root).as_posix()
