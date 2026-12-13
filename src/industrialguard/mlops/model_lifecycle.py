"""Integrity-checked filesystem registry for paired inference artifacts.

Checkpoint files remain at their historical paths; registry manifests refer to
them without copying or mutating them. A calibration is inseparable from that
checkpoint identity and inference profile.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")


class RegistryError(ValueError):
    """Invalid, unsafe, or unverifiable model registry entry."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configuration_fingerprint(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _inside(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise RegistryError("Artifact reference escapes the project root")
    return candidate


@dataclass(frozen=True, slots=True)
class ModelVersion:
    manifest: dict[str, Any]

    @property
    def model_name(self) -> str:
        return str(self.manifest["model_name"])

    @property
    def version(self) -> str:
        return str(self.manifest["model_version"])


class FilesystemModelRegistry:
    """Read-only resolver and immutable writer for model-version manifests."""

    def __init__(self, project_root: Path, registry_dir: Path):
        self.project_root = project_root.resolve()
        self.registry_dir = registry_dir.resolve()
        if not self.registry_dir.is_relative_to(self.project_root):
            raise RegistryError("Registry directory must be inside project root")

    def _manifest_path(self, model_name: str, version: str) -> Path:
        if not _NAME.fullmatch(model_name) or not re.fullmatch(r"[1-9][0-9]*", version):
            raise RegistryError("Invalid model name or version")
        path = (self.registry_dir / model_name / f"{version}.json").resolve()
        if not path.is_relative_to(self.registry_dir.resolve()):
            raise RegistryError("Model manifest path escapes the registry directory")
        return path

    def register(self, manifest: dict[str, Any]) -> Path:
        validate_manifest(manifest)
        self.verify_artifacts(manifest)
        path = self._manifest_path(manifest["model_name"], manifest["model_version"])
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != payload:
                raise RegistryError(
                    f"Refusing to overwrite existing version {path.name}"
                )
            return path
        # Exclusive create prevents accidental replacement of an existing version.
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
        return path

    def resolve(
        self, model_name: str, version: str, *, verify: bool = True
    ) -> ModelVersion:
        path = self._manifest_path(model_name, version)
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RegistryError(
                f"Model manifest unavailable or invalid: {path.name}"
            ) from exc
        validate_manifest(manifest)
        if verify:
            self.verify_artifacts(manifest)
        return ModelVersion(manifest)

    def verify_artifacts(self, manifest: dict[str, Any]) -> None:
        for artifact in [
            *manifest["checkpoint_artifacts"],
            manifest["calibration_artifact"],
        ]:
            path = _inside(self.project_root, artifact["path"])
            if not path.is_file():
                raise RegistryError(
                    f"Registered artifact is missing: {artifact['kind']}"
                )
            if sha256_file(path) != artifact["sha256"]:
                raise RegistryError(
                    f"Registered artifact hash mismatch: {artifact['kind']}"
                )
        calibration_path = _inside(
            self.project_root, manifest["calibration_artifact"]["path"]
        )
        try:
            calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RegistryError(
                "Calibration artifact is not valid readable JSON"
            ) from exc
        scales = manifest["inference_scales"]
        if calibration.get("category") != manifest["category"]:
            raise RegistryError("Calibration category does not match model version")
        if calibration.get("model_name") != manifest["model_name"]:
            raise RegistryError("Calibration model does not match model version")
        if calibration.get("inference_scales") != scales:
            raise RegistryError(
                "Calibration inference profile does not match model version"
            )
        if calibration.get("sample_count") != manifest["calibration_sample_count"]:
            raise RegistryError("Calibration sample count does not match model version")
        if not math.isclose(
            float(calibration.get("quantile", -1)), manifest["calibration_quantile"]
        ):
            raise RegistryError("Calibration quantile does not match model version")

    def list_versions(
        self, model_name: str, *, verify: bool = True
    ) -> list[ModelVersion]:
        if not _NAME.fullmatch(model_name):
            raise RegistryError("Invalid model name")
        folder = self.registry_dir / model_name
        if not folder.exists():
            return []
        versions = []
        for path in sorted(folder.glob("*.json"), key=lambda item: int(item.stem)):
            versions.append(self.resolve(model_name, path.stem, verify=verify))
        return versions


def validate_manifest(manifest: dict[str, Any]) -> None:
    required = {
        "schema_version",
        "model_name",
        "model_version",
        "category",
        "profile",
        "checkpoint_artifacts",
        "calibration_artifact",
        "image_size",
        "calibration_quantile",
        "calibration_sample_count",
        "inference_scales",
        "configuration",
        "configuration_fingerprint",
        "software",
        "random_seed",
        "source_execution_run_id",
        "source_mlflow_run_id",
        "lifecycle_status",
        "evaluation_designation",
        "registry_key",
        "created_at",
        "source_evaluation_run_id",
        "metric_provenance",
        "device",
    }
    if not isinstance(manifest, dict) or required - set(manifest):
        raise RegistryError(
            f"Model manifest missing required fields: {sorted(required - set(manifest)) if isinstance(manifest, dict) else 'object'}"
        )
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise RegistryError("Unsupported model manifest schema version")
    for key in ("model_name", "category"):
        if not isinstance(manifest[key], str) or not _NAME.fullmatch(manifest[key]):
            raise RegistryError(f"Invalid {key}")
    if manifest["profile"] not in {"single", "multiscale"}:
        raise RegistryError("Unsupported inference profile")
    if manifest["profile"] == "single" and manifest["inference_scales"] != [1.0]:
        raise RegistryError("Single-scale profile must use [1.0]")
    if manifest["profile"] == "multiscale" and manifest["inference_scales"] == [1.0]:
        raise RegistryError("Multiscale profile requires multiple/non-default scales")
    if manifest["image_size"] != 256 or manifest["calibration_sample_count"] < 1:
        raise RegistryError("Invalid image size or calibration sample count")
    quantile = manifest["calibration_quantile"]
    if (
        not isinstance(quantile, (int, float))
        or not math.isfinite(quantile)
        or not 0 < quantile < 1
    ):
        raise RegistryError("Calibration quantile must be finite and in (0, 1)")
    if (
        not isinstance(manifest["checkpoint_artifacts"], list)
        or not manifest["checkpoint_artifacts"]
    ):
        raise RegistryError("At least one checkpoint artifact is required")
    for artifact in [
        *manifest["checkpoint_artifacts"],
        manifest["calibration_artifact"],
    ]:
        if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str):
            raise RegistryError("Malformed artifact reference")
        if not _SHA256.fullmatch(str(artifact.get("sha256", ""))):
            raise RegistryError("Artifact SHA-256 is invalid")
    if manifest["configuration_fingerprint"] != configuration_fingerprint(
        manifest["configuration"]
    ):
        raise RegistryError("Configuration fingerprint mismatch")
    if manifest["lifecycle_status"] != "imported_existing_checkpoint":
        raise RegistryError("Unexpected lifecycle status")
    if (
        not isinstance(manifest["source_execution_run_id"], str)
        or not manifest["source_execution_run_id"]
    ):
        raise RegistryError("Source execution identity is required")
    if manifest["source_mlflow_run_id"] is not None and not isinstance(
        manifest["source_mlflow_run_id"], str
    ):
        raise RegistryError("Source MLflow run identity must be a string or null")
    if (
        manifest["evaluation_designation"]
        != "EXPLORATORY_TEST_REUSED_NOT_INDEPENDENT_VALIDATION"
    ):
        raise RegistryError("Evaluation designation must preserve Phase 11 limitations")
