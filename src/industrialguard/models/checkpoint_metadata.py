"""Shared metadata envelope for otherwise model-specific checkpoints."""

from __future__ import annotations

import json
import math
import platform
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

CHECKPOINT_METADATA_SCHEMA_NAME = "industrialguard.checkpoint_metadata"
CHECKPOINT_METADATA_SCHEMA_VERSION = 1
CHECKPOINT_METADATA_KEY = "industrialguard_checkpoint_metadata"


def _json_value(value: Any, *, path: str = "metadata") -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        if isinstance(value, str) and (
            (
                len(value) >= 3
                and value[0].isalpha()
                and value[1] == ":"
                and value[2] in "\\/"
            )
            or value.startswith(("\\\\", "/"))
        ):
            raise ValueError(f"{path} cannot contain an absolute local path")
        return value
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{path} contains a non-finite number")
        return number
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise TypeError(f"{path} cannot contain tensor payloads")
        return _json_value(value.detach().cpu().item(), path=path)
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError(f"{path} mapping keys must be strings")
        if any(
            any(
                marker in key.lower()
                for marker in ("password", "token", "secret", "credential")
            )
            for key in value
        ):
            raise ValueError(f"{path} contains a credential-like field name")
        return {
            key: _json_value(item, path=f"{path}.{key}") for key, item in value.items()
        }
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise TypeError(f"{path} cannot contain array payloads")
        return _json_value(value.item(), path=path)
    if isinstance(value, (tuple, list)):
        return [_json_value(item, path=path) for item in value]
    raise TypeError(f"{path} has unsupported value type {type(value).__name__}")


def serialize_checkpoint_metadata(metadata: Mapping[str, Any]) -> str:
    """Return canonical strict JSON for a metadata envelope."""
    return json.dumps(_json_value(metadata), indent=2, sort_keys=True, allow_nan=False)


def build_checkpoint_metadata(
    model_name: str, configuration: Mapping[str, Any]
) -> dict[str, Any]:
    """Build shared descriptive metadata without inventing unavailable values."""
    config = _json_value(configuration, path="configuration")
    if not isinstance(config, dict):
        raise TypeError("Checkpoint configuration must be a mapping")
    if model_name not in {"padim", "patchcore", "efficientad"}:
        raise ValueError(f"Unsupported checkpoint model identity: {model_name!r}")
    backbone = config.get("backbone_name", config.get("backbone"))
    if not isinstance(backbone, str):
        backbone = None
    backbone_weights: dict[str, Any] | None = None
    if isinstance(config.get("pretrained"), bool):
        backbone_weights = {"pretrained": config["pretrained"]}
    elif isinstance(config.get("teacher_checkpoint_sha256"), str):
        backbone_weights = {
            "teacher_checkpoint_sha256": config["teacher_checkpoint_sha256"]
        }
    calibration = config.get("map_calibration", config.get("calibration"))
    metadata = {
        "schema_name": CHECKPOINT_METADATA_SCHEMA_NAME,
        "schema_version": CHECKPOINT_METADATA_SCHEMA_VERSION,
        "model_name": model_name,
        "model_version": config.get("model_version"),
        "architecture": config.get("architecture"),
        "backbone_name": backbone,
        "backbone_weights": backbone_weights,
        "input_resolution": config.get("input_resolution"),
        "preprocessing": config.get("preprocessing"),
        "configuration": config,
        "calibration": calibration,
        "training_metadata": None,
        "evaluation_metadata": None,
        "source_provenance": None,
        "created_at": None,
        "framework_versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
        },
    }
    # Validate now so checkpoint writes cannot persist unserializable metadata.
    serialize_checkpoint_metadata(metadata)
    return metadata


def _backbone_weights(config: Mapping[str, Any]) -> dict[str, Any] | None:
    if isinstance(config.get("pretrained"), bool):
        return {"pretrained": config["pretrained"]}
    if isinstance(config.get("teacher_checkpoint_sha256"), str):
        return {"teacher_checkpoint_sha256": config["teacher_checkpoint_sha256"]}
    return None


def _first_configuration_difference(
    left: Any, right: Any, prefix: str = "configuration"
) -> str:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}"
            if key not in left or key not in right:
                return path
            if left[key] != right[key]:
                return _first_configuration_difference(left[key], right[key], path)
    return prefix


def validate_checkpoint_metadata(
    metadata: Any,
    *,
    model_name: str,
    configuration: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed on schema, identity, or duplicated configuration disagreement."""
    if not isinstance(metadata, Mapping):
        raise TypeError("Shared checkpoint metadata envelope must be a mapping")
    value = _json_value(metadata, path="checkpoint_metadata")
    required_fields = {
        "schema_name",
        "schema_version",
        "model_name",
        "model_version",
        "architecture",
        "backbone_name",
        "backbone_weights",
        "input_resolution",
        "preprocessing",
        "configuration",
        "calibration",
        "training_metadata",
        "evaluation_metadata",
        "source_provenance",
        "created_at",
        "framework_versions",
    }
    missing_fields = sorted(required_fields - set(value))
    if missing_fields:
        raise ValueError(
            "Checkpoint metadata lacks required fields: " + ", ".join(missing_fields)
        )
    if value.get("schema_name") != CHECKPOINT_METADATA_SCHEMA_NAME:
        raise ValueError("Checkpoint metadata schema_name is unsupported")
    if value.get("schema_version") != CHECKPOINT_METADATA_SCHEMA_VERSION:
        raise ValueError("Checkpoint metadata schema_version is unsupported")
    if value.get("model_name") != model_name:
        raise ValueError("Checkpoint metadata model_name does not match the model")
    for field in ("model_version", "architecture", "backbone_name", "created_at"):
        if value[field] is not None and not isinstance(value[field], str):
            raise TypeError(f"Checkpoint metadata {field} must be a string or null")
    for field in (
        "backbone_weights",
        "preprocessing",
        "calibration",
        "training_metadata",
        "evaluation_metadata",
        "source_provenance",
    ):
        if value[field] is not None and not isinstance(value[field], Mapping):
            raise TypeError(f"Checkpoint metadata {field} must be a mapping or null")
    resolution = value["input_resolution"]
    if resolution is not None and (
        isinstance(resolution, bool)
        or not (
            isinstance(resolution, int)
            and resolution > 0
            or isinstance(resolution, list)
            and bool(resolution)
            and all(
                isinstance(part, int) and not isinstance(part, bool) and part > 0
                for part in resolution
            )
        )
    ):
        raise ValueError("Checkpoint metadata input_resolution is invalid")
    expected_config = _json_value(configuration, path="configuration")
    if value.get("configuration") != expected_config:
        field = _first_configuration_difference(
            value.get("configuration"), expected_config
        )
        raise ValueError(
            f"Checkpoint metadata field {field!r} disagrees with model metadata"
        )
    config = expected_config
    expected_backbone = config.get("backbone_name", config.get("backbone"))
    if not isinstance(expected_backbone, str):
        expected_backbone = None
    if value.get("backbone_name") != expected_backbone:
        raise ValueError("Checkpoint metadata backbone_name is inconsistent")
    if value.get("backbone_weights") != _backbone_weights(config):
        raise ValueError("Checkpoint metadata backbone_weights is inconsistent")
    for field in ("input_resolution", "preprocessing", "architecture", "model_version"):
        if value.get(field) != config.get(field):
            raise ValueError(f"Checkpoint metadata {field} is inconsistent")
    expected_calibration = config.get("map_calibration", config.get("calibration"))
    if value.get("calibration") != expected_calibration:
        raise ValueError("Checkpoint metadata calibration is inconsistent")
    if not isinstance(value["framework_versions"], Mapping):
        raise TypeError("Checkpoint metadata framework_versions must be a mapping")
    if not all(
        isinstance(key, str) and isinstance(version, str)
        for key, version in value["framework_versions"].items()
    ):
        raise TypeError("Checkpoint metadata framework_versions must contain strings")
    return value
