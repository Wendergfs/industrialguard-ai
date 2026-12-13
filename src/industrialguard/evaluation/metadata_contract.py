"""Versioned, JSON-safe descriptive metadata for evaluation reports."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

EVALUATION_METADATA_SCHEMA_VERSION = 1
_IMAGE_MEAN = (0.485, 0.456, 0.406)
_IMAGE_STD = (0.229, 0.224, 0.225)
_REVISION_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$", re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)


def _json_value(value: Any) -> Any:
    """Copy supported values to strict JSON types without stringifying objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Evaluation metadata cannot contain non-finite numbers")
        return value
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, torch.Tensor):
        return _json_value(value.detach().cpu().tolist())
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Evaluation metadata mapping keys must be strings")
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    raise TypeError(f"Unsupported evaluation metadata value: {type(value).__name__}")


@dataclass(frozen=True)
class EvaluationMetadata:
    """Descriptive evaluation context; thresholds are external to model calibration."""

    schema_version: int
    model_name: str
    model_version: str | None
    model_config: dict[str, Any]
    backbone: str | None
    input_shape: tuple[int, ...] | None
    preprocessing: dict[str, Any] | None
    internal_calibration: dict[str, Any] | None
    evaluation_thresholds: dict[str, Any]
    source_revision: str | None
    source_dirty: bool | None
    package_fingerprint: str | None
    dataset_fingerprint: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-native copy with stable schema field names."""
        return _json_value(asdict(self))


def _external_thresholds(
    thresholds: Mapping[str, Any], threshold_source: str | None
) -> dict[str, Any]:
    """Keep evaluator thresholds distinct from model-internal calibration state."""
    output: dict[str, Any] = {}
    for category, values in thresholds.items():
        if not isinstance(category, str) or not isinstance(values, Mapping):
            continue
        category_thresholds: dict[str, Any] = {}
        for level in ("image", "pixel"):
            item = values.get(level)
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                category_thresholds[level] = {
                    "value": float(item),
                    "method": values.get("selection"),
                    "source": threshold_source,
                    "quantile": values.get("quantile"),
                    "mad_multiplier": values.get("mad_multiplier"),
                }
        output[category] = category_thresholds
    return output


def _preprocessing_metadata(
    model_name: str,
    config: Mapping[str, Any],
    input_shape: tuple[int, ...] | None,
) -> dict[str, Any] | None:
    if model_name == "efficientad":
        value = config.get("preprocessing")
        return _json_value(value) if isinstance(value, Mapping) else None
    if input_shape is None or len(input_shape) != 3 or input_shape[0] != 3:
        return None
    return {
        "source": "industrialguard.data.transforms.ImageTransform",
        "color_space": "RGB",
        "resize": {
            "height": int(input_shape[-2]),
            "width": int(input_shape[-1]),
            "image_interpolation": "PIL_BILINEAR",
            "mask_interpolation": "PIL_NEAREST",
        },
        "normalization": {"mean": list(_IMAGE_MEAN), "std": list(_IMAGE_STD)},
    }


def adapt_padim_metadata(
    config: Mapping[str, Any], input_shape: tuple[int, ...] | None
) -> tuple[str | None, dict[str, Any] | None]:
    """Map only PaDiM fields established by its current config and transform."""
    backbone = config.get("backbone")
    return (
        backbone if isinstance(backbone, str) else None,
        _preprocessing_metadata("padim", config, input_shape),
    )


def adapt_patchcore_metadata(
    config: Mapping[str, Any], input_shape: tuple[int, ...] | None
) -> tuple[str | None, dict[str, Any] | None]:
    """Map PatchCore's canonical backbone field and shared input transform."""
    backbone = config.get("backbone_name")
    return (
        backbone if isinstance(backbone, str) else None,
        _preprocessing_metadata("patchcore", config, input_shape),
    )


def adapt_efficientad_metadata(
    config: Mapping[str, Any], input_shape: tuple[int, ...] | None
) -> tuple[str | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Preserve EfficientAD's native preprocessing/calibration metadata."""
    del input_shape  # The model's saved preprocessing contract is authoritative.
    preprocessing = config.get("preprocessing")
    calibration = config.get("map_calibration")
    return (
        None,
        _json_value(preprocessing) if isinstance(preprocessing, Mapping) else None,
        _json_value(calibration) if isinstance(calibration, Mapping) else None,
    )


def build_evaluation_metadata(
    model: Any,
    *,
    input_shape: tuple[int, ...] | None,
    thresholds: Mapping[str, Any],
    threshold_source: str | None = None,
    provenance: Mapping[str, Any] | None = None,
    dataset_fingerprint: str | None = None,
) -> EvaluationMetadata:
    """Build the shared report envelope from observed model/evaluator values only."""
    metadata = model.metadata()
    if not isinstance(metadata, Mapping):
        raise TypeError("Model metadata must be a mapping to build evaluation metadata")
    model_name = getattr(model, "model_name", None) or metadata.get("model")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Evaluation metadata requires an observed model identity")
    config = metadata.get("config", {})
    if not isinstance(config, Mapping):
        config = {}
    config_copy = _json_value(config)
    model_version = config.get("model_version")
    if not isinstance(model_version, str):
        model_version = None

    internal_calibration = None
    if model_name == "padim":
        backbone, preprocessing = adapt_padim_metadata(config, input_shape)
    elif model_name == "patchcore":
        backbone, preprocessing = adapt_patchcore_metadata(config, input_shape)
    elif model_name == "efficientad":
        backbone, preprocessing, internal_calibration = adapt_efficientad_metadata(
            config, input_shape
        )
    else:
        # Lightweight test doubles and future models retain identity/config only;
        # no model-specific backbone or preprocessing claims are inferred.
        backbone, preprocessing = None, None

    provenance = provenance or {}
    source_revision = provenance.get("source_commit_sha")
    source_dirty = provenance.get("source_worktree_dirty")
    package_fingerprint = provenance.get("package_sha256")
    if not isinstance(source_revision, str) or not _REVISION_RE.fullmatch(
        source_revision
    ):
        source_revision = None
    if source_dirty is not None and not isinstance(source_dirty, bool):
        source_dirty = None
    if not isinstance(package_fingerprint, str) or not _SHA256_RE.fullmatch(
        package_fingerprint
    ):
        package_fingerprint = None
    if not isinstance(dataset_fingerprint, str) or not _SHA256_RE.fullmatch(
        dataset_fingerprint
    ):
        dataset_fingerprint = None

    return EvaluationMetadata(
        schema_version=EVALUATION_METADATA_SCHEMA_VERSION,
        model_name=model_name,
        model_version=model_version,
        model_config=config_copy,
        backbone=backbone,
        input_shape=input_shape,
        preprocessing=preprocessing,
        internal_calibration=internal_calibration,
        evaluation_thresholds=_json_value(
            _external_thresholds(thresholds, threshold_source)
        ),
        source_revision=source_revision,
        source_dirty=source_dirty,
        package_fingerprint=package_fingerprint,
        dataset_fingerprint=dataset_fingerprint,
    )


def serialize_evaluation_metadata(metadata: EvaluationMetadata) -> str:
    """Serialize stable, strict JSON without NaN/Infinity tokens."""
    return json.dumps(metadata.to_dict(), indent=2, sort_keys=True, allow_nan=False)
