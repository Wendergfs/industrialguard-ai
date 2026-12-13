"""Versioned, strict-JSON per-image records for evaluation reports."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

PER_IMAGE_DIAGNOSTIC_SCHEMA_VERSION = 1
_MODEL_NAMES = {"padim", "patchcore", "efficientad"}
_FORBIDDEN_DIAGNOSTIC_KEYS = {
    "image",
    "image_data",
    "raw_image",
    "mask",
    "ground_truth_mask",
}


@dataclass(frozen=True)
class PerImageDiagnosticRecord:
    """One evaluator-owned record; ``prediction`` is image-level only."""

    schema_version: int
    sample_id: str | None
    model_name: str
    image_score: float | None
    prediction: int | None
    input_shape: tuple[int, ...] | None
    anomaly_map_shape: tuple[int, ...] | None
    thresholds: dict[str, Any]
    ground_truth_available: bool
    diagnostic_metadata: dict[str, Any] | None
    non_finite_count: int

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON-native representation."""
        return _sanitize(asdict(self))[0]


def _sanitize(
    value: Any, *, key: str | None = None, diagnostic: bool = False
) -> tuple[Any, int]:
    """Convert supported diagnostics to JSON types; non-finite numbers become null."""
    if diagnostic and key is not None and key.lower() in _FORBIDDEN_DIAGNOSTIC_KEYS:
        raise ValueError(f"Per-image diagnostics cannot contain raw {key!r} data")
    if (
        diagnostic
        and key is not None
        and any(
            marker in key.lower()
            for marker in ("password", "token", "secret", "credential")
        )
    ):
        raise ValueError("Per-image diagnostics cannot contain credential fields")
    if (
        diagnostic
        and key is not None
        and "map" in key.lower()
        and not any(marker in key.lower() for marker in ("shape", "dimension"))
        and isinstance(value, (list, tuple, np.ndarray, torch.Tensor))
    ):
        raise ValueError("Per-image diagnostics cannot embed full anomaly maps")
    if (
        diagnostic
        and key is not None
        and key.lower() in {"anomaly_map", "raw_map", "map_values"}
        and isinstance(value, (np.ndarray, torch.Tensor, list, tuple))
    ):
        raise ValueError("Per-image diagnostics cannot embed full anomaly maps")
    if value is None or isinstance(value, (str, bool, int)):
        if (
            diagnostic
            and isinstance(value, str)
            and (
                (
                    len(value) >= 3
                    and value[0].isalpha()
                    and value[1] == ":"
                    and value[2] in "\\/"
                )
                or value.startswith(("\\\\", "/"))
            )
        ):
            raise ValueError(
                "Per-image diagnostics cannot contain absolute local paths"
            )
        return value, 0
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return (number, 0) if math.isfinite(number) else (None, 1)
    if isinstance(value, np.integer):
        return int(value), 0
    if isinstance(value, np.ndarray):
        if value.ndim > 0:
            raise ValueError("Per-image diagnostics cannot embed array payloads")
        return _sanitize(value.item(), key=key, diagnostic=diagnostic)
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("Per-image diagnostics cannot embed tensor payloads")
        return _sanitize(value.detach().cpu().item(), key=key, diagnostic=diagnostic)
    if isinstance(value, Mapping):
        if not all(isinstance(name, str) for name in value):
            raise TypeError("Per-image diagnostic mapping keys must be strings")
        mapping_result: dict[str, Any] = {}
        count = 0
        for name, item in value.items():
            mapping_result[name], item_count = _sanitize(
                item, key=name, diagnostic=diagnostic
            )
            count += item_count
        return mapping_result, count
    if isinstance(value, (tuple, list)):
        list_result = []
        count = 0
        for item in value:
            sanitized, item_count = _sanitize(item, diagnostic=diagnostic)
            list_result.append(sanitized)
            count += item_count
        return list_result, count
    raise TypeError(f"Unsupported per-image diagnostic value: {type(value).__name__}")


def adapt_model_diagnostics(
    model_name: str, diagnostic: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """Namespace native diagnostics without flattening model-specific semantics.

    EfficientAD input must be its matching per-image diagnostic row, never the
    mutable ``diagnostics_snapshot()``/``last_inference_call`` model snapshot.
    """
    if diagnostic is None:
        return None
    if model_name == "efficientad":
        if "snapshot_scope" in diagnostic or diagnostic.get("schema") == (
            "industrialguard.efficientad.diagnostics"
        ):
            raise ValueError(
                "EfficientAD last-inference snapshots are not evaluation collection records"
            )
        return {"efficientad": dict(diagnostic)}
    if model_name == "padim":
        return {"padim": dict(diagnostic)}
    if model_name == "patchcore":
        return {"patchcore": dict(diagnostic)}
    # Keep future model data namespaced, without assigning known semantics.
    return {model_name: dict(diagnostic)}


def _threshold_entry(
    value: Any, *, level: str, source: str | None, method: Any
) -> dict[str, Any]:
    threshold: float | None = None
    if isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
        candidate = float(value)
        if math.isfinite(candidate):
            threshold = candidate
    return {
        "value": threshold,
        "source": source,
        "scope": level,
        "method": method if isinstance(method, str) else None,
    }


def build_per_image_diagnostic(
    *,
    model_name: str,
    sample_id: str | None,
    image_score: Any,
    input_shape: tuple[int, ...] | None,
    anomaly_map_shape: tuple[int, ...] | None,
    thresholds: Mapping[str, Any] | None,
    threshold_source: str | None,
    ground_truth_available: bool,
    model_diagnostic: Mapping[str, Any] | None = None,
) -> PerImageDiagnosticRecord:
    """Build a record without changing predictions or consuming model output."""
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Per-image diagnostic requires an observed model name")
    if sample_id is not None and not isinstance(sample_id, str):
        raise TypeError("sample_id must be a string or null")
    if not isinstance(ground_truth_available, bool):
        raise TypeError("ground_truth_available must be a boolean")
    if input_shape is not None and (
        len(input_shape) != 3
        or any(
            isinstance(part, bool) or not isinstance(part, int) or part < 1
            for part in input_shape
        )
    ):
        raise ValueError("input_shape must be a positive C,H,W tuple or null")
    if anomaly_map_shape is not None and (
        len(anomaly_map_shape) != 2
        or any(
            isinstance(part, bool) or not isinstance(part, int) or part < 1
            for part in anomaly_map_shape
        )
    ):
        raise ValueError("anomaly_map_shape must be a positive H,W tuple or null")
    raw_score = image_score
    if isinstance(raw_score, torch.Tensor):
        if raw_score.numel() != 1:
            raise ValueError("Per-image image_score must be scalar")
        raw_score = raw_score.detach().cpu().item()
    if isinstance(raw_score, np.generic):
        raw_score = raw_score.item()
    score, score_non_finite_count = _sanitize(raw_score)
    if score is not None and not isinstance(score, (float, int)):
        raise TypeError("Per-image image_score must be numeric or null")
    score_value = float(score) if score is not None else None

    threshold_values = thresholds or {}
    image_threshold = _threshold_entry(
        threshold_values.get("image"),
        level="image",
        source=threshold_source,
        method=threshold_values.get("selection"),
    )
    pixel_threshold = _threshold_entry(
        threshold_values.get("pixel"),
        level="pixel",
        source=threshold_source,
        method=threshold_values.get("selection"),
    )
    prediction = (
        int(score_value >= image_threshold["value"])
        if score_value is not None and image_threshold["value"] is not None
        else None
    )
    adapted = adapt_model_diagnostics(model_name, model_diagnostic)
    sanitized_diagnostics, diagnostic_non_finite_count = _sanitize(
        adapted, diagnostic=True
    )
    record = PerImageDiagnosticRecord(
        schema_version=PER_IMAGE_DIAGNOSTIC_SCHEMA_VERSION,
        sample_id=sample_id,
        model_name=model_name,
        image_score=score_value,
        prediction=prediction,
        input_shape=input_shape,
        anomaly_map_shape=anomaly_map_shape,
        thresholds={"image": image_threshold, "pixel": pixel_threshold},
        ground_truth_available=ground_truth_available,
        diagnostic_metadata=sanitized_diagnostics,
        non_finite_count=(
            score_non_finite_count
            + diagnostic_non_finite_count
            + sum(
                isinstance(threshold_values.get(level), (float, np.floating))
                and not math.isfinite(float(threshold_values[level]))
                for level in ("image", "pixel")
            )
        ),
    )
    return record


def serialize_per_image_diagnostic(
    record: PerImageDiagnosticRecord | Mapping[str, Any],
) -> str:
    """Serialize a record deterministically with strict JSON number handling."""
    if isinstance(record, PerImageDiagnosticRecord):
        value = record.to_dict()
    elif isinstance(record, Mapping):
        value = dict(record)
    else:
        raise TypeError("Per-image diagnostic must be a record or mapping")
    diagnostics = value.get("diagnostic_metadata")
    if diagnostics is not None:
        if not isinstance(diagnostics, Mapping):
            raise TypeError("diagnostic_metadata must be a mapping or null")
        safe_diagnostics: dict[str, Any] = {}
        for namespace, payload in diagnostics.items():
            if not isinstance(namespace, str) or not isinstance(payload, Mapping):
                raise TypeError("Model diagnostic namespaces must contain mappings")
            safe_diagnostics[namespace], _ = _sanitize(payload, diagnostic=True)
        value["diagnostic_metadata"] = safe_diagnostics
    sanitized, _ = _sanitize(value)
    return json.dumps(sanitized, indent=2, sort_keys=True, allow_nan=False)
