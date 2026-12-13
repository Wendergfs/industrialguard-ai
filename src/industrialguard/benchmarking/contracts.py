"""Strict, versioned benchmark result serialization and fingerprints."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
import torch

BENCHMARK_SCHEMA_VERSION = 1


def _json_value(value: Any, *, counters: dict[str, int] | None = None) -> Any:
    """Convert nested values to strict JSON values; non-finite numbers become null."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise TypeError("Benchmark JSON cannot contain non-scalar tensors")
        value = value.detach().cpu().item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str) and (
        PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute()
    ):
        return None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            if counters is not None:
                counters["non_finite_values"] = counters.get("non_finite_values", 0) + 1
            return None
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Benchmark JSON mapping keys must be strings")
        return {
            key: _json_value(item, counters=counters)
            for key, item in value.items()
            if not _sensitive_key(key)
        }
    if isinstance(value, (tuple, list)):
        return [_json_value(item, counters=counters) for item in value]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_value(item, counters=counters) for item in value]
    if isinstance(value, Path):
        return None
    raise TypeError(f"Unsupported benchmark JSON value: {type(value).__name__}")


def _sensitive_key(key: str) -> bool:
    lowered = key.lower()
    markers = (
        "password",
        "token",
        "secret",
        "credential",
        "api_key",
        "filepath",
        "file_path",
        "checkpoint_path",
        "local_path",
    )
    return any(marker in lowered for marker in markers) or lowered in {
        "authorization",
        "auth",
        "headers",
        "path",
    }


def canonical_json(value: Any) -> str:
    """Return canonical JSON, normalizing non-finite numeric values to null."""
    native = _json_value(value)
    return json.dumps(
        native,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def fingerprint_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BenchmarkResult:
    """Model-agnostic result envelope. Model-native details stay namespaced."""

    schema_version: int
    run_id: str
    created_at: str
    model_name: str
    model_version: str | None
    model_configuration: Mapping[str, Any]
    model_config_fingerprint: str
    checkpoint_fingerprint: str | None
    dataset_id: str
    dataset_split: str
    dataset_authorization_status: str
    data_designation: str
    sample_count: int
    image_metrics: Mapping[str, Any]
    pixel_metrics: Mapping[str, Any]
    threshold_provenance: Mapping[str, Any]
    performance: Mapping[str, Any]
    environment: Mapping[str, Any]
    random_seeds: Mapping[str, int | None]
    source_provenance: Mapping[str, Any]
    dataset_fingerprint: str
    results_fingerprint: str
    diagnostics: Mapping[str, Any]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = _json_value(asdict(self), counters={})
        validate_benchmark_result(payload)
        return payload

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            indent=indent,
            allow_nan=False,
        )


_RESULT_FIELDS = {
    "schema_version",
    "run_id",
    "created_at",
    "model_name",
    "model_version",
    "model_configuration",
    "model_config_fingerprint",
    "checkpoint_fingerprint",
    "dataset_id",
    "dataset_split",
    "dataset_authorization_status",
    "data_designation",
    "sample_count",
    "image_metrics",
    "pixel_metrics",
    "threshold_provenance",
    "performance",
    "environment",
    "random_seeds",
    "source_provenance",
    "dataset_fingerprint",
    "results_fingerprint",
    "diagnostics",
    "warnings",
}


def validate_benchmark_result(payload: Mapping[str, Any]) -> None:
    """Validate the public envelope and reject unknown fields/schema versions."""
    if not isinstance(payload, Mapping):
        raise TypeError("Benchmark result must be a mapping")
    extra = set(payload) - _RESULT_FIELDS
    missing = _RESULT_FIELDS - set(payload)
    if extra or missing:
        raise ValueError(
            f"Benchmark result fields mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    if payload["schema_version"] != BENCHMARK_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported benchmark schema version: {payload['schema_version']!r}"
        )
    for field in (
        "run_id",
        "model_name",
        "dataset_id",
        "dataset_split",
        "dataset_authorization_status",
        "data_designation",
    ):
        if not isinstance(payload[field], str) or not payload[field]:
            raise ValueError(f"Benchmark result {field} must be a non-empty string")
    if (
        isinstance(payload["sample_count"], bool)
        or not isinstance(payload["sample_count"], int)
        or payload["sample_count"] < 0
    ):
        raise ValueError("sample_count must be a non-negative integer")
    for field in (
        "model_configuration",
        "image_metrics",
        "pixel_metrics",
        "threshold_provenance",
        "performance",
        "environment",
        "random_seeds",
        "diagnostics",
    ):
        if not isinstance(payload[field], Mapping):
            raise TypeError(f"Benchmark result {field} must be a mapping")
    for field in (
        "model_config_fingerprint",
        "dataset_fingerprint",
        "results_fingerprint",
    ):
        if not isinstance(payload[field], str) or not re.fullmatch(
            r"[0-9a-f]{64}", payload[field]
        ):
            raise ValueError(f"{field} must be a lowercase SHA-256 fingerprint")
    checkpoint = payload["checkpoint_fingerprint"]
    if checkpoint is not None and (
        not isinstance(checkpoint, str) or not re.fullmatch(r"[0-9a-f]{64}", checkpoint)
    ):
        raise ValueError("checkpoint_fingerprint must be null or lowercase SHA-256")
    if payload["data_designation"] not in {"synthetic", "authorized_real"}:
        raise ValueError("data_designation must be synthetic or authorized_real")
    try:
        created = datetime.fromisoformat(str(payload["created_at"]))
    except ValueError as exc:
        raise ValueError("created_at must be an ISO-8601 timestamp") from exc
    if created.tzinfo is None:
        raise ValueError("created_at must include a timezone")
    thresholds = payload["threshold_provenance"]
    if set(thresholds) != {"image", "pixel"}:
        raise ValueError(
            "threshold_provenance must contain exactly image and pixel scopes"
        )
    for level in ("image", "pixel"):
        item = thresholds[level]
        if not isinstance(item, Mapping):
            raise TypeError(f"{level} threshold provenance must be a mapping")
        required_threshold_fields = {
            "value",
            "type",
            "quantile",
            "source",
            "split",
            "sample_count",
            "dataset_id",
            "sample_fingerprint",
            "calibration_run_id",
            "calibration_timestamp",
            "protocol",
        }
        if set(item) != required_threshold_fields:
            raise ValueError(
                f"{level} threshold provenance fields are incomplete or unexpected"
            )
        if (
            isinstance(item["value"], bool)
            or not isinstance(item["value"], (int, float))
            or not math.isfinite(float(item["value"]))
        ):
            raise ValueError(f"{level} threshold value must be finite")
        if not isinstance(item["sample_count"], int) or item["sample_count"] < 1:
            raise ValueError(f"{level} calibration sample_count must be positive")
        if not isinstance(item["sample_fingerprint"], str) or not re.fullmatch(
            r"[0-9a-f]{64}", item["sample_fingerprint"]
        ):
            raise ValueError(f"{level} calibration sample fingerprint must be SHA-256")
        if (
            item["type"] != "normal_quantile"
            or isinstance(item["quantile"], bool)
            or not isinstance(item["quantile"], (int, float))
            or not 0 < float(item["quantile"]) < 1
        ):
            raise ValueError(f"{level} threshold must use a valid normal quantile")
        for name in ("source", "split", "dataset_id", "calibration_run_id", "protocol"):
            if not isinstance(item[name], str) or not item[name]:
                raise ValueError(f"{level} threshold {name} must be a non-empty string")
        try:
            calibration_time = datetime.fromisoformat(
                str(item["calibration_timestamp"])
            )
        except ValueError as exc:
            raise ValueError(f"{level} calibration_timestamp must be ISO-8601") from exc
        if calibration_time.tzinfo is None:
            raise ValueError(f"{level} calibration_timestamp must include a timezone")
    # Ensure all nested fields are serializable and no NaN/Infinity tokens leak.
    json.dumps(payload, allow_nan=False)


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
