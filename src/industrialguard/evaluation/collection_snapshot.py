"""Immutable, deterministic collection-scoped evaluation diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .diagnostic_contract import serialize_per_image_diagnostic

COLLECTION_SNAPSHOT_SCHEMA_NAME = "industrialguard.evaluation.collection_snapshot"
COLLECTION_SNAPSHOT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CollectionSnapshot:
    """Snapshot stored as canonical JSON so callers cannot mutate its contents."""

    _canonical_json: str

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh detached representation of the immutable snapshot."""
        value = json.loads(self._canonical_json)
        if not isinstance(value, dict):  # Defensive guard for the public type.
            raise TypeError("Collection snapshot JSON root must be an object")
        return value

    def serialize(self) -> str:
        """Return stable strict JSON suitable for artifact storage."""
        return self._canonical_json

    @classmethod
    def deserialize(cls, content: str) -> CollectionSnapshot:
        """Load only this supported snapshot schema from strict JSON."""
        try:
            value = json.loads(content, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise ValueError("Collection snapshot is not valid strict JSON") from exc
        if not isinstance(value, dict):
            raise TypeError("Collection snapshot root must be an object")
        if value.get("schema_name") != COLLECTION_SNAPSHOT_SCHEMA_NAME:
            raise ValueError("Collection snapshot schema_name is unsupported")
        if value.get("schema_version") != COLLECTION_SNAPSHOT_SCHEMA_VERSION:
            raise ValueError("Collection snapshot schema_version is unsupported")
        return cls(_dump(value))


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON constant {value} is forbidden")


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False)


def _flatten_numbers(value: Any, prefix: str = "") -> dict[str, float | None]:
    fields: dict[str, float | None] = {}
    if isinstance(value, Mapping):
        for key in sorted(value):
            if not isinstance(key, str):
                continue
            path = f"{prefix}.{key}" if prefix else key
            fields.update(_flatten_numbers(value[key], path))
    elif isinstance(value, (float, int)) and not isinstance(value, bool):
        number = float(value)
        fields[prefix] = number if math.isfinite(number) else None
    elif value is None and prefix:
        fields[prefix] = None
    return fields


def _numeric_summary(values: Sequence[float | None]) -> dict[str, Any]:
    finite = sorted(value for value in values if value is not None)
    return {
        "count": len(finite),
        "missing_count": len(values) - len(finite),
        "min": finite[0] if finite else None,
        "max": finite[-1] if finite else None,
        "mean": math.fsum(finite) / len(finite) if finite else None,
    }


def build_collection_snapshot(
    records: Sequence[Mapping[str, Any]],
    *,
    dataset: str | None,
    category: str | None,
    split: str | None,
    model_name: str | None,
    model_version: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> CollectionSnapshot:
    """Build a detached snapshot exclusively from this evaluation's records.

    Input order is retained in ``records``; fingerprints and numeric aggregation
    are canonicalized so equivalent collection membership produces stable output.
    Missing numeric diagnostic fields remain missing and are never filled with 0.
    """
    canonical_records: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"Collection record {index} must be a mapping")
        if record.get("schema_version") != 1:
            raise ValueError(f"Collection record {index} has an unsupported schema")
        if not isinstance(record.get("model_name"), str):
            raise TypeError(f"Collection record {index} lacks model identity")
        try:
            canonical_records.append(json.loads(serialize_per_image_diagnostic(record)))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Collection record {index} is not strict JSON data"
            ) from exc

    if model_name is None and canonical_records:
        model_name = canonical_records[0]["model_name"]
    if model_name is not None and any(
        record["model_name"] != model_name for record in canonical_records
    ):
        raise ValueError("Collection records contain mixed model identities")

    stable_records = sorted(
        canonical_records,
        key=lambda record: _dump(record),
    )
    identity = {
        "dataset": dataset,
        "category": category,
        "split": split,
        "model_name": model_name,
        "model_version": model_version,
        "records": stable_records,
    }
    fingerprint = hashlib.sha256(_dump(identity).encode("utf-8")).hexdigest()

    sample_ids = [record.get("sample_id") for record in canonical_records]
    present_ids = [sample_id for sample_id in sample_ids if sample_id is not None]
    id_counts = Counter(present_ids)
    namespaces = sorted(
        {
            namespace
            for record in canonical_records
            for namespace in (record.get("diagnostic_metadata") or {})
        }
    )

    per_record_numeric: list[dict[str, float | None]] = []
    for record in canonical_records:
        fields: dict[str, float | None] = {}
        fields.update(_flatten_numbers(record.get("image_score"), "image_score"))
        fields.update(_flatten_numbers(record.get("thresholds", {}), "thresholds"))
        diagnostics = record.get("diagnostic_metadata") or {}
        for namespace, values in diagnostics.items():
            fields.update(_flatten_numbers(values, f"diagnostics.{namespace}"))
        per_record_numeric.append(fields)

    numeric_paths = sorted({path for fields in per_record_numeric for path in fields})
    numeric_summaries: dict[str, Any] = {}
    missing_value_count = 0
    for path in numeric_paths:
        values = [fields.get(path) for fields in per_record_numeric]
        numeric_summaries[path] = _numeric_summary(values)
        missing_value_count += numeric_summaries[path]["missing_count"]

    prediction_counts = Counter(
        str(record["prediction"])
        if record.get("prediction") in (0, 1)
        else "unavailable"
        for record in canonical_records
    )
    map_shapes = Counter(
        "x".join(str(part) for part in record["anomaly_map_shape"])
        if isinstance(record.get("anomaly_map_shape"), list)
        else "unavailable"
        for record in canonical_records
    )
    total_non_finite = sum(
        int(record.get("non_finite_count", 0)) for record in canonical_records
    )
    safe_provenance = (
        {
            key: provenance.get(key)
            for key in (
                "source_revision",
                "source_dirty",
                "package_fingerprint",
                "dataset_fingerprint",
            )
        }
        if provenance is not None
        else None
    )
    payload = {
        "schema_name": COLLECTION_SNAPSHOT_SCHEMA_NAME,
        "schema_version": COLLECTION_SNAPSHOT_SCHEMA_VERSION,
        "collection_id": f"sha256:{fingerprint}",
        "collection_fingerprint_sha256": fingerprint,
        "model_name": model_name,
        "model_version": model_version,
        "dataset": dataset,
        "category": category,
        "split": split,
        "sample_count": len(canonical_records),
        "sample_id_counts": {
            "present": len(present_ids),
            "missing": len(canonical_records) - len(present_ids),
            "duplicate_records": sum(count - 1 for count in id_counts.values()),
        },
        "diagnostic_namespaces": namespaces,
        "aggregate": {
            "image_level": {
                "image_score": numeric_summaries.get(
                    "image_score", _numeric_summary([])
                ),
                "prediction_counts": {
                    name: prediction_counts.get(name, 0)
                    for name in ("0", "1", "unavailable")
                },
            },
            "pixel_level": {
                "anomaly_map_shape_counts": dict(sorted(map_shapes.items())),
                "pixel_threshold": numeric_summaries.get(
                    "thresholds.pixel.value", _numeric_summary([])
                ),
            },
            "numeric_diagnostics": numeric_summaries,
        },
        "non_finite_value_count": total_non_finite,
        "missing_value_count": missing_value_count,
        "provenance_references": safe_provenance,
        "creation_metadata": {"created_at_utc": None},
        "records": canonical_records,
    }
    return CollectionSnapshot(_dump(payload))
