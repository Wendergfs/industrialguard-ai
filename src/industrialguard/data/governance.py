"""Fail-closed dataset manifest and evaluation-readiness governance.

This layer validates governance metadata, not image bytes. Physical image/mask
integrity remains the responsibility of the existing validation-manifest API.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

MANIFEST_SCHEMA = "industrialguard.dataset_manifest"
MANIFEST_VERSION = "1.0"
GOVERNANCE_STATUSES = {
    "DISCOVERED",
    "DOCUMENTED",
    "AUDIT_PENDING",
    "QUARANTINED",
    "RESEARCH_APPROVED",
    "BENCHMARK_APPROVED",
    "COMMERCIAL_RESTRICTED",
    "REJECTED",
}
EXPOSURE_STATUSES = {
    "UNEXPOSED_VERIFIED",
    "EXPOSED_CONFIRMED",
    "EXPOSURE_UNKNOWN",
    "QUARANTINED",
    "RELEASED_WITH_EVIDENCE",
}
ROLES = {
    "TRAIN",
    "VALIDATION",
    "CALIBRATION",
    "DEVELOPMENT_TEST",
    "SEALED_HOLDOUT",
    "QUARANTINED",
}
PROTOCOL_STATUSES = {
    "DRAFT",
    "REVIEWED",
    "LOCKED",
    "EXECUTABLE",
    "BLOCKED",
    "SUPERSEDED",
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_OPAQUE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SPLIT_FOR_ROLE = {
    "TRAIN": "train",
    "VALIDATION": "validation",
    "CALIBRATION": "calibration",
    "DEVELOPMENT_TEST": "development_test",
    "SEALED_HOLDOUT": "sealed_holdout",
}
_ROLES_FOR_USAGE: dict[str, set[str]] = {
    # Kept as the single role policy imported by runtime authorization.
    # A training capability never includes validation or calibration records.
    "training": {"TRAIN"},
    "validation": {"VALIDATION"},
    "calibration": {"CALIBRATION"},
    # These scopes authorize only the records for their own operation. A full
    # benchmark must obtain separate training, validation, calibration, and
    # development-test capabilities.
    "benchmark": {"DEVELOPMENT_TEST"},
    "final_evaluation": {"SEALED_HOLDOUT"},
    "commercial": {
        "TRAIN",
        "VALIDATION",
        "CALIBRATION",
        "DEVELOPMENT_TEST",
        "SEALED_HOLDOUT",
    },
}


def _canonical_content(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Exclude generation-only fields and self-fingerprints from content hash."""
    result = {
        key: value
        for key, value in manifest.items()
        if key not in {"generated_at", "manifest_fingerprint", "generation_metadata"}
    }
    rows = result.get("records")
    if isinstance(rows, list):
        result["records"] = sorted(
            rows,
            key=lambda row: (
                (
                    str(row.get("dataset_id", "")),
                    str(row.get("category", "")),
                    str(row.get("sample_id", "")),
                )
                if isinstance(row, Mapping)
                else ("", "", "")
            ),
        )
    return result


def canonical_manifest_bytes(manifest: Mapping[str, Any]) -> bytes:
    """Return stable UTF-8 JSON bytes for a manifest content fingerprint."""
    return json.dumps(
        _canonical_content(manifest),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def manifest_fingerprint(manifest: Mapping[str, Any]) -> str:
    """Compute the deterministic SHA-256 over identity-bearing manifest data."""
    return hashlib.sha256(canonical_manifest_bytes(manifest)).hexdigest()


def dataset_content_fingerprint(records: Any) -> str:
    """Fingerprint sample file identities independently of role assignments."""
    rows = (
        [
            {
                key: row.get(key)
                for key in (
                    "dataset_id",
                    "category",
                    "sample_id",
                    "image_sha256",
                    "mask_sha256",
                )
            }
            for row in records
            if isinstance(row, Mapping)
        ]
        if isinstance(records, list)
        else []
    )
    rows.sort(
        key=lambda row: (
            str(row["dataset_id"]),
            str(row["category"]),
            str(row["sample_id"]),
        )
    )
    payload = json.dumps(
        rows, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_fingerprint(records: Any) -> str:
    """Fingerprint split membership separately from image file identities."""
    rows = (
        [
            {
                key: row.get(key)
                for key in (
                    "dataset_id",
                    "category",
                    "sample_id",
                    "split",
                    "role",
                    "acquisition_group",
                )
            }
            for row in records
            if isinstance(row, Mapping)
        ]
        if isinstance(records, list)
        else []
    )
    rows.sort(
        key=lambda row: (
            str(row["dataset_id"]),
            str(row["category"]),
            str(row["sample_id"]),
        )
    )
    payload = json.dumps(
        rows, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _err(code: str, message: str, *, sample_id: str | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {"code": code, "message": message}
    if sample_id is not None:
        result["sample_id"] = sample_id
    return result


def validate_governance_manifest(
    manifest: Any,
) -> dict[str, Any]:
    """Validate schema, identities, assignments, fingerprints and leakage.

    The function is pure and never opens paths named by manifest records.
    """
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    if not isinstance(manifest, Mapping):
        return {
            "valid": False,
            "errors": [_err("manifest_type", "Manifest must be a JSON object.")],
            "warnings": [],
        }

    required = {
        "schema_name",
        "schema_version",
        "dataset_id",
        "dataset_version",
        "dataset_source",
        "license_ref",
        "governance_status",
        "dataset_fingerprint",
        "split_fingerprint",
        "protocol",
        "records",
    }
    missing = sorted(required - set(manifest))
    if missing:
        errors.append(
            _err(
                "missing_manifest_fields",
                f"Missing required fields: {', '.join(missing)}.",
            )
        )
    if manifest.get("schema_name") != MANIFEST_SCHEMA:
        errors.append(_err("schema_name", f"schema_name must be {MANIFEST_SCHEMA!r}."))
    if manifest.get("schema_version") != MANIFEST_VERSION:
        errors.append(
            _err(
                "schema_version",
                f"Unsupported schema version {manifest.get('schema_version')!r}.",
            )
        )
    status = manifest.get("governance_status")
    if not isinstance(status, str) or status not in GOVERNANCE_STATUSES:
        errors.append(_err("governance_status", "Unknown dataset governance status."))
    for key in ("dataset_id", "dataset_version", "dataset_source", "license_ref"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            errors.append(
                _err("manifest_identity", f"{key} must be a non-empty string.")
            )
    if isinstance(manifest.get("dataset_id"), str) and not _OPAQUE_ID.fullmatch(
        manifest["dataset_id"]
    ):
        errors.append(
            _err("dataset_identity", "dataset_id must be a portable opaque identifier.")
        )
    if "manifest_fingerprint" not in manifest:
        errors.append(
            _err("manifest_fingerprint_missing", "manifest_fingerprint is required.")
        )
    extra_manifest = (
        set(manifest)
        - required
        - {"manifest_fingerprint", "generated_at", "generation_metadata"}
    )
    if extra_manifest:
        errors.append(
            _err(
                "unknown_manifest_fields",
                "Manifest contains fields outside schema v1.0.",
            )
        )
    for key in ("dataset_fingerprint", "split_fingerprint"):
        value = manifest.get(key)
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            errors.append(
                _err(
                    "invalid_fingerprint", f"{key} must be a lowercase SHA-256 digest."
                )
            )

    protocol = manifest.get("protocol")
    if not isinstance(protocol, Mapping):
        errors.append(
            _err("protocol_metadata", "protocol must contain version and status.")
        )
    else:
        if not isinstance(protocol.get("version"), str) or not protocol.get("version"):
            errors.append(_err("protocol_metadata", "protocol.version is required."))
        if (
            not isinstance(protocol.get("status"), str)
            or protocol.get("status") not in PROTOCOL_STATUSES
        ):
            errors.append(_err("protocol_status", "Unknown protocol status."))

    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        errors.append(_err("records", "records must be a non-empty array."))
        records = []
    seen_ids: set[str] = set()
    hashes: dict[str, tuple[str, str]] = {}
    mask_hashes: dict[str, str] = {}
    groups: dict[str, set[tuple[str, str]]] = defaultdict(set)
    categories: set[str] = set()
    dataset_id = manifest.get("dataset_id")
    for row in records:
        if not isinstance(row, Mapping):
            errors.append(_err("record_type", "Each record must be an object."))
            continue
        row_required = {
            "dataset_id",
            "category",
            "sample_id",
            "image_ref",
            "image_sha256",
            "split",
            "role",
            "label",
            "acquisition_group",
            "provenance_ref",
            "exposure_status",
            "quarantined",
            "governance_status",
            "mask_ref",
            "mask_sha256",
        }
        row_allowed = row_required | {"perceptual_fingerprint"}
        if row_required - set(row):
            errors.append(
                _err(
                    "record_fields_missing", "Record is missing required schema fields."
                )
            )
        if set(row) - row_allowed:
            errors.append(
                _err(
                    "record_fields_unknown",
                    "Record contains fields outside schema v1.0.",
                )
            )
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            errors.append(
                _err("sample_identity", "sample_id is required and cannot be blank.")
            )
            sid = None
        elif sid in seen_ids:
            errors.append(
                _err("duplicate_sample_id", "sample_id is duplicated.", sample_id=sid)
            )
        else:
            seen_ids.add(sid)
        if isinstance(sid, str) and not _OPAQUE_ID.fullmatch(sid):
            errors.append(
                _err(
                    "sample_identity",
                    "sample_id must be a portable opaque identifier.",
                    sample_id=sid,
                )
            )
        if row.get("dataset_id") != dataset_id:
            errors.append(
                _err(
                    "dataset_identity_mismatch",
                    "Record dataset_id differs from its manifest.",
                    sample_id=sid,
                )
            )
        category = row.get("category")
        if not isinstance(category, str) or not category.strip():
            errors.append(
                _err("category_required", "category is required.", sample_id=sid)
            )
        else:
            categories.add(category)
        role = row.get("role")
        split = row.get("split")
        if not isinstance(role, str) or role not in ROLES:
            errors.append(
                _err("unknown_role", "Record role is unsupported.", sample_id=sid)
            )
        elif not isinstance(split, str) or not split.strip():
            errors.append(_err("split_required", "split is required.", sample_id=sid))
        if (
            isinstance(role, str)
            and role in _SPLIT_FOR_ROLE
            and split != _SPLIT_FOR_ROLE[role]
        ):
            errors.append(
                _err(
                    "role_split_mismatch",
                    "split name is inconsistent with role.",
                    sample_id=sid,
                )
            )
        label = row.get("label")
        if type(label) is not int or label not in (0, 1):
            errors.append(
                _err("invalid_label", "label must be integer 0 or 1.", sample_id=sid)
            )
        elif role in {"TRAIN", "VALIDATION", "CALIBRATION"} and label != 0:
            errors.append(
                _err(
                    "normal_only_role",
                    "Training, validation, and calibration roles must contain normal samples only.",
                    sample_id=sid,
                )
            )
        image_ref = row.get("image_ref")
        if not isinstance(image_ref, str) or not image_ref.strip():
            errors.append(
                _err("image_ref_required", "image_ref is required.", sample_id=sid)
            )
        elif _unsafe_ref(image_ref):
            errors.append(
                _err(
                    "unsafe_path",
                    "image_ref must be a relative logical reference without traversal.",
                    sample_id=sid,
                )
            )
        image_hash = row.get("image_sha256")
        if not isinstance(image_hash, str) or not _SHA256.fullmatch(image_hash):
            errors.append(
                _err(
                    "invalid_image_hash",
                    "image_sha256 must be lowercase SHA-256.",
                    sample_id=sid,
                )
            )
        else:
            previous = hashes.get(image_hash)
            if previous is not None:
                code = (
                    "cross_role_duplicate_hash"
                    if previous[1] != role
                    else "duplicate_image_hash"
                )
                errors.append(
                    _err(
                        code,
                        f"Image hash duplicates sample {previous[0]!r}.",
                        sample_id=sid,
                    )
                )
            else:
                hashes[image_hash] = (str(sid), str(role))
        mask_ref, mask_hash = row.get("mask_ref"), row.get("mask_sha256")
        if label == 1 and (not isinstance(mask_ref, str) or not mask_ref.strip()):
            errors.append(
                _err(
                    "anomaly_mask_required",
                    "Anomalous records require mask_ref.",
                    sample_id=sid,
                )
            )
        if mask_ref is not None:
            if (
                not isinstance(mask_ref, str)
                or not mask_ref.strip()
                or _unsafe_ref(mask_ref)
            ):
                errors.append(
                    _err(
                        "invalid_mask_ref",
                        "mask_ref must be null or a safe relative reference.",
                        sample_id=sid,
                    )
                )
            if not isinstance(mask_hash, str) or not _SHA256.fullmatch(mask_hash):
                errors.append(
                    _err(
                        "invalid_mask_hash",
                        "A mask reference requires a lowercase SHA-256.",
                        sample_id=sid,
                    )
                )
            else:
                prior_mask = mask_hashes.get(mask_hash)
                if prior_mask is not None:
                    errors.append(
                        _err(
                            "duplicate_mask_hash",
                            "Mask content is assigned to multiple records.",
                            sample_id=sid,
                        )
                    )
                else:
                    mask_hashes[mask_hash] = str(sid)
        elif mask_hash is not None:
            errors.append(
                _err(
                    "orphan_mask_hash",
                    "mask_sha256 cannot exist without mask_ref.",
                    sample_id=sid,
                )
            )
        group = row.get("acquisition_group")
        if group is not None:
            if not isinstance(group, str) or not group.strip():
                errors.append(
                    _err(
                        "invalid_group",
                        "acquisition_group must be null or non-empty.",
                        sample_id=sid,
                    )
                )
            elif isinstance(role, str):
                groups[group].add((role, str(split)))
        exposure = row.get("exposure_status")
        if not isinstance(exposure, str) or exposure not in EXPOSURE_STATUSES:
            errors.append(
                _err(
                    "exposure_status",
                    "Unknown or missing exposure status.",
                    sample_id=sid,
                )
            )
        if (
            not isinstance(row.get("provenance_ref"), str)
            or not row["provenance_ref"].strip()
        ):
            errors.append(
                _err(
                    "provenance_ref",
                    "provenance_ref is required; use an explicit unresolved reference rather than omitting it.",
                    sample_id=sid,
                )
            )
        if (
            not isinstance(row.get("governance_status"), str)
            or row.get("governance_status") not in GOVERNANCE_STATUSES
        ):
            errors.append(
                _err(
                    "record_governance_status",
                    "Unknown record governance status.",
                    sample_id=sid,
                )
            )
        if type(row.get("quarantined")) is not bool:
            errors.append(
                _err(
                    "quarantine_status",
                    "quarantined must be an explicit boolean.",
                    sample_id=sid,
                )
            )
    for _group, assignments in groups.items():
        protected = {
            assignment for assignment in assignments if assignment[0] in _SPLIT_FOR_ROLE
        }
        if len(protected) > 1:
            errors.append(
                _err("group_leakage", "An acquisition group crosses protected roles.")
            )
    expected_dataset_fingerprint: str | None
    expected_split_fingerprint: str | None
    try:
        expected_dataset_fingerprint = dataset_content_fingerprint(records)
        expected_split_fingerprint = split_fingerprint(records)
    except (TypeError, ValueError):
        expected_dataset_fingerprint = expected_split_fingerprint = None
        errors.append(
            _err(
                "manifest_not_strict_json",
                "Manifest record values cannot be serialized as strict JSON.",
            )
        )
    if manifest.get("dataset_fingerprint") != expected_dataset_fingerprint:
        errors.append(
            _err(
                "dataset_fingerprint_mismatch",
                "dataset_fingerprint does not match sample image/mask identities.",
            )
        )
    if manifest.get("split_fingerprint") != expected_split_fingerprint:
        errors.append(
            _err(
                "split_fingerprint_mismatch",
                "split_fingerprint does not match sample role assignments.",
            )
        )
    try:
        actual_manifest_fingerprint = manifest_fingerprint(manifest)
    except (TypeError, ValueError):
        actual_manifest_fingerprint = None
        errors.append(
            _err(
                "manifest_not_strict_json",
                "Manifest contains a non-JSON or non-finite value.",
            )
        )
    if isinstance(manifest.get("manifest_fingerprint"), str):
        if (
            actual_manifest_fingerprint is not None
            and manifest["manifest_fingerprint"] != actual_manifest_fingerprint
        ):
            errors.append(
                _err(
                    "manifest_fingerprint_mismatch",
                    "Declared manifest fingerprint does not match canonical content.",
                )
            )
    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "record_count": len(records),
        "categories": sorted(categories),
        "content_fingerprint": actual_manifest_fingerprint,
    }


def _unsafe_ref(value: str) -> bool:
    posix = PurePosixPath(value.replace("\\", "/"))
    return (
        posix.is_absolute()
        or PureWindowsPath(value).is_absolute()
        or bool(PureWindowsPath(value).drive)
        or "://" in value
        or ".." in posix.parts
    )


def _validate_quarantine_registry(value: Any) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    if (
        not isinstance(value, Mapping)
        or value.get("schema_name") != "industrialguard.quarantine_registry"
        or value.get("schema_version") != "1.0"
    ):
        return [
            _err(
                "quarantine_registry_invalid",
                "A version 1.0 quarantine registry is required.",
            )
        ]
    entries = value.get("entries")
    if not isinstance(entries, list):
        return [
            _err("quarantine_registry_invalid", "Quarantine entries must be an array.")
        ]
    for entry in entries:
        if not isinstance(entry, Mapping):
            errors.append(
                _err(
                    "quarantine_entry_invalid",
                    "Each quarantine entry must be an object.",
                )
            )
            continue
        required_text = ("dataset", "category", "split", "reason", "resolution_status")
        if not all(
            isinstance(entry.get(key), str) and entry[key].strip()
            for key in required_text
        ):
            errors.append(
                _err(
                    "quarantine_entry_invalid",
                    "Quarantine dataset/category/split/reason/status fields are required.",
                )
            )
        if entry.get("sample_id") is not None and not isinstance(
            entry.get("sample_id"), str
        ):
            errors.append(
                _err(
                    "quarantine_entry_invalid",
                    "Quarantine sample_id must be null or a string.",
                )
            )
        exposure = entry.get("exposure_status")
        if not isinstance(exposure, str) or exposure not in EXPOSURE_STATUSES:
            errors.append(
                _err(
                    "quarantine_entry_invalid", "Quarantine exposure_status is invalid."
                )
            )
        if entry.get("quarantined") is not True:
            errors.append(
                _err(
                    "quarantine_entry_invalid",
                    "Registry entries must remain actively quarantined.",
                )
            )
        refs = entry.get("evidence_refs")
        if (
            not isinstance(refs, list)
            or not refs
            or not all(isinstance(ref, str) and ref for ref in refs)
        ):
            errors.append(
                _err(
                    "quarantine_evidence_missing",
                    "Each quarantine entry requires evidence references.",
                )
            )
    return errors


def evaluate_readiness(
    manifest: Any,
    registry: Any,
    *,
    usage: Literal[
        "training",
        "validation",
        "calibration",
        "benchmark",
        "final_evaluation",
        "commercial",
    ],
    category: str | None = None,
    sample_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Return a deterministic GO/CONDITIONAL_GO/NO_GO decision with evidence."""
    validation = validate_governance_manifest(manifest)
    failed: list[dict[str, Any]] = list(validation["errors"])
    warnings: list[dict[str, Any]] = []
    missing: list[str] = []
    dataset_id = manifest.get("dataset_id") if isinstance(manifest, Mapping) else None
    if not isinstance(usage, str) or usage not in _ROLES_FOR_USAGE:
        failed.append(_err("usage_unknown", f"Unsupported requested usage {usage!r}."))
    if (
        not isinstance(registry, Mapping)
        or registry.get("schema_name") != "industrialguard.dataset_governance_registry"
        or registry.get("schema_version") != "1.0"
    ):
        failed.append(
            _err(
                "registry_invalid",
                "Governance registry is missing or has an unsupported schema.",
            )
        )
        registry = {}
    datasets = registry.get("datasets", {}) if isinstance(registry, Mapping) else {}
    dataset = (
        datasets.get(dataset_id, {})
        if isinstance(datasets, Mapping) and isinstance(dataset_id, str)
        else {}
    )
    if not isinstance(dataset, Mapping):
        dataset = {}
    if not dataset:
        missing.append("dataset governance entry")
        failed.append(
            _err("dataset_unregistered", "Dataset has no governance registry entry.")
        )
    expected_status = dataset.get("governance_status")
    allowed = (
        "COMMERCIAL_APPROVED"
        if usage == "commercial"
        else "BENCHMARK_APPROVED"
        if usage in {"benchmark", "final_evaluation"}
        else {"RESEARCH_APPROVED", "BENCHMARK_APPROVED"}
    )
    allowed_statuses = {allowed} if isinstance(allowed, str) else allowed
    if not isinstance(expected_status, str) or expected_status not in allowed_statuses:
        failed.append(
            _err(
                "governance_not_approved",
                f"Dataset status {expected_status!r} does not authorize {usage}.",
            )
        )
    authorized_usages = dataset.get("authorized_usages", [])
    if not isinstance(authorized_usages, list) or usage not in authorized_usages:
        failed.append(
            _err(
                "license_usage_not_authorized",
                "The dataset registry does not explicitly authorize this usage.",
            )
        )
    if usage == "commercial" and dataset.get("license_status") != "COMMERCIAL_APPROVED":
        failed.append(
            _err(
                "commercial_rights_missing",
                "Commercial use requires explicit documented commercial rights.",
            )
        )
    quarantine = (
        registry.get("quarantine_registry", {}) if isinstance(registry, Mapping) else {}
    )
    failed.extend(_validate_quarantine_registry(quarantine))
    quarantine_entries = (
        quarantine.get("entries", []) if isinstance(quarantine, Mapping) else []
    )
    protocol = manifest.get("protocol", {}) if isinstance(manifest, Mapping) else {}
    if (
        not isinstance(protocol, Mapping)
        or not isinstance(protocol.get("status"), str)
        or protocol.get("status") not in {"LOCKED", "EXECUTABLE"}
    ):
        failed.append(
            _err(
                "protocol_not_locked",
                "Evaluation protocol must be LOCKED or EXECUTABLE.",
            )
        )
    if isinstance(protocol, Mapping) and protocol.get("status") == "BLOCKED":
        failed.append(_err("protocol_blocked", "The protocol is explicitly blocked."))
    registry_protocol = (
        registry.get("evaluation_protocol", {}) if isinstance(registry, Mapping) else {}
    )
    if not isinstance(registry_protocol, Mapping):
        failed.append(
            _err(
                "protocol_registry_invalid", "Registry evaluation_protocol is required."
            )
        )
    else:
        if registry_protocol.get("status") == "BLOCKED":
            failed.append(
                _err(
                    "protocol_registry_blocked",
                    "The authoritative evaluation protocol is blocked for execution.",
                )
            )
        if registry_protocol.get("status") not in {"LOCKED", "EXECUTABLE"}:
            failed.append(
                _err(
                    "protocol_registry_invalid",
                    "The authoritative protocol status is not executable.",
                )
            )
        if isinstance(protocol, Mapping) and protocol.get(
            "version"
        ) != registry_protocol.get("version"):
            failed.append(
                _err(
                    "protocol_version_mismatch",
                    "Manifest protocol version differs from the registry protocol.",
                )
            )
    roles = _ROLES_FOR_USAGE.get(usage, set())
    manifest_records = (
        manifest.get("records", []) if isinstance(manifest, Mapping) else []
    )
    if not isinstance(manifest_records, list):
        manifest_records = []
    if not sample_ids:
        failed.append(
            _err(
                "sample_scope_required",
                "An explicit non-empty sample_ids scope is required.",
            )
        )
    selected = [
        r
        for r in manifest_records
        if isinstance(r, Mapping)
        and (category is None or r.get("category") == category)
        and sample_ids is not None
        and r.get("sample_id") in sample_ids
    ]
    found_ids = {r.get("sample_id") for r in selected}
    if sample_ids and found_ids != sample_ids:
        failed.append(
            _err(
                "sample_scope_unknown_id",
                "The requested sample scope contains unknown or out-of-category IDs.",
            )
        )
    if not selected:
        failed.append(
            _err(
                "no_selected_records",
                "No manifest records match the requested category.",
            )
        )
    for row in selected:
        sid = row.get("sample_id")
        if not isinstance(row.get("role"), str) or row.get("role") not in roles:
            failed.append(
                _err(
                    "role_not_authorized",
                    f"Role {row.get('role')!r} is not permitted for {usage}.",
                    sample_id=sid if isinstance(sid, str) else None,
                )
            )
        if row.get("quarantined") is True or row.get("role") == "QUARANTINED":
            failed.append(
                _err(
                    "sample_quarantined",
                    "Quarantined records cannot be used.",
                    sample_id=sid if isinstance(sid, str) else None,
                )
            )
        for entry in quarantine_entries if isinstance(quarantine_entries, list) else []:
            if not isinstance(entry, Mapping):
                continue
            if (
                entry.get("dataset") == dataset_id
                and entry.get("category") == row.get("category")
                and entry.get("split") == row.get("split")
                and (entry.get("sample_id") is None or entry.get("sample_id") == sid)
                and entry.get("quarantined") is True
            ):
                failed.append(
                    _err(
                        "registry_quarantine",
                        "Record matches an active quarantine registry entry.",
                        sample_id=sid if isinstance(sid, str) else None,
                    )
                )
                break
        if not isinstance(row.get("exposure_status"), str) or row.get(
            "exposure_status"
        ) not in {"UNEXPOSED_VERIFIED", "RELEASED_WITH_EVIDENCE"}:
            failed.append(
                _err(
                    "exposure_unverified",
                    "Unknown or exposed records require quarantine or an evidence-backed release.",
                    sample_id=sid if isinstance(sid, str) else None,
                )
            )
        if row.get("governance_status") not in {
            "RESEARCH_APPROVED",
            "BENCHMARK_APPROVED",
        }:
            failed.append(
                _err(
                    "record_not_approved",
                    "Record governance status does not authorize research use.",
                    sample_id=sid if isinstance(sid, str) else None,
                )
            )
        if usage == "calibration" and row.get("label") != 0:
            failed.append(
                _err(
                    "calibration_not_normal_only",
                    "Threshold calibration accepts normal samples only.",
                    sample_id=sid if isinstance(sid, str) else None,
                )
            )
    evidence = (
        list(dataset.get("evidence_refs", []))
        if isinstance(dataset.get("evidence_refs", []), list)
        else []
    )
    if not evidence:
        missing.append("dataset owner/license/provenance evidence references")
        failed.append(
            _err(
                "evidence_missing", "Governance approval requires evidence references."
            )
        )
    limitations = dataset.get("conditional_limitations", [])
    if isinstance(limitations, list):
        warnings.extend(
            _err("conditional_limitation", str(item))
            for item in limitations
            if isinstance(item, str) and item.strip()
        )
    status = "NO_GO" if failed else "CONDITIONAL_GO" if warnings or missing else "GO"
    decision = {
        "decision": status,
        "policy_version": "9.7.1",
        "usage": usage,
        "requested_operation": usage,
        "dataset_id": dataset_id,
        "category": category,
        "manifest_fingerprint": validation.get("content_fingerprint"),
        "checks": {
            "manifest_valid": validation["valid"],
            "dataset_approved": expected_status in allowed_statuses,
            "protocol_locked": isinstance(protocol, Mapping)
            and protocol.get("status") in {"LOCKED", "EXECUTABLE"},
            "selected_record_count": len(selected),
        },
        "failed_checks": failed,
        "warnings": warnings,
        "evidence_references": evidence,
        "missing_information": missing,
        "blocked_datasets": [dataset_id] if status == "NO_GO" and dataset_id else [],
        "blocked_sample_count": len(
            {x.get("sample_id") for x in failed if x.get("sample_id")}
        ),
        "remediation": sorted({x["code"] for x in failed}),
        "authorization_scope": {
            "dataset_id": dataset_id,
            "category": category,
            "usage": usage,
            "sample_ids": sorted(
                str(row.get("sample_id"))
                for row in selected
                if isinstance(row.get("sample_id"), str)
            ),
        },
    }
    trace = json.dumps(decision, sort_keys=True, separators=(",", ":"), allow_nan=False)
    decision["decision_id"] = hashlib.sha256(trace.encode("utf-8")).hexdigest()
    return decision


def load_json_object(path: str) -> dict[str, Any]:
    """Read a UTF-8 JSON object without interpreting referenced file paths."""
    with open(path, encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def require_readiness_for_targets(
    manifest_paths: list[str],
    registry_path: str,
    *,
    targets: Mapping[str, list[str]],
    sample_ids_by_target: Mapping[
        tuple[str, str], set[str] | list[str] | tuple[str, ...]
    ],
    usage: Literal[
        "training",
        "validation",
        "calibration",
        "benchmark",
        "final_evaluation",
        "commercial",
    ],
) -> list[dict[str, Any]]:
    """Require GO for each dataset/category before an execution entry point proceeds."""
    expected_scope_keys = {
        (dataset_id, category)
        for dataset_id, categories in targets.items()
        for category in categories
    }
    if set(sample_ids_by_target) != expected_scope_keys:
        raise ValueError(
            "sample_ids_by_target must contain exactly one explicit scope for every requested dataset/category"
        )
    manifests: dict[str, dict[str, Any]] = {}
    for path in manifest_paths:
        value = load_json_object(path)
        dataset_id = value.get("dataset_id")
        if not isinstance(dataset_id, str) or dataset_id in manifests:
            raise ValueError(
                "Each governance manifest must declare a unique dataset_id."
            )
        manifests[dataset_id] = value
    missing = sorted(set(targets) - set(manifests))
    if missing:
        raise ValueError(
            f"A governance manifest is required for each selected dataset: {', '.join(missing)}."
        )
    registry = load_json_object(registry_path)
    quarantine_path = Path(registry_path).with_name("quarantine_registry.json")
    if not quarantine_path.is_file():
        raise ValueError(
            "The required quarantine_registry.json is missing beside the governance registry."
        )
    registry["quarantine_registry"] = load_json_object(str(quarantine_path))
    decisions = [
        evaluate_readiness(
            manifests[dataset_id],
            registry,
            usage=usage,
            category=category,
            sample_ids=set(sample_ids_by_target[(dataset_id, category)]),
        )
        for dataset_id, categories in targets.items()
        for category in categories
    ]
    blocked = [item for item in decisions if item["decision"] != "GO"]
    if blocked:
        codes = sorted(
            {issue["code"] for item in blocked for issue in item["failed_checks"]}
        )
        raise ValueError(
            f"Dataset governance gate rejected {usage}: {', '.join(codes) or 'conditional decision'}."
        )
    return decisions
