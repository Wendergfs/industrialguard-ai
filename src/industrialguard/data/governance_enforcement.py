"""Runtime governance capabilities and local evidence integrity checks.

This module separates a readiness decision from an execution capability. A
capability is issued only by :func:`authorize_execution`; callers cannot gain
authorization by supplying a boolean. It is an in-process application boundary,
not a sandbox against arbitrary code already executing in the Python process.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Literal

from .governance import (
    _ROLES_FOR_USAGE,
    evaluate_readiness,
    split_fingerprint,
    validate_governance_manifest,
)
from .governance_signatures import (
    SignatureVerificationError,
    load_trust_root_registry,
    verify_signed_envelope,
)

EVIDENCE_SCHEMA = "industrialguard.governance_evidence"
EVIDENCE_VERSION = "1.0"
POLICY_VERSION = "9.7.1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_AUTHORITY = object()
_USAGE_ROLES = _ROLES_FOR_USAGE


def canonical_sample_identity(
    manifest: Mapping[str, Any], record: Mapping[str, Any]
) -> str:
    """Stable sample identity independent of machine-specific absolute paths."""
    fields = {
        "dataset_id": manifest.get("dataset_id"),
        "dataset_version": manifest.get("dataset_version"),
        "category": record.get("category"),
        "sample_id": record.get("sample_id"),
        "split": record.get("split"),
        "role": record.get("role"),
        "image_ref": record.get("image_ref"),
        "mask_ref": record.get("mask_ref"),
        "acquisition_group": record.get("acquisition_group"),
        "image_sha256": record.get("image_sha256"),
        "mask_sha256": record.get("mask_sha256"),
        "provenance_ref": record.get("provenance_ref"),
    }
    payload = json.dumps(
        fields,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        after = os.fstat(stream.fileno())
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError(f"Evidence changed while it was being verified: {path.name}")
    return digest.hexdigest()


def _stat_signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): _freeze_json(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


@dataclass(frozen=True)
class EvidenceVerification:
    evidence_id: str
    evidence_type: str
    subject_dataset: str
    source_ref: str
    content_sha256: str | None
    exists: bool
    structurally_valid: bool
    integrity_verified: bool
    source_authenticated: bool
    substantively_reviewed: bool
    status: str
    errors: tuple[str, ...] = ()
    source_type: str | None = None
    verification_method: str | None = None
    subject_sample: str | None = None
    verified_at: str | None = None
    verifier_present: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_name": EVIDENCE_SCHEMA,
            "schema_version": EVIDENCE_VERSION,
            "evidence_id": self.evidence_id,
            "evidence_type": self.evidence_type,
            "subject_dataset": self.subject_dataset,
            "source_ref_sha256": hashlib.sha256(
                self.source_ref.encode("utf-8")
            ).hexdigest(),
            "source_type": self.source_type,
            "content_sha256": self.content_sha256,
            "verification_method": self.verification_method,
            "subject_sample": self.subject_sample,
            "verified_at": self.verified_at,
            "verifier_present": self.verifier_present,
            "exists": self.exists,
            "structurally_valid": self.structurally_valid,
            "integrity_verified": self.integrity_verified,
            "source_authenticated": self.source_authenticated,
            "substantively_reviewed": self.substantively_reviewed,
            "status": self.status,
            "errors": list(self.errors),
        }


_EVIDENCE_TYPES = {
    "dataset_origin",
    "license",
    "ownership",
    "collection_methodology",
    "sample_identity",
    "historical_exposure",
    "quarantine_release",
    "holdout_independence",
    "annotation_review",
    "split_membership",
    "manifest_integrity",
    "commercial_authorization",
}


def verify_evidence_record(
    record: Any, *, dataset_id: str, evidence_root: str | Path
) -> EvidenceVerification:
    """Verify evidence structure and local document integrity without claims of truth.

    Remote URLs are never fetched. A SHA-256 confirms byte integrity only; it
    does not authenticate the author or prove the document's claims.
    """
    errors: list[str] = []
    if not isinstance(record, Mapping):
        return EvidenceVerification(
            "unknown",
            "unknown",
            dataset_id,
            "",
            None,
            False,
            False,
            False,
            False,
            False,
            "INVALID",
            ("record must be an object",),
        )
    evidence_id = record.get("evidence_id")
    evidence_type = record.get("evidence_type")
    subject = record.get("subject_dataset")
    source_ref = record.get("source_ref")
    expected_hash = record.get("content_sha256")
    source_type = record.get("source_type")
    required_fields = {
        "schema_name",
        "schema_version",
        "evidence_id",
        "evidence_type",
        "subject_dataset",
        "subject_sample",
        "source_type",
        "source_ref",
        "content_sha256",
        "verification_method",
        "verification_status",
        "verified_at",
        "verifier",
        "related_decision",
    }
    if set(record) != required_fields:
        errors.append("evidence fields do not match schema 1.0")
    if (
        record.get("schema_name") != EVIDENCE_SCHEMA
        or record.get("schema_version") != EVIDENCE_VERSION
    ):
        errors.append("unsupported evidence schema")
    if not isinstance(evidence_id, str) or not evidence_id.strip():
        errors.append("evidence_id is required")
        evidence_id = "unknown"
    if evidence_type not in _EVIDENCE_TYPES:
        errors.append("unsupported evidence_type")
        evidence_type = str(evidence_type or "unknown")
    if subject != dataset_id:
        errors.append("subject_dataset mismatch")
    if not isinstance(source_ref, str) or not source_ref.strip():
        errors.append("source_ref is required")
        source_ref = ""
    if source_type not in {"local_file", "remote_reference", "external_statement"}:
        errors.append("unsupported source_type")
    if source_type == "local_file" and (
        not isinstance(expected_hash, str) or not _SHA256.fullmatch(expected_hash)
    ):
        errors.append("local evidence requires a lowercase SHA-256")
    if (
        source_type != "local_file"
        and expected_hash is not None
        and (not isinstance(expected_hash, str) or not _SHA256.fullmatch(expected_hash))
    ):
        errors.append("content_sha256 must be null or a lowercase SHA-256")
    method = record.get("verification_method")
    if method not in {"local_sha256", "unverified_remote", "trusted_signature"}:
        errors.append("unsupported verification method")
    if source_type == "local_file" and method != "local_sha256":
        errors.append("local files require local_sha256 verification")
    if source_type != "local_file" and method == "local_sha256":
        errors.append("local_sha256 cannot verify a non-local source")
    if record.get("verification_status") not in {"UNVERIFIED", "INTEGRITY_VERIFIED"}:
        errors.append("verification_status must be UNVERIFIED or INTEGRITY_VERIFIED")
    if record.get("verified_at") is not None and not isinstance(
        record.get("verified_at"), str
    ):
        errors.append("verified_at must be a string or null")
    elif isinstance(record.get("verified_at"), str):
        try:
            datetime.fromisoformat(record["verified_at"])
        except ValueError:
            errors.append("verified_at must be ISO-8601")
    if record.get("verifier") is not None and not isinstance(
        record.get("verifier"), str
    ):
        errors.append("verifier must be a string or null")
    if (
        not isinstance(record.get("related_decision"), str)
        or not record["related_decision"].strip()
    ):
        errors.append("related_decision is required")
    if record.get("subject_sample") is not None and not isinstance(
        record.get("subject_sample"), str
    ):
        errors.append("subject_sample must be a string or null")
    if errors:
        return EvidenceVerification(
            str(evidence_id),
            str(evidence_type),
            dataset_id,
            str(source_ref),
            expected_hash if isinstance(expected_hash, str) else None,
            False,
            False,
            False,
            False,
            False,
            "INVALID",
            tuple(errors),
            str(source_type) if source_type else None,
            str(method) if method else None,
            record.get("subject_sample")
            if isinstance(record.get("subject_sample"), str)
            else None,
            record.get("verified_at")
            if isinstance(record.get("verified_at"), str)
            else None,
            bool(record.get("verifier")),
        )
    if source_type != "local_file":
        return EvidenceVerification(
            str(evidence_id),
            str(evidence_type),
            dataset_id,
            str(source_ref),
            expected_hash,
            False,
            True,
            False,
            False,
            False,
            "UNVERIFIED",
            ("remote/external evidence is not fetched or authenticated",),
            str(source_type),
            str(method),
            record.get("subject_sample"),
            record.get("verified_at"),
            bool(record.get("verifier")),
        )
    logical = PurePosixPath(str(source_ref).replace("\\", "/"))
    if (
        logical.is_absolute()
        or ".." in logical.parts
        or ":" in str(source_ref)
        or "?" in str(source_ref)
    ):
        return EvidenceVerification(
            str(evidence_id),
            str(evidence_type),
            dataset_id,
            str(source_ref),
            str(expected_hash),
            False,
            True,
            False,
            False,
            False,
            "UNVERIFIED",
            ("unsafe or remote evidence source is not fetched",),
            str(source_type),
            str(method),
            record.get("subject_sample"),
            record.get("verified_at"),
            bool(record.get("verifier")),
        )
    root = Path(evidence_root).resolve()
    candidate = root / Path(*logical.parts)
    probe = candidate
    has_symlink = False
    while probe != root and probe != probe.parent:
        if probe.is_symlink():
            has_symlink = True
            break
        probe = probe.parent
    path = candidate.resolve()
    if not path.is_relative_to(root) or has_symlink or not path.is_file():
        return EvidenceVerification(
            str(evidence_id),
            str(evidence_type),
            dataset_id,
            str(source_ref),
            str(expected_hash),
            False,
            True,
            False,
            False,
            False,
            "UNVERIFIED",
            ("local evidence file is missing or escapes evidence_root",),
            str(source_type),
            str(method),
            record.get("subject_sample"),
            record.get("verified_at"),
            bool(record.get("verifier")),
        )
    try:
        actual_hash = _sha256(path)
    except (OSError, ValueError):
        return EvidenceVerification(
            str(evidence_id),
            str(evidence_type),
            dataset_id,
            str(source_ref),
            str(expected_hash),
            True,
            True,
            False,
            False,
            False,
            "UNVERIFIED",
            ("local evidence could not be read stably",),
            str(source_type),
            str(method),
            record.get("subject_sample"),
            record.get("verified_at"),
            bool(record.get("verifier")),
        )
    matches = actual_hash == expected_hash
    status = "INTEGRITY_VERIFIED" if matches else "INVALID"
    return EvidenceVerification(
        str(evidence_id),
        str(evidence_type),
        dataset_id,
        str(source_ref),
        actual_hash,
        True,
        True,
        matches,
        False,
        False,
        status,
        () if matches else ("content fingerprint mismatch",),
        str(source_type),
        str(method),
        record.get("subject_sample"),
        record.get("verified_at"),
        bool(record.get("verifier")),
    )


@dataclass(frozen=True, init=False)
class ExecutionAuthorization:
    """Immutable, validator-issued capability scoped to exact manifest/policy inputs."""

    dataset_id: str
    dataset_version: str
    categories: tuple[str, ...]
    sample_ids: tuple[str, ...]
    usage: str
    manifest_fingerprint: str
    split_fingerprint: str
    policy_fingerprint: str
    policy_version: str
    issued_at_ns: int
    decision_id: str
    _authority: object
    _manifest_path: Path
    _registry_path: Path
    _evidence_root: Path
    _manifest_snapshot: str
    _registry_snapshot: str
    _manifest: Mapping[str, Any]
    _registry: Mapping[str, Any]
    _file_stat_snapshot: Mapping[str, tuple[int, int, int, int, int]]
    _decision_trace: Mapping[str, Any]
    _trust_root_registry_path: Path | None
    _trust_root_registry_sha256: str | None

    def __init__(self, **kwargs: Any) -> None:
        authority = kwargs.pop("_authority", None)
        if authority is not _AUTHORITY:
            raise TypeError(
                "ExecutionAuthorization is issued only by the governance validator"
            )
        object.__setattr__(self, "_authority", authority)
        for key, value in kwargs.items():
            object.__setattr__(self, key, value)

    @property
    def is_validated(self) -> bool:
        return self._authority is _AUTHORITY

    def decision_trace(self) -> dict[str, Any]:
        """Return an immutable-decision snapshot without local paths or secrets."""
        return json.loads(
            json.dumps(dict(self._decision_trace), sort_keys=True, allow_nan=False)
        )

    def verify_current(self) -> None:
        """Reject stale manifest/registry/evidence snapshots before use."""
        for raw_path, expected in self._file_stat_snapshot.items():
            try:
                actual = _stat_signature(Path(raw_path))
            except OSError as exc:
                raise PermissionError(
                    "A governance input or evidence file disappeared after authorization"
                ) from exc
            if actual != expected:
                raise PermissionError(
                    "A governance input or evidence file changed after authorization"
                )
        if self._trust_root_registry_path is not None:
            try:
                load_trust_root_registry(
                    self._trust_root_registry_path,
                    expected_sha256=str(self._trust_root_registry_sha256),
                )
            except SignatureVerificationError as exc:
                raise PermissionError(
                    "Pinned trust-root registry changed after authorization"
                ) from exc
        # Local execution assumes governance inputs are immutable while a run
        # is active. Device/inode/size/mtime/ctime changes invalidate the token;
        # file payloads consumed by the dataset are still SHA-256 checked.

    def authorized_record(
        self, *, category: str, image_ref: str, usage_role: str
    ) -> Mapping[str, Any]:
        self.verify_current()
        if category not in self.categories:
            raise PermissionError(
                f"Category {category!r} is outside authorization scope"
            )
        rows = [
            row
            for row in self._manifest.get("records", [])
            if isinstance(row, Mapping)
            and row.get("category") == category
            and row.get("image_ref") == image_ref
        ]
        if len(rows) != 1:
            raise PermissionError(
                f"Expected exactly one authorized manifest record for {image_ref!r}"
            )
        row = rows[0]
        if row.get("sample_id") not in self.sample_ids:
            raise PermissionError("Sample ID is outside the authorization scope")
        permitted = _USAGE_ROLES.get(self.usage, set())
        if usage_role not in permitted or row.get("role") != usage_role:
            raise PermissionError(
                f"Manifest role {row.get('role')!r} is not authorized for {self.usage}"
            )
        if row.get("quarantined") is not False or row.get("exposure_status") not in {
            "UNEXPOSED_VERIFIED",
            "RELEASED_WITH_EVIDENCE",
        }:
            raise PermissionError(
                "Sample quarantine or exposure state blocks execution"
            )
        return MappingProxyType(dict(row))

    def _assert_row_scope(self, row: Mapping[str, Any]) -> None:
        if (
            row.get("dataset_id") != self.dataset_id
            or row.get("category") not in self.categories
            or row.get("sample_id") not in self.sample_ids
            or row.get("role") not in _USAGE_ROLES.get(self.usage, set())
        ):
            raise PermissionError("Manifest row is outside the authorization scope")

    def verify_batch(self, batch: Any, *, usage_role: str) -> None:
        """Check consumed sample IDs and normal labels at a model fit boundary."""
        self.verify_current()
        if not isinstance(batch, Mapping):
            raise PermissionError("Governed model batches must be mappings")
        if usage_role not in _USAGE_ROLES.get(self.usage, set()):
            raise PermissionError(
                f"Capability usage {self.usage!r} cannot consume role {usage_role!r}"
            )
        sample_ids = batch.get("sample_id")
        if isinstance(sample_ids, str):
            sample_ids = [sample_ids]
        if not isinstance(sample_ids, (list, tuple)) or not sample_ids:
            raise PermissionError("Governed batch is missing explicit sample_id values")
        if any(
            not isinstance(sample_id, str) or sample_id not in self.sample_ids
            for sample_id in sample_ids
        ):
            raise PermissionError("Batch contains a sample ID outside capability scope")
        labels = batch.get("label")
        if labels is None:
            raise PermissionError("Governed batch is missing explicit binary labels")
        if hasattr(labels, "detach"):
            labels = labels.detach().cpu().tolist()
        if not isinstance(labels, (list, tuple)):
            labels = [labels]
        if len(labels) != len(sample_ids) or any(
            type(label) is not int or label != 0 for label in labels
        ):
            raise PermissionError(
                "TRAIN, VALIDATION, and CALIBRATION batches require one explicit normal label (0) per sample"
            )
        for field, expected in (
            ("dataset", self.dataset_id),
            ("category", None),
        ):
            values = batch.get(field)
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, (list, tuple)) or len(values) != len(sample_ids):
                raise PermissionError(
                    f"Governed batch is missing aligned {field} values"
                )
            if field == "dataset" and any(value != expected for value in values):
                raise PermissionError("Batch dataset identity differs from capability")
            if field == "category" and any(
                value not in self.categories for value in values
            ):
                raise PermissionError("Batch category is outside capability scope")
        records_by_id = {
            row.get("sample_id"): row
            for row in self._manifest.get("records", [])
            if isinstance(row, Mapping)
        }
        if any(
            records_by_id.get(sample_id, {}).get("role") != usage_role
            for sample_id in sample_ids
        ):
            raise PermissionError("Batch sample role differs from capability role")

    def verify_file(
        self,
        row: Mapping[str, Any],
        path: str | Path,
        *,
        kind: Literal["image", "mask"],
    ) -> None:
        self.verify_current()
        self._assert_row_scope(row)
        reference_key, hash_key = (
            ("image_ref", "image_sha256")
            if kind == "image"
            else ("mask_ref", "mask_sha256")
        )
        path = Path(path)
        expected_ref, expected_hash = row.get(reference_key), row.get(hash_key)
        if (
            not isinstance(expected_ref, str)
            or not isinstance(expected_hash, str)
            or not _SHA256.fullmatch(expected_hash)
        ):
            raise PermissionError(f"Manifest {kind} binding is missing or malformed")
        if _sha256(path) != expected_hash:
            raise PermissionError(
                f"Loaded {kind} content does not match the authorized manifest hash"
            )

    def verify_payload(
        self, row: Mapping[str, Any], payload: bytes, *, kind: Literal["image", "mask"]
    ) -> None:
        """Bind decoded bytes to the manifest, closing path replacement TOCTOU."""
        self.verify_current()
        self._assert_row_scope(row)
        hash_key = "image_sha256" if kind == "image" else "mask_sha256"
        expected_hash = row.get(hash_key)
        if (
            not isinstance(expected_hash, str)
            or hashlib.sha256(payload).hexdigest() != expected_hash
        ):
            raise PermissionError(
                f"Consumed {kind} bytes do not match the authorized manifest hash"
            )


def authorize_execution(
    manifest_path: str | Path,
    registry_path: str | Path,
    *,
    usage: Literal[
        "training",
        "validation",
        "calibration",
        "benchmark",
        "final_evaluation",
        "commercial",
    ],
    categories: list[str] | tuple[str, ...],
    sample_ids: list[str] | tuple[str, ...] | set[str],
    evidence_root: str | Path,
    trust_root_registry_path: str | Path | None = None,
    expected_trust_root_registry_sha256: str | None = None,
) -> ExecutionAuthorization:
    """Validate local governance inputs and issue a scoped runtime capability."""
    manifest_file, registry_file = (
        Path(manifest_path).resolve(),
        Path(registry_path).resolve(),
    )
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        registry = json.loads(registry_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionError(
            "Governance manifest or registry is unavailable or malformed"
        ) from exc
    if not isinstance(manifest, dict) or not isinstance(registry, dict):
        raise PermissionError("Governance manifest and registry must be JSON objects")
    quarantine_path = registry_file.with_name("quarantine_registry.json")
    if quarantine_path.is_file():
        registry["quarantine_registry"] = json.loads(
            quarantine_path.read_text(encoding="utf-8")
        )
    validation = validate_governance_manifest(manifest)
    if not validation.get("valid"):
        raise PermissionError(
            "Governance manifest failed structural and fingerprint validation"
        )
    dataset_id = manifest["dataset_id"]
    selected = tuple(sorted(set(categories)))
    if not selected or any(
        not isinstance(category, str) or not category for category in selected
    ):
        raise PermissionError("At least one explicit category is required")
    if not isinstance(sample_ids, (list, tuple, set)) or not sample_ids:
        raise PermissionError("A non-empty explicit sample_ids scope is required")
    if any(not isinstance(sample_id, str) or not sample_id for sample_id in sample_ids):
        raise PermissionError("Authorization sample IDs must be non-empty strings")
    scoped_ids = tuple(sorted(set(sample_ids)))
    if len(scoped_ids) != len(sample_ids):
        raise PermissionError("Authorization sample IDs must be unique")
    role_set = _USAGE_ROLES.get(usage, set())
    record_by_id = {
        row.get("sample_id"): row
        for row in manifest.get("records", [])
        if isinstance(row, Mapping)
    }
    for sample_id in scoped_ids:
        row = record_by_id.get(sample_id)
        if row is None:
            raise PermissionError(
                f"Unknown sample ID in authorization scope: {sample_id}"
            )
        if row.get("category") not in selected:
            raise PermissionError(
                f"Sample {sample_id!r} is outside requested categories"
            )
        if row.get("role") not in role_set:
            raise PermissionError(
                f"Sample {sample_id!r} role {row.get('role')!r} is not permitted for {usage}"
            )
        if row.get("quarantined") is not False or row.get("exposure_status") not in {
            "UNEXPOSED_VERIFIED",
            "RELEASED_WITH_EVIDENCE",
        }:
            raise PermissionError(
                f"Sample {sample_id!r} is quarantined or exposure-unverified"
            )
    dataset_registry = registry.get("datasets", {}).get(dataset_id, {})
    evidence_records = (
        dataset_registry.get("evidence_records", [])
        if isinstance(dataset_registry, Mapping)
        else []
    )
    if not isinstance(evidence_records, list) or not evidence_records:
        raise PermissionError(
            "No verifiable evidence records are registered for this dataset"
        )
    trust_roots: dict[str, Any] | None = None
    trust_root_path: Path | None = None
    if trust_root_registry_path is not None:
        trust_root_path = Path(trust_root_registry_path).resolve()
        if not expected_trust_root_registry_sha256:
            raise PermissionError(
                "Trust-root registry requires an independently provisioned SHA-256 pin"
            )
        try:
            trust_roots = load_trust_root_registry(
                trust_root_path,
                expected_sha256=expected_trust_root_registry_sha256,
            )
        except SignatureVerificationError as exc:
            raise PermissionError(f"Trust-root validation failed: {exc}") from exc
    signed_records = dataset_registry.get("signed_evidence", [])
    if not isinstance(signed_records, list):
        raise PermissionError("signed_evidence must be a list")
    if dataset_registry.get("evidence_signature_policy") != "required":
        raise PermissionError(
            "Dataset governance must explicitly require signed evidence"
        )
    signature_required = True
    if trust_roots is None or not expected_trust_root_registry_sha256:
        raise PermissionError(
            "Dataset policy requires signed evidence and a pinned trust-root registry"
        )
    verified_ids: set[str] = set()
    signature_statuses: list[dict[str, Any]] = []
    signed_by_id: dict[str, Mapping[str, Any]] = {}
    for envelope in signed_records:
        if not isinstance(envelope, Mapping) or not isinstance(
            envelope.get("payload"), Mapping
        ):
            raise PermissionError("A signed evidence envelope is malformed")
        evidence_id = envelope["payload"].get("evidence_id")
        if not isinstance(evidence_id, str) or evidence_id in signed_by_id:
            raise PermissionError("Signed evidence IDs must be unique strings")
        signed_by_id[evidence_id] = envelope
    registered_evidence_ids: list[str] = []
    for evidence_record in evidence_records:
        evidence_id = (
            evidence_record.get("evidence_id")
            if isinstance(evidence_record, Mapping)
            else None
        )
        if not isinstance(evidence_id, str) or not evidence_id:
            raise PermissionError("Evidence record IDs must be present and unique")
        registered_evidence_ids.append(evidence_id)
    if len(set(registered_evidence_ids)) != len(registered_evidence_ids):
        raise PermissionError("Evidence record IDs must be present and unique")
    missing_signatures = set(registered_evidence_ids) - set(signed_by_id)
    if missing_signatures:
        raise PermissionError(
            f"Evidence {min(missing_signatures)} is missing its required signature"
        )
    extra_signatures = set(signed_by_id) - set(registered_evidence_ids)
    if extra_signatures:
        raise PermissionError(
            f"Signed evidence references unregistered evidence {min(extra_signatures)}"
        )
    for evidence in evidence_records:
        evidence_verification = verify_evidence_record(
            evidence, dataset_id=dataset_id, evidence_root=evidence_root
        )
        if evidence_verification.status != "INTEGRITY_VERIFIED":
            raise PermissionError(
                "Evidence verification failed for "
                f"{evidence_verification.evidence_id}: {evidence_verification.status}"
            )
        verified_ids.add(evidence_verification.evidence_id)
        envelope = signed_by_id.get(evidence_verification.evidence_id)
        if signature_required and envelope is None:
            raise PermissionError(
                f"Evidence {evidence_verification.evidence_id} is missing its required signature"
            )
        if envelope is not None:
            if trust_roots is None or not expected_trust_root_registry_sha256:
                raise PermissionError(
                    "Signed evidence is present but no pinned trust-root registry was supplied"
                )
            payload = envelope.get("payload")
            if not isinstance(payload, Mapping) or payload.get("evidence") != evidence:
                raise PermissionError(
                    f"Signed evidence payload does not bind record {evidence_verification.evidence_id}"
                )
            try:
                signature = verify_signed_envelope(
                    envelope,
                    trust_roots,
                    expected_purpose="dataset_evidence",
                    expected_dataset_id=dataset_id,
                    expected_dataset_version=manifest["dataset_version"],
                    expected_categories=set(selected),
                    expected_evidence_id=evidence_verification.evidence_id,
                    expected_trust_registry_sha256=expected_trust_root_registry_sha256,
                )
            except SignatureVerificationError as exc:
                raise PermissionError(
                    f"Evidence signature failed for {evidence_verification.evidence_id}: {exc}"
                ) from exc
            signature_statuses.append(signature.to_dict())
    if not set(dataset_registry.get("evidence_refs", [])) <= verified_ids:
        raise PermissionError(
            "Every governance evidence reference must resolve to an integrity-verified evidence record"
        )
    evidence_by_id = {
        str(item.get("evidence_id")): item
        for item in evidence_records
        if isinstance(item, Mapping) and isinstance(item.get("evidence_id"), str)
    }
    for row in manifest.get("records", []):
        if not isinstance(row, Mapping):
            continue
        provenance_ref = row.get("provenance_ref")
        normalized_ref = (
            provenance_ref.removeprefix("evidence:")
            if isinstance(provenance_ref, str)
            else ""
        )
        evidence = evidence_by_id.get(normalized_ref)
        if evidence is None:
            raise PermissionError(
                f"Sample {row.get('sample_id')!r} provenance_ref is not bound to a verified evidence record"
            )
        subject_sample = evidence.get("subject_sample")
        if subject_sample is not None and subject_sample != row.get("sample_id"):
            raise PermissionError(
                f"Sample {row.get('sample_id')!r} references evidence for another sample"
            )
    decisions: list[dict[str, Any]] = []
    for category in selected:
        category_sample_ids = {
            sample_id
            for sample_id in scoped_ids
            if record_by_id[sample_id].get("category") == category
        }
        readiness_result = evaluate_readiness(
            manifest,
            registry,
            usage=usage,
            category=category,
            sample_ids=category_sample_ids,
        )
        if readiness_result.get("decision") != "GO":
            raise PermissionError(
                "Governance decision "
                f"{readiness_result.get('decision')} blocks {usage} for {category}"
            )
        decisions.append(readiness_result)
    registry_digest = hashlib.sha256(
        json.dumps(
            registry, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    split_digest = split_fingerprint(manifest["records"])
    governed_paths = {manifest_file, registry_file}
    if trust_root_path is not None:
        governed_paths.add(trust_root_path)
    if quarantine_path.is_file():
        governed_paths.add(quarantine_path.resolve())
    for evidence in evidence_records:
        if (
            isinstance(evidence, Mapping)
            and evidence.get("source_type") == "local_file"
            and isinstance(evidence.get("source_ref"), str)
        ):
            logical = PurePosixPath(evidence["source_ref"].replace("\\", "/"))
            source = (Path(evidence_root).resolve() / Path(*logical.parts)).resolve()
            if source.is_file():
                governed_paths.add(source)
    file_stats = MappingProxyType(
        {str(path): _stat_signature(path) for path in governed_paths}
    )
    evidence_statuses = [
        verify_evidence_record(
            item, dataset_id=dataset_id, evidence_root=evidence_root
        ).to_dict()
        for item in evidence_records
    ]
    trace_core = {
        "schema_name": "industrialguard.governance_decision",
        "schema_version": "1.0",
        "policy_version": POLICY_VERSION,
        "dataset_id": dataset_id,
        "dataset_version": manifest["dataset_version"],
        "manifest_fingerprint": manifest["manifest_fingerprint"],
        "split_fingerprint": split_digest,
        "requested_operation": usage,
        "authorization_scope": {
            "categories": list(selected),
            "roles": sorted(_USAGE_ROLES.get(usage, set())),
            "sample_ids": list(scoped_ids),
        },
        "checks": {
            "manifest_valid": True,
            "evidence_integrity": True,
            "readiness_go": True,
        },
        "evidence": evidence_statuses,
        "evidence_signatures": signature_statuses,
        "warnings": [
            warning
            for decision in decisions
            for warning in decision.get("warnings", [])
        ],
        "blocking_reasons": [],
        "remediation": [],
        "issued_at_ns": time.time_ns(),
    }
    decision_identity = {
        key: value for key, value in trace_core.items() if key != "issued_at_ns"
    }
    trace_core["decision_id"] = hashlib.sha256(
        json.dumps(
            decision_identity, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return ExecutionAuthorization(
        _authority=_AUTHORITY,
        dataset_id=dataset_id,
        dataset_version=manifest["dataset_version"],
        categories=selected,
        sample_ids=scoped_ids,
        usage=usage,
        manifest_fingerprint=manifest["manifest_fingerprint"],
        split_fingerprint=split_digest,
        policy_fingerprint=registry_digest,
        policy_version=POLICY_VERSION,
        issued_at_ns=trace_core["issued_at_ns"],
        decision_id=trace_core["decision_id"],
        _manifest_path=manifest_file,
        _registry_path=registry_file,
        _evidence_root=Path(evidence_root).resolve(),
        _manifest_snapshot=manifest["manifest_fingerprint"],
        _registry_snapshot=registry_digest,
        _manifest=_freeze_json(manifest),
        _registry=_freeze_json(registry),
        _file_stat_snapshot=file_stats,
        _decision_trace=MappingProxyType(trace_core),
        _trust_root_registry_path=trust_root_path,
        _trust_root_registry_sha256=expected_trust_root_registry_sha256,
    )


def authorize_targets(
    manifest_paths: list[str | Path],
    registry_path: str | Path,
    *,
    targets: Mapping[str, list[str]],
    sample_ids_by_target: Mapping[
        tuple[str, str], list[str] | tuple[str, ...] | set[str]
    ],
    usage: Literal[
        "training",
        "validation",
        "calibration",
        "benchmark",
        "final_evaluation",
        "commercial",
    ],
    evidence_root: str | Path | None = None,
    trust_root_registry_path: str | Path | None = None,
    expected_trust_root_registry_sha256: str | None = None,
) -> dict[tuple[str, str], ExecutionAuthorization]:
    """Issue one narrowly scoped capability per selected dataset/category."""
    expected_scope_keys = {
        (dataset_id, category)
        for dataset_id, categories in targets.items()
        for category in categories
    }
    if set(sample_ids_by_target) != expected_scope_keys:
        raise PermissionError(
            "sample_ids_by_target must contain exactly one explicit scope for every requested dataset/category"
        )
    manifests: dict[str, Path] = {}
    for raw_path in manifest_paths:
        path = Path(raw_path)
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PermissionError(
                "A governance manifest is unavailable or malformed"
            ) from exc
        dataset_id = value.get("dataset_id") if isinstance(value, dict) else None
        if not isinstance(dataset_id, str) or dataset_id in manifests:
            raise PermissionError("Governance manifests must have unique dataset IDs")
        manifests[dataset_id] = path
    registry = Path(registry_path).resolve()
    evidence_directory = (
        Path(evidence_root).resolve() if evidence_root else registry.parent / "evidence"
    )
    contexts: dict[tuple[str, str], ExecutionAuthorization] = {}
    for dataset_id, categories in targets.items():
        manifest = manifests.get(dataset_id)
        if manifest is None:
            raise PermissionError(
                f"No governance manifest was supplied for {dataset_id}"
            )
        for category in categories:
            contexts[(dataset_id, category)] = authorize_execution(
                manifest,
                registry,
                usage=usage,
                categories=[category],
                sample_ids=sample_ids_by_target[(dataset_id, category)],
                evidence_root=evidence_directory,
                trust_root_registry_path=trust_root_registry_path,
                expected_trust_root_registry_sha256=expected_trust_root_registry_sha256,
            )
    return contexts


def sample_ids_for_targets(
    manifest_paths: list[str | Path],
    *,
    targets: Mapping[str, list[str]],
    usage: str,
) -> dict[tuple[str, str], list[str]]:
    """Build explicit per-dataset/category IDs from the one role policy."""
    roles = _USAGE_ROLES.get(usage)
    if not roles:
        raise ValueError(f"Unsupported governance usage {usage!r}")
    manifests: dict[str, Mapping[str, Any]] = {}
    for raw_path in manifest_paths:
        try:
            value = json.loads(Path(raw_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PermissionError(
                "A governance manifest is unavailable or malformed"
            ) from exc
        dataset_id = value.get("dataset_id") if isinstance(value, Mapping) else None
        if not isinstance(dataset_id, str) or dataset_id in manifests:
            raise PermissionError("Governance manifests must have unique dataset IDs")
        manifests[dataset_id] = value
    result: dict[tuple[str, str], list[str]] = {}
    for dataset_id, categories in targets.items():
        manifest = manifests.get(dataset_id)
        if manifest is None:
            raise PermissionError(
                f"No governance manifest was supplied for {dataset_id}"
            )
        for category in categories:
            ids = sorted(
                row["sample_id"]
                for row in manifest.get("records", [])
                if isinstance(row, Mapping)
                and row.get("category") == category
                and row.get("role") in roles
                and isinstance(row.get("sample_id"), str)
                and row.get("quarantined") is False
                and row.get("exposure_status")
                in {"UNEXPOSED_VERIFIED", "RELEASED_WITH_EVIDENCE"}
            )
            result[(dataset_id, category)] = ids
    return result
