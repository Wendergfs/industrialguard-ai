"""Validation and loading of user-managed independent image manifests.

Structural validation checks the manifest and its files.  The ``supervised``
policy additionally establishes independence from configured official dataset
archives by comparing every holdout image SHA-256 with every discovered image
in those archives.  File roots must remain immutable between validation and
consumption: portable path-based checks cannot prevent a concurrent symlink or
file replacement race on every supported operating system.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from .archive_reader import ArchiveReader
from .discovery import IMAGE_EXTENSIONS, discover_images
from .transforms import PairedTransform, evaluation_transform, mask_to_l

_REQUIRED_COLUMNS = {
    "sample_id",
    "dataset",
    "category",
    "label",
    "image_path",
    "mask_path",
}
_PARTITION_COLUMNS = ("partition", "split")
_KNOWN_PARTITIONS = {
    "train",
    "validation",
    "val",
    "test",
    "official_test",
    "holdout",
    "independent_validation",
}
_FORBIDDEN_PARTITIONS = {"train", "test", "official_test"}
_SUPPORTED_DATASETS = {"mpdd", "mvtec"}
_PROVENANCE_ERROR_CODES = {
    "partition_unverified",
    "partition_required",
    "partition_leakage",
    "provenance_unavailable",
    "official_inventory_unavailable",
    "official_inventory_mismatch",
    "official_inventory_incomplete",
    "official_hash_incomplete",
    "official_content_overlap",
    "official_original_overlap",
    "provenance_metadata_required",
    "provenance_metadata_invalid",
    "missing_provenance_row",
    "extra_provenance_row",
    "duplicate_original_identity",
    "original_hash_mismatch",
    "unrecorded_transformation",
    "invalid_collection_date",
    "missing_annotation_metadata",
    "missing_collection_provenance",
    "evidence_review_pending",
    "invalid_evidence_reference",
    "invalid_transformation_chain",
    "transformation_digest_mismatch",
    "snapshot_changed_during_validation",
    "evaluation_file_hash_mismatch",
}
_ALLOWED_TRANSFORMATIONS = {
    "resize": {"width", "height", "resampling"},
    "crop": {"left", "top", "right", "bottom"},
    "rotate": {"degrees", "expand"},
    "horizontal_flip": set(),
    "vertical_flip": set(),
    "color_convert": {"mode"},
    "format_convert": {"format"},
}
_EVIDENCE_STATUSES = {"pending", "accepted", "rejected"}


@dataclass(frozen=True)
class ValidationRecord:
    """One labeled image and optional pixel mask in an independent holdout."""

    sample_id: str
    dataset: str
    category: str
    label: int
    image_path: Path
    mask_path: Path | None
    partition: str | None = None
    image_sha256: str = ""
    mask_sha256: str | None = None
    image_identity: tuple[int, int, int, int] | None = None
    mask_identity: tuple[int, int, int, int] | None = None


@dataclass
class ValidationManifestReport:
    """Structured outcome of a read-only validation-manifest audit."""

    manifest: str
    root: str
    valid: bool
    structural_valid: bool
    validation_policy: str
    provenance_sha256: str | None
    records: list[ValidationRecord]
    errors: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    counts: dict[str, int]
    data_sha256: str | None = None
    provenance_metadata_sha256: str | None = None
    original_hashes_verified: bool | None = None
    archive_exclusion_verified: bool | None = None
    evidence_review_status: str = "pending"
    transformation_chain_verified: bool | None = None
    calibration_eligible: bool = False
    snapshot_files: tuple[tuple[Path, str, tuple[int, int, int, int]], ...] = ()
    manifest_file_sha256: str | None = None
    provenance_metadata_file_sha256: str | None = None

    def as_dict(self, *, include_paths: bool = False) -> dict[str, Any]:
        """Return a JSON-compatible report; omit local paths by default."""
        result: dict[str, Any] = {
            "valid": self.valid,
            "structural_valid": self.structural_valid,
            "validation_policy": self.validation_policy,
            "provenance_sha256": self.provenance_sha256,
            "original_hashes_verified": self.original_hashes_verified,
            "archive_exclusion_verified": self.archive_exclusion_verified,
            "evidence_review_status": self.evidence_review_status,
            "transformation_chain_verified": self.transformation_chain_verified,
            "calibration_eligible": self.calibration_eligible,
            "errors": self.errors,
            "warnings": self.warnings,
            "counts": self.counts,
            "data_sha256": self.data_sha256,
            "provenance_metadata_sha256": self.provenance_metadata_sha256,
        }
        if include_paths:
            result.update(manifest=self.manifest, root=self.root)
        return result


class ValidationManifestError(ValueError):
    """Raised when a manifest fails validation, with its structured report."""

    def __init__(self, report: ValidationManifestReport):
        self.report = report
        summary = "; ".join(
            f"{item['code']}: {item['message']}" for item in report.errors[:5]
        )
        super().__init__(f"Validation manifest is invalid: {summary}")


_CALIBRATION_INPUT_TOKEN = object()


def _issue(
    code: str,
    row: int | None = None,
    field: str | None = None,
    sample_id: str | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {"code": code, "message": message or code.replace("_", " ")}
    if row is not None:
        item["row"] = row
    if field is not None:
        item["field"] = field
    if sample_id:
        item["sample_id"] = sample_id
    return item


def _dataset_categories(config_path: str | Path | None) -> dict[str, set[str]]:
    if config_path is None:
        config_path = Path(__file__).resolve().parents[3] / "configs" / "dataset.yaml"
    try:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        return {
            name: set(spec.get("categories", ()))
            for name, spec in raw.get("datasets", {}).items()
        }
    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
        return {}


def _dataset_name(value: str, taxonomy: dict[str, set[str]]) -> str | None:
    if value in taxonomy:
        return value
    suffix = "-validation"
    candidate = value.removesuffix(suffix) if value.endswith(suffix) else None
    return candidate if candidate in taxonomy else None


def _resolve_member(
    root: Path,
    raw: str,
    field: str,
    row: int,
    sample: str,
    errors: list[dict[str, Any]],
) -> Path | None:
    value = raw.strip().replace("\\", "/")
    if not value:
        return None
    relative = Path(value)
    if relative.is_absolute() or PureWindowsPath(value).is_absolute():
        errors.append(_issue("absolute_path", row, field, sample))
        return None
    try:
        resolved = (root / relative).resolve(strict=True)
        contained = os.path.commonpath((str(root), str(resolved))) == str(root)
    except FileNotFoundError:
        try:
            unresolved = (root / relative).resolve(strict=False)
            contained = os.path.commonpath((str(root), str(unresolved))) == str(root)
        except (OSError, RuntimeError, ValueError):
            errors.append(_issue("invalid_path", row, field, sample))
            return None
        errors.append(
            _issue(
                "missing_file" if contained else "path_traversal", row, field, sample
            )
        )
        return None
    except (OSError, RuntimeError, ValueError):
        errors.append(_issue("invalid_path", row, field, sample))
        return None
    if not contained:
        errors.append(_issue("path_traversal", row, field, sample))
        return None
    if not resolved.is_file():
        errors.append(_issue("missing_file", row, field, sample))
        return None
    return resolved


def _identity(path: Path) -> tuple[int, int, int, int]:
    info = path.stat()
    return (
        int(info.st_dev),
        int(info.st_ino),
        int(info.st_size),
        int(info.st_mtime_ns),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_file_sha256(path: Path) -> tuple[str, tuple[int, int, int, int]]:
    """Hash a file while rejecting identity or content changes during the read."""
    before = _identity(path)
    digest = _sha256(path)
    after = _identity(path)
    if before != after:
        raise OSError("file identity changed while hashing")
    return digest, after


def _valid_digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _validate_transform_chain(
    history: object, original_sha256: str, evaluation_sha256: str
) -> tuple[bool, str | None]:
    """Check a structured digest-linked transformation sequence."""
    if not isinstance(history, list):
        return False, "Transformation history must be a JSON array."
    if not history:
        if original_sha256 != evaluation_sha256:
            return False, "Changed evaluation bytes require a transformation chain."
        return True, None
    previous = original_sha256
    for expected_order, item in enumerate(history, start=1):
        if not isinstance(item, dict):
            return False, "Transformation entries must be structured objects."
        required = {
            "operation",
            "version",
            "parameters",
            "input_sha256",
            "output_sha256",
            "order",
        }
        if set(item) != required:
            return (
                False,
                "Transformation entry fields do not match the required schema.",
            )
        operation = item["operation"]
        parameters = item["parameters"]
        if not isinstance(operation, str) or operation not in _ALLOWED_TRANSFORMATIONS:
            return False, f"Unsupported transformation operation: {operation!r}."
        if item["version"] != "1":
            return (
                False,
                "Only documented transformation schema version '1' is supported.",
            )
        if (
            not isinstance(parameters, dict)
            or set(parameters) != _ALLOWED_TRANSFORMATIONS[operation]
        ):
            return False, f"Invalid parameters for transformation {operation!r}."
        if item["order"] != expected_order or isinstance(item["order"], bool):
            return False, "Transformation entries must have contiguous execution order."
        input_digest, output_digest = item["input_sha256"], item["output_sha256"]
        if not _valid_digest(input_digest) or not _valid_digest(output_digest):
            return (
                False,
                "Transformation input/output digests must be lowercase SHA-256.",
            )
        if input_digest != previous or output_digest == input_digest:
            return (
                False,
                "Transformation digest chain is disconnected or contains a no-op.",
            )
        if operation == "resize":
            valid_parameters = (
                type(parameters["width"]) is int
                and parameters["width"] > 0
                and type(parameters["height"]) is int
                and parameters["height"] > 0
                and isinstance(parameters["resampling"], str)
                and parameters["resampling"]
                in {"nearest", "bilinear", "bicubic", "lanczos"}
            )
        elif operation == "crop":
            valid_parameters = (
                all(
                    type(parameters[k]) is int and parameters[k] >= 0
                    for k in parameters
                )
                and parameters["right"] > parameters["left"]
                and parameters["bottom"] > parameters["top"]
            )
        elif operation == "rotate":
            valid_parameters = (
                isinstance(parameters["degrees"], (int, float))
                and not isinstance(parameters["degrees"], bool)
                and math.isfinite(parameters["degrees"])
                and type(parameters["expand"]) is bool
            )
        elif operation == "color_convert":
            valid_parameters = isinstance(parameters["mode"], str) and parameters[
                "mode"
            ] in {"RGB", "RGBA", "L"}
        elif operation == "format_convert":
            valid_parameters = isinstance(parameters["format"], str) and parameters[
                "format"
            ] in {"PNG", "JPEG", "BMP", "TIFF"}
        else:
            valid_parameters = True
        if not valid_parameters:
            return False, f"Invalid parameter values for transformation {operation!r}."
        previous = output_digest
    if previous != evaluation_sha256:
        return (
            False,
            "Transformation chain output digest does not match the evaluation image.",
        )
    return True, None


def _fingerprint(root: Path, records: list[ValidationRecord]) -> str:
    """Canonical record JSON; normalized relative paths are identity-bearing."""
    rows = [
        {
            "category": r.category,
            "dataset": r.dataset,
            "image_path": r.image_path.relative_to(root).as_posix(),
            "image_sha256": r.image_sha256,
            "label": r.label,
            "mask_path": r.mask_path.relative_to(root).as_posix()
            if r.mask_path
            else None,
            "mask_sha256": r.mask_sha256,
            "partition": r.partition,
            "sample_id": r.sample_id,
        }
        for r in sorted(
            records, key=lambda item: (item.dataset, item.category, item.sample_id)
        )
    ]
    encoded = json.dumps(
        rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class _MetadataResult:
    errors: tuple[dict[str, Any], ...]
    fingerprint: str | None
    original_snapshots: tuple[tuple[Path, str, tuple[int, int, int, int]], ...]
    evidence_snapshots: tuple[tuple[Path, str, tuple[int, int, int, int]], ...]
    metadata_file_sha256: str | None
    metadata_identity: tuple[int, int, int, int] | None
    original_hashes_verified: bool
    transformation_chain_verified: bool
    evidence_review_status: str


def _validate_provenance_metadata(
    metadata_path: Path,
    root: Path,
    records: list[ValidationRecord],
    official_hashes: set[str],
) -> _MetadataResult:
    """Validate linked provenance rows, human review state, and digest chains."""
    required = {
        "sample_id",
        "dataset",
        "category",
        "label",
        "image_path",
        "mask_path",
        "collection_source",
        "collection_evidence",
        "collection_date",
        "original_filename",
        "original_path",
        "original_sha256",
        "transformation_history",
        "annotation_status",
        "evidence_review_status",
        "evidence_reviewed_by",
        "evidence_reviewed_at",
    }
    errors: list[dict[str, Any]] = []
    original_snapshots: list[tuple[Path, str, tuple[int, int, int, int]]] = []
    evidence_snapshots: list[tuple[Path, str, tuple[int, int, int, int]]] = []
    canonical_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    seen_names: dict[tuple[str, str], str] = {}
    evidence_statuses: set[str] = set()
    original_hashes_verified = True
    transformation_verified = True
    expected = {record.sample_id: record for record in records}

    def result(fingerprint: str | None = None, file_hash=None, identity=None):
        return _MetadataResult(
            tuple(errors),
            fingerprint,
            tuple(original_snapshots),
            tuple(evidence_snapshots),
            file_hash,
            identity,
            original_hashes_verified,
            transformation_verified
            and not any(
                item["code"]
                in {"invalid_transformation_chain", "transformation_digest_mismatch"}
                for item in errors
            ),
            "accepted"
            if evidence_statuses == {"accepted"}
            else "rejected"
            if "rejected" in evidence_statuses
            else "pending",
        )

    try:
        metadata_before_hash, metadata_before_identity = _stable_file_sha256(
            metadata_path
        )
        with metadata_path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream, strict=True)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)):
                errors.append(
                    _issue(
                        "provenance_metadata_invalid",
                        message="Provenance CSV contains duplicate columns.",
                    )
                )
                return result(metadata_before_hash, metadata_before_identity)
            missing = required - set(fields)
            if missing:
                errors.append(
                    _issue(
                        "provenance_metadata_invalid",
                        message=f"Provenance CSV is missing columns: {', '.join(sorted(missing))}.",
                    )
                )
                return result(metadata_before_hash, metadata_before_identity)
            for row_number, row in enumerate(reader, start=2):
                if None in row or any(value is None for value in row.values()):
                    errors.append(
                        _issue(
                            "provenance_metadata_invalid",
                            row_number,
                            message="Provenance row has an incorrect number of fields.",
                        )
                    )
                    continue
                sample = (row.get("sample_id") or "").strip()
                if sample in seen_ids:
                    errors.append(
                        _issue(
                            "provenance_metadata_invalid",
                            row_number,
                            "sample_id",
                            sample,
                            "Duplicate sample_id in provenance metadata.",
                        )
                    )
                    continue
                seen_ids.add(sample)
                record = expected.get(sample)
                if record is None:
                    errors.append(
                        _issue("extra_provenance_row", row_number, "sample_id", sample)
                    )
                    continue
                expected_fields = {
                    "dataset": record.dataset,
                    "category": record.category,
                    "label": str(record.label),
                    "image_path": record.image_path.relative_to(root).as_posix(),
                    "mask_path": record.mask_path.relative_to(root).as_posix()
                    if record.mask_path
                    else "",
                }
                for field, value in expected_fields.items():
                    if (row.get(field) or "").strip().replace("\\", "/") != value:
                        errors.append(
                            _issue(
                                "provenance_metadata_invalid",
                                row_number,
                                field,
                                sample,
                                f"Provenance {field} does not match the evaluation manifest.",
                            )
                        )

                source = (row.get("collection_source") or "").strip()
                evidence_ref = (row.get("collection_evidence") or "").strip()
                collection_date = (row.get("collection_date") or "").strip()
                filename = (row.get("original_filename") or "").strip()
                digest = (row.get("original_sha256") or "").strip().lower()
                annotation = (row.get("annotation_status") or "").strip().lower()
                review_status = (
                    (row.get("evidence_review_status") or "").strip().lower()
                )
                reviewer = (row.get("evidence_reviewed_by") or "").strip()
                reviewed_at = (row.get("evidence_reviewed_at") or "").strip()
                evidence_statuses.add(review_status)
                if (
                    not source
                    or not filename
                    or annotation not in {"reviewed", "adjudicated"}
                ):
                    errors.append(
                        _issue(
                            "missing_annotation_metadata", row_number, sample_id=sample
                        )
                    )
                if (
                    not filename
                    or Path(filename).name != filename
                    or PureWindowsPath(filename).name != filename
                ):
                    errors.append(
                        _issue(
                            "provenance_metadata_invalid",
                            row_number,
                            "original_filename",
                            sample,
                        )
                    )
                try:
                    parsed = date.fromisoformat(collection_date)
                    if parsed.isoformat() != collection_date or parsed > date.today():
                        raise ValueError
                except ValueError:
                    errors.append(
                        _issue(
                            "invalid_collection_date",
                            row_number,
                            "collection_date",
                            sample,
                        )
                    )
                if annotation not in {"reviewed", "adjudicated"} or (
                    record.label == 1 and annotation != "adjudicated"
                ):
                    errors.append(
                        _issue(
                            "missing_annotation_metadata",
                            row_number,
                            "annotation_status",
                            sample,
                            "Anomalous samples require adjudicated annotation.",
                        )
                    )

                if review_status not in _EVIDENCE_STATUSES:
                    errors.append(
                        _issue(
                            "invalid_evidence_reference",
                            row_number,
                            "evidence_review_status",
                            sample,
                            "Evidence review status must be pending, accepted, or rejected.",
                        )
                    )
                if review_status != "accepted":
                    errors.append(
                        _issue(
                            "evidence_review_pending",
                            row_number,
                            "evidence_review_status",
                            sample,
                            "Human evidence review must be accepted before calibration.",
                        )
                    )
                if review_status == "accepted":
                    if not reviewer:
                        errors.append(
                            _issue(
                                "invalid_evidence_reference",
                                row_number,
                                "evidence_reviewed_by",
                                sample,
                            )
                        )
                    try:
                        reviewed_date = date.fromisoformat(reviewed_at)
                        if (
                            reviewed_date.isoformat() != reviewed_at
                            or reviewed_date > date.today()
                        ):
                            raise ValueError
                    except ValueError:
                        errors.append(
                            _issue(
                                "invalid_evidence_reference",
                                row_number,
                                "evidence_reviewed_at",
                                sample,
                            )
                        )
                evidence_path = _resolve_member(
                    root,
                    evidence_ref,
                    "collection_evidence",
                    row_number,
                    sample,
                    errors,
                )
                if evidence_path is None:
                    errors.append(
                        _issue(
                            "invalid_evidence_reference",
                            row_number,
                            "collection_evidence",
                            sample,
                            "Evidence reference must point to an existing file inside the holdout root.",
                        )
                    )
                else:
                    evidence_hash, evidence_identity = _stable_file_sha256(
                        evidence_path
                    )
                    evidence_snapshots.append(
                        (evidence_path, evidence_hash, evidence_identity)
                    )

                if not _valid_digest(digest):
                    errors.append(
                        _issue(
                            "provenance_metadata_invalid",
                            row_number,
                            "original_sha256",
                            sample,
                        )
                    )
                    original_hashes_verified = False
                try:
                    history = json.loads(row.get("transformation_history") or "")
                except json.JSONDecodeError:
                    history = None
                chain_message: str | None
                if history is None:
                    chain_valid, chain_message = (
                        False,
                        "Transformation history is malformed JSON.",
                    )
                else:
                    chain_valid, chain_message = _validate_transform_chain(
                        history, digest, record.image_sha256
                    )
                if not chain_valid:
                    errors.append(
                        _issue(
                            "invalid_transformation_chain",
                            row_number,
                            "transformation_history",
                            sample,
                            chain_message or "Invalid transformation chain.",
                        )
                    )
                    transformation_verified = False

                original_path = _resolve_member(
                    root,
                    row.get("original_path") or "",
                    "original_path",
                    row_number,
                    sample,
                    errors,
                )
                if original_path is None:
                    errors.append(
                        _issue(
                            "provenance_metadata_invalid",
                            row_number,
                            "original_path",
                            sample,
                        )
                    )
                    original_hashes_verified = False
                elif _valid_digest(digest):
                    original_hash, original_identity = _stable_file_sha256(
                        original_path
                    )
                    original_snapshots.append(
                        (original_path, original_hash, original_identity)
                    )
                    if original_hash != digest:
                        errors.append(
                            _issue(
                                "original_hash_mismatch",
                                row_number,
                                "original_sha256",
                                sample,
                            )
                        )
                        original_hashes_verified = False
                    if digest in official_hashes:
                        errors.append(
                            _issue(
                                "official_original_overlap",
                                row_number,
                                "original_sha256",
                                sample,
                            )
                        )
                    previous = seen_hashes.get(digest)
                    if previous and previous != sample:
                        errors.append(
                            _issue(
                                "duplicate_original_identity",
                                row_number,
                                "original_sha256",
                                sample,
                            )
                        )
                    seen_hashes[digest] = sample
                    name_key = (source.casefold(), filename.casefold())
                    if name_key in seen_names and seen_names[name_key] != sample:
                        errors.append(
                            _issue(
                                "duplicate_original_identity",
                                row_number,
                                "original_filename",
                                sample,
                            )
                        )
                    seen_names[name_key] = sample
                canonical_rows.append(
                    {
                        "sample_id": sample,
                        "dataset": record.dataset,
                        "category": record.category,
                        "label": record.label,
                        "image_path": expected_fields["image_path"],
                        "mask_path": expected_fields["mask_path"],
                        "collection_source": source,
                        "collection_evidence": evidence_ref,
                        "collection_date": collection_date,
                        "original_filename": filename,
                        "original_path": (
                            original_path.relative_to(root).as_posix()
                            if original_path
                            else None
                        ),
                        "original_sha256": digest,
                        "transformation_history": history,
                        "annotation_status": annotation,
                        "evidence_review_status": review_status,
                        "evidence_reviewed_by": reviewer,
                        "evidence_reviewed_at": reviewed_at,
                    }
                )
        for sample in sorted(set(expected) - seen_ids):
            errors.append(_issue("missing_provenance_row", sample_id=sample))
        metadata_after_hash, metadata_after_identity = _stable_file_sha256(
            metadata_path
        )
        if (
            metadata_before_hash != metadata_after_hash
            or metadata_before_identity != metadata_after_identity
        ):
            errors.append(
                _issue(
                    "snapshot_changed_during_validation",
                    message="Provenance metadata changed during validation.",
                )
            )
        fingerprint = hashlib.sha256(
            json.dumps(
                sorted(canonical_rows, key=lambda item: item["sample_id"]),
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return (
            result(fingerprint, metadata_after_hash, metadata_after_identity)
            if not errors
            else _MetadataResult(
                tuple(errors),
                fingerprint,
                tuple(original_snapshots),
                tuple(evidence_snapshots),
                metadata_after_hash,
                metadata_after_identity,
                original_hashes_verified,
                transformation_verified,
                "accepted"
                if evidence_statuses == {"accepted"}
                else "rejected"
                if "rejected" in evidence_statuses
                else "pending",
            )
        )
    except (OSError, UnicodeError, csv.Error, TypeError, ValueError) as exc:
        errors.append(
            _issue(
                "provenance_metadata_invalid",
                message=f"Provenance metadata could not be verified ({type(exc).__name__}).",
            )
        )
        return _MetadataResult(
            tuple(errors),
            None,
            tuple(original_snapshots),
            tuple(evidence_snapshots),
            None,
            None,
            False,
            False,
            "pending",
        )


def _archive_config(dataset: str, config: Path) -> tuple[Path, str, str | None]:
    try:
        spec = json.loads(config.read_text(encoding="utf-8"))["datasets"][dataset]
        value = str(spec["archive"])
        for variable in re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", value):
            configured = os.environ.get(variable)
            if not configured:
                raise FileNotFoundError(
                    "archive environment variable is not configured"
                )
            value = value.replace("${" + variable + "}", configured)
        archive = Path(value)
        if not archive.is_absolute():
            archive = config.resolve().parent.parent / archive
        if not archive.is_file():
            raise FileNotFoundError("configured official archive is unavailable")
        return (
            archive.resolve(strict=True),
            str(spec["format"]),
            spec.get("expected_root"),
        )
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("dataset archive configuration is invalid") from exc


def _archive_member_hashes(
    archive_path: Path, archive_format: str, member_names: set[str]
) -> dict[str, str]:
    hashes: dict[str, str] = {}
    if archive_format.lower() == "zip":
        with zipfile.ZipFile(archive_path) as archive:
            for name in member_names:
                with archive.open(name) as stream:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
                    hashes[name] = digest.hexdigest()
    elif archive_format.lower() in {"tar.xz", "tar_xz"}:
        with tarfile.open(archive_path, "r:xz") as archive:
            for member in archive:
                if member.name not in member_names or not member.isfile():
                    continue
                member_stream = archive.extractfile(member)
                if member_stream is None:
                    continue
                with member_stream:
                    digest = hashlib.sha256()
                    chunk = member_stream.read(1024 * 1024)
                    while chunk:
                        digest.update(chunk)
                        chunk = member_stream.read(1024 * 1024)
                    hashes[member.name] = digest.hexdigest()
    else:
        raise ValueError("unsupported dataset archive format")
    return hashes


def _official_hashes(
    dataset: str, config: Path, errors: list[dict[str, Any]]
) -> tuple[dict[str, str], str | None]:
    try:
        archive, archive_format, expected_root = _archive_config(dataset, config)
        spec = json.loads(config.read_text(encoding="utf-8"))["datasets"][dataset]
        reader = ArchiveReader(archive, archive_format)
        discovered, warnings = discover_images(
            dataset, reader.names(), spec["categories"], expected_root
        )
        inventory = (
            config.resolve().parent.parent
            / "reports"
            / "dataset_audit"
            / f"{dataset}_inventory.csv"
        )
        if not inventory.is_file():
            errors.append(
                _issue(
                    "official_inventory_unavailable",
                    message=f"The authoritative {dataset} audit inventory is unavailable.",
                )
            )
            return {}, None
        with inventory.open(newline="", encoding="utf-8-sig") as stream:
            audit = csv.DictReader(stream, strict=True)
            stored = {
                (
                    r["dataset"],
                    r["category"],
                    r["image_path"],
                    r["image_type"],
                    r["split"],
                )
                for r in audit
            }
        actual = {
            (r.dataset, r.category, r.image_path, r.image_type, r.split)
            for r in discovered
        }
        if stored != actual:
            errors.append(
                _issue(
                    "official_inventory_mismatch",
                    message=f"The authoritative {dataset} audit inventory does not match the configured archive.",
                )
            )
            return {}, None
        if (
            warnings
            or not discovered
            or any(record.image_type == "unknown" for record in discovered)
        ):
            errors.append(
                _issue(
                    "official_inventory_incomplete",
                    message=f"The configured {dataset} archive cannot be fully classified.",
                )
            )
            return {}, None
        names = {record.image_path for record in discovered}
        hashes = _archive_member_hashes(archive, archive_format, names)
        if names != set(hashes):
            errors.append(
                _issue(
                    "official_hash_incomplete",
                    message=f"Not all official {dataset} images could be hashed.",
                )
            )
            return {}, None
        archive_sha = _sha256(archive)
        rows = [{"path": name, "sha256": hashes[name]} for name in sorted(hashes)]
        provenance = hashlib.sha256(
            json.dumps(
                {"archive_sha256": archive_sha, "records": rows},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        return hashes, provenance
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        csv.Error,
        UnicodeError,
        tarfile.TarError,
        zipfile.BadZipFile,
        json.JSONDecodeError,
    ) as exc:
        # Avoid including configured paths or environment values in diagnostics.
        errors.append(
            _issue(
                "provenance_unavailable",
                message=f"Authoritative {dataset} archive evidence is unavailable or unreadable ({type(exc).__name__}).",
            )
        )
        return {}, None


def validate_validation_manifest(
    manifest: str | Path,
    root: str | Path,
    *,
    categories: set[str] | None = None,
    dataset_config: str | Path | None = None,
    policy: Literal["structural", "supervised"] = "structural",
    source_datasets: set[str] | None = None,
    provenance_metadata: str | Path | None = None,
    require_anomalous_samples: bool = True,
) -> ValidationManifestReport:
    """Validate structure; supervised policy also requires verified provenance."""
    if policy not in {"structural", "supervised"}:
        raise ValueError("policy must be 'structural' or 'supervised'")
    if type(require_anomalous_samples) is not bool:
        raise ValueError("require_anomalous_samples must be a boolean")
    manifest_path, root_path = Path(manifest).resolve(), Path(root).resolve()
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    records: list[ValidationRecord] = []
    all_valid_records: list[ValidationRecord] = []
    report = ValidationManifestReport(
        manifest=str(manifest_path),
        root=str(root_path),
        valid=False,
        structural_valid=False,
        validation_policy=policy,
        provenance_sha256=None,
        records=records,
        errors=errors,
        warnings=warnings,
        counts={},
    )

    def finish(row_count: int = 0) -> ValidationManifestReport:
        report.structural_valid = not any(
            issue["code"] not in _PROVENANCE_ERROR_CODES for issue in errors
        )
        report.calibration_eligible = (
            policy == "supervised"
            and report.original_hashes_verified is True
            and report.archive_exclusion_verified is True
            and report.evidence_review_status == "accepted"
            and report.transformation_chain_verified is True
            and not errors
        )
        report.valid = not errors and (
            policy != "supervised" or report.calibration_eligible
        )
        report.counts = {
            "rows": row_count,
            "valid_records": len(records),
            "errors": len(errors),
            "warnings": len(warnings),
            "normal_records": sum(r.label == 0 for r in records),
            "anomalous_records": sum(r.label == 1 for r in records),
        }
        if report.structural_valid and records:
            report.data_sha256 = _fingerprint(root_path, records)
        return report

    if not root_path.is_dir():
        errors.append(_issue("missing_root", message="Validation root does not exist"))
        return finish()
    if not manifest_path.is_file():
        errors.append(
            _issue("missing_manifest", message="Manifest file does not exist")
        )
        return finish()
    try:
        manifest_file_sha256, manifest_identity = _stable_file_sha256(manifest_path)
    except OSError:
        errors.append(
            _issue(
                "unreadable_manifest",
                message="Manifest file changed or could not be hashed.",
            )
        )
        return finish()
    taxonomy = _dataset_categories(dataset_config)
    if not taxonomy:
        errors.append(
            _issue(
                "dataset_config_unavailable",
                message="Dataset taxonomy configuration is unavailable.",
            )
        )
        return finish()

    seen_ids: set[str] = set()
    seen_paths: dict[Path, tuple[str, str]] = {}
    seen_inodes: dict[tuple[int, int], tuple[str, str]] = {}
    seen_hashes: dict[str, tuple[str, str, str]] = {}
    row_count = 0
    try:
        stream = manifest_path.open(newline="", encoding="utf-8-sig")
        with stream:
            reader = csv.DictReader(stream, strict=True)
            fields = reader.fieldnames or []
            if not fields:
                errors.append(
                    _issue(
                        "empty_manifest",
                        message="Manifest is empty or has no CSV header.",
                    )
                )
                return finish()
            if len(fields) != len(set(fields)):
                errors.append(
                    _issue(
                        "duplicate_columns",
                        message="CSV header contains duplicate column names.",
                    )
                )
                return finish()
            missing = sorted(_REQUIRED_COLUMNS - set(fields))
            if missing:
                errors.append(
                    _issue(
                        "missing_columns",
                        message=f"Missing required columns: {', '.join(missing)}",
                    )
                )
                return finish()
            partition_columns = [name for name in _PARTITION_COLUMNS if name in fields]
            if not partition_columns:
                message = "No partition/split provenance is present; a CSV label cannot prove independence."
                (errors if policy == "supervised" else warnings).append(
                    _issue("partition_unverified", message=message)
                )
            for row_number, row in enumerate(reader, start=2):
                row_count += 1
                if None in row:
                    errors.append(
                        _issue(
                            "excess_fields",
                            row_number,
                            message="CSV row has more fields than the header.",
                        )
                    )
                    continue
                if any(value is None for value in row.values()):
                    errors.append(
                        _issue(
                            "missing_fields",
                            row_number,
                            message="CSV row has fewer fields than the header.",
                        )
                    )
                    continue
                sample = (row.get("sample_id") or "").strip()
                dataset = (row.get("dataset") or "").strip()
                category = (row.get("category") or "").strip()
                valid = True
                if not sample:
                    errors.append(_issue("empty_sample_id", row_number, "sample_id"))
                    valid = False
                elif sample in seen_ids:
                    errors.append(
                        _issue("duplicate_sample_id", row_number, "sample_id", sample)
                    )
                    valid = False
                seen_ids.add(sample)
                source = _dataset_name(dataset, taxonomy)
                if source not in _SUPPORTED_DATASETS or source not in taxonomy:
                    errors.append(
                        _issue("unknown_dataset", row_number, "dataset", sample)
                    )
                    valid = False
                elif category not in taxonomy[source]:
                    errors.append(
                        _issue(
                            "dataset_category_mismatch", row_number, "category", sample
                        )
                    )
                    valid = False
                raw_label = (row.get("label") or "").strip()
                label = int(raw_label) if raw_label in {"0", "1"} else -1
                if label < 0:
                    errors.append(_issue("invalid_label", row_number, "label", sample))
                    valid = False
                values = [
                    (row.get(col) or "").strip().lower() for col in partition_columns
                ]
                nonempty = {value for value in values if value}
                if len(nonempty) > 1:
                    errors.append(
                        _issue(
                            "partition_disagreement",
                            row_number,
                            sample_id=sample,
                            message="Nonempty partition and split values disagree.",
                        )
                    )
                    valid = False
                partition = next(iter(nonempty), None)
                if policy == "supervised" and (
                    not partition_columns or any(not value for value in values)
                ):
                    errors.append(
                        _issue(
                            "partition_required",
                            row_number,
                            sample_id=sample,
                            message="Supervised calibration requires a nonblank partition/split value.",
                        )
                    )
                elif partition_columns and any(not value for value in values):
                    warnings.append(
                        _issue(
                            "partition_blank",
                            row_number,
                            sample_id=sample,
                            message="Partition/split is blank; its provenance is unverified.",
                        )
                    )
                if partition and partition not in _KNOWN_PARTITIONS:
                    errors.append(
                        _issue("unknown_partition", row_number, sample_id=sample)
                    )
                    valid = False
                if _FORBIDDEN_PARTITIONS.intersection(nonempty):
                    errors.append(
                        _issue("partition_leakage", row_number, sample_id=sample)
                    )

                image_path = _resolve_member(
                    root_path,
                    row.get("image_path") or "",
                    "image_path",
                    row_number,
                    sample,
                    errors,
                )
                if image_path is None:
                    valid = False
                image_digest = ""
                image_identity = None
                size = None
                if image_path is not None:
                    try:
                        image_identity = _identity(image_path)
                        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                            raise ValueError("unsupported image extension")
                        with Image.open(image_path) as image:
                            image.load()
                            size = image.size
                        image_digest, digest_identity = _stable_file_sha256(image_path)
                        if digest_identity != image_identity:
                            raise OSError("image changed during validation")
                    except (OSError, ValueError, UnidentifiedImageError, EOFError):
                        errors.append(
                            _issue("invalid_image", row_number, "image_path", sample)
                        )
                        valid = False
                    prior = seen_paths.get(image_path)
                    if prior:
                        errors.append(
                            _issue(
                                "duplicate_image_path", row_number, "image_path", sample
                            )
                        )
                        valid = False
                    seen_paths[image_path] = (sample, "image")
                    if image_identity and image_identity[1]:
                        inode_key = image_identity[:2]
                        prior_inode = seen_inodes.get(inode_key)
                        if prior_inode and prior_inode[0] != sample:
                            errors.append(
                                _issue(
                                    "duplicate_file_identity",
                                    row_number,
                                    "image_path",
                                    sample,
                                )
                            )
                            valid = False
                        seen_inodes[inode_key] = (sample, "image")
                    if image_digest:
                        prior_hash = seen_hashes.get(image_digest)
                        if prior_hash and prior_hash[0] != sample:
                            code = (
                                "cross_partition_content_overlap"
                                if prior_hash[2] != (partition or "")
                                else "duplicate_image_content"
                            )
                            errors.append(
                                _issue(
                                    code,
                                    row_number,
                                    "image_path",
                                    sample,
                                    "Image bytes duplicate another sample, despite path or sample ID differences.",
                                )
                            )
                            valid = False
                        seen_hashes[image_digest] = (sample, "image", partition or "")

                mask_value = (row.get("mask_path") or "").strip()
                mask_path = (
                    _resolve_member(
                        root_path, mask_value, "mask_path", row_number, sample, errors
                    )
                    if mask_value
                    else None
                )
                if label == 1 and not mask_value:
                    errors.append(
                        _issue("missing_mask", row_number, "mask_path", sample)
                    )
                    valid = False
                mask_digest = None
                mask_identity = None
                if mask_path:
                    try:
                        mask_identity = _identity(mask_path)
                        with Image.open(mask_path) as mask_image:
                            mask_image.load()
                            normalized = mask_to_l(mask_image)
                            mask_size = normalized.size
                            histogram = normalized.histogram()
                        if sum(histogram[2:255]):
                            errors.append(
                                _issue(
                                    "non_binary_mask", row_number, "mask_path", sample
                                )
                            )
                            valid = False
                        if size and size != mask_size:
                            errors.append(
                                _issue(
                                    "dimension_mismatch",
                                    row_number,
                                    "mask_path",
                                    sample,
                                )
                            )
                            valid = False
                        empty = not sum(histogram[1:])
                        if label == 1 and empty:
                            errors.append(
                                _issue(
                                    "empty_anomaly_mask",
                                    row_number,
                                    "mask_path",
                                    sample,
                                )
                            )
                            valid = False
                        if label == 0 and not empty:
                            errors.append(
                                _issue(
                                    "nonempty_normal_mask",
                                    row_number,
                                    "mask_path",
                                    sample,
                                )
                            )
                            valid = False
                        mask_digest, digest_identity = _stable_file_sha256(mask_path)
                        if digest_identity != mask_identity:
                            raise OSError("mask changed during validation")
                    except (OSError, ValueError, UnidentifiedImageError, EOFError):
                        errors.append(
                            _issue("invalid_mask", row_number, "mask_path", sample)
                        )
                        valid = False
                    prior = seen_paths.get(mask_path)
                    if prior:
                        code = (
                            "image_mask_path_collision"
                            if prior[1] != "mask"
                            else "duplicate_mask_path"
                        )
                        errors.append(_issue(code, row_number, "mask_path", sample))
                        valid = False
                    seen_paths[mask_path] = (sample, "mask")
                    if mask_identity and mask_identity[1]:
                        inode_key = mask_identity[:2]
                        if inode_key in seen_inodes:
                            errors.append(
                                _issue(
                                    "duplicate_file_identity",
                                    row_number,
                                    "mask_path",
                                    sample,
                                )
                            )
                            valid = False
                        seen_inodes[inode_key] = (sample, "mask")
                    if mask_digest:
                        prior_hash = seen_hashes.get(mask_digest)
                        if (
                            prior_hash
                            and prior_hash[1] == "mask"
                            and prior_hash[0] != sample
                        ):
                            errors.append(
                                _issue(
                                    "duplicate_mask_content",
                                    row_number,
                                    "mask_path",
                                    sample,
                                )
                            )
                            valid = False
                        seen_hashes[mask_digest] = (sample, "mask", partition or "")

                if valid:
                    assert image_path is not None
                    record = ValidationRecord(
                        sample,
                        dataset,
                        category,
                        label,
                        image_path,
                        mask_path,
                        partition,
                        image_digest,
                        mask_digest,
                        image_identity,
                        mask_identity,
                    )
                    all_valid_records.append(record)
                    if categories is None or category in categories:
                        records.append(record)
    except (UnicodeError, csv.Error, OSError) as exc:
        errors.append(
            _issue(
                "malformed_csv",
                message=f"Manifest could not be parsed ({type(exc).__name__}).",
            )
        )
        return finish(row_count)
    try:
        current_manifest_sha, current_manifest_identity = _stable_file_sha256(
            manifest_path
        )
        if (
            current_manifest_sha != manifest_file_sha256
            or current_manifest_identity != manifest_identity
        ):
            errors.append(
                _issue(
                    "snapshot_changed_during_validation",
                    message="Evaluation manifest changed during validation.",
                )
            )
    except OSError:
        errors.append(
            _issue(
                "snapshot_changed_during_validation",
                message="Evaluation manifest changed during validation.",
            )
        )
    if row_count == 0:
        errors.append(
            _issue("empty_manifest", message="Manifest contains no data rows.")
        )
    if categories and not records:
        errors.append(
            _issue(
                "no_selected_category",
                message="Manifest has no valid records for selected categories.",
            )
        )
    selected_categories = categories or {r.category for r in records}
    for category in selected_categories:
        subset = [r for r in records if r.category == category]
        if not any(r.label == 0 for r in subset):
            errors.append(
                _issue(
                    "missing_normal_samples",
                    message=f"Category {category!r} has no valid normal samples.",
                )
            )
        if require_anomalous_samples and not any(r.label == 1 for r in subset):
            errors.append(
                _issue(
                    "missing_anomalous_samples",
                    message=f"Category {category!r} has no valid anomalous samples.",
                )
            )

    metadata_result: _MetadataResult | None = None
    archive_verification_ok = False
    if policy == "supervised" and not errors:
        if provenance_metadata is None:
            errors.append(
                _issue(
                    "provenance_metadata_required",
                    message="Supervised calibration requires a companion provenance metadata CSV.",
                )
            )
        requested = set(source_datasets or ())
        if not requested:
            requested = {
                name
                for record in records
                if (name := _dataset_name(record.dataset, taxonomy)) is not None
            }
        if not requested:
            errors.append(
                _issue(
                    "provenance_unavailable",
                    message="No source dataset could be determined for provenance validation.",
                )
            )
        else:
            combined: dict[str, str] = {}
            provenance_parts: list[tuple[str, str]] = []
            config = (
                Path(dataset_config)
                if dataset_config
                else Path(__file__).resolve().parents[3] / "configs" / "dataset.yaml"
            )
            for name in sorted(requested):
                hashes, provenance = _official_hashes(name, config, errors)
                combined.update(hashes)
                if provenance:
                    provenance_parts.append((name, provenance))
            official = set(combined.values())
            archive_verification_ok = len(provenance_parts) == len(
                requested
            ) and not any(issue["code"].startswith("official_") for issue in errors)
            for record in all_valid_records:
                if record.image_sha256 in official:
                    errors.append(
                        _issue(
                            "official_content_overlap",
                            sample_id=record.sample_id,
                            message="Holdout image content matches an image in the authoritative official dataset archive.",
                        )
                    )
            if len(provenance_parts) == len(requested):
                report.provenance_sha256 = hashlib.sha256(
                    json.dumps(provenance_parts, separators=(",", ":")).encode()
                ).hexdigest()
            if provenance_metadata is not None:
                metadata_result = _validate_provenance_metadata(
                    Path(provenance_metadata).resolve(),
                    root_path,
                    all_valid_records,
                    official,
                )
                errors.extend(metadata_result.errors)
                report.provenance_metadata_sha256 = metadata_result.fingerprint
                report.provenance_metadata_file_sha256 = (
                    metadata_result.metadata_file_sha256
                )
                report.original_hashes_verified = (
                    metadata_result.original_hashes_verified
                )
                report.transformation_chain_verified = (
                    metadata_result.transformation_chain_verified
                )
                report.evidence_review_status = metadata_result.evidence_review_status
            report.archive_exclusion_verified = archive_verification_ok and not any(
                issue["code"]
                in {"official_content_overlap", "official_original_overlap"}
                for issue in errors
            )
    elif policy == "structural":
        report.original_hashes_verified = None
        report.archive_exclusion_verified = None
        report.transformation_chain_verified = None
        warnings.append(
            _issue(
                "provenance_unverified",
                message="Structural validation does not establish experimental independence.",
            )
        )
        if provenance_metadata is not None and not errors:
            metadata_result = _validate_provenance_metadata(
                Path(provenance_metadata).resolve(), root_path, all_valid_records, set()
            )
            errors.extend(metadata_result.errors)
            report.provenance_metadata_sha256 = metadata_result.fingerprint
            report.provenance_metadata_file_sha256 = (
                metadata_result.metadata_file_sha256
            )
            report.original_hashes_verified = metadata_result.original_hashes_verified
            report.transformation_chain_verified = (
                metadata_result.transformation_chain_verified
            )
            report.evidence_review_status = metadata_result.evidence_review_status

    report.manifest_file_sha256 = manifest_file_sha256
    snapshot_files: dict[Path, tuple[str, tuple[int, int, int, int]]] = {
        manifest_path: (manifest_file_sha256, manifest_identity)
    }
    for record in all_valid_records:
        if record.image_identity and record.image_sha256:
            snapshot_files[record.image_path] = (
                record.image_sha256,
                record.image_identity,
            )
        if record.mask_path and record.mask_identity and record.mask_sha256:
            snapshot_files[record.mask_path] = (
                record.mask_sha256,
                record.mask_identity,
            )
    if provenance_metadata is not None and metadata_result:
        if metadata_result.metadata_file_sha256 and metadata_result.metadata_identity:
            snapshot_files[Path(provenance_metadata).resolve()] = (
                metadata_result.metadata_file_sha256,
                metadata_result.metadata_identity,
            )
        for path, digest, identity in (
            *metadata_result.original_snapshots,
            *metadata_result.evidence_snapshots,
        ):
            snapshot_files[path] = (digest, identity)
    report.snapshot_files = tuple(
        (path, digest, identity)
        for path, (digest, identity) in sorted(
            snapshot_files.items(), key=lambda item: str(item[0])
        )
    )
    return finish(row_count)


class ValidationManifestDataset(Dataset):
    """Load calibration records bound to both Phase 7 and Phase 9 capabilities."""

    def __init__(
        self,
        manifest: str | Path,
        root: str | Path,
        *,
        image_size: int | tuple[int, int] = 256,
        categories: set[str] | None = None,
        dataset_config: str | Path | None = None,
        policy: Literal["structural", "supervised"] = "structural",
        authorization=None,
        require_anomalous_samples: bool = True,
    ) -> None:
        from .governance_enforcement import ExecutionAuthorization

        if (
            not isinstance(authorization, ExecutionAuthorization)
            or not authorization.is_validated
        ):
            raise PermissionError(
                "ValidationManifestDataset requires validator-issued governance authorization"
            )
        if authorization.usage not in {"calibration", "synthetic_test"}:
            raise PermissionError(
                "Validation manifest data requires calibration authorization"
            )
        self.manifest_path, self.root = Path(manifest).resolve(), Path(root).resolve()
        self.authorization = authorization
        self.transform: PairedTransform = evaluation_transform(image_size)
        self.validation_report = validate_validation_manifest(
            self.manifest_path,
            self.root,
            categories=categories,
            dataset_config=dataset_config,
            policy=policy,
            require_anomalous_samples=require_anomalous_samples,
        )
        if not self.validation_report.valid:
            raise ValidationManifestError(self.validation_report)
        self.records = self.validation_report.records
        self.data_sha256 = self.validation_report.data_sha256
        self.categories = sorted({record.category for record in self.records})
        self._authorized_records = {}
        if authorization.usage == "synthetic_test":
            temp_root = Path(tempfile.gettempdir()).resolve()
            if not self.root.is_relative_to(temp_root):
                raise PermissionError(
                    "Synthetic test authorization only permits temporary fixture roots"
                )
        else:
            for record in self.records:
                image_ref = record.image_path.relative_to(self.root).as_posix()
                bound = authorization.authorized_record(
                    category=record.category,
                    image_ref=image_ref,
                    usage_role="CALIBRATION",
                )
                if (
                    bound.get("dataset_id") != record.dataset
                    or bound.get("sample_id") != record.sample_id
                    or bound.get("label") != record.label
                    or bound.get("image_sha256") != record.image_sha256
                    or bound.get("mask_ref")
                    != (
                        record.mask_path.relative_to(self.root).as_posix()
                        if record.mask_path
                        else None
                    )
                    or bound.get("mask_sha256") != record.mask_sha256
                ):
                    raise PermissionError(
                        "Phase 7 calibration record differs from its Phase 9 governance binding"
                    )
                self._authorized_records[record.sample_id] = bound

    def __len__(self) -> int:
        return len(self.records)

    def _open_checked(
        self,
        path: Path,
        identity: tuple[int, int, int, int] | None,
        expected_sha256: str | None,
        *,
        record: ValidationRecord,
        kind: Literal["image", "mask"],
    ) -> Image.Image:
        if identity is None or not expected_sha256:
            raise RuntimeError(
                "Validation file identity changed after manifest validation"
            )
        self.authorization.verify_current()
        try:
            if not os.path.commonpath(
                (str(self.root), str(path.resolve(strict=True)))
            ) == str(self.root):
                raise RuntimeError("Validation file escaped the declared root")
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                "Validation file path changed after manifest validation"
            ) from exc
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            observed = (
                int(opened.st_dev),
                int(opened.st_ino),
                int(opened.st_size),
                int(opened.st_mtime_ns),
            )
            if observed != identity:
                raise RuntimeError(
                    "Validation file identity changed before consumption"
                )
            payload = stream.read()
            after = os.fstat(stream.fileno())
            if (
                after.st_dev,
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            ) != observed:
                raise RuntimeError("Validation file changed while being read")
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise RuntimeError(
                "Validation file content changed after manifest validation"
            )
        if self.authorization.usage != "synthetic_test":
            self.authorization.verify_payload(
                self._authorized_records[record.sample_id], payload, kind=kind
            )
        image = Image.open(io.BytesIO(payload))
        image.load()
        return image.copy()

    def __getitem__(self, index: int) -> dict[str, object]:
        try:
            if (
                self.validation_report.manifest_file_sha256 is None
                or _sha256(self.manifest_path)
                != self.validation_report.manifest_file_sha256
            ):
                raise RuntimeError("Validation manifest changed after validation")
        except OSError as exc:
            raise RuntimeError(
                "Validation manifest disappeared after validation"
            ) from exc
        record = self.records[index]
        image = self._open_checked(
            record.image_path,
            record.image_identity,
            record.image_sha256,
            record=record,
            kind="image",
        ).convert("RGB")
        mask = (
            Image.new("L", image.size, 0)
            if record.mask_path is None
            else mask_to_l(
                self._open_checked(
                    record.mask_path,
                    record.mask_identity,
                    record.mask_sha256,
                    record=record,
                    kind="mask",
                )
            )
        )
        image_tensor, mask_tensor = self.transform(image, mask)
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(record.label, dtype=torch.long),
            "category": record.category,
            "dataset": record.dataset,
            "sample_id": record.sample_id,
            "image_path": record.image_path.relative_to(self.root).as_posix(),
            "mask_path": record.mask_path.relative_to(self.root).as_posix()
            if record.mask_path
            else "",
        }


class ValidatedCalibrationInput:
    """Capability object issued only after complete supervised preflight."""

    def __init__(
        self, report: ValidationManifestReport, image_size, token, authorization=None
    ) -> None:
        if token is not _CALIBRATION_INPUT_TOKEN:
            raise TypeError("Use create_validated_calibration_input()")
        if not report.valid or not report.calibration_eligible:
            raise ValidationManifestError(report)
        from .governance_enforcement import ExecutionAuthorization

        if (
            not isinstance(authorization, ExecutionAuthorization)
            or not authorization.is_validated
        ):
            raise PermissionError(
                "ValidatedCalibrationInput requires validator-issued governance authorization"
            )
        self.__token = token
        self.__root = Path(report.root).resolve()
        self.__dataset = ValidationManifestDataset.__new__(ValidationManifestDataset)
        self.__dataset.manifest_path = Path(report.manifest).resolve()
        self.__dataset.root = self.__root
        self.__dataset.transform = evaluation_transform(image_size)
        self.__dataset.validation_report = report
        self.__dataset.records = list(report.records)
        self.__dataset.data_sha256 = report.data_sha256
        self.__dataset.categories = sorted(
            {record.category for record in report.records}
        )
        self.__dataset.authorization = authorization
        self.__dataset._authorized_records = {}
        if authorization.usage == "synthetic_test":
            if not self.__root.is_relative_to(Path(tempfile.gettempdir()).resolve()):
                raise PermissionError(
                    "Synthetic test authorization only permits temporary fixture roots"
                )
        else:
            if authorization.usage != "calibration":
                raise PermissionError(
                    "ValidatedCalibrationInput requires calibration authorization"
                )
            for record in report.records:
                image_ref = record.image_path.relative_to(self.__root).as_posix()
                bound = authorization.authorized_record(
                    category=record.category,
                    image_ref=image_ref,
                    usage_role="CALIBRATION",
                )
                if (
                    bound.get("sample_id") != record.sample_id
                    or bound.get("image_sha256") != record.image_sha256
                    or bound.get("label") != record.label
                    or bound.get("mask_sha256") != record.mask_sha256
                    or bound.get("mask_ref")
                    != (
                        record.mask_path.relative_to(self.__root).as_posix()
                        if record.mask_path
                        else None
                    )
                ):
                    raise PermissionError(
                        "Validated calibration record differs from the governance manifest"
                    )
                self.__dataset._authorized_records[record.sample_id] = bound
        self.__snapshots = report.snapshot_files
        self.__report_data_sha256 = report.data_sha256
        self.__report_metadata_sha256 = report.provenance_metadata_sha256
        self.__categories = tuple(self.__dataset.categories)

    @property
    def categories(self) -> tuple[str, ...]:
        return self.__categories

    @property
    def data_sha256(self) -> str | None:
        return self.__report_data_sha256

    @property
    def provenance_metadata_sha256(self) -> str | None:
        return self.__report_metadata_sha256

    @property
    def record_count(self) -> int:
        return len(self.__dataset.records)

    def verify_current(self) -> None:
        """Rehash the complete preflight snapshot before any model inference."""
        if self.__token is not _CALIBRATION_INPUT_TOKEN:
            raise RuntimeError("Calibration input capability is invalid")
        for path, expected_sha256, expected_identity in self.__snapshots:
            try:
                actual_sha256, actual_identity = _stable_file_sha256(path)
            except OSError as exc:
                raise RuntimeError("A preflight file is missing or changed") from exc
            if actual_sha256 != expected_sha256 or actual_identity != expected_identity:
                raise RuntimeError("A preflight file changed after validation")

    def loader(self, batch_size: int, categories: set[str] | None = None):
        """Build a loader backed only by the validated immutable record set."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        from torch.utils.data import DataLoader, Subset

        indices = [
            index
            for index, record in enumerate(self.__dataset.records)
            if categories is None or record.category in categories
        ]
        if (
            categories
            and {self.__dataset.records[i].category for i in indices} != categories
        ):
            raise ValueError(
                "Validated calibration input does not cover requested categories"
            )
        return DataLoader(
            Subset(self.__dataset, indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )


def create_validated_calibration_input(
    manifest: str | Path,
    provenance_metadata: str | Path,
    root: str | Path,
    *,
    categories: set[str],
    source_datasets: set[str],
    dataset_config: str | Path | None = None,
    image_size: int | tuple[int, int] = 256,
    authorization=None,
) -> ValidatedCalibrationInput:
    """Run all supervised checks and issue the only F1-capable input type."""
    from .governance_enforcement import ExecutionAuthorization

    if (
        not isinstance(authorization, ExecutionAuthorization)
        or not authorization.is_validated
    ):
        raise PermissionError(
            "Supervised calibration requires validator-issued governance authorization"
        )
    report = validate_validation_manifest(
        manifest,
        root,
        categories=categories,
        dataset_config=dataset_config,
        policy="supervised",
        source_datasets=source_datasets,
        provenance_metadata=provenance_metadata,
    )
    if not report.valid or not report.calibration_eligible:
        raise ValidationManifestError(report)
    return ValidatedCalibrationInput(
        report, image_size, _CALIBRATION_INPUT_TOKEN, authorization
    )
