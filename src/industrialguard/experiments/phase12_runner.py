"""Isolated Phase 12 PaDiM experiment with a pinned, normal-only scope.

This module is not a production governance authorization and is not imported by
the production training/evaluation CLIs. Real execution requires a separate
owner-risk opt-in and validates the pinned archive and all 289 selected images
before extraction or decoding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

import torch
from torch.utils.data import DataLoader

from industrialguard.data.archive_reader import ArchiveReader
from industrialguard.data.cache_manager import CacheManager, sha256_file
from industrialguard.data.discovery import ImageRecord
from industrialguard.data.torch_dataset import IndustrialAnomalyDataset
from industrialguard.data.transforms import evaluation_transform, training_transform
from industrialguard.mlops.reproducibility import seed_everything
from industrialguard.models.padim import PaDiM

EXPERIMENT_ID = "phase12_mpdd_bracket_black_padim_exploratory_v1"
EXPECTED_ARCHIVE_SHA256 = (
    "6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7"
)
SOURCE_MANIFEST_FINGERPRINT = (
    "198cfaae1e3cce7990e7aaeb1c7773427cee57b558a34e26b05a4a31aaa80852"
)
SOURCE_SPLIT_FINGERPRINT = (
    "caf932b6287d3f59a3ccef17977416d93d27fe6cb4755a97eaa4d071bcdffcb3"
)
EXPECTED_SCOPE_FINGERPRINT = (
    "9df06e88be3923f060cdca3f3073f6ee4f30e96f664eeb97d7f5a4abe0b4ef69"
)
EXPECTED_TRAIN_COUNT = 260
EXPECTED_VALIDATION_COUNT = 29
SCOPE_PATH = Path("configs/experimental/phase12_mpdd_bracket_black_scope.json")
WEIGHT_ENUM_NAME = "IMAGENET1K_V1"
WEIGHT_HASH_PREFIX = "f37072fd"
OWNER_RISK_ACCEPTANCE_TEXT = (
    "Owner explicitly accepts exploratory use despite unresolved MPDD provenance "
    "and license uncertainty. This is not legal clearance, dataset ownership, "
    "production governance approval, or redistribution permission."
)
_PERMIT_ISSUER = object()
_ARCHIVE_VERIFICATION_ISSUER = object()


class Phase12PreflightError(RuntimeError):
    """Raised when an experiment input does not satisfy the pinned Phase 12 gate."""


@dataclass(frozen=True, init=False)
class Phase12ArchiveVerification:
    """Runner-issued proof that an archive passed digest, CRC, and scope checks."""

    archive_path: Path
    archive_sha256: str
    expected_archive_sha256: str
    scope_fingerprint: str
    file_signature: tuple[int, int, int, int, int]
    report: Mapping[str, Any]
    _validated: bool

    def __init__(
        self,
        *,
        _issuer: object,
        archive_path: Path,
        archive_sha256: str,
        expected_archive_sha256: str,
        scope_fingerprint: str,
        file_signature: tuple[int, int, int, int, int],
        report: Mapping[str, Any],
    ) -> None:
        if _issuer is not _ARCHIVE_VERIFICATION_ISSUER:
            raise TypeError(
                "Archive verification proof is issued only by Phase 12 preflight"
            )
        object.__setattr__(self, "archive_path", archive_path)
        object.__setattr__(self, "archive_sha256", archive_sha256)
        object.__setattr__(self, "expected_archive_sha256", expected_archive_sha256)
        object.__setattr__(self, "scope_fingerprint", scope_fingerprint)
        object.__setattr__(self, "file_signature", file_signature)
        object.__setattr__(self, "report", MappingProxyType(dict(report)))
        object.__setattr__(self, "_validated", True)

    @property
    def is_validated(self) -> bool:
        return self._validated

    def to_dict(self) -> dict[str, Any]:
        return dict(self.report)

    def verify_archive_unchanged(self, archive_path: str | Path) -> None:
        path = Path(archive_path).expanduser().resolve(strict=True)
        if (
            not self.is_validated
            or path != self.archive_path
            or _file_signature(path) != self.file_signature
        ):
            raise Phase12PreflightError(
                "Archive no longer matches the validated Phase 12 snapshot"
            )


def canonical_json_sha256(value: Mapping[str, Any]) -> str:
    """Hash a JSON mapping with stable UTF-8 serialization."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def _scope_body(document: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in document.items() if key != "scope_fingerprint"}


def seal_scope_projection(body: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copied projection with its canonical fingerprint attached."""
    document = json.loads(json.dumps(dict(body), sort_keys=True, allow_nan=False))
    document["scope_fingerprint"] = canonical_json_sha256(document)
    return document


def project_scope_from_source_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the isolated Phase 12 projection without changing its source manifest."""
    if manifest.get("dataset_id") != "mpdd":
        raise Phase12PreflightError("Source manifest must identify dataset mpdd")
    if manifest.get("manifest_fingerprint") != SOURCE_MANIFEST_FINGERPRINT:
        raise Phase12PreflightError(
            "Source manifest fingerprint is not the reviewed pin"
        )
    if manifest.get("split_fingerprint") != SOURCE_SPLIT_FINGERPRINT:
        raise Phase12PreflightError("Source split fingerprint is not the reviewed pin")
    records = [
        row
        for row in manifest.get("records", [])
        if isinstance(row, Mapping)
        and row.get("dataset_id") == "mpdd"
        and row.get("category") == "bracket_black"
        and row.get("role") in {"TRAIN", "VALIDATION"}
    ]
    body = {
        "schema_name": "industrialguard.phase12_scope_projection",
        "schema_version": 1,
        "experiment_id": EXPERIMENT_ID,
        "dataset_id": "mpdd",
        "category": "bracket_black",
        "archive_sha256": EXPECTED_ARCHIVE_SHA256,
        "source_manifest": {
            "manifest_fingerprint": SOURCE_MANIFEST_FINGERPRINT,
            "split_fingerprint": SOURCE_SPLIT_FINGERPRINT,
        },
        "scope_policy": {
            "training_role": "TRAIN",
            "validation_role": "VALIDATION",
            "train_count": 260,
            "validation_count": 29,
            "label": 0,
            "test_or_quarantine_included": False,
        },
        "records": [
            {
                key: row.get(key)
                for key in (
                    "sample_id",
                    "dataset_id",
                    "category",
                    "role",
                    "split",
                    "label",
                    "image_ref",
                    "image_sha256",
                    "mask_ref",
                    "mask_sha256",
                    "quarantined",
                    "exposure_status",
                )
            }
            for row in records
        ],
    }
    return seal_scope_projection(body)


def validate_scope_projection(
    document: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate scope identity, role, normality, path, and quarantine invariants."""
    if document.get("schema_name") != "industrialguard.phase12_scope_projection":
        raise Phase12PreflightError("Unsupported Phase 12 scope projection")
    if document.get("schema_version") != 1:
        raise Phase12PreflightError("Unsupported Phase 12 scope projection version")
    if document.get("experiment_id") != EXPERIMENT_ID:
        raise Phase12PreflightError("Scope projection experiment ID does not match")
    if (
        document.get("dataset_id") != "mpdd"
        or document.get("category") != "bracket_black"
    ):
        raise Phase12PreflightError("Scope projection must be MPDD bracket_black only")
    if document.get("archive_sha256") != EXPECTED_ARCHIVE_SHA256:
        raise Phase12PreflightError("Scope projection archive pin does not match")
    source = document.get("source_manifest")
    if not isinstance(source, Mapping) or (
        source.get("manifest_fingerprint") != SOURCE_MANIFEST_FINGERPRINT
        or source.get("split_fingerprint") != SOURCE_SPLIT_FINGERPRINT
    ):
        raise Phase12PreflightError(
            "Scope projection source manifest pin does not match"
        )
    fingerprint = document.get("scope_fingerprint")
    actual_fingerprint = canonical_json_sha256(_scope_body(document))
    if fingerprint != actual_fingerprint:
        raise Phase12PreflightError("Scope projection fingerprint is invalid")
    if fingerprint != EXPECTED_SCOPE_FINGERPRINT:
        raise Phase12PreflightError(
            "Scope projection differs from the pinned reviewed scope"
        )
    rows = document.get("records")
    if not isinstance(rows, list):
        raise Phase12PreflightError("Scope projection records must be a list")
    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
    image_refs: set[str] = set()
    for raw_row in rows:
        if not isinstance(raw_row, Mapping):
            raise Phase12PreflightError("Scope projection contains a non-object row")
        row = dict(raw_row)
        sample_id = row.get("sample_id")
        image_ref = row.get("image_ref")
        if not isinstance(sample_id, str) or sample_id in sample_ids:
            raise Phase12PreflightError("Scope sample IDs must be present and unique")
        if not isinstance(image_ref, str) or image_ref in image_refs:
            raise Phase12PreflightError(
                "Scope image references must be present and unique"
            )
        sample_ids.add(sample_id)
        image_refs.add(image_ref)
        if (
            row.get("dataset_id") != "mpdd"
            or row.get("category") != "bracket_black"
            or row.get("label") != 0
            or row.get("quarantined") is not False
            or row.get("exposure_status") != "UNEXPOSED_VERIFIED"
            or row.get("mask_ref") is not None
            or row.get("mask_sha256") is not None
        ):
            raise Phase12PreflightError(
                f"Sample {sample_id!r} is not an eligible normal, non-quarantined image"
            )
        role = row.get("role")
        if role not in {"TRAIN", "VALIDATION"}:
            raise Phase12PreflightError(
                f"Sample {sample_id!r} has an unsupported role/split assignment"
            )
        expected_split = {"TRAIN": "train", "VALIDATION": "validation"}[role]
        if expected_split is None or row.get("split") != expected_split:
            raise Phase12PreflightError(
                f"Sample {sample_id!r} has an unsupported role/split assignment"
            )
        path = PurePosixPath(image_ref)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in image_ref
            or path.parts[:4] != ("MPDD", "bracket_black", "train", "good")
            or path.suffix.lower() != ".png"
        ):
            raise Phase12PreflightError(
                f"Sample {sample_id!r} has an unsafe image path"
            )
        stem = path.stem
        if (
            len(stem) != 3
            or not stem.isdigit()
            or sample_id != f"mpdd-bracket_black-train-good-{stem}"
        ):
            raise Phase12PreflightError(
                f"Sample {sample_id!r} does not match its pinned image reference"
            )
        image_hash = row.get("image_sha256")
        if (
            not isinstance(image_hash, str)
            or len(image_hash) != 64
            or any(char not in "0123456789abcdef" for char in image_hash)
        ):
            raise Phase12PreflightError(
                f"Sample {sample_id!r} lacks a valid image SHA-256"
            )
        (train if role == "TRAIN" else validation).append(row)
    expected_counts = (EXPECTED_TRAIN_COUNT, EXPECTED_VALIDATION_COUNT)
    if len(train) != expected_counts[0] or len(validation) != expected_counts[1]:
        raise Phase12PreflightError(
            "Scope counts differ from the expected TRAIN/VALIDATION counts "
            f"({len(train)}/{len(validation)} != {expected_counts[0]}/{expected_counts[1]})"
        )
    train.sort(key=lambda row: row["image_ref"])
    validation.sort(key=lambda row: row["image_ref"])
    if {row["sample_id"] for row in train} & {row["sample_id"] for row in validation}:
        raise Phase12PreflightError("TRAIN and VALIDATION sample IDs overlap")
    return train, validation


def _sha256_stream(stream: Any) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _file_signature(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def validate_archive_scope(
    archive_path: str | Path,
    scope_document: Mapping[str, Any],
) -> Phase12ArchiveVerification:
    """Verify the pinned ZIP and selected image hashes without decoding media."""
    path = Path(archive_path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise Phase12PreflightError("MPDD archive path is not a regular file")
    signature_before = _file_signature(path)
    actual_archive_sha256 = sha256_file(path)
    if actual_archive_sha256 != EXPECTED_ARCHIVE_SHA256:
        raise Phase12PreflightError(
            "MPDD archive SHA-256 mismatch; refusing to open the ZIP or read members"
        )
    train, validation = validate_scope_projection(
        scope_document,
    )
    rows = train + validation
    try:
        with zipfile.ZipFile(path, "r") as archive:
            names = [info.filename for info in archive.infolist() if not info.is_dir()]
            if len(names) != len(set(names)):
                raise Phase12PreflightError("MPDD ZIP contains duplicate member paths")
            bad_member = archive.testzip()
            if bad_member is not None:
                raise Phase12PreflightError(
                    f"MPDD ZIP CRC check failed for member {bad_member!r}"
                )
            name_set = set(names)
            missing = [
                row["image_ref"] for row in rows if row["image_ref"] not in name_set
            ]
            if missing:
                raise Phase12PreflightError(
                    f"MPDD archive is missing scoped images: {missing[:3]}"
                )
            mismatches: list[str] = []
            for row in rows:
                with archive.open(row["image_ref"], "r") as stream:
                    observed = _sha256_stream(stream)
                if observed != row["image_sha256"]:
                    mismatches.append(row["sample_id"])
            if mismatches:
                raise Phase12PreflightError(
                    "Scoped archive image hashes differ from the pinned manifest: "
                    + ", ".join(mismatches[:5])
                )
    except (OSError, zipfile.BadZipFile, KeyError) as exc:
        if isinstance(exc, Phase12PreflightError):
            raise
        raise Phase12PreflightError(
            "MPDD ZIP integrity or member check failed"
        ) from exc
    if _file_signature(path) != signature_before:
        raise Phase12PreflightError("MPDD archive changed during preflight")
    report = {
        "archive_name": path.name,
        "archive_size_bytes": signature_before[2],
        "archive_sha256": actual_archive_sha256,
        "archive_sha256_matches_pin": True,
        "zip_crc": "PASS",
        "scope_fingerprint": scope_document["scope_fingerprint"],
        "source_manifest_fingerprint": SOURCE_MANIFEST_FINGERPRINT,
        "source_split_fingerprint": SOURCE_SPLIT_FINGERPRINT,
        "train_count": len(train),
        "validation_count": len(validation),
        "sample_hashes_verified": len(rows),
        "selected_sample_hashes_match": True,
        "test_or_quarantine_rows_selected": 0,
        "image_decoding_performed": False,
    }
    return Phase12ArchiveVerification(
        _issuer=_ARCHIVE_VERIFICATION_ISSUER,
        archive_path=path,
        archive_sha256=actual_archive_sha256,
        expected_archive_sha256=EXPECTED_ARCHIVE_SHA256,
        scope_fingerprint=str(scope_document["scope_fingerprint"]),
        file_signature=signature_before,
        report=report,
    )


def load_scope_projection(path: str | Path) -> dict[str, Any]:
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Phase12PreflightError(
            "Phase 12 scope projection is missing or malformed"
        ) from exc
    if not isinstance(document, dict):
        raise Phase12PreflightError("Phase 12 scope projection must be a JSON object")
    return document


def inspect_runtime(*, require_cuda: bool = True) -> dict[str, Any]:
    """Report runtime versions and ensure a usable CUDA/torchvision stack."""
    try:
        import torchvision
        from torchvision.models import resnet18
    except Exception as exc:
        raise Phase12PreflightError(
            "torchvision cannot be imported in this runtime"
        ) from exc
    if require_cuda and not torch.cuda.is_available():
        raise Phase12PreflightError(
            "CUDA is unavailable; select a Colab GPU runtime before execution"
        )
    # Constructing an unweighted architecture verifies the installed binary/API
    # pairing without downloading weights or touching any dataset.
    resnet18(weights=None)
    gpu = None
    vram = None
    capability = None
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        gpu = properties.name
        vram = int(properties.total_memory)
        capability = [int(properties.major), int(properties.minor)]
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu,
        "gpu_vram_bytes": vram,
        "gpu_compute_capability": capability,
        "requested_device": "cuda:0",
        "resolved_device": "cuda:0" if torch.cuda.is_available() else "cpu",
    }


def inspect_pretrained_weights() -> dict[str, Any]:
    """Describe the exact torchvision weights artifact without downloading it."""
    try:
        from torchvision.models import ResNet18_Weights
    except Exception as exc:
        raise Phase12PreflightError(
            "Cannot inspect torchvision ResNet18 weights"
        ) from exc
    weights = ResNet18_Weights.IMAGENET1K_V1
    url = weights.url
    filename = Path(url).name
    destination = Path(torch.hub.get_dir()) / "checkpoints" / filename
    size_bytes: int | None = None
    try:
        request = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(request, timeout=10) as response:
            raw_size = response.headers.get("Content-Length")
            if raw_size and raw_size.isdigit():
                size_bytes = int(raw_size)
    except (OSError, urllib.error.URLError, TimeoutError):
        pass
    return {
        "weights_enum": f"ResNet18_Weights.{weights.name}",
        "source_url": url,
        "expected_filename": filename,
        "torchvision_hash_prefix": filename.removesuffix(".pth").rsplit("-", 1)[-1],
        "full_sha256": None,
        "artifact_size_bytes": size_bytes,
        "destination": str(destination),
        "cached": destination.is_file(),
        "cached_size_bytes": destination.stat().st_size
        if destination.is_file()
        else None,
    }


def _verify_pretrained_weights(
    *, allow_download: bool, print_plan: bool = True
) -> dict[str, Any]:
    from torchvision import models
    from torchvision.models import ResNet18_Weights

    weights_info = inspect_pretrained_weights()
    destination = Path(weights_info["destination"])
    if not destination.is_file():
        if print_plan:
            print(
                json.dumps(
                    {"pretrained_download_plan": weights_info},
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
        if not allow_download:
            raise Phase12PreflightError(
                "Pretrained ResNet18 weights are not cached; explicitly allow the "
                "download only after reviewing the source, size, and destination"
            )
        # Explicit opt-in above; torchvision verifies the published filename hash prefix.
        models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if not destination.is_file():
        raise Phase12PreflightError(
            "Torchvision did not create the expected weight file"
        )
    observed_sha256 = sha256_file(destination)
    if not observed_sha256.startswith(WEIGHT_HASH_PREFIX):
        raise Phase12PreflightError(
            "ResNet18 weight SHA-256 does not match torchvision's pin"
        )
    state = torch.load(destination, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or not state:
        raise Phase12PreflightError("ResNet18 checkpoint is not a non-empty state dict")
    probe = models.resnet18(weights=None)
    probe.load_state_dict(state, strict=True)
    del probe
    return {
        **weights_info,
        "full_sha256": observed_sha256,
        "cached": True,
        "cached_size_bytes": destination.stat().st_size,
        "hash_prefix_verified": True,
        "state_dict_load_verified": True,
    }


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _effective_configuration(
    project_root: Path, device: torch.device
) -> dict[str, Any]:
    try:
        import yaml

        config = yaml.safe_load(
            (project_root / "configs" / "models" / "padim.yaml").read_text(
                encoding="utf-8"
            )
        )
    except (OSError, ValueError) as exc:
        raise Phase12PreflightError(
            "PaDiM model configuration is missing or invalid"
        ) from exc
    expected = {
        "model": "padim",
        "dataset": "mpdd",
        "categories": ["bracket_black"],
        "backbone": "resnet18",
        "pretrained": True,
        "image_size": 256,
        "batch_size": 16,
        "seed": 42,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise Phase12PreflightError(
                f"Existing PaDiM config {key!r} differs from the reviewed Phase 12 value"
            )
    hyper = config.get("hyperparameters", {})
    for key, value in {
        "feature_dim": 50,
        "covariance_epsilon": 0.0001,
        "patch_batch_size": 256,
        "smoothing_sigma": 2.0,
    }.items():
        if hyper.get(key) != value:
            raise Phase12PreflightError(
                f"Existing PaDiM hyperparameter {key!r} differs from the reviewed Phase 12 value"
            )
    return {
        "experiment_id": EXPERIMENT_ID,
        "dataset": "mpdd",
        "category": "bracket_black",
        "train_count": 260,
        "validation_count": 29,
        "backbone": "resnet18",
        "weights_enum": "ResNet18_Weights.IMAGENET1K_V1",
        "pretrained": True,
        "image_size": 256,
        "batch_size": 16,
        "feature_dim": 50,
        "seed": 42,
        "covariance_epsilon": 0.0001,
        "patch_batch_size": 256,
        "smoothing_sigma": 2.0,
        "device": str(device),
        "threshold_calibration_enabled": False,
        "validation_use": "normal-only descriptive score diagnostics; no threshold selection",
        "test_access": False,
        "owner_risk_acceptance": {
            "accepted": True,
            "acceptance_text": OWNER_RISK_ACCEPTANCE_TEXT,
            "legal_clearance": False,
            "production_governance_approval": False,
            "redistribution_permission": False,
        },
    }


@dataclass(frozen=True, init=False)
class Phase12ScopePermit:
    """In-process scope binding for this isolated experiment; not governance authority."""

    rows_by_ref: Mapping[str, Mapping[str, Any]]
    sample_ids_by_role: Mapping[str, frozenset[str]]
    role_by_sample_id: Mapping[str, str]
    scope_fingerprint: str
    archive_verification: Phase12ArchiveVerification
    _validated: bool

    def __init__(
        self,
        *,
        _issuer: object,
        rows: Sequence[Mapping[str, Any]],
        fingerprint: str,
        archive_verification: Phase12ArchiveVerification,
    ):
        if _issuer is not _PERMIT_ISSUER:
            raise TypeError("Phase12ScopePermit is issued only by the Phase 12 runner")
        copied = [dict(row) for row in rows]
        object.__setattr__(
            self,
            "rows_by_ref",
            MappingProxyType(
                {str(row["image_ref"]): MappingProxyType(row) for row in copied}
            ),
        )
        object.__setattr__(
            self,
            "sample_ids_by_role",
            MappingProxyType(
                {
                    role: frozenset(
                        str(row["sample_id"]) for row in copied if row["role"] == role
                    )
                    for role in ("TRAIN", "VALIDATION")
                }
            ),
        )
        object.__setattr__(
            self,
            "role_by_sample_id",
            MappingProxyType(
                {str(row["sample_id"]): str(row["role"]) for row in copied}
            ),
        )
        object.__setattr__(self, "scope_fingerprint", fingerprint)
        object.__setattr__(self, "archive_verification", archive_verification)
        object.__setattr__(self, "_validated", True)

    @property
    def is_validated(self) -> bool:
        return self._validated

    def verify_payload(
        self, row: Mapping[str, Any], payload: bytes, *, kind: str
    ) -> None:
        if kind != "image" or row.get("mask_ref") is not None:
            raise PermissionError("Phase 12 scope permits selected normal images only")
        expected_row = self.rows_by_ref.get(str(row.get("image_ref")))
        if expected_row is None or dict(expected_row) != dict(row):
            raise PermissionError("Payload row is outside the pinned Phase 12 scope")
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected_row.get("image_sha256"):
            raise PermissionError(
                "Consumed image bytes do not match the pinned SHA-256"
            )

    def verify_batch(self, batch: Mapping[str, Any], *, usage_role: str) -> None:
        role = usage_role.upper()
        allowed = self.sample_ids_by_role.get(role)
        if not allowed:
            raise PermissionError("Phase 12 scope does not authorize this role")
        sample_ids = batch.get("sample_id")
        if isinstance(sample_ids, str):
            sample_ids = [sample_ids]
        if not isinstance(sample_ids, (list, tuple)) or not sample_ids:
            raise PermissionError("Phase 12 batch requires explicit sample IDs")
        if any(sample_id not in allowed for sample_id in sample_ids):
            raise PermissionError(f"Batch contains a sample outside {role} scope")
        labels = batch.get("label")
        if not isinstance(labels, torch.Tensor) or torch.any(labels != 0):
            raise PermissionError("Phase 12 fit/diagnostics accept normal labels only")
        datasets = batch.get("dataset")
        categories = batch.get("category")
        if datasets is not None and any(item != "mpdd" for item in datasets):
            raise PermissionError("Phase 12 batch contains a non-MPDD dataset")
        if categories is not None and any(
            item != "bracket_black" for item in categories
        ):
            raise PermissionError("Phase 12 batch contains a non-target category")

    def verify_loader(self, loader: Any, *, role: str) -> None:
        role_upper = role.upper()
        dataset = getattr(loader, "dataset", None)
        if dataset is None:
            raise PermissionError("Phase 12 DataLoader has no bound dataset")
        if (
            getattr(loader, "industrialguard_phase12_scope", None) is not self
            or getattr(loader, "industrialguard_phase12_role", None) != role_upper
            or getattr(dataset, "experimental_scope", None) is not self
            or getattr(dataset, "experimental_role", None) != role_upper
        ):
            raise PermissionError(
                "DataLoader is not bound to this Phase 12 scope and role"
            )
        expected_ids = self.sample_ids_by_role.get(role_upper, frozenset())
        actual_ids = {
            self.rows_by_ref[record.image_path]["sample_id"]
            for record in getattr(dataset, "records", [])
            if record.image_path in self.rows_by_ref
        }
        if len(dataset) != len(expected_ids) or actual_ids != set(expected_ids):
            raise PermissionError(
                "DataLoader sample membership differs from the pinned scope"
            )


def _issue_scope_permit(
    train_rows: Sequence[Mapping[str, Any]],
    validation_rows: Sequence[Mapping[str, Any]],
    fingerprint: str,
    archive_verification: Phase12ArchiveVerification,
) -> Phase12ScopePermit:
    return Phase12ScopePermit(
        _issuer=_PERMIT_ISSUER,
        rows=[*train_rows, *validation_rows],
        fingerprint=fingerprint,
        archive_verification=archive_verification,
    )


def _records_for_role(
    rows: Sequence[Mapping[str, Any]], role: str
) -> list[ImageRecord]:
    split = "train" if role == "TRAIN" else "validation"
    return [
        ImageRecord(
            dataset="mpdd",
            category="bracket_black",
            image_path=str(row["image_ref"]),
            image_type="normal",
            split=split,
            defect_type="",
            mask_path="",
        )
        for row in rows
    ]


def build_phase12_loaders(
    archive_path: str | Path,
    scope_document: Mapping[str, Any],
    *,
    archive_verification: Phase12ArchiveVerification,
    cache_root: str | Path,
    image_size: int = 256,
    batch_size: int = 16,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, Phase12ScopePermit, dict[str, Any]]:
    """Materialize and decode only pinned TRAIN/VALIDATION images under cache_root."""
    train_rows, validation_rows = validate_scope_projection(scope_document)
    archive = Path(archive_path).expanduser().resolve(strict=True)
    if (
        type(archive_verification) is not Phase12ArchiveVerification
        or not archive_verification.is_validated
        or archive_verification.archive_sha256
        != archive_verification.expected_archive_sha256
        or archive_verification.scope_fingerprint
        != scope_document.get("scope_fingerprint")
    ):
        raise Phase12PreflightError(
            "DataLoader construction requires matching archive/scope preflight proof"
        )
    archive_verification.verify_archive_unchanged(archive)
    permit = _issue_scope_permit(
        train_rows,
        validation_rows,
        str(scope_document["scope_fingerprint"]),
        archive_verification,
    )
    requested = [row["image_ref"] for row in [*train_rows, *validation_rows]]
    reader = ArchiveReader(archive, "zip")
    paths = CacheManager(cache_root).materialize(
        reader, "mpdd", archive, requested, expected_root="MPDD"
    )
    mismatches = [
        row["sample_id"]
        for row in [*train_rows, *validation_rows]
        if sha256_file(paths[row["image_ref"]]) != row["image_sha256"]
    ]
    if mismatches:
        raise Phase12PreflightError(
            "Materialized scope image bytes changed after archive validation: "
            + ", ".join(mismatches[:5])
        )
    archive_verification.verify_archive_unchanged(archive)
    rows_by_ref = permit.rows_by_ref
    train_dataset = IndustrialAnomalyDataset(
        _records_for_role(train_rows, "TRAIN"),
        paths,
        training_transform(image_size),
        authorization=None,
        authorized_records=rows_by_ref,
        experimental_scope=permit,
        experimental_role="TRAIN",
    )
    validation_dataset = IndustrialAnomalyDataset(
        _records_for_role(validation_rows, "VALIDATION"),
        paths,
        evaluation_transform(image_size),
        authorization=None,
        authorized_records=rows_by_ref,
        experimental_scope=permit,
        experimental_role="VALIDATION",
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    for loader, role in ((train_loader, "TRAIN"), (validation_loader, "VALIDATION")):
        loader.industrialguard_phase12_scope = permit
        loader.industrialguard_phase12_role = role
        permit.verify_loader(loader, role=role)
    return (
        train_loader,
        validation_loader,
        permit,
        {
            "materialized_images": len(requested),
            "materialized_masks": 0,
            "sample_hashes_rechecked_after_materialization": len(requested),
            "train_loader_samples": len(train_dataset),
            "validation_loader_samples": len(validation_dataset),
        },
    )


def _normal_score_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    values = [float(row["image_score"]) for row in records]
    if not values or not all(math.isfinite(value) for value in values):
        raise RuntimeError("Validation produced empty or non-finite normal scores")
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "std_population": statistics.pstdev(values),
        "median": statistics.median(values),
        "threshold_calibration_performed": False,
        "test_data_used": False,
    }


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_phase12_experiment(
    *,
    archive_path: str | Path,
    project_root: str | Path | None = None,
    scope_path: str | Path | None = None,
    output_root: str | Path | None = None,
    owner_risk_accepted: bool = False,
    allow_pretrained_download: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run only the pinned PaDiM fit and normal-only validation diagnostics."""
    if owner_risk_accepted is not True:
        raise PermissionError(
            "Set the explicit Phase 12 owner-risk opt-in after reviewing the unresolved risks"
        )
    if not torch.cuda.is_available():
        raise Phase12PreflightError("Phase 12 real execution requires CUDA")
    resolved_device = torch.device(device)
    if resolved_device.type != "cuda" or not torch.cuda.is_available():
        raise Phase12PreflightError("Phase 12 requires an available CUDA device")
    root = Path(project_root).resolve() if project_root else _project_root()
    selected_scope_path = Path(scope_path) if scope_path else root / SCOPE_PATH
    scope_document = load_scope_projection(selected_scope_path)
    archive_report = validate_archive_scope(archive_path, scope_document)
    runtime = inspect_runtime(require_cuda=True)
    weights = _verify_pretrained_weights(allow_download=allow_pretrained_download)
    effective_config = _effective_configuration(root, resolved_device)
    effective_config["pretrained_weights"] = {
        "identifier": weights["weights_enum"],
        "source_url": weights["source_url"],
        "filename": weights["expected_filename"],
        "sha256": weights["full_sha256"],
        "size_bytes": weights["cached_size_bytes"],
    }
    config_hash = canonical_json_sha256(effective_config)
    run_id = uuid.uuid4().hex
    reports_root = (
        Path(output_root) if output_root else root / "reports/experiments/phase12/runs"
    )
    run_dir = reports_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    started_at = datetime.now(UTC).isoformat()
    status: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "run_id": run_id,
        "status": "RUNNING",
        "started_at": started_at,
    }
    _write_json(run_dir / "run_status.json", status)
    _write_json(run_dir / "effective_config.json", effective_config)
    _write_json(run_dir / "archive_scope_verification.json", archive_report.to_dict())
    _write_json(run_dir / "runtime_metadata.json", runtime)
    _write_json(run_dir / "pretrained_weights.json", weights)
    (run_dir / "run.log").write_text(
        f"{started_at} Phase 12 exploratory run started; owner risk opt-in recorded.\n",
        encoding="utf-8",
    )
    torch.cuda.reset_peak_memory_stats(resolved_device)
    train_seconds = 0.0
    validation_seconds = 0.0
    try:
        with tempfile.TemporaryDirectory(prefix="industrialguard-phase12-") as temp_dir:
            train_loader, validation_loader, permit, loader_report = (
                build_phase12_loaders(
                    archive_path,
                    scope_document,
                    archive_verification=archive_report,
                    cache_root=Path(temp_dir) / "selected-cache",
                )
            )
            permit.verify_loader(train_loader, role="TRAIN")
            permit.verify_loader(validation_loader, role="VALIDATION")
            seed_everything(42)
            from industrialguard.models.backbones import build_backbone

            model = PaDiM(
                backbone=build_backbone("resnet18", pretrained=True),
                backbone_name="resnet18",
                pretrained=True,
                feature_dim=50,
                covariance_epsilon=0.0001,
                patch_batch_size=256,
                smoothing_sigma=2.0,
                seed=42,
                diagnostics_enabled=True,
                device=resolved_device,
            )
            train_started = time.perf_counter()
            model.fit_phase12_exploratory(train_loader, scope=permit)
            train_seconds = time.perf_counter() - train_started
            validation_started = time.perf_counter()
            validation_scores: list[dict[str, Any]] = []
            model.eval()
            with torch.no_grad():
                for batch in validation_loader:
                    permit.verify_batch(batch, usage_role="VALIDATION")
                    output = model.predict(batch["image"].to(resolved_device))
                    for sample_id, score in zip(
                        batch["sample_id"],
                        output.image_score.detach().cpu().tolist(),
                        strict=True,
                    ):
                        validation_scores.append(
                            {
                                "sample_id": sample_id,
                                "image_score": float(score),
                                "label": 0,
                            }
                        )
            validation_seconds = time.perf_counter() - validation_started
            if len(validation_scores) != 29:
                raise RuntimeError("Validation loader did not yield exactly 29 samples")
            validation_summary = _normal_score_summary(validation_scores)
            model.save_checkpoint(
                run_dir / "padim_checkpoint.pt",
                experiment_id=EXPERIMENT_ID,
                run_id=run_id,
                dataset_archive_sha256=EXPECTED_ARCHIVE_SHA256,
                scope_fingerprint=permit.scope_fingerprint,
            )
            _write_json(run_dir / "loader_verification.json", loader_report)
            _write_json(
                run_dir / "padim_diagnostics.json", model.diagnostics_snapshot()
            )
            _write_json(
                run_dir / "validation_normal_scores.json",
                {
                    "summary": validation_summary,
                    "scores": validation_scores,
                    "threshold_calibration_performed": False,
                    "test_data_used": False,
                },
            )
        memory = {
            "cuda_peak_allocated_bytes": int(
                torch.cuda.max_memory_allocated(resolved_device)
            ),
            "cuda_peak_reserved_bytes": int(
                torch.cuda.max_memory_reserved(resolved_device)
            ),
        }
        completed_at = datetime.now(UTC).isoformat()
        final = {
            **status,
            "status": "COMPLETED",
            "completed_at": completed_at,
            "training_fit_seconds": train_seconds,
            "validation_diagnostic_seconds": validation_seconds,
            "configuration_sha256": config_hash,
            "validation_normal_score_summary": validation_summary,
            "memory": memory,
            "result_label": "EXPLORATORY — NOT GOVERNANCE APPROVED — NOT FOR COMMERCIAL OR REDISTRIBUTION USE",
        }
        _write_json(run_dir / "run_metadata.json", final)
        _write_json(run_dir / "run_status.json", final)
        with (run_dir / "run.log").open("a", encoding="utf-8") as log:
            log.write(f"{completed_at} Run completed.\n")
        return final
    except BaseException as exc:
        failed_at = datetime.now(UTC).isoformat()
        failure = {
            **status,
            "status": "FAILED",
            "failed_at": failed_at,
            "failure_type": type(exc).__name__,
            "failure_message": str(exc),
        }
        _write_json(run_dir / "failure.json", failure)
        _write_json(run_dir / "run_status.json", failure)
        with (run_dir / "run.log").open("a", encoding="utf-8") as log:
            log.write(f"{failed_at} Run failed: {type(exc).__name__}: {exc}\n")
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser(
        "preflight", help="Verify archive/scope and CUDA without training"
    )
    preflight.add_argument("--archive", required=True, type=Path)
    preflight.add_argument("--project-root", type=Path, default=_project_root())
    preflight.add_argument("--scope", type=Path)
    execute = subparsers.add_parser("run", help="Run the isolated Phase 12 experiment")
    execute.add_argument("--archive", required=True, type=Path)
    execute.add_argument("--project-root", type=Path, default=_project_root())
    execute.add_argument("--scope", type=Path)
    execute.add_argument("--accept-owner-risk", action="store_true")
    execute.add_argument("--allow-pretrained-download", action="store_true")
    args = parser.parse_args()
    if args.command == "preflight":
        runtime = inspect_runtime(require_cuda=True)
        weights = inspect_pretrained_weights()
        scope_file = args.scope or args.project_root / SCOPE_PATH
        scope = load_scope_projection(scope_file)
        archive_report = validate_archive_scope(args.archive, scope)
        print(
            json.dumps(
                {
                    "runtime": runtime,
                    "weights": weights,
                    "archive": archive_report.to_dict(),
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
        return 0
    result = run_phase12_experiment(
        archive_path=args.archive,
        project_root=args.project_root,
        scope_path=args.scope,
        owner_risk_accepted=args.accept_owner_risk,
        allow_pretrained_download=args.allow_pretrained_download,
    )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
