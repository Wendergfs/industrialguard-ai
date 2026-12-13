"""Explicit local scope for the Phase 10 MPDD comparison run.

This is an experiment-scoped data-integrity contract, not production
authorization or a sandbox against arbitrary code running in this process.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any
from zipfile import ZipFile

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch.utils.data._utils.collate import default_collate

from industrialguard.data.transforms import PairedTransform, mask_to_l

_SCOPE_ISSUER = object()
_ROLES = ("TRAIN", "CALIBRATION", "TEST")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Phase10ArchiveDataset(Dataset[dict[str, Any]]):
    """Decode one verified archive record per access; no extraction is needed."""

    def __init__(
        self,
        archive_path: str | Path,
        records: Sequence[Mapping[str, Any]],
        *,
        role: str,
        transform: PairedTransform,
        scope: Phase10BenchmarkScope,
    ) -> None:
        role = role.upper()
        if role not in _ROLES:
            raise ValueError(f"Unsupported Phase 10 data role: {role}")
        self.archive_path = Path(archive_path).resolve(strict=True)
        self.records = tuple(MappingProxyType(dict(row)) for row in records)
        self.sample_ids = tuple(str(row["sample_id"]) for row in self.records)
        self.role = role
        self.transform = transform
        self.scope = scope
        if not self.records or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError(
                "Phase 10 archive dataset requires unique non-empty records"
            )
        if any(row.get("role") != role for row in self.records):
            raise PermissionError("Phase 10 dataset record role mismatch")
        for row in self.records:
            category = str(row.get("category", ""))
            member_value = row.get("archive_member")
            if category not in {
                "bracket_black",
                "bracket_brown",
                "bracket_white",
                "connector",
                "metal_plate",
                "tubes",
            } or not isinstance(member_value, str):
                raise PermissionError("Phase 10 record has an invalid category/member")
            member = PurePosixPath(member_value)
            if member.is_absolute() or ".." in member.parts:
                raise PermissionError("Phase 10 archive member path is unsafe")
            expected_prefix = (
                ("MPDD", category, "train", "good")
                if role in {"TRAIN", "CALIBRATION"}
                else ("MPDD", category, "test")
            )
            if member.parts[: len(expected_prefix)] != expected_prefix:
                raise PermissionError(
                    f"Phase 10 {role} record does not match its official archive split"
                )
        if role in {"TRAIN", "CALIBRATION"} and any(
            row.get("label") != 0 for row in self.records
        ):
            raise PermissionError(f"{role} dataset must contain normal samples only")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.records[index]
        with ZipFile(self.archive_path) as archive:
            image_bytes = archive.read(str(row["archive_member"]))
            image_hash = _sha256(image_bytes)
            if image_hash != row.get("image_sha256"):
                raise PermissionError(
                    "MPDD image bytes changed from the verified inventory"
                )
            with Image.open(BytesIO(image_bytes)) as image_source:
                image_source.verify()
            with Image.open(BytesIO(image_bytes)) as image_source:
                image = image_source.convert("RGB")
                image.load()
            mask_name = row.get("mask_member")
            if mask_name:
                mask_bytes = archive.read(str(mask_name))
                mask_hash = _sha256(mask_bytes)
                if mask_hash != row.get("mask_sha256"):
                    raise PermissionError(
                        "MPDD mask bytes changed from the verified inventory"
                    )
                with Image.open(BytesIO(mask_bytes)) as mask_source:
                    mask_source.verify()
                with Image.open(BytesIO(mask_bytes)) as mask_source:
                    mask = mask_to_l(mask_source)
                    mask.load()
            else:
                mask_hash = ""
                mask = Image.new("L", image.size, 0)

        if image.size != tuple(row["image_size"]):
            raise ValueError("MPDD image dimensions differ from the verified inventory")
        if mask.size != image.size:
            raise ValueError("MPDD image and ground-truth mask dimensions differ")
        if row["label"] == 1 and mask.getbbox() is None:
            raise ValueError("Anomalous MPDD sample has an empty ground-truth mask")
        if row["label"] == 0 and mask.getbbox() is not None:
            raise ValueError("Normal MPDD sample unexpectedly has a non-empty mask")
        image_tensor, mask_tensor = self.transform(image, mask)
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": int(row["label"]),
            "sample_id": str(row["sample_id"]),
            "dataset": "mpdd",
            "category": str(row["category"]),
            "phase10_role": self.role,
            "image_sha256": image_hash,
            "mask_sha256": mask_hash,
        }


class Phase10BenchmarkScope:
    """Runner-issued membership/hash contract for this explicit comparison run."""

    def __init__(
        self,
        *,
        _issuer: object,
        archive_sha256: str,
        records_by_role: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> None:
        if _issuer is not _SCOPE_ISSUER:
            raise TypeError("Phase 10 benchmark scope is issued only by its runner")
        if len(archive_sha256) != 64:
            raise ValueError("Phase 10 scope requires a SHA-256 archive identity")
        prepared: dict[str, tuple[Mapping[str, Any], ...]] = {}
        by_id: dict[str, Mapping[str, Any]] = {}
        for role in _ROLES:
            rows = tuple(MappingProxyType(dict(row)) for row in records_by_role[role])
            ids = [str(row["sample_id"]) for row in rows]
            if not rows or len(ids) != len(set(ids)):
                raise ValueError(f"Phase 10 {role} scope must have unique sample IDs")
            for row in rows:
                sample_id = str(row["sample_id"])
                if sample_id in by_id:
                    raise PermissionError("Phase 10 sample appears in multiple roles")
                by_id[sample_id] = row
                if row.get("role") != role:
                    raise PermissionError("Phase 10 scope record role mismatch")
                expected_split = "train" if role in {"TRAIN", "CALIBRATION"} else "test"
                if row.get("physical_split") != expected_split:
                    raise PermissionError(
                        f"Phase 10 {role} record has an incompatible physical split"
                    )
                if role in {"TRAIN", "CALIBRATION"} and row.get("label") != 0:
                    raise PermissionError(
                        "Phase 10 fitting/calibration scope is normal-only"
                    )
            prepared[role] = rows
        self.archive_sha256 = archive_sha256
        self.records_by_role = MappingProxyType(prepared)
        self.records_by_id = MappingProxyType(by_id)
        self.usage = "training"
        self.is_validated = True

    def verify_loader(self, loader: Any, *, role: str) -> None:
        role = role.upper()
        dataset = getattr(loader, "dataset", None)
        if (
            role not in _ROLES
            or type(dataset) is not Phase10ArchiveDataset
            or dataset.scope is not self
            or dataset.role != role
            or getattr(loader, "industrialguard_phase10_scope", None) is not self
            or getattr(loader, "industrialguard_phase10_role", None) != role
            or loader.num_workers != 0
            or loader.collate_fn is not default_collate
        ):
            raise PermissionError(
                "Loader is not bound to this exact Phase 10 scope and role"
            )
        if tuple(dataset.sample_ids) != tuple(
            str(row["sample_id"]) for row in self.records_by_role[role]
        ):
            raise PermissionError(
                "Loader sample membership differs from Phase 10 scope"
            )
        sampler = loader.sampler
        if role == "TRAIN":
            if not isinstance(sampler, RandomSampler) or sampler.replacement:
                raise PermissionError(
                    "TRAIN must use a no-replacement deterministic sampler"
                )
        elif not isinstance(sampler, SequentialSampler):
            raise PermissionError(f"{role} must use sequential, exactly-once sampling")

    def verify_batch(self, batch: Mapping[str, Any], *, usage_role: str) -> None:
        role = usage_role.upper()
        if role not in _ROLES:
            raise PermissionError("Phase 10 scope does not authorize this batch role")
        ids = batch.get("sample_id")
        if isinstance(ids, str):
            ids = [ids]
        labels = batch.get("label")
        image_hashes = batch.get("image_sha256")
        mask_hashes = batch.get("mask_sha256")
        batch_roles = batch.get("phase10_role")
        if (
            not isinstance(ids, (list, tuple))
            or not ids
            or not isinstance(labels, torch.Tensor)
            or labels.numel() != len(ids)
            or not isinstance(image_hashes, (list, tuple))
            or len(image_hashes) != len(ids)
            or not isinstance(mask_hashes, (list, tuple))
            or len(mask_hashes) != len(ids)
            or not isinstance(batch_roles, (list, tuple))
            or len(batch_roles) != len(ids)
        ):
            raise PermissionError(
                "Phase 10 batch is missing aligned identity/hash metadata"
            )
        if len({str(item) for item in ids}) != len(ids):
            raise PermissionError("Duplicate sample ID in Phase 10 batch")
        for index, sample_id_value in enumerate(ids):
            sample_id = str(sample_id_value)
            row = self.records_by_id.get(sample_id)
            if row is None or row not in self.records_by_role[role]:
                raise PermissionError("Sample ID is outside the current Phase 10 role")
            expected_mask_hash = str(row.get("mask_sha256") or "")
            if (
                str(batch_roles[index]).upper() != role
                or int(labels[index]) != int(row["label"])
                or image_hashes[index] != row["image_sha256"]
                or mask_hashes[index] != expected_mask_hash
            ):
                raise PermissionError(
                    "Phase 10 sample payload identity or label mismatch"
                )


def issue_phase10_scope(
    *, archive_sha256: str, records_by_role: Mapping[str, Sequence[Mapping[str, Any]]]
) -> Phase10BenchmarkScope:
    """Create the scoped permit used only by the Phase 10 comparison runner."""
    return Phase10BenchmarkScope(
        _issuer=_SCOPE_ISSUER,
        archive_sha256=archive_sha256,
        records_by_role=records_by_role,
    )


def bind_phase10_loader(
    loader: DataLoader, scope: Phase10BenchmarkScope, role: str
) -> None:
    loader.industrialguard_phase10_scope = scope
    loader.industrialguard_phase10_role = role.upper()
    scope.verify_loader(loader, role=role)
