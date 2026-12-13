"""Immutable data contracts for authorized normal calibration inputs.

These objects carry validated metadata and canonical tensor fingerprints. They
are not a Python sandbox or a substitute for the governance validator. A trusted
producer must still bind archive and inventory membership before constructing
an :class:`AuthorizedCalibrationSource`.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any

import torch

from .governance_enforcement import ExecutionAuthorization

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RECORD_FIELDS = frozenset(
    {
        "sample_id",
        "dataset_id",
        "category",
        "role",
        "governance_split",
        "source_split",
        "label",
        "archive_ref",
        "inventory_ref",
        "image_ref",
        "image_sha256",
        "image_file_identity",
        "mask_ref",
        "mask_sha256",
        "mask_file_identity",
    }
)


def _require_text(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or any(ord(character) < 32 for character in value)
    ):
        raise ValueError(f"{name} must be normalized non-empty text")
    return value


def _require_sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _require_relative_reference(value: object, name: str) -> str:
    reference = _require_text(value, name)
    path = PurePosixPath(reference)
    if (
        path.is_absolute()
        or "\\" in reference
        or ":" in reference
        or any(part in {"", ".", ".."} for part in reference.split("/"))
    ):
        raise ValueError(f"{name} must be a normalized relative POSIX reference")
    return reference


def _require_file_identity(value: object, name: str) -> tuple[int, int, int, int]:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 4
        or any(type(part) is not int or part < 0 for part in value)
    ):
        raise ValueError(f"{name} must be a four-integer file identity tuple")
    return tuple(value)


def _canonical_json(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Contract metadata is not canonical JSON data") from exc


def evaluation_transform_identity(transform: Any) -> str:
    """Fingerprint a deterministic evaluation ``PairedTransform`` contract."""
    if (
        getattr(transform, "training", True)
        or getattr(transform, "horizontal_flip", True)
        or getattr(transform, "vertical_flip", True)
    ):
        raise ValueError(
            "Calibration transforms must be deterministic evaluation transforms"
        )
    image_size = getattr(transform, "image_size", None)
    if (
        not isinstance(image_size, (tuple, list))
        or len(image_size) != 2
        or any(type(size) is not int or size < 1 for size in image_size)
    ):
        raise ValueError("Evaluation transform has invalid image dimensions")
    normalize = getattr(transform, "normalize", None)
    if type(normalize) is not bool:
        raise ValueError("Evaluation transform normalization setting is invalid")
    contract = {
        "schema": "industrialguard-paired-evaluation-transform-v1",
        "image_size": list(image_size),
        "image_conversion": "RGB",
        "image_interpolation": "PIL.BILINEAR",
        "mask_interpolation": "PIL.NEAREST",
        "mask_binarization": "pixel_gt_zero",
        "normalization": (
            {
                "enabled": True,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            }
            if normalize
            else {"enabled": False}
        ),
    }
    return hashlib.sha256(_canonical_json(contract)).hexdigest()


def _freeze_record(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != _RECORD_FIELDS:
        raise ValueError(
            "Each calibration record must contain exactly the contract fields"
        )

    record = dict(raw)
    for name in (
        "sample_id",
        "dataset_id",
        "category",
        "role",
        "governance_split",
        "source_split",
    ):
        record[name] = _require_text(record[name], name)
    if record["role"] != "CALIBRATION":
        raise ValueError("Calibration source records must have role CALIBRATION")
    if record["governance_split"] != "calibration":
        raise ValueError("Governance split must be calibration")
    if record["source_split"] != "train":
        raise ValueError(
            "Normal calibration records must originate from source split train"
        )
    if type(record["label"]) is not int or record["label"] != 0:
        raise ValueError("Normal calibration records require integer label 0")

    for name in ("archive_ref", "inventory_ref", "image_ref"):
        record[name] = _require_relative_reference(record[name], name)
    record["image_sha256"] = _require_sha256(record["image_sha256"], "image_sha256")
    record["image_file_identity"] = _require_file_identity(
        record["image_file_identity"], "image_file_identity"
    )

    mask_values = (
        record["mask_ref"],
        record["mask_sha256"],
        record["mask_file_identity"],
    )
    if all(value is None for value in mask_values):
        pass
    elif any(value is None for value in mask_values):
        raise ValueError(
            "Mask reference, hash, and file identity must be present together"
        )
    else:
        record["mask_ref"] = _require_relative_reference(record["mask_ref"], "mask_ref")
        record["mask_sha256"] = _require_sha256(record["mask_sha256"], "mask_sha256")
        record["mask_file_identity"] = _require_file_identity(
            record["mask_file_identity"], "mask_file_identity"
        )
        raise ValueError("Normal CALIBRATION records cannot bind a defect mask")

    return MappingProxyType(record)


@dataclass(frozen=True, init=False)
class AuthorizedCalibrationSource:
    """A deterministic, single-category snapshot of authorized normal records.

    ``source_split`` is represented and checked against the governance row, but
    this value alone does not prove archive membership. The trusted producer
    must establish archive/inventory equivalence before issuing this object.
    """

    authorization: ExecutionAuthorization
    dataset_id: str
    category: str
    records: tuple[Mapping[str, Any], ...]
    expected_sample_ids: tuple[str, ...]
    archive_fingerprint: str
    inventory_fingerprint: str
    transform_identity: str
    snapshot_sha256: str

    def __init__(
        self,
        authorization: ExecutionAuthorization,
        *,
        dataset_id: str,
        category: str,
        records: Iterable[Mapping[str, Any]],
        archive_fingerprint: str,
        inventory_fingerprint: str,
        transform_identity: str,
    ) -> None:
        if (
            not isinstance(authorization, ExecutionAuthorization)
            or not authorization.is_validated
            or authorization.usage != "calibration"
        ):
            raise PermissionError(
                "AuthorizedCalibrationSource requires an existing validated CALIBRATION capability"
            )
        dataset = _require_text(dataset_id, "dataset_id")
        category_name = _require_text(category, "category")
        if (
            authorization.dataset_id != dataset
            or category_name not in authorization.categories
        ):
            raise PermissionError(
                "Capability does not cover the source dataset/category"
            )
        archive_digest = _require_sha256(archive_fingerprint, "archive_fingerprint")
        inventory_digest = _require_sha256(
            inventory_fingerprint, "inventory_fingerprint"
        )
        transform_digest = _require_sha256(transform_identity, "transform_identity")
        authorization.verify_current()

        frozen_records = tuple(_freeze_record(record) for record in records)
        if not frozen_records:
            raise ValueError("Calibration source must contain at least one record")
        if any(
            record["dataset_id"] != dataset or record["category"] != category_name
            for record in frozen_records
        ):
            raise ValueError(
                "Calibration records must match the source dataset/category"
            )
        ids = tuple(sorted(record["sample_id"] for record in frozen_records))
        if len(ids) != len(set(ids)):
            raise ValueError("Calibration source contains duplicate sample IDs")
        if set(ids) != set(authorization.sample_ids):
            raise PermissionError(
                "Source sample IDs must exactly match capability scope"
            )

        for record in frozen_records:
            authorized = authorization.authorized_record(
                category=category_name,
                image_ref=record["image_ref"],
                usage_role="CALIBRATION",
            )
            expected = {
                "dataset_id": dataset,
                "category": category_name,
                "sample_id": record["sample_id"],
                "role": "CALIBRATION",
                "split": record["governance_split"],
                "label": 0,
                "image_ref": record["image_ref"],
                "image_sha256": record["image_sha256"],
                "mask_ref": None,
                "mask_sha256": None,
            }
            if any(authorized.get(key) != value for key, value in expected.items()):
                raise PermissionError(
                    f"Calibration record {record['sample_id']!r} differs from its capability binding"
                )

        frozen_records = tuple(
            sorted(frozen_records, key=lambda record: record["sample_id"])
        )
        snapshot_payload = {
            "schema": "industrialguard-authorized-calibration-source-v1",
            "dataset_id": dataset,
            "category": category_name,
            "records": [dict(record) for record in frozen_records],
            "archive_fingerprint": archive_digest,
            "inventory_fingerprint": inventory_digest,
            "transform_identity": transform_digest,
            "authorization": {
                "manifest_fingerprint": authorization.manifest_fingerprint,
                "split_fingerprint": authorization.split_fingerprint,
                "policy_fingerprint": authorization.policy_fingerprint,
            },
        }
        snapshot = hashlib.sha256(_canonical_json(snapshot_payload)).hexdigest()
        object.__setattr__(self, "authorization", authorization)
        object.__setattr__(self, "dataset_id", dataset)
        object.__setattr__(self, "category", category_name)
        object.__setattr__(self, "records", frozen_records)
        object.__setattr__(self, "expected_sample_ids", ids)
        object.__setattr__(self, "archive_fingerprint", archive_digest)
        object.__setattr__(self, "inventory_fingerprint", inventory_digest)
        object.__setattr__(self, "transform_identity", transform_digest)
        object.__setattr__(self, "snapshot_sha256", snapshot)

    def record_for(self, sample_id: str) -> Mapping[str, Any]:
        """Return the immutable record bound to ``sample_id``."""
        for record in self.records:
            if record["sample_id"] == sample_id:
                return record
        raise KeyError(sample_id)


def canonical_tensor_fingerprint(tensor: torch.Tensor, *, role: str) -> str:
    """Hash one float32 tensor in canonical C-order, with its semantic role.

    Canonical representation: little-endian IEEE-754 float32, contiguous
    row-major bytes, preceded by canonical JSON containing tensor role, dtype,
    and shape. Device/stride are normalized; values, shape and role are bound.
    This is distinct from source-file SHA-256.
    """
    semantic_role = _require_text(role, "tensor role")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("tensor must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise ValueError("tensor must use float32")
    if tensor.layout != torch.strided or not torch.isfinite(tensor).all().item():
        raise ValueError("tensor must be strided and finite")
    contiguous = tensor.detach().to(device="cpu").contiguous()
    raw = contiguous.numpy().astype("<f4", copy=False).tobytes(order="C")
    header = _canonical_json(
        {
            "role": semantic_role,
            "dtype": "float32-le",
            "order": "C",
            "shape": list(contiguous.shape),
        }
    )
    digest = hashlib.sha256(b"industrialguard-tensor-v1\0")
    digest.update(struct.pack(">Q", len(header)))
    digest.update(header)
    digest.update(struct.pack(">Q", len(raw)))
    digest.update(raw)
    return digest.hexdigest()


def tensor_pair_fingerprint(image: torch.Tensor, mask: torch.Tensor) -> str:
    """Hash image and mask fingerprints with unambiguous length framing."""
    image_hash = canonical_tensor_fingerprint(image, role="image")
    mask_hash = canonical_tensor_fingerprint(mask, role="mask")
    digest = hashlib.sha256(b"industrialguard-tensor-pair-v1\0")
    for value in (image_hash, mask_hash):
        encoded = bytes.fromhex(value)
        digest.update(struct.pack(">Q", len(encoded)))
        digest.update(encoded)
    return digest.hexdigest()


@dataclass(frozen=True, init=False)
class VerifiedCalibrationSample:
    """Immutable metadata and private tensor copies for one authorized sample.

    The object validates claims against its source snapshot. It does not itself
    read files or prove that the producer computed those claims honestly.
    """

    source: AuthorizedCalibrationSource
    sample_id: str
    role: str
    dataset_id: str
    category: str
    archive_ref: str
    inventory_ref: str
    image_ref: str
    image_file_identity: tuple[int, int, int, int]
    image_bytes_sha256: str
    mask_ref: str | None
    mask_file_identity: tuple[int, int, int, int] | None
    mask_bytes_sha256: str | None
    label: int
    transform_identity: str
    image_tensor_fingerprint: str
    mask_tensor_fingerprint: str
    tensor_fingerprint: str
    _image: torch.Tensor = field(repr=False, compare=False)
    _mask: torch.Tensor = field(repr=False, compare=False)

    def __init__(
        self,
        source: AuthorizedCalibrationSource,
        *,
        sample_id: str,
        image_file_identity: tuple[int, int, int, int],
        image_bytes_sha256: str,
        image_tensor: torch.Tensor,
        mask_tensor: torch.Tensor,
        mask_file_identity: tuple[int, int, int, int] | None = None,
        mask_bytes_sha256: str | None = None,
        transform_identity: str | None = None,
        tensor_fingerprint: str | None = None,
    ) -> None:
        if type(source) is not AuthorizedCalibrationSource:
            raise TypeError("source must be an AuthorizedCalibrationSource")
        source.authorization.verify_current()
        sample = _require_text(sample_id, "sample_id")
        row = source.record_for(sample)
        image_identity = _require_file_identity(
            image_file_identity, "image_file_identity"
        )
        image_hash = _require_sha256(image_bytes_sha256, "image_bytes_sha256")
        if (
            image_identity != row["image_file_identity"]
            or image_hash != row["image_sha256"]
        ):
            raise ValueError(
                "Consumed image identity/hash differs from the source snapshot"
            )

        if row["mask_ref"] is None:
            if mask_file_identity is not None or mask_bytes_sha256 is not None:
                raise ValueError(
                    "Sample supplied mask provenance absent from the source"
                )
        else:
            if mask_file_identity is None or mask_bytes_sha256 is None:
                raise ValueError("Bound mask provenance is missing from the sample")
            if (
                _require_file_identity(mask_file_identity, "mask_file_identity")
                != row["mask_file_identity"]
                or _require_sha256(mask_bytes_sha256, "mask_bytes_sha256")
                != row["mask_sha256"]
            ):
                raise ValueError(
                    "Consumed mask identity/hash differs from the source snapshot"
                )

        transform = _require_sha256(
            source.transform_identity
            if transform_identity is None
            else transform_identity,
            "transform_identity",
        )
        if transform != source.transform_identity:
            raise ValueError("Sample transform identity differs from its source")

        image_copy = self._copy_tensor(image_tensor, "image_tensor")
        mask_copy = self._copy_tensor(mask_tensor, "mask_tensor")
        if image_copy.ndim != 3 or image_copy.shape[0] != 3:
            raise ValueError("image_tensor must have shape (3, height, width)")
        if mask_copy.ndim != 3 or mask_copy.shape[0] != 1:
            raise ValueError("mask_tensor must have shape (1, height, width)")
        if image_copy.shape[-2:] != mask_copy.shape[-2:]:
            raise ValueError("Image and mask tensor spatial dimensions must agree")
        if not torch.all((mask_copy == 0) | (mask_copy == 1)).item():
            raise ValueError("mask_tensor must be binary")
        if torch.count_nonzero(mask_copy).item() != 0:
            raise ValueError("Normal CALIBRATION samples require an empty mask tensor")

        actual_tensor_fingerprint = tensor_pair_fingerprint(image_copy, mask_copy)
        if (
            tensor_fingerprint is not None
            and _require_sha256(tensor_fingerprint, "tensor_fingerprint")
            != actual_tensor_fingerprint
        ):
            raise ValueError(
                "Provided tensor fingerprint does not match tensor contents"
            )

        values = {
            "source": source,
            "sample_id": sample,
            "role": "CALIBRATION",
            "dataset_id": source.dataset_id,
            "category": source.category,
            "archive_ref": row["archive_ref"],
            "inventory_ref": row["inventory_ref"],
            "image_ref": row["image_ref"],
            "image_file_identity": image_identity,
            "image_bytes_sha256": image_hash,
            "mask_ref": row["mask_ref"],
            "mask_file_identity": mask_file_identity,
            "mask_bytes_sha256": mask_bytes_sha256,
            "label": 0,
            "transform_identity": transform,
            "image_tensor_fingerprint": canonical_tensor_fingerprint(
                image_copy, role="image"
            ),
            "mask_tensor_fingerprint": canonical_tensor_fingerprint(
                mask_copy, role="mask"
            ),
            "tensor_fingerprint": actual_tensor_fingerprint,
            "_image": image_copy,
            "_mask": mask_copy,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @staticmethod
    def _copy_tensor(value: torch.Tensor, name: str) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.device.type != "cpu" or value.dtype != torch.float32:
            raise ValueError(f"{name} must be CPU float32")
        if value.layout != torch.strided or not torch.isfinite(value).all().item():
            raise ValueError(f"{name} must be strided and finite")
        return value.detach().contiguous().clone()

    @property
    def image_tensor(self) -> torch.Tensor:
        """Return a defensive copy; mutation cannot alter the stored sample."""
        return self._image.clone()

    @property
    def mask_tensor(self) -> torch.Tensor:
        """Return a defensive copy; mutation cannot alter the stored sample."""
        return self._mask.clone()

    def verify_tensor_integrity(self) -> None:
        """Recompute the canonical tensor fingerprint of the stored copies."""
        if (
            canonical_tensor_fingerprint(self._image, role="image")
            != self.image_tensor_fingerprint
            or canonical_tensor_fingerprint(self._mask, role="mask")
            != self.mask_tensor_fingerprint
            or tensor_pair_fingerprint(self._image, self._mask)
            != self.tensor_fingerprint
        ):
            raise ValueError("Stored calibration tensor contents changed")

    def verify_tensors(self, image: torch.Tensor, mask: torch.Tensor) -> None:
        """Verify the exact values the runner is about to consume."""
        if (
            canonical_tensor_fingerprint(image, role="image")
            != self.image_tensor_fingerprint
            or canonical_tensor_fingerprint(mask, role="mask")
            != self.mask_tensor_fingerprint
            or tensor_pair_fingerprint(image, mask) != self.tensor_fingerprint
        ):
            raise ValueError(
                "Consumed calibration tensors differ from the verified sample"
            )
