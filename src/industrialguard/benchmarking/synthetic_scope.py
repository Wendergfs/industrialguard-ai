"""Manifest-bound execution scope for generated synthetic experiments.

This is an engineering guard for the project's synthetic pipeline, not a
security sandbox against arbitrary Python code running in the same process.
It is deliberately separate from dataset governance capabilities.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

_ISSUER = object()
_SPLITS = ("train", "calibration", "test")


def tensor_sha256(value: torch.Tensor) -> str:
    """Hash an exact canonical tensor representation: dtype, shape, and bytes."""
    tensor = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(json.dumps(list(tensor.shape), separators=(",", ":")).encode())
    digest.update(b"\0")
    digest.update(tensor.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


class SyntheticExperimentScope:
    """Exact synthetic sample scope issued from generated pipeline manifests."""

    usage = "synthetic_pipeline"
    is_validated = True

    def __init__(
        self,
        *,
        _issuer: object,
        dataset_id: str,
        source_manifest: Path,
        prepared_manifest: Path,
        source_fingerprint: str,
        records_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    ) -> None:
        if _issuer is not _ISSUER:
            raise TypeError(
                "SyntheticExperimentScope is issued from pipeline manifests"
            )
        self.dataset_id = dataset_id
        self.source_manifest = source_manifest.resolve(strict=True)
        self.prepared_manifest = prepared_manifest.resolve(strict=True)
        self.source_fingerprint = source_fingerprint
        self._source_file_hash = _file_sha256(self.source_manifest)
        self._prepared_file_hash = _file_sha256(self.prepared_manifest)
        prepared: dict[str, tuple[Mapping[str, Any], ...]] = {}
        all_ids: set[str] = set()
        for split in _SPLITS:
            rows = tuple(MappingProxyType(dict(row)) for row in records_by_split[split])
            ids = [str(row.get("sample_id", "")) for row in rows]
            if (
                not rows
                or any(not sample_id for sample_id in ids)
                or len(ids) != len(set(ids))
            ):
                raise ValueError(f"Synthetic {split} scope requires unique sample IDs")
            if all_ids.intersection(ids):
                raise ValueError("Synthetic samples cannot appear in multiple splits")
            all_ids.update(ids)
            if any(row.get("split") != split for row in rows):
                raise ValueError(f"Synthetic {split} scope contains a mismatched role")
            prepared[split] = rows
        self.records_by_split = MappingProxyType(prepared)
        self.records_by_id = MappingProxyType(
            {
                str(row["sample_id"]): row
                for values in prepared.values()
                for row in values
            }
        )

    @classmethod
    def from_manifests(
        cls, source_manifest: str | Path, prepared_manifest: str | Path
    ) -> SyntheticExperimentScope:
        """Issue a scope only for a marked, matching synthetic pipeline dataset."""
        source_path = Path(source_manifest).resolve(strict=True)
        prepared_path = Path(prepared_manifest).resolve(strict=True)
        source = _read_json(source_path)
        prepared = _read_json(prepared_path)
        if (
            source.get("schema_version") != 1
            or source.get("data_designation") != "SYNTHETIC"
            or source.get("generator") != "industrialguard.phase2.synthetic.v1"
            or prepared.get("schema_version") != 1
            or prepared.get("data_designation") != "SYNTHETIC"
        ):
            raise PermissionError(
                "Synthetic pipeline provenance markers are missing or invalid"
            )
        dataset_id = source.get("dataset_id")
        if not isinstance(dataset_id, str) or not dataset_id.startswith("synthetic-"):
            raise PermissionError("Synthetic dataset identity is missing or invalid")
        source_fingerprint = _canonical_hash(source)
        if prepared.get("source_manifest_sha256") != source_fingerprint:
            raise PermissionError(
                "Prepared data do not match the generated source manifest"
            )
        source_rows = source.get("records")
        if not isinstance(source_rows, list):
            raise PermissionError("Synthetic source manifest has no record inventory")
        if source.get("dataset_fingerprint") != _canonical_hash(source_rows):
            raise PermissionError("Synthetic source inventory fingerprint is invalid")
        source_by_id = {str(row.get("sample_id")): row for row in source_rows}
        if len(source_by_id) != len(source_rows) or "None" in source_by_id:
            raise PermissionError("Synthetic source manifest sample IDs must be unique")
        prepared_rows = prepared.get("records")
        if not isinstance(prepared_rows, list) or {
            str(row.get("sample_id")) for row in prepared_rows
        } != set(source_by_id):
            raise PermissionError(
                "Prepared sample membership differs from source manifest"
            )
        if prepared.get("prepared_fingerprint") != _canonical_hash(prepared_rows):
            raise PermissionError("Prepared tensor inventory fingerprint is invalid")
        for row in prepared_rows:
            source_row = source_by_id[str(row["sample_id"])]
            if (
                row.get("split") != source_row.get("split")
                or row.get("label") != source_row.get("label")
                or row.get("source_image_sha256") != source_row.get("image_sha256")
                or row.get("source_mask_sha256") != source_row.get("mask_sha256")
            ):
                raise PermissionError(
                    "Prepared role, label, or source hash differs from source manifest"
                )
        return cls(
            _issuer=_ISSUER,
            dataset_id=dataset_id,
            source_manifest=source_path,
            prepared_manifest=prepared_path,
            source_fingerprint=source_fingerprint,
            records_by_split={
                split: [row for row in prepared_rows if row.get("split") == split]
                for split in _SPLITS
            },
        )

    def verify_current(self) -> None:
        """Reject manifest edits after this scope was issued."""
        if (
            _file_sha256(self.source_manifest) != self._source_file_hash
            or _file_sha256(self.prepared_manifest) != self._prepared_file_hash
        ):
            raise PermissionError(
                "Synthetic pipeline manifest changed after scope issuance"
            )

    def verify_loader(self, loader: Any, *, role: str) -> None:
        """Verify exact in-memory batch membership, labels, and tensor content."""
        split = {"validation": "calibration", "valid": "calibration"}.get(
            role.lower(), role.lower()
        )
        self.verify_current()
        if split not in {"train", "calibration"} or not isinstance(
            loader, (list, tuple)
        ):
            raise PermissionError(
                "Synthetic fitting accepts only train/calibration batch lists"
            )
        expected = {str(row["sample_id"]): row for row in self.records_by_split[split]}
        consumed: list[str] = []
        for batch in loader:
            self._verify_batch(batch, split, collect=consumed)
        if set(consumed) != set(expected) or len(consumed) != len(expected):
            raise PermissionError(
                "Synthetic loader must consume each authorized ID exactly once"
            )

    def verify_batch(self, batch: Mapping[str, Any], *, usage_role: str) -> None:
        """Recheck payload identity immediately before model consumption."""
        self.verify_current()
        self._verify_batch(batch, usage_role.lower())

    def verify_samples(self, samples: Sequence[Any], *, role: str) -> None:
        """Bind benchmark records to exact calibration/test tensor identities."""
        self.verify_current()
        split = {
            "evaluation": "test",
            "test": "test",
            "calibration": "calibration",
        }.get(role.lower(), role.lower())
        expected = {
            str(row["sample_id"]): row for row in self.records_by_split.get(split, ())
        }
        ids: list[str] = []
        for sample in samples:
            sample_id = str(getattr(sample, "sample_id", ""))
            row = expected.get(sample_id)
            image = getattr(sample, "image", None)
            mask = getattr(sample, "mask", None)
            if row is None or not isinstance(image, torch.Tensor):
                raise PermissionError(
                    "Synthetic benchmark sample is outside its authorized role"
                )
            if tensor_sha256(image) != row.get("tensor_sha256"):
                raise PermissionError(
                    "Synthetic benchmark image differs from its prepared manifest"
                )
            if int(getattr(sample, "label", -1)) != int(row["label"]):
                raise PermissionError(
                    "Synthetic benchmark label differs from its prepared manifest"
                )
            expected_mask = row.get("mask_tensor_sha256")
            if expected_mask is None:
                if mask is not None:
                    raise PermissionError(
                        "Synthetic sample has an unauthorized ground-truth mask"
                    )
            elif (
                not isinstance(mask, torch.Tensor)
                or tensor_sha256(mask) != expected_mask
            ):
                raise PermissionError(
                    "Synthetic benchmark mask differs from its prepared manifest"
                )
            ids.append(sample_id)
        expected_ids = set(expected)
        if set(ids) != expected_ids or len(ids) != len(expected_ids):
            raise PermissionError(
                "Synthetic benchmark role must consume every authorized ID once"
            )

    def _verify_batch(
        self, batch: Any, split: str, *, collect: list[str] | None = None
    ) -> None:
        if not isinstance(batch, Mapping):
            raise PermissionError("Synthetic batches must be mappings")
        forbidden = {"path", "image_path", "mask_path", "filepath", "filename"}
        if forbidden.intersection(batch):
            raise PermissionError(
                "Synthetic batches cannot contain external file paths"
            )
        images = batch.get("image")
        labels = batch.get("label")
        ids = batch.get("sample_id")
        hashes = batch.get("tensor_sha256")
        if isinstance(ids, str):
            ids = [ids]
        if isinstance(hashes, str):
            hashes = [hashes]
        if not isinstance(images, torch.Tensor) or images.ndim != 4:
            raise PermissionError("Synthetic batch image must have shape NCHW")
        labels_tensor = (
            torch.as_tensor(labels).reshape(-1) if labels is not None else None
        )
        if (
            not isinstance(ids, (list, tuple))
            or len(ids) != images.shape[0]
            or not isinstance(hashes, (list, tuple))
            or len(hashes) != images.shape[0]
            or labels_tensor is None
            or labels_tensor.numel() != images.shape[0]
            or not torch.isfinite(images).all()
        ):
            raise PermissionError(
                "Synthetic batch identity, labels, or tensor values are invalid"
            )
        if (
            batch.get("dataset") != self.dataset_id
            or batch.get("synthetic") is not True
        ):
            raise PermissionError("Synthetic batch provenance does not match its scope")
        allowed_splits = {"train", "calibration", "test"}
        if split not in allowed_splits:
            raise PermissionError("Unknown synthetic sample role")
        seen: set[str] = set()
        for index, (sample_id_value, digest_value) in enumerate(
            zip(ids, hashes, strict=True)
        ):
            sample_id = str(sample_id_value)
            row = self.records_by_id.get(sample_id)
            if row is None or row.get("split") != split or sample_id in seen:
                raise PermissionError(
                    "Synthetic sample is outside the authorized split"
                )
            seen.add(sample_id)
            label = int(labels_tensor[index])
            if label != int(row["label"]):
                raise PermissionError(
                    "Synthetic sample label differs from its manifest"
                )
            if tensor_sha256(images[index]) != digest_value or digest_value != row.get(
                "tensor_sha256"
            ):
                raise PermissionError(
                    "Synthetic tensor differs from its prepared manifest"
                )
            if split in {"train", "calibration"} and label != 0:
                raise PermissionError(
                    "Synthetic fitting and calibration must be normal-only"
                )
            if collect is not None:
                collect.append(sample_id)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError("Synthetic pipeline manifest must be a JSON object")
    return value


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
