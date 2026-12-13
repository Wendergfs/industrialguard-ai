"""PyTorch dataset returning images, binary masks, labels, and provenance."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from .calibration_contracts import (
    AuthorizedCalibrationSource,
    VerifiedCalibrationSample,
    evaluation_transform_identity,
)
from .discovery import ImageRecord
from .governance_enforcement import ExecutionAuthorization
from .transforms import PairedTransform


class IndustrialAnomalyDataset(Dataset):
    """Map discovered records to normalized image and pixel-mask tensors."""

    def __init__(
        self,
        records: list[ImageRecord],
        cached_paths: Mapping[str, Path],
        transform: PairedTransform,
        *,
        authorization: ExecutionAuthorization | None,
        authorized_records: Mapping[str, Mapping[str, object]] | None = None,
        experimental_scope: object | None = None,
        experimental_role: str | None = None,
        calibration_source: AuthorizedCalibrationSource | None = None,
    ):
        self.records: list[ImageRecord] | tuple[ImageRecord, ...] = list(records)
        self.cached_paths = cached_paths
        self.transform = transform
        if authorization is not None and experimental_scope is not None:
            raise PermissionError(
                "Production authorization and Phase 12 exploratory scope cannot be combined"
            )
        if authorization is not None:
            if (
                not isinstance(authorization, ExecutionAuthorization)
                or not authorization.is_validated
            ):
                raise PermissionError(
                    "IndustrialAnomalyDataset requires validator-issued authorization"
                )
            self.authorization: Any = authorization
            self.experimental_scope = None
            self.experimental_role = None
        else:
            # This separate, explicit adapter is never accepted by IndustrialDataModule
            # or the production training/evaluation CLIs.
            from industrialguard.experiments.phase12_runner import Phase12ScopePermit

            role = str(experimental_role or "").upper()
            if (
                type(experimental_scope) is not Phase12ScopePermit
                or not experimental_scope.is_validated
                or role not in {"TRAIN", "VALIDATION"}
            ):
                raise PermissionError(
                    "File-backed data require validator-issued governance authorization; "
                    "the only experimental exception is the pinned Phase 12 TRAIN/VALIDATION scope"
                )
            self.authorization = experimental_scope
            self.experimental_scope = experimental_scope
            self.experimental_role = role
        self.authorized_records = MappingProxyType(
            {
                key: MappingProxyType(dict(value))
                for key, value in (authorized_records or {}).items()
            }
        )
        self.calibration_source = calibration_source
        if calibration_source is not None:
            if (
                type(calibration_source) is not AuthorizedCalibrationSource
                or self.authorization is not calibration_source.authorization
                or self.experimental_scope is not None
                or evaluation_transform_identity(transform)
                != calibration_source.transform_identity
            ):
                raise PermissionError(
                    "Calibration dataset requires its source capability and exact deterministic transform"
                )
            if len(self.records) != len(calibration_source.expected_sample_ids):
                raise PermissionError("Calibration dataset and source sizes differ")
            record_ids: list[str] = []
            for record in self.records:
                bound = self.authorized_records.get(record.image_path)
                if (
                    bound is None
                    or record.dataset != calibration_source.dataset_id
                    or record.category != calibration_source.category
                    or record.split != "train"
                    or record.image_type != "normal"
                    or record.mask_path not in (None, "")
                    or bound.get("role") != "CALIBRATION"
                    or bound.get("sample_id")
                    not in calibration_source.expected_sample_ids
                    or bound.get("image_ref") != record.image_path
                    or bound.get("mask_ref") is not None
                ):
                    raise PermissionError(
                        "Calibration dataset record differs from its archive/inventory source"
                    )
                sample_id = str(bound["sample_id"])
                source_record = calibration_source.record_for(sample_id)
                image_path = Path(self.cached_paths[record.image_path])
                stat = image_path.stat()
                identity = (
                    int(stat.st_dev),
                    int(stat.st_ino),
                    int(stat.st_size),
                    int(stat.st_mtime_ns),
                )
                if (
                    source_record["sample_id"] != sample_id
                    or source_record["image_ref"] != record.image_path
                    or source_record["image_file_identity"] != identity
                    or source_record["source_split"] != record.split
                    or source_record["label"] != 0
                ):
                    raise PermissionError(
                        "Calibration cached file does not match the bound source snapshot"
                    )
                record_ids.append(sample_id)
            if tuple(record_ids) != calibration_source.expected_sample_ids:
                raise PermissionError(
                    "Calibration dataset order/membership differs from the source snapshot"
                )
            self.records = tuple(self.records)
            self.cached_paths = MappingProxyType(dict(cached_paths))
        self._synthetic_only = (
            authorization is not None and authorization.usage == "synthetic_test"
        )
        if self._synthetic_only:
            temp_root = Path(tempfile.gettempdir()).resolve()
            if any(
                record.dataset != "synthetic"
                or not Path(cached_paths.get(record.image_path, temp_root))
                .resolve()
                .is_relative_to(temp_root)
                for record in self.records
            ):
                raise PermissionError(
                    "Synthetic test capability only permits synthetic records under the temporary directory"
                )
        elif any(
            record.image_path not in self.authorized_records for record in self.records
        ):
            raise PermissionError(
                "Every dataset record must be bound to one authorized manifest row"
            )
        elif self.experimental_scope is not None and any(
            self.authorized_records[record.image_path].get("role")
            != self.experimental_role
            or record.dataset != "mpdd"
            or record.category != "bracket_black"
            or record.image_type != "normal"
            or record.split != (self.experimental_role or "").lower()
            for record in self.records
        ):
            raise PermissionError(
                "Phase 12 dataset records must exactly match their normal TRAIN or VALIDATION scope"
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object] | VerifiedCalibrationSample:
        if self.calibration_source is not None:
            return self._verified_calibration_sample(index)
        record = self.records[index]
        image_path = self.cached_paths[record.image_path]
        image_bytes = image_path.read_bytes()
        if not self._synthetic_only:
            bound = self.authorized_records[record.image_path]
            expected_label = bound.get("label")
            if (
                bound.get("dataset_id") != record.dataset
                or bound.get("category") != record.category
                or bound.get("image_ref") != record.image_path
                or bound.get("mask_ref") != (record.mask_path or None)
                or expected_label != int(record.image_type == "anomalous")
            ):
                raise PermissionError(
                    "Dataset record identity or image/mask pairing changed after authorization"
                )
            self.authorization.verify_payload(bound, image_bytes, kind="image")
        with Image.open(io.BytesIO(image_bytes)) as source:
            image = source.convert("RGB")
        if record.image_type == "anomalous":
            if not record.mask_path:
                raise FileNotFoundError(
                    f"Anomalous image has no discovered mask: {record.image_path}"
                )
            mask_path = self.cached_paths[record.mask_path]
            mask_bytes = mask_path.read_bytes()
            if not self._synthetic_only:
                self.authorization.verify_payload(bound, mask_bytes, kind="mask")
            with Image.open(io.BytesIO(mask_bytes)) as source_mask:
                mask = source_mask.copy()
            if image.size != mask.size:
                raise ValueError(
                    "Image and ground-truth mask source dimensions differ for "
                    f"{record.image_path}: image={image.size}, mask={mask.size}"
                )
        else:
            mask_path = None
            mask = Image.new("L", image.size, color=0)
        image_tensor, mask_tensor = self.transform(image, mask)
        if image_tensor.shape[-2:] != mask_tensor.shape[-2:]:
            raise RuntimeError(
                f"Image/mask dimensions differ for sample {record.image_path}"
            )
        bound_record = self.authorized_records.get(record.image_path)
        sample_id = (
            str(bound_record["sample_id"])
            if bound_record is not None
            and isinstance(bound_record.get("sample_id"), str)
            else f"{record.dataset}:{record.category}:{record.image_path}"
        )
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "label": torch.tensor(
                int(record.image_type == "anomalous"), dtype=torch.long
            ),
            "category": record.category,
            "dataset": record.dataset,
            "sample_id": sample_id,
            "image_path": record.image_path,
            "mask_path": record.mask_path,
        }

    def _verified_calibration_sample(self, index: int) -> VerifiedCalibrationSample:
        source = self.calibration_source
        if source is None:
            raise RuntimeError("Calibration source is unavailable")
        source.authorization.verify_current()
        if evaluation_transform_identity(self.transform) != source.transform_identity:
            raise PermissionError("Calibration transform changed after source binding")
        record = self.records[index]
        image_path = Path(self.cached_paths[record.image_path])
        sample_id = str(self.authorized_records[record.image_path]["sample_id"])
        source_record = source.record_for(sample_id)
        bound = self.authorized_records[record.image_path]

        def read_bound_file(
            path: Path, expected_identity: tuple[int, ...]
        ) -> tuple[bytes, str, tuple[int, int, int, int]]:
            if path.is_symlink():
                raise PermissionError("Calibration cache files cannot be symlinks")
            with path.open("rb") as stream:
                opened = os.fstat(stream.fileno())
                before = (
                    int(opened.st_dev),
                    int(opened.st_ino),
                    int(opened.st_size),
                    int(opened.st_mtime_ns),
                )
                if before != expected_identity:
                    raise PermissionError(
                        "Calibration file identity changed after binding"
                    )
                payload = stream.read()
                after_stat = os.fstat(stream.fileno())
                after = (
                    int(after_stat.st_dev),
                    int(after_stat.st_ino),
                    int(after_stat.st_size),
                    int(after_stat.st_mtime_ns),
                )
                if after != before:
                    raise PermissionError("Calibration file changed while being read")
            return payload, hashlib.sha256(payload).hexdigest(), after

        image_bytes, image_hash, image_identity = read_bound_file(
            image_path, source_record["image_file_identity"]
        )
        self.authorization.verify_payload(bound, image_bytes, kind="image")
        if image_hash != source_record["image_sha256"]:
            raise PermissionError(
                "Calibration image bytes differ from source fingerprint"
            )
        with Image.open(io.BytesIO(image_bytes)) as opened_image:
            opened_image.load()
            image = opened_image.convert("RGB")
        mask = Image.new("L", image.size, color=0)
        image_tensor, mask_tensor = self.transform(image, mask)
        if evaluation_transform_identity(self.transform) != source.transform_identity:
            raise PermissionError(
                "Calibration transform changed during sample preparation"
            )
        sample = VerifiedCalibrationSample(
            source,
            sample_id=sample_id,
            image_file_identity=image_identity,
            image_bytes_sha256=image_hash,
            image_tensor=image_tensor,
            mask_tensor=mask_tensor,
            transform_identity=source.transform_identity,
        )
        sample.verify_tensor_integrity()
        return sample
