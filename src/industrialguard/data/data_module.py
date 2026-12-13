"""Configuration-driven PyTorch datasets and DataLoaders for anomaly data."""

from __future__ import annotations

import csv
import hashlib
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .archive_reader import ArchiveReader
from .cache_manager import CacheManager
from .calibration_contracts import (
    AuthorizedCalibrationSource,
    VerifiedCalibrationSample,
    evaluation_transform_identity,
)
from .dataset_audit import read_config, read_dataset_config
from .discovery import ImageRecord, discover_images
from .governance_enforcement import ExecutionAuthorization
from .torch_dataset import IndustrialAnomalyDataset
from .transforms import evaluation_transform, training_transform


def _seed_worker(worker_id: int) -> None:
    """Seed Python random in each worker from DataLoader's torch seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)


class IndustrialDataModule:
    """Build train-normal, validation-normal, and official-test DataLoaders."""

    def __init__(
        self,
        dataset: str | None = None,
        categories: list[str] | None = None,
        *,
        dataset_config: str | Path = "configs/dataset.yaml",
        experiment_config: str | Path = "configs/experiment.yaml",
        cache_dir: str | Path | None = None,
        image_size: int | None = None,
        batch_size: int | None = None,
        num_workers: int | None = None,
        pin_memory: bool | None = None,
        persistent_workers: bool | None = None,
        seed: int | None = None,
        validation_fraction: float | None = None,
        limit_per_split: int | None = None,
        authorization: ExecutionAuthorization | None = None,
        training_authorization: ExecutionAuthorization | None = None,
        validation_authorization: ExecutionAuthorization | None = None,
        calibration_authorization: ExecutionAuthorization | None = None,
        evaluation_authorization: ExecutionAuthorization | None = None,
    ):
        if (
            not isinstance(authorization, ExecutionAuthorization)
            or not authorization.is_validated
        ):
            raise PermissionError(
                "IndustrialDataModule construction requires validator-issued governance authorization"
            )
        self.dataset_config_path = Path(dataset_config).resolve()
        self.project_root = self.dataset_config_path.parent.parent
        self.experiment = (
            read_config(experiment_config) if Path(experiment_config).is_file() else {}
        )
        self.dataset_name = dataset or self.experiment.get("dataset", "mpdd")
        self.dataset_config = read_dataset_config(
            self.dataset_config_path, self.dataset_name
        )
        if self.dataset_name not in self.dataset_config["datasets"]:
            raise ValueError(f"Unknown dataset {self.dataset_name!r}")
        spec = self.dataset_config["datasets"][self.dataset_name]
        self.categories = list(
            categories
            if categories is not None
            else self.experiment.get("categories", spec["categories"])
        )
        if authorization.usage == "synthetic_test":
            raise PermissionError(
                "Synthetic test authorization cannot authorize an archive-backed DataModule"
            )
        if authorization.dataset_id != self.dataset_name or not set(
            self.categories
        ).issubset(authorization.categories):
            raise PermissionError(
                "Governance authorization does not cover this dataset/category selection"
            )
        self.authorization = authorization
        self.training_authorization = training_authorization
        self.validation_authorization = validation_authorization
        self.calibration_authorization = calibration_authorization
        self.evaluation_authorization = evaluation_authorization
        for capability, expected_usage, capability_name in (
            (training_authorization, "training", "training"),
            (validation_authorization, "validation", "validation"),
            (calibration_authorization, "calibration", "calibration"),
            (evaluation_authorization, None, "evaluation"),
        ):
            if capability is None:
                continue
            if (
                not isinstance(capability, ExecutionAuthorization)
                or not capability.is_validated
                or capability.dataset_id != self.dataset_name
                or not set(self.categories).issubset(capability.categories)
                or (expected_usage is not None and capability.usage != expected_usage)
                or (
                    capability_name == "evaluation"
                    and capability.usage not in {"benchmark", "final_evaluation"}
                )
            ):
                raise PermissionError(
                    f"{capability_name.title()} authorization has incompatible dataset, category, or usage scope"
                )
        unknown = sorted(set(self.categories) - set(spec["categories"]))
        if unknown:
            raise ValueError(f"Unknown {self.dataset_name} categories: {unknown}")
        self.image_size = (
            self.experiment.get("image_size", 256) if image_size is None else image_size
        )
        self.batch_size = (
            self.experiment.get("batch_size", 16) if batch_size is None else batch_size
        )
        self.num_workers = (
            self.experiment.get("num_workers", 0)
            if num_workers is None
            else num_workers
        )
        self.pin_memory = (
            self.experiment.get("pin_memory", False)
            if pin_memory is None
            else pin_memory
        )
        self.persistent_workers = (
            self.experiment.get("persistent_workers", False)
            if persistent_workers is None
            else persistent_workers
        )
        self.seed = self.experiment.get("seed", 42) if seed is None else seed
        self.validation_fraction = (
            self.experiment.get("validation_fraction", 0.1)
            if validation_fraction is None
            else validation_fraction
        )
        self.limit_per_split = limit_per_split
        cache_value = cache_dir or self.experiment.get("cache_dir", ".cache/datasets")
        cache_path = Path(cache_value)
        self.cache_dir = (
            cache_path if cache_path.is_absolute() else self.project_root / cache_path
        )
        if self.batch_size < 1 or self.num_workers < 0:
            raise ValueError("batch_size must be positive and num_workers non-negative")
        if self.limit_per_split is not None and self.limit_per_split < 1:
            raise ValueError("limit_per_split must be positive when provided")
        self._datasets: dict[str, IndustrialAnomalyDataset] = {}
        self.split_records: dict[str, list[ImageRecord]] = {}
        self.inventory_only_records: list[ImageRecord] = []
        self._split_authorizations: dict[str, ExecutionAuthorization] = {}
        self._cached_paths: dict[str, Path] = {}
        self._test_split_cached = False
        self._test_spec: dict | None = None
        self._archive_signature_snapshot: tuple[int, int, int, int, int] | None = None
        self._archive_sha256_snapshot: str | None = None
        self._inventory_sha256_snapshot: str | None = None
        self._inventory_path = (
            self.project_root
            / "reports"
            / "dataset_audit"
            / f"{self.dataset_name}_inventory.csv"
        )
        self._calibration_source: AuthorizedCalibrationSource | None = None
        self._archive_membership_signature: set[
            tuple[str, str, str | None, str, str]
        ] = set()

    def _load_inventory(self) -> list[ImageRecord]:
        inventory = self._inventory_path
        if not inventory.is_file():
            raise FileNotFoundError(
                f"Audit inventory not found: {inventory}. Run the dataset audit first."
            )
        records = []
        with inventory.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["category"] not in self.categories:
                    continue
                records.append(
                    ImageRecord(
                        dataset=row["dataset"],
                        category=row["category"],
                        image_path=row["image_path"],
                        image_type=row["image_type"],
                        split=row["split"],
                        defect_type=row["defect_type"],
                        mask_path=row["mask_path"],
                    )
                )
        if not records:
            raise ValueError(
                f"No inventory samples found for {self.dataset_name}: {self.categories}"
            )
        return records

    def _limit(self, records: list[ImageRecord], split_name: str) -> list[ImageRecord]:
        limit = self.limit_per_split
        if limit is None or len(records) <= limit:
            return records
        if limit < 1:
            raise ValueError("limit_per_split must be positive when provided")
        ordered = sorted(records, key=lambda record: record.image_path)
        rng = random.Random(self.seed + sum(map(ord, split_name)))
        rng.shuffle(ordered)
        if split_name == "test" and limit >= 2:
            anomaly = next(
                (item for item in ordered if item.image_type == "anomalous"), None
            )
            normal = next(
                (item for item in ordered if item.image_type == "normal"), None
            )
            chosen = [item for item in (normal, anomaly) if item is not None]
            chosen_ids = {item.image_path for item in chosen}
            chosen.extend(item for item in ordered if item.image_path not in chosen_ids)
            return chosen[:limit]
        return ordered[:limit]

    def prepare_splits(self) -> dict[str, list[ImageRecord]]:
        """Plan deterministic splits without reading any image payloads."""
        if self.split_records:
            return self.split_records
        spec = self.dataset_config["datasets"][self.dataset_name]
        inventory_hash_before = self._sha256_file(self._inventory_path)
        records = self._load_inventory()
        inventory_hash_after = self._sha256_file(self._inventory_path)
        if inventory_hash_before != inventory_hash_after:
            raise PermissionError("Dataset inventory changed during split validation")
        archive_path = Path(spec["archive"]).resolve()
        archive_stat_before = self._stat_signature(archive_path)
        archive_hash_before = self._sha256_file(archive_path)
        archive_reader = ArchiveReader(archive_path, spec["format"])
        archive_records, archive_warnings = discover_images(
            self.dataset_name,
            archive_reader.names(),
            self.categories,
            spec.get("expected_root"),
        )
        if archive_warnings:
            raise PermissionError(
                "Archive discovery produced warnings; manifest membership cannot be established"
            )
        inventory_signature = {
            (
                row.category,
                row.image_path,
                row.mask_path or None,
                row.image_type,
                row.split,
            )
            for row in records
        }
        archive_signature = {
            (
                row.category,
                row.image_path,
                row.mask_path or None,
                row.image_type,
                row.split,
            )
            for row in archive_records
        }
        if (
            len(inventory_signature) != len(records)
            or len(archive_signature) != len(archive_records)
            or archive_signature != inventory_signature
        ):
            raise PermissionError(
                "Archive records differ from the audit inventory; refusing stale or partial membership"
            )
        archive_stat_after = self._stat_signature(archive_path)
        archive_hash_after = self._sha256_file(archive_path)
        if (
            archive_stat_before != archive_stat_after
            or archive_hash_before != archive_hash_after
        ):
            raise PermissionError(
                "Dataset archive changed during membership validation"
            )
        self._archive_signature_snapshot = archive_stat_after
        self._archive_sha256_snapshot = archive_hash_after
        self._inventory_sha256_snapshot = inventory_hash_after
        self._archive_membership_signature = archive_signature
        missing_masks = [
            record.image_path
            for record in records
            if record.image_type == "anomalous" and not record.mask_path
        ]
        if missing_masks:
            preview = ", ".join(missing_masks[:5])
            raise ValueError(
                f"{len(missing_masks)} anomalous inventory records lack a ground-truth mask: {preview}"
            )
        if self.authorization is None:
            raise PermissionError(
                "Dataset split construction requires governance authorization"
            )
        self.authorization.verify_current()
        manifest_rows = [
            row
            for row in self.authorization._manifest.get("records", [])
            if isinstance(row, Mapping)
            and row.get("dataset_id") == self.dataset_name
            and row.get("category") in self.categories
        ]
        manifest_by_ref: dict[str, Mapping[str, Any]] = {}
        for row in manifest_rows:
            image_ref = row.get("image_ref")
            if not isinstance(image_ref, str) or image_ref in manifest_by_ref:
                raise PermissionError(
                    "Manifest image references must be unique within the selected dataset/categories"
                )
            manifest_by_ref[image_ref] = row
        inventory_refs = {record.image_path for record in records}
        unlisted = inventory_refs - set(manifest_by_ref)
        non_archive_records = set(manifest_by_ref) - inventory_refs
        if unlisted:
            raise PermissionError(
                "Dataset inventory contains samples missing from the authorized manifest"
            )
        if any(
            manifest_by_ref[ref].get("role") != "CALIBRATION"
            or (
                self.calibration_authorization is not None
                and manifest_by_ref[ref].get("sample_id")
                in self.calibration_authorization.sample_ids
            )
            for ref in non_archive_records
        ):
            raise PermissionError(
                "An authorized manifest sample is absent from the configured dataset archive"
            )
        by_ref = {ref: manifest_by_ref[ref] for ref in inventory_refs}
        role_to_split = {
            "TRAIN": "train",
            "VALIDATION": "validation",
            "CALIBRATION": "calibration",
            "DEVELOPMENT_TEST": "test",
            "SEALED_HOLDOUT": "test",
        }
        assigned: dict[str, list[ImageRecord]] = {
            "train": [],
            "validation": [],
            "calibration": [],
            "test": [],
        }
        self._authorized_rows: dict[str, Mapping[str, Any]] = {}
        self.inventory_only_records = []
        for record in records:
            row = by_ref[record.image_path]
            role = row.get("role")
            if role == "QUARANTINED" or row.get("quarantined") is True:
                self.inventory_only_records.append(record)
                continue
            expected_role = role_to_split.get(role) if isinstance(role, str) else None
            if expected_role is None:
                self.inventory_only_records.append(record)
                continue
            capability = self._capability_for_role(str(role))
            if capability is None or row.get("sample_id") not in capability.sample_ids:
                self.inventory_only_records.append(record)
                continue
            capability.authorized_record(
                category=record.category,
                image_ref=record.image_path,
                usage_role=str(role),
            )
            if (
                row.get("category") != record.category
                or row.get("dataset_id") != record.dataset
            ):
                raise PermissionError(
                    "Manifest dataset/category identity differs from the inventory record"
                )
            if expected_role == "train" and (
                record.split != "train" or record.image_type != "normal"
            ):
                raise PermissionError(
                    "TRAIN manifest members must be normal source training images"
                )
            if expected_role in {"validation", "calibration"} and (
                record.split != "train" or record.image_type != "normal"
            ):
                raise PermissionError(
                    f"{role} manifest members must be normal source training images"
                )
            if expected_role == "test" and record.split != "test":
                raise PermissionError(
                    "Test-role manifest member is not in the official test inventory"
                )
            if (record.image_type == "anomalous") != (row.get("label") == 1):
                raise PermissionError(
                    "Manifest label differs from the dataset inventory record"
                )
            if record.image_type == "anomalous" and record.mask_path != row.get(
                "mask_ref"
            ):
                raise PermissionError(
                    "Manifest mask reference does not match the image-mask pairing"
                )
            if record.image_type == "normal" and row.get("mask_ref") is not None:
                raise PermissionError(
                    "Normal records must not be bound to a defect mask"
                )
            assigned[expected_role].append(record)
            self._authorized_rows[record.image_path] = row
            self._split_authorizations.setdefault(expected_role, capability)
            if self._split_authorizations[expected_role] is not capability:
                raise PermissionError(
                    f"{expected_role} records are bound to multiple authorization capabilities"
                )
        self.split_records = {
            name: self._limit(split_records, name)
            for name, split_records in assigned.items()
        }
        self._test_spec = spec
        return self.split_records

    def _capability_for_role(self, role: str) -> ExecutionAuthorization | None:
        """Return only a capability whose operation scope matches the row role."""
        allowed_usages = {
            "TRAIN": {"training"},
            "VALIDATION": {"validation"},
            "CALIBRATION": {"calibration"},
            "DEVELOPMENT_TEST": {"benchmark"},
            "SEALED_HOLDOUT": {"final_evaluation"},
        }.get(role, set())
        candidates = {
            "TRAIN": (self.training_authorization, self.authorization),
            "VALIDATION": (self.validation_authorization, self.authorization),
            "CALIBRATION": (self.calibration_authorization,),
            "DEVELOPMENT_TEST": (self.evaluation_authorization, self.authorization),
            "SEALED_HOLDOUT": (self.evaluation_authorization, self.authorization),
        }.get(role, ())
        for capability in candidates:
            if (
                isinstance(capability, ExecutionAuthorization)
                and capability.is_validated
                and capability.dataset_id == self.dataset_name
                and capability.usage in allowed_usages
                and any(
                    category in capability.categories for category in self.categories
                )
            ):
                return capability
        return None

    @staticmethod
    def _stat_signature(path: Path) -> tuple[int, int, int, int, int]:
        stat = path.stat()
        return (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _verify_archive_snapshot(self) -> None:
        if self._test_spec is None or self._archive_signature_snapshot is None:
            raise PermissionError("Archive membership snapshot is unavailable")
        archive_path = Path(self._test_spec["archive"]).resolve()
        if self._stat_signature(archive_path) != self._archive_signature_snapshot:
            raise PermissionError("Dataset archive changed after membership validation")
        reader = ArchiveReader(archive_path, self._test_spec["format"])
        discovered, warnings = discover_images(
            self.dataset_name,
            reader.names(),
            self.categories,
            self._test_spec.get("expected_root"),
        )
        current = {
            (
                row.category,
                row.image_path,
                row.mask_path or None,
                row.image_type,
                row.split,
            )
            for row in discovered
        }
        if (
            warnings
            or len(current) != len(discovered)
            or current != self._archive_membership_signature
        ):
            raise PermissionError(
                "Dataset archive membership changed after authorization"
            )

    def setup(self) -> None:
        """Prepare train/validation; defer official test materialization."""
        if self._datasets:
            return
        self.prepare_splits()
        self._verify_archive_snapshot()
        spec = self._test_spec
        if spec is None:
            raise RuntimeError(
                "Dataset configuration is unavailable after split planning"
            )
        selected = [
            record
            for split_name, split_records in self.split_records.items()
            if split_name in {"train", "validation", "calibration"}
            for record in split_records
        ]
        member_names = [record.image_path for record in selected]
        member_names.extend(record.mask_path for record in selected if record.mask_path)
        reader = ArchiveReader(spec["archive"], spec["format"])
        self._cached_paths = CacheManager(self.cache_dir).materialize(
            reader,
            self.dataset_name,
            spec["archive"],
            member_names,
            spec.get("expected_root"),
        )
        self._verify_archive_snapshot()
        for record in selected:
            row = self._authorized_rows[record.image_path]
            capability = self._capability_for_role(str(row.get("role")))
            if capability is None:
                raise PermissionError(
                    "Selected record lost its authorization capability"
                )
            capability.verify_file(
                row, self._cached_paths[record.image_path], kind="image"
            )
            if record.mask_path:
                capability.verify_file(
                    row, self._cached_paths[record.mask_path], kind="mask"
                )
        augmentation = self.experiment.get("augmentation", {})
        train_transform = training_transform(
            self.image_size,
            horizontal_flip=bool(augmentation.get("horizontal_flip", False)),
            vertical_flip=bool(augmentation.get("vertical_flip", False)),
        )
        eval_transform = evaluation_transform(self.image_size)
        if self.split_records["calibration"] and len(self.categories) == 1:
            capability = self._split_authorizations["calibration"]
            source_records = []
            for record in self.split_records["calibration"]:
                if record.split != "train" or record.image_type != "normal":
                    raise PermissionError(
                        "Calibration source must contain only normal source-train inventory records"
                    )
                row = self._authorized_rows[record.image_path]
                cached_image = self._cached_paths[record.image_path]
                stat = cached_image.stat()
                source_records.append(
                    {
                        "sample_id": row["sample_id"],
                        "dataset_id": record.dataset,
                        "category": record.category,
                        "role": row["role"],
                        "governance_split": row["split"],
                        "source_split": record.split,
                        "label": int(record.image_type == "anomalous"),
                        "archive_ref": record.image_path,
                        "inventory_ref": record.image_path,
                        "image_ref": record.image_path,
                        "image_sha256": row["image_sha256"],
                        "image_file_identity": (
                            int(stat.st_dev),
                            int(stat.st_ino),
                            int(stat.st_size),
                            int(stat.st_mtime_ns),
                        ),
                        "mask_ref": None,
                        "mask_sha256": None,
                        "mask_file_identity": None,
                    }
                )
            if (
                self._archive_sha256_snapshot is None
                or self._inventory_sha256_snapshot is None
            ):
                raise PermissionError("Archive/inventory fingerprints are unavailable")
            self._calibration_source = AuthorizedCalibrationSource(
                capability,
                dataset_id=self.dataset_name,
                category=self.categories[0],
                records=source_records,
                archive_fingerprint=self._archive_sha256_snapshot,
                inventory_fingerprint=self._inventory_sha256_snapshot,
                transform_identity=evaluation_transform_identity(eval_transform),
            )
        self._datasets = {}
        if self.split_records["train"]:
            self._datasets["train"] = IndustrialAnomalyDataset(
                self.split_records["train"],
                self._cached_paths,
                train_transform,
                authorization=self._split_authorizations["train"],
                authorized_records=self._authorized_rows,
            )
        for split_name in ("validation", "calibration"):
            if self.split_records[split_name]:
                split_records = self.split_records[split_name]
                calibration_source = None
                if split_name == "calibration" and self._calibration_source is not None:
                    split_records = sorted(
                        split_records,
                        key=lambda item: self._authorized_rows[item.image_path][
                            "sample_id"
                        ],
                    )
                    calibration_source = self._calibration_source
                self._datasets[split_name] = IndustrialAnomalyDataset(
                    split_records,
                    self._cached_paths,
                    eval_transform,
                    authorization=self._split_authorizations[split_name],
                    authorized_records=self._authorized_rows,
                    calibration_source=calibration_source,
                )

    def calibration_source(self) -> AuthorizedCalibrationSource:
        """Return the archive/inventory-bound normal calibration source."""
        if not self._datasets:
            self.setup()
        source = self._calibration_source
        if source is None:
            raise PermissionError("No authorized CALIBRATION source is available")
        if len(self.categories) != 1:
            raise PermissionError(
                "Calibration evaluation requires a single-category DataModule"
            )
        spec = self._test_spec
        if spec is None:
            raise PermissionError("Dataset archive configuration is unavailable")
        self._verify_archive_snapshot()
        if (
            self._archive_sha256_snapshot is None
            or self._sha256_file(Path(spec["archive"]).resolve())
            != self._archive_sha256_snapshot
            or self._inventory_sha256_snapshot is None
            or self._sha256_file(self._inventory_path)
            != self._inventory_sha256_snapshot
        ):
            raise PermissionError(
                "Archive or inventory changed after source validation"
            )
        if source.authorization is not self.calibration_authorization:
            raise PermissionError("Calibration capability changed after source binding")
        source.authorization.verify_current()
        return source

    def iter_calibration_samples(self, source: AuthorizedCalibrationSource):
        """Yield only the source's ordered, file-verified calibration samples."""
        if (
            type(source) is not AuthorizedCalibrationSource
            or source is not self._calibration_source
        ):
            raise PermissionError(
                "Calibration source was not issued by this DataModule"
            )
        if not self._datasets:
            self.setup()
        self.calibration_source()
        dataset = self._datasets.get("calibration")
        if (
            dataset is None
            or getattr(dataset, "calibration_source", None) is not source
        ):
            raise PermissionError("Calibration dataset no longer matches its source")
        if len(dataset) != len(source.expected_sample_ids):
            raise PermissionError(
                "Calibration dataset membership changed after binding"
            )
        for index, expected_id in enumerate(source.expected_sample_ids):
            sample = dataset[index]
            if (
                type(sample) is not VerifiedCalibrationSample
                or sample.sample_id != expected_id
            ):
                raise PermissionError(
                    "Calibration dataset yielded an unexpected sample"
                )
            yield sample

    def _cache_test_split(self) -> None:
        """Materialize official test files only when evaluation requests them."""
        if self._test_split_cached:
            return
        spec = self._test_spec
        if spec is None:
            raise RuntimeError("DataModule setup must run before test loading")
        self._verify_archive_snapshot()
        test_records = self.split_records["test"]
        capability = self._split_authorizations.get("test")
        if capability is None:
            raise PermissionError(
                "No explicitly authorized non-quarantined evaluation samples are available"
            )
        for record in test_records:
            row = self._authorized_rows[record.image_path]
            capability.authorized_record(
                category=record.category,
                image_ref=record.image_path,
                usage_role=str(row.get("role")),
            )
        member_names = [record.image_path for record in test_records]
        member_names.extend(
            record.mask_path for record in test_records if record.mask_path
        )
        paths = CacheManager(self.cache_dir).materialize(
            ArchiveReader(spec["archive"], spec["format"]),
            self.dataset_name,
            spec["archive"],
            member_names,
            spec.get("expected_root"),
        )
        self._verify_archive_snapshot()
        self._cached_paths.update(paths)
        for record in test_records:
            row = self._authorized_rows[record.image_path]
            capability.verify_file(row, paths[record.image_path], kind="image")
            if record.mask_path:
                capability.verify_file(row, paths[record.mask_path], kind="mask")
        self._test_split_cached = True
        self._datasets["test"] = IndustrialAnomalyDataset(
            test_records,
            self._cached_paths,
            evaluation_transform(self.image_size),
            authorization=capability,
            authorized_records=self._authorized_rows,
        )

    def _loader(self, split: str, *, shuffle: bool) -> DataLoader:
        capability = self._split_authorizations.get(split) or self.authorization
        if capability is None:
            raise PermissionError(f"No authorization is configured for {split}")
        capability.verify_current()
        if not self._datasets:
            self.setup()
        if split == "test":
            self._cache_test_split()
        if split not in self._datasets:
            raise PermissionError(
                f"No explicitly authorized samples are available for the {split} split"
            )
        dataset = self._datasets[split]
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers and self.num_workers > 0,
            worker_init_fn=_seed_worker,
            generator=generator,
        )
        loader.industrialguard_authorization = capability
        loader.industrialguard_split = split
        return loader

    def train_dataloader(self) -> DataLoader:
        return self._loader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader("validation", shuffle=False)

    def calibration_dataloader(self) -> DataLoader:
        return self._loader("calibration", shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader("test", shuffle=False)
