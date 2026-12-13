"""Explicit, TEST-excluding MPDD TRAIN/VALIDATION directory discovery.

This module never recursively scans a parent directory. It reads only the
configured ``MPDD/<category>/train/good``, ``validation`` and
``ground_truth/<defect>`` directories. Any ambiguous layout is fatal.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

from industrialguard.data.transforms import mask_to_l

MPDD_CATEGORIES = (
    "bracket_black",
    "bracket_brown",
    "bracket_white",
    "connector",
    "metal_plate",
    "tubes",
)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
FORBIDDEN_COMPONENTS = {"test", "testing", "quarantine", "quarantined"}


@dataclass(frozen=True)
class Phase10Sample:
    dataset_id: str
    category: str
    source_split: str
    defect_type: str
    label: int
    image_ref: str
    image_path: Path
    image_sha256: str
    width: int
    height: int
    mask_ref: str | None = None
    mask_path: Path | None = None
    mask_sha256: str | None = None
    mask_width: int | None = None
    mask_height: int | None = None

    @property
    def sample_id(self) -> str:
        path_key = hashlib.sha256(self.image_ref.encode("utf-8")).hexdigest()[:20]
        return f"mpdd-{self.category}-{self.source_split}-{path_key}"

    def manifest_row(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "category": self.category,
            "sample_id": self.sample_id,
            "source_split": self.source_split,
            "defect_type": self.defect_type,
            "label": self.label,
            "image_ref": self.image_ref,
            "image_sha256": self.image_sha256,
            "width": self.width,
            "height": self.height,
            "mask_ref": self.mask_ref,
            "mask_sha256": self.mask_sha256,
            "mask_width": self.mask_width,
            "mask_height": self.mask_height,
        }


@dataclass(frozen=True)
class DatasetInventory:
    root_name: str
    categories: tuple[str, ...]
    samples: tuple[Phase10Sample, ...]
    fingerprint: str
    counts: dict[str, dict[str, int]]

    def rows(self) -> list[dict[str, object]]:
        return [sample.manifest_row() for sample in self.samples]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        after = os.fstat(stream.fileno())

    def identity(st: os.stat_result) -> tuple[int, int, int, int]:
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns

    if identity(before) != identity(after):
        raise ValueError(f"File changed while hashing: {path.name}")
    return digest.hexdigest()


def _relative_reference(root: Path, path: Path) -> str:
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise PermissionError("Dataset member resolves outside the configured root")
    return resolved.relative_to(root).as_posix()


def _assert_safe_path(
    root: Path,
    path: Path,
    *,
    role: str,
    required_components: tuple[str, ...] = (),
) -> Path:
    absolute = path if path.is_absolute() else root / path
    lexical = Path(os.path.abspath(absolute))
    try:
        lexical_parts = lexical.relative_to(root).parts
    except ValueError as exc:
        raise PermissionError(f"Configured {role} path escapes the MPDD root") from exc
    folded_lexical_parts = {part.casefold() for part in lexical_parts}
    if folded_lexical_parts & FORBIDDEN_COMPONENTS:
        raise PermissionError(f"Configured {role} path is TEST/quarantine-like")
    if any(
        component.casefold() not in folded_lexical_parts
        for component in required_components
    ):
        raise PermissionError(
            f"Configured {role} path must contain the requested category and explicit split component"
        )
    try:
        resolved = absolute.resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError(f"Configured {role} directory is unavailable") from exc
    if not resolved.is_relative_to(root):
        raise PermissionError(f"Configured {role} path escapes the MPDD root")
    relative_parts = [part.casefold() for part in resolved.relative_to(root).parts]
    if any(part in FORBIDDEN_COMPONENTS for part in relative_parts):
        raise PermissionError(f"Configured {role} path is TEST/quarantine-like")
    current = root
    for part in resolved.relative_to(root).parts:
        current = current / part
        if current.is_symlink():
            raise PermissionError(f"Symlinks are not allowed in the {role} path")
    if not resolved.is_dir():
        raise NotADirectoryError(f"Configured {role} path is not a directory")
    return resolved


def _direct_image_files(directory: Path, *, role: str) -> list[Path]:
    files: list[Path] = []
    for child in sorted(directory.iterdir(), key=lambda item: item.name.casefold()):
        if child.is_symlink():
            raise PermissionError(f"Symlink found in configured {role} directory")
        if child.is_dir():
            raise ValueError(
                f"Nested directory in {role} is ambiguous; refusing recursive scan"
            )
        if child.suffix.lower() in IMAGE_SUFFIXES:
            files.append(child)
        elif child.name not in {".DS_Store", "Thumbs.db"}:
            raise ValueError(f"Unsupported file in {role} directory: {child.name}")
    return files


def _image_dimensions(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        width, height = image.size
        image.convert("RGB").load()
    if width < 1 or height < 1:
        raise ValueError(f"Invalid image dimensions: {path.name}")
    return width, height


def _mask_dimensions(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        normalized = mask_to_l(image)
        normalized.load()
        width, height = normalized.size
        if normalized.getbbox() is None:
            raise ValueError(f"Anomalous defect mask is empty: {path.name}")
    return width, height


def discover_mpdd(
    dataset_root: str | Path,
    *,
    categories: Iterable[str] | None = None,
    train_dir_pattern: str = "MPDD/{category}/train/good",
    validation_dir_pattern: str = "MPDD/{category}/validation",
    mask_dir_pattern: str = "MPDD/{category}/ground_truth",
) -> DatasetInventory:
    """Inventory only explicit TRAIN and VALIDATION roots; never visit TEST.

    ``dataset_root`` is the extraction parent containing ``MPDD/``. The
    default official-source split is named ``validation``; a ``test`` path is
    never accepted as an alias. Patterns may be overridden, but every resolved
    path remains confined to this root and must retain the role-specific path
    component.
    """
    root = Path(dataset_root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError("MPDD dataset root must be a directory")
    selected = tuple(categories or MPDD_CATEGORIES)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("At least one unique MPDD category is required")
    unknown = set(selected) - set(MPDD_CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown MPDD categories: {sorted(unknown)}")
    dataset_folder = root / "MPDD"
    if not dataset_folder.is_dir() or dataset_folder.is_symlink():
        raise FileNotFoundError("Expected an MPDD/ directory beneath dataset root")

    samples: list[Phase10Sample] = []
    image_hashes: dict[str, tuple[str, str]] = {}
    mask_hashes: dict[str, str] = {}
    canonical_paths: set[str] = set()
    counts: dict[str, dict[str, int]] = {}

    for category in selected:
        _assert_safe_path(
            root,
            dataset_folder / category,
            role="category",
            required_components=(category,),
        )
        train_dir = _assert_safe_path(
            root,
            Path(train_dir_pattern.format(category=category)),
            role="training",
            required_components=(category, "train"),
        )
        validation_dir = _assert_safe_path(
            root,
            Path(validation_dir_pattern.format(category=category)),
            role="validation",
            required_components=(category, "validation"),
        )
        mask_dir = _assert_safe_path(
            root,
            Path(mask_dir_pattern.format(category=category)),
            role="mask",
            required_components=(category, "ground_truth"),
        )
        for directory, required in (
            (train_dir, "train"),
            (validation_dir, "validation"),
            (mask_dir, "ground_truth"),
        ):
            parts = {part.casefold() for part in directory.relative_to(root).parts}
            if required not in parts or category.casefold() not in parts:
                raise PermissionError(
                    f"Configured {required} path does not contain its category and explicit role components"
                )

        train_files = _direct_image_files(train_dir, role="TRAIN")
        if not train_files:
            raise ValueError(f"No normal TRAIN images found for {category}")
        validation_children = sorted(
            validation_dir.iterdir(), key=lambda item: item.name.casefold()
        )
        validation_classes = [path for path in validation_children if path.is_dir()]
        if any(p.is_symlink() for p in validation_classes):
            raise PermissionError("Symlink found in VALIDATION directories")
        if any(
            not child.is_dir() and child.name not in {".DS_Store", "Thumbs.db"}
            for child in validation_children
        ):
            raise ValueError("Unexpected file directly under VALIDATION")
        if not validation_classes or not any(
            p.name.casefold() == "good" for p in validation_classes
        ):
            raise ValueError(
                f"VALIDATION must contain a normal 'good' directory for {category}"
            )

        class_files: dict[str, list[Path]] = {}
        canonical_classes: dict[str, str] = {}
        for defect_dir in validation_classes:
            defect_name = defect_dir.name
            if defect_name.casefold() in FORBIDDEN_COMPONENTS:
                raise PermissionError("TEST/quarantine-like directory under VALIDATION")
            canonical_name = defect_name.casefold()
            if canonical_name in canonical_classes:
                raise ValueError(
                    "Duplicate VALIDATION class names after case normalization"
                )
            canonical_classes[canonical_name] = defect_name
            class_files[defect_name] = _direct_image_files(
                defect_dir,
                role=f"VALIDATION/{defect_name}",
            )
        good_name = canonical_classes.get("good")
        if good_name is None:
            raise ValueError(
                f"VALIDATION must contain a normal 'good' directory for {category}"
            )
        if not class_files[good_name]:
            raise ValueError(f"No normal VALIDATION images found for {category}")
        defect_names = [name for name in class_files if name.casefold() != "good"]

        expected_masks: dict[tuple[str, str], Path] = {}
        for defect in defect_names:
            defect_mask_dir = mask_dir / defect
            if not defect_mask_dir.exists():
                raise FileNotFoundError(
                    f"Missing mask directory for VALIDATION defect class {defect!r}"
                )
            safe_defect_mask_dir = _assert_safe_path(
                root, defect_mask_dir, role="ground-truth mask"
            )
            for mask_path in _direct_image_files(
                safe_defect_mask_dir, role=f"ground_truth/{defect}"
            ):
                key = (defect, mask_path.stem.removesuffix("_mask"))
                if key in expected_masks:
                    raise ValueError(f"Duplicate semantic defect mask key: {key}")
                expected_masks[key] = mask_path

        category_rows: list[Phase10Sample] = []
        all_images = [("train", "good", path) for path in train_files]
        all_images.extend(
            ("validation", name, path)
            for name, files in class_files.items()
            for path in files
        )
        consumed_masks: set[tuple[str, str]] = set()
        for split, defect, image_path in all_images:
            image_ref = _relative_reference(root, image_path)
            canonical = image_ref.casefold()
            if canonical in canonical_paths:
                raise ValueError(f"Duplicate canonical image path: {image_ref}")
            canonical_paths.add(canonical)
            image_hash = _sha256(image_path)
            previous = image_hashes.get(image_hash)
            if previous is not None:
                raise ValueError(
                    f"Duplicate image content across roles/records: {previous[0]} and {image_ref}"
                )
            image_hashes[image_hash] = (image_ref, split)
            width, height = _image_dimensions(image_path)
            label = int(defect.casefold() != "good")
            mask_ref = None
            resolved_mask = None
            mask_hash = None
            mask_width = None
            mask_height = None
            defect_type = "" if label == 0 else defect
            if label:
                key = (defect, image_path.stem)
                resolved_mask = expected_masks.get(key)
                if resolved_mask is None:
                    raise FileNotFoundError(
                        f"No exact ground-truth mask match for {image_ref}"
                    )
                consumed_masks.add(key)
                mask_ref = _relative_reference(root, resolved_mask)
                mask_hash = _sha256(resolved_mask)
                previous_mask = mask_hashes.get(mask_hash)
                if previous_mask is not None:
                    raise ValueError(
                        f"Duplicate mask content: {previous_mask} and {mask_ref}"
                    )
                mask_hashes[mask_hash] = mask_ref
                mask_width, mask_height = _mask_dimensions(resolved_mask)
                if (mask_width, mask_height) != (width, height):
                    raise ValueError(
                        f"Image/mask dimensions differ for {image_ref}: "
                        f"image={(width, height)}, mask={(mask_width, mask_height)}"
                    )
            category_rows.append(
                Phase10Sample(
                    dataset_id="mpdd",
                    category=category,
                    source_split=split,
                    defect_type=defect_type,
                    label=label,
                    image_ref=image_ref,
                    image_path=image_path,
                    image_sha256=image_hash,
                    width=width,
                    height=height,
                    mask_ref=mask_ref,
                    mask_path=resolved_mask,
                    mask_sha256=mask_hash,
                    mask_width=mask_width,
                    mask_height=mask_height,
                )
            )
        unpaired = set(expected_masks) - consumed_masks
        if unpaired:
            raise ValueError(
                f"Unmatched VALIDATION masks for {category}: {sorted(unpaired)[:5]}"
            )
        samples.extend(category_rows)
        counts[category] = {
            "train_normal": len(train_files),
            "validation_normal": len(class_files[good_name]),
            "validation_anomalous": sum(
                len(files)
                for name, files in class_files.items()
                if name.casefold() != "good"
            ),
            "validation_masks": len(consumed_masks),
        }

    rows = [
        sample.manifest_row() for sample in sorted(samples, key=lambda s: s.image_ref)
    ]
    canonical_json = json.dumps(
        {"schema_version": 1, "records": rows},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    fingerprint = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return DatasetInventory(
        root_name="MPDD",
        categories=tuple(selected),
        samples=tuple(sorted(samples, key=lambda s: s.image_ref)),
        fingerprint=fingerprint,
        counts=counts,
    )


def write_dataset_manifest(inventory: DatasetInventory, path: str | Path) -> None:
    """Write a deterministic relative-path CSV without overwriting files."""
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite dataset manifest: {target.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = inventory.rows()
    fields = list(rows[0]) if rows else []
    with target.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def inventory_mpdd_archive(
    archive_path: str | Path, *, verify_crc: bool = True
) -> dict[str, object]:
    """Inventory an MPDD ZIP without decoding image or mask pixels.

    The physical ``train``, ``validation`` and ``test`` directory names are
    preserved. Official TEST is never aliased to validation. ZIP CRC32 values
    are recorded as archive metadata, not represented as cryptographic file
    hashes. The archive SHA-256 and canonical inventory fingerprint are
    separate fields.
    """
    source = Path(archive_path)
    if source.is_symlink():
        raise ValueError("MPDD archive must not be a symlink")
    archive = source.resolve(strict=True)
    if not archive.is_file():
        raise ValueError("MPDD archive must be a regular file")
    archive_sha256 = _sha256(archive)
    try:
        zip_file = zipfile.ZipFile(archive)
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError("MPDD archive is not a readable ZIP file") from exc

    category_names = set(MPDD_CATEGORIES)
    counts: dict[str, dict[str, dict[str, int]]] = {
        category: {split: {} for split in ("train", "validation", "test")}
        for category in MPDD_CATEGORIES
    }
    mask_counts: dict[str, dict[str, int]] = {
        category: {} for category in MPDD_CATEGORIES
    }
    masks: dict[tuple[str, str, str], str] = {}
    images: list[dict[str, object]] = []
    member_names: set[str] = set()

    with zip_file:
        for info in zip_file.infolist():
            name = info.filename
            if "\\" in name:
                raise ValueError("ZIP member paths must use POSIX separators")
            path = PurePosixPath(name)
            parts = path.parts
            if (
                path.is_absolute()
                or not parts
                or any(part in {"", ".", ".."} for part in parts)
                or ":" in parts[0]
            ):
                raise ValueError("Unsafe path in MPDD ZIP member")
            if info.is_dir():
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError("Symlink ZIP members are not allowed")
            if name in member_names:
                raise ValueError("Duplicate MPDD ZIP member path")
            member_names.add(name)
            if len(parts) != 5 or parts[0] != "MPDD" or parts[1] not in category_names:
                raise ValueError(f"Unexpected or ambiguous MPDD member: {name}")
            category = parts[1]
            area, class_name, filename = (
                parts[2].casefold(),
                parts[3].casefold(),
                parts[4],
            )
            if PurePosixPath(filename).suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"Unsupported MPDD archive member: {name}")

            if area == "ground_truth":
                stem = PurePosixPath(filename).stem
                if stem.casefold().endswith("_mask"):
                    stem = stem[:-5]
                key = (category, class_name, stem.casefold())
                if key in masks:
                    raise ValueError("Duplicate semantic MPDD mask key")
                masks[key] = name
                mask_counts[category][class_name] = (
                    mask_counts[category].get(class_name, 0) + 1
                )
                continue
            if area not in {"train", "validation", "test"}:
                raise ValueError(f"Unsupported MPDD split directory: {area}")
            label = int(class_name != "good")
            if area == "train" and label:
                raise ValueError("MPDD TRAIN must contain normal/good samples only")
            stem = PurePosixPath(filename).stem.casefold()
            images.append(
                {
                    "sample_id": hashlib.sha256(name.encode("utf-8")).hexdigest()[:24],
                    "category": category,
                    "physical_split": area,
                    "role": "TRAIN"
                    if area == "train"
                    else (
                        "OFFICIAL_TEST_FINAL_ONLY" if area == "test" else "VALIDATION"
                    ),
                    "defect_class": class_name,
                    "label": label,
                    "archive_member": name,
                    "size_bytes": info.file_size,
                    "zip_crc32": f"{info.CRC:08x}",
                    "_mask_key": (category, class_name, stem),
                }
            )
            category_counts = counts[category][area]
            category_counts[class_name] = category_counts.get(class_name, 0) + 1

        used_masks: set[str] = set()
        records: list[dict[str, object]] = []
        for image in images:
            mask_key = image.pop("_mask_key")
            assert isinstance(mask_key, tuple)
            mask_name = masks.get(mask_key) if image["label"] == 1 else None
            if (
                image["label"] == 1
                and image["physical_split"] != "train"
                and not mask_name
            ):
                raise ValueError(
                    f"Missing mask for MPDD archive member {image['archive_member']}"
                )
            if mask_name:
                used_masks.add(mask_name)
            image["mask_member"] = mask_name
            records.append(image)
        if set(masks.values()) != used_masks:
            raise ValueError("MPDD archive contains unmatched ground-truth masks")

        crc_failure = zip_file.testzip() if verify_crc else None
        if crc_failure is not None:
            raise ValueError(f"ZIP CRC validation failed for {crc_failure}")

    totals = {
        split: sum(
            sum(counts[category][split].values()) for category in MPDD_CATEGORIES
        )
        for split in ("train", "validation", "test")
    }
    canonical_records = [
        {
            "archive_member": row["archive_member"],
            "size_bytes": row["size_bytes"],
            "zip_crc32": row["zip_crc32"],
            "mask_member": row["mask_member"],
        }
        for row in sorted(records, key=lambda row: str(row["archive_member"]))
    ]
    fingerprint = hashlib.sha256(
        json.dumps(
            canonical_records,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": 1,
        "dataset": "mpdd",
        "archive": {
            "name": archive.name,
            "size_bytes": archive.stat().st_size,
            "sha256": archive_sha256,
            "zip_crc_validated": verify_crc,
            "pixel_payloads_decoded": False,
        },
        "layout": {
            "categories_present": [
                category
                for category in MPDD_CATEGORIES
                if any(counts[category].values())
            ],
            "official_validation_present": totals["validation"] > 0,
            "official_test_present": totals["test"] > 0,
            "test_role": "final_evaluation_only",
        },
        "counts": {
            "images_by_category_split_class": counts,
            "ground_truth_masks_by_category_class": mask_counts,
            "totals_by_split": totals,
            "image_count": len(records),
            "mask_count": len(masks),
        },
        "records": records,
        "inventory_fingerprint": fingerprint,
        "fingerprint_basis": (
            "canonical archive member, uncompressed size, ZIP CRC32 and mask member; "
            "CRC32 is not a cryptographic file digest"
        ),
        "discovery_policy": {
            "test_pixels_decoded": False,
            "test_payloads_read_for_crc_validation": verify_crc,
            "test_member_labels_used_for_model_selection": False,
            "test_not_aliased_to_validation": True,
        },
    }
