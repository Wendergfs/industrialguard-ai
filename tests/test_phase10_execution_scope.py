from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from PIL import Image
from torch.utils.data import DataLoader

from industrialguard.benchmarking.phase10_execution import _make_split_manifest
from industrialguard.benchmarking.phase10_scope import (
    Phase10ArchiveDataset,
    bind_phase10_loader,
    issue_phase10_scope,
)
from industrialguard.data.transforms import evaluation_transform
from industrialguard.models.base import BaseAnomalyModel


def _png(color: tuple[int, int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _mask() -> bytes:
    buffer = BytesIO()
    image = Image.new("L", (8, 8), 0)
    image.putpixel((3, 3), 255)
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _grayscale_mask() -> bytes:
    """MPDD masks may use antialiased grayscale foreground values."""
    buffer = BytesIO()
    image = Image.new("L", (8, 8), 0)
    image.putpixel((3, 3), 37)
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _fixture(tmp_path: Path):
    train_bytes, cal_bytes, test_bytes, mask_bytes = (
        _png((10, 20, 30)),
        _png((20, 30, 40)),
        _png((30, 40, 50)),
        _mask(),
    )
    archive = tmp_path / "synthetic-mpdd.zip"
    members = {
        "MPDD/bracket_black/train/good/a.png": train_bytes,
        "MPDD/bracket_black/train/good/b.png": cal_bytes,
        "MPDD/bracket_black/test/scratch/c.png": test_bytes,
        "MPDD/bracket_black/ground_truth/scratch/c_mask.png": mask_bytes,
    }
    with ZipFile(archive, "w") as stream:
        for name, payload in members.items():
            stream.writestr(name, payload)
    rows = [
        {
            "sample_id": "train-a",
            "category": "bracket_black",
            "label": 0,
            "role": "TRAIN",
            "physical_split": "train",
            "archive_member": "MPDD/bracket_black/train/good/a.png",
            "image_sha256": hashlib.sha256(train_bytes).hexdigest(),
            "image_size": [8, 8],
            "mask_member": None,
            "mask_sha256": None,
        },
        {
            "sample_id": "cal-b",
            "category": "bracket_black",
            "label": 0,
            "role": "CALIBRATION",
            "physical_split": "train",
            "archive_member": "MPDD/bracket_black/train/good/b.png",
            "image_sha256": hashlib.sha256(cal_bytes).hexdigest(),
            "image_size": [8, 8],
            "mask_member": None,
            "mask_sha256": None,
        },
        {
            "sample_id": "test-c",
            "category": "bracket_black",
            "label": 1,
            "role": "TEST",
            "physical_split": "test",
            "archive_member": "MPDD/bracket_black/test/scratch/c.png",
            "image_sha256": hashlib.sha256(test_bytes).hexdigest(),
            "image_size": [8, 8],
            "mask_member": "MPDD/bracket_black/ground_truth/scratch/c_mask.png",
            "mask_sha256": hashlib.sha256(mask_bytes).hexdigest(),
        },
    ]
    roles = {
        role: [row]
        for role, row in zip(("TRAIN", "CALIBRATION", "TEST"), rows, strict=True)
    }
    scope = issue_phase10_scope(archive_sha256="a" * 64, records_by_role=roles)
    return archive, roles, scope


def _loader(archive, rows, role, scope):
    dataset = Phase10ArchiveDataset(
        archive,
        rows,
        role=role,
        transform=evaluation_transform(8),
        scope=scope,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=role == "TRAIN", num_workers=0)
    bind_phase10_loader(loader, scope, role)
    return loader


def test_phase10_scope_binds_exact_archive_payload_and_role(tmp_path: Path) -> None:
    archive, roles, scope = _fixture(tmp_path)
    for role in ("TRAIN", "CALIBRATION", "TEST"):
        loader = _loader(archive, roles[role], role, scope)
        batch = next(iter(loader))
        scope.verify_batch(batch, usage_role=role)
    BaseAnomalyModel._require_training_authorization(
        _loader(archive, roles["TRAIN"], "TRAIN", scope),
        _loader(archive, roles["CALIBRATION"], "CALIBRATION", scope),
        scope,
        scope,
    )


def test_phase10_scope_rejects_role_substitution_and_payload_hash_mismatch(
    tmp_path: Path,
) -> None:
    archive, roles, scope = _fixture(tmp_path)
    test_loader = _loader(archive, roles["TEST"], "TEST", scope)
    batch = next(iter(test_loader))
    with pytest.raises(PermissionError, match="outside the current Phase 10 role"):
        scope.verify_batch(batch, usage_role="CALIBRATION")
    batch["image_sha256"] = ["0" * 64]
    with pytest.raises(PermissionError, match="payload identity"):
        scope.verify_batch(batch, usage_role="TEST")


def test_phase10_scope_rejects_repeated_or_swapped_loader(tmp_path: Path) -> None:
    archive, roles, scope = _fixture(tmp_path)
    loader = _loader(archive, roles["TRAIN"], "TRAIN", scope)
    with pytest.raises(PermissionError, match="exact Phase 10 scope"):
        scope.verify_loader(loader, role="CALIBRATION")
    # TEST can't be relabeled CALIBRATION even when it reuses the allowed dataset.
    test_loader = _loader(archive, roles["TEST"], "TEST", scope)
    test_loader.industrialguard_phase10_role = "CALIBRATION"
    with pytest.raises(PermissionError):
        scope.verify_loader(test_loader, role="CALIBRATION")


def test_phase10_dataset_uses_existing_nonzero_mask_semantics(tmp_path: Path) -> None:
    image_bytes, mask_bytes = _png((40, 50, 60)), _grayscale_mask()
    archive = tmp_path / "grayscale-mask.zip"
    image_member = "MPDD/bracket_black/test/scratch/a.png"
    mask_member = "MPDD/bracket_black/ground_truth/scratch/a_mask.png"
    normal_bytes = _png((10, 20, 30))
    normal_member = "MPDD/bracket_black/train/good/normal.png"
    with ZipFile(archive, "w") as stream:
        stream.writestr(image_member, image_bytes)
        stream.writestr(mask_member, mask_bytes)
        stream.writestr(normal_member, normal_bytes)
    row = {
        "sample_id": "test-a",
        "category": "bracket_black",
        "label": 1,
        "role": "TEST",
        "physical_split": "test",
        "archive_member": image_member,
        "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
        "image_size": [8, 8],
        "mask_member": mask_member,
        "mask_sha256": hashlib.sha256(mask_bytes).hexdigest(),
    }
    normal_row_base = {
        "category": "bracket_black",
        "label": 0,
        "physical_split": "train",
        "archive_member": normal_member,
        "image_sha256": hashlib.sha256(normal_bytes).hexdigest(),
        "image_size": [8, 8],
        "mask_member": None,
        "mask_sha256": None,
    }
    scope = issue_phase10_scope(
        archive_sha256="b" * 64,
        records_by_role={
            "TRAIN": [{**normal_row_base, "sample_id": "train-a", "role": "TRAIN"}],
            "CALIBRATION": [
                {**normal_row_base, "sample_id": "cal-a", "role": "CALIBRATION"}
            ],
            "TEST": [row],
        },
    )
    dataset = Phase10ArchiveDataset(
        archive,
        [row],
        role="TEST",
        transform=evaluation_transform(8),
        scope=scope,
    )
    sample = dataset[0]
    assert sample["mask"].sum().item() == 1


def test_phase10_scope_rejects_test_content_labeled_as_calibration(
    tmp_path: Path,
) -> None:
    _, roles, _ = _fixture(tmp_path)
    rows = {key: list(value) for key, value in roles.items()}
    rows["CALIBRATION"] = [
        {
            **roles["TEST"][0],
            "sample_id": "misassigned-test",
            "role": "CALIBRATION",
            "physical_split": "test",
            "label": 0,
        }
    ]
    with pytest.raises(PermissionError, match="physical split"):
        issue_phase10_scope(archive_sha256="c" * 64, records_by_role=rows)


def test_phase10_split_manifest_is_deterministic_and_disjoint() -> None:
    rows = [
        {
            "sample_id": f"train-{index}",
            "archive_member": f"MPDD/bracket_black/train/good/{index}.png",
            "physical_split": "train",
            "label": 0,
            "image_sha256": f"{index:064x}",
            "mask_member": None,
            "mask_sha256": None,
        }
        for index in range(10)
    ]
    rows.extend(
        [
            {
                "sample_id": "test-normal",
                "archive_member": "MPDD/bracket_black/test/good/normal.png",
                "physical_split": "test",
                "label": 0,
                "image_sha256": "a" * 64,
                "mask_member": None,
                "mask_sha256": None,
            },
            {
                "sample_id": "test-anomaly",
                "archive_member": "MPDD/bracket_black/test/scratch/anomaly.png",
                "physical_split": "test",
                "label": 1,
                "image_sha256": "b" * 64,
                "mask_member": "MPDD/bracket_black/ground_truth/scratch/anomaly_mask.png",
                "mask_sha256": "c" * 64,
            },
        ]
    )
    args = SimpleNamespace(
        categories=["bracket_black"], seed=42, calibration_fraction=0.1
    )
    first = _make_split_manifest({"bracket_black": rows}, args)
    second = _make_split_manifest({"bracket_black": rows}, args)
    assert first == second
    roles = first["categories"]["bracket_black"]
    train_ids = {row["sample_id"] for row in roles["TRAIN"]}
    calibration_ids = {row["sample_id"] for row in roles["CALIBRATION"]}
    test_ids = {row["sample_id"] for row in roles["TEST"]}
    assert len(calibration_ids) == 1
    assert not train_ids & calibration_ids
    assert not train_ids & test_ids
    assert not calibration_ids & test_ids
    assert test_ids == {"test-normal", "test-anomaly"}
