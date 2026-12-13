"""Synthetic unit tests for the isolated calibration data contracts."""

import hashlib

import pytest
import torch

from industrialguard.data.calibration_contracts import (
    AuthorizedCalibrationSource,
    VerifiedCalibrationSample,
    tensor_pair_fingerprint,
)
from tests.test_evaluation_calibration import authorized_calibration_loader

ARCHIVE_SHA = "a" * 64
INVENTORY_SHA = "b" * 64
TRANSFORM_SHA = "c" * 64


def make_source(tmp_path, *, row_changes=None):
    _, authorization, _, _ = authorized_calibration_loader(tmp_path)
    manifest_rows = authorization._manifest["records"]
    authorized = next(row for row in manifest_rows if row["role"] == "CALIBRATION")
    image_path = tmp_path / "validation-root" / authorized["image_ref"]
    stat = image_path.stat()
    record = {
        "sample_id": authorized["sample_id"],
        "dataset_id": authorized["dataset_id"],
        "category": authorized["category"],
        "role": authorized["role"],
        "governance_split": authorized["split"],
        "source_split": "train",
        "label": authorized["label"],
        "archive_ref": authorized["image_ref"],
        "inventory_ref": authorized["image_ref"],
        "image_ref": authorized["image_ref"],
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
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
    if row_changes:
        record.update(row_changes)
    source = AuthorizedCalibrationSource(
        authorization,
        dataset_id=authorization.dataset_id,
        category=authorized["category"],
        records=[record],
        archive_fingerprint=ARCHIVE_SHA,
        inventory_fingerprint=INVENTORY_SHA,
        transform_identity=TRANSFORM_SHA,
    )
    return source, image_path, record


def make_sample(source, image_path, record, **changes):
    stat = image_path.stat()
    values = {
        "source": source,
        "sample_id": record["sample_id"],
        "image_file_identity": (
            int(stat.st_dev),
            int(stat.st_ino),
            int(stat.st_size),
            int(stat.st_mtime_ns),
        ),
        "image_bytes_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "image_tensor": torch.ones(3, 8, 8, dtype=torch.float32),
        "mask_tensor": torch.zeros(1, 8, 8, dtype=torch.float32),
    }
    values.update(changes)
    return VerifiedCalibrationSample(**values)


def test_valid_source_and_verified_sample(tmp_path):
    source, image_path, record = make_source(tmp_path)
    sample = make_sample(source, image_path, record)
    assert source.expected_sample_ids == (record["sample_id"],)
    assert sample.role == "CALIBRATION"
    assert sample.label == 0
    assert sample.image_bytes_sha256 == record["image_sha256"]
    assert sample.mask_bytes_sha256 is None
    assert sample.tensor_fingerprint == tensor_pair_fingerprint(
        sample.image_tensor, sample.mask_tensor
    )
    sample.verify_tensor_integrity()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"role": "TEST"}, "role CALIBRATION"),
        ({"source_split": "test"}, "source split train"),
        ({"label": 1}, "integer label 0"),
        ({"image_sha256": "not-a-hash"}, "lowercase SHA-256"),
        ({"archive_ref": "../outside.png"}, "relative POSIX reference"),
        ({"inventory_ref": "C:/private/image.png"}, "relative POSIX reference"),
        ({"image_file_identity": (1, 2, -1, 4)}, "file identity tuple"),
        ({"unrecognized": "field"}, "exactly the contract fields"),
    ],
)
def test_invalid_source_record_is_rejected(tmp_path, changes, message):
    _, authorization, _, _ = authorized_calibration_loader(tmp_path)
    base = authorization._manifest["records"]
    authorized = next(row for row in base if row["role"] == "CALIBRATION")
    record = {
        "sample_id": authorized["sample_id"],
        "dataset_id": authorized["dataset_id"],
        "category": authorized["category"],
        "role": authorized["role"],
        "governance_split": authorized["split"],
        "source_split": "train",
        "label": authorized["label"],
        "archive_ref": authorized["image_ref"],
        "inventory_ref": authorized["image_ref"],
        "image_ref": authorized["image_ref"],
        "image_sha256": authorized["image_sha256"],
        "image_file_identity": (1, 2, 3, 4),
        "mask_ref": None,
        "mask_sha256": None,
        "mask_file_identity": None,
    }
    record.update(changes)
    with pytest.raises((ValueError, PermissionError), match=message):
        AuthorizedCalibrationSource(
            authorization,
            dataset_id=authorization.dataset_id,
            category=authorized["category"],
            records=[record],
            archive_fingerprint=ARCHIVE_SHA,
            inventory_fingerprint=INVENTORY_SHA,
            transform_identity=TRANSFORM_SHA,
        )


def test_source_requires_existing_calibration_capability(tmp_path):
    with pytest.raises(PermissionError, match="existing validated CALIBRATION"):
        AuthorizedCalibrationSource(
            object(),
            dataset_id="mpdd",
            category="bracket_black",
            records=[],
            archive_fingerprint=ARCHIVE_SHA,
            inventory_fingerprint=INVENTORY_SHA,
            transform_identity=TRANSFORM_SHA,
        )


def test_source_records_and_tensor_properties_are_defensive(tmp_path):
    source, image_path, record = make_source(tmp_path)
    with pytest.raises(TypeError):
        source.records[0]["label"] = 1
    with pytest.raises(AttributeError):
        source.records.append(record)

    original = torch.ones(3, 8, 8, dtype=torch.float32)
    sample = make_sample(source, image_path, record, image_tensor=original)
    original.zero_()
    exposed = sample.image_tensor
    exposed.zero_()
    assert torch.all(sample.image_tensor == 1)
    sample.verify_tensor_integrity()


def test_verified_sample_rejects_wrong_hash_or_file_identity(tmp_path):
    source, image_path, record = make_source(tmp_path)
    with pytest.raises(ValueError, match="identity/hash differs"):
        make_sample(source, image_path, record, image_bytes_sha256="d" * 64)
    with pytest.raises(ValueError, match="identity/hash differs"):
        make_sample(source, image_path, record, image_file_identity=(9, 8, 7, 6))
    with pytest.raises(ValueError, match="lowercase SHA-256"):
        make_sample(source, image_path, record, image_bytes_sha256="bad")


@pytest.mark.parametrize(
    "bad_tensor",
    [
        torch.full((3, 8, 8), float("nan")),
        torch.full((3, 8, 8), float("inf")),
        torch.full((3, 8, 8), float("-inf")),
    ],
)
def test_non_finite_tensors_are_rejected(tmp_path, bad_tensor):
    source, image_path, record = make_source(tmp_path)
    with pytest.raises(ValueError, match="finite"):
        make_sample(source, image_path, record, image_tensor=bad_tensor)


def test_mask_geometry_and_normal_mask_semantics_are_enforced(tmp_path):
    source, image_path, record = make_source(tmp_path)
    with pytest.raises(ValueError, match="spatial dimensions"):
        make_sample(
            source,
            image_path,
            record,
            mask_tensor=torch.zeros(1, 7, 8, dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="empty mask"):
        make_sample(
            source,
            image_path,
            record,
            mask_tensor=torch.ones(1, 8, 8, dtype=torch.float32),
        )


def test_source_and_tensor_fingerprints_are_deterministic(tmp_path):
    source_a, image_path, record = make_source(tmp_path)
    source_b = AuthorizedCalibrationSource(
        source_a.authorization,
        dataset_id=source_a.dataset_id,
        category=source_a.category,
        records=list(source_a.records),
        archive_fingerprint=source_a.archive_fingerprint,
        inventory_fingerprint=source_a.inventory_fingerprint,
        transform_identity=source_a.transform_identity,
    )
    assert source_a.snapshot_sha256 == source_b.snapshot_sha256
    sample_a = make_sample(source_a, image_path, record)
    sample_b = make_sample(source_b, image_path, record)
    assert sample_a.tensor_fingerprint == sample_b.tensor_fingerprint
    assert sample_a.image_bytes_sha256 == sample_b.image_bytes_sha256


def test_wrong_claimed_tensor_fingerprint_is_rejected(tmp_path):
    source, image_path, record = make_source(tmp_path)
    with pytest.raises(ValueError, match="does not match tensor contents"):
        make_sample(source, image_path, record, tensor_fingerprint="d" * 64)
