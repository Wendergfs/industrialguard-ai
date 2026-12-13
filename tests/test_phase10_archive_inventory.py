from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pytest

from industrialguard.benchmarking.phase10_dataset import inventory_mpdd_archive


def _archive(path: Path, members: dict[str, bytes]) -> Path:
    with ZipFile(path, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return path


def test_archive_inventory_keeps_official_test_separate_and_pairs_mask(
    tmp_path: Path,
) -> None:
    archive = _archive(
        tmp_path / "mpdd.zip",
        {
            "MPDD/bracket_black/train/good/train.png": b"train-image",
            "MPDD/bracket_black/test/good/normal.png": b"normal-test",
            "MPDD/bracket_black/test/scratch/defect.png": b"defect-test",
            "MPDD/bracket_black/ground_truth/scratch/defect_mask.png": b"mask",
        },
    )

    inventory = inventory_mpdd_archive(archive)

    assert inventory["layout"]["official_validation_present"] is False
    assert inventory["layout"]["official_test_present"] is True
    assert inventory["layout"]["test_role"] == "final_evaluation_only"
    assert inventory["counts"]["totals_by_split"] == {
        "train": 1,
        "validation": 0,
        "test": 2,
    }
    test_rows = [row for row in inventory["records"] if row["physical_split"] == "test"]
    assert {row["role"] for row in test_rows} == {"OFFICIAL_TEST_FINAL_ONLY"}
    defect = next(row for row in test_rows if row["label"] == 1)
    assert (
        defect["mask_member"]
        == "MPDD/bracket_black/ground_truth/scratch/defect_mask.png"
    )
    assert inventory["archive"]["pixel_payloads_decoded"] is False
    assert inventory["discovery_policy"]["test_not_aliased_to_validation"] is True


def test_archive_inventory_rejects_missing_anomaly_mask(tmp_path: Path) -> None:
    archive = _archive(
        tmp_path / "missing-mask.zip",
        {"MPDD/bracket_black/test/scratch/defect.png": b"image"},
    )
    with pytest.raises(ValueError, match="Missing mask"):
        inventory_mpdd_archive(archive)


def test_archive_inventory_rejects_path_traversal(tmp_path: Path) -> None:
    archive = _archive(
        tmp_path / "traversal.zip",
        {"MPDD/bracket_black/train/good/../../escape.png": b"image"},
    )
    with pytest.raises(ValueError, match="Unsafe path"):
        inventory_mpdd_archive(archive)


def test_archive_inventory_rejects_train_anomaly(tmp_path: Path) -> None:
    archive = _archive(
        tmp_path / "train-anomaly.zip",
        {"MPDD/bracket_black/train/scratch/defect.png": b"image"},
    )
    with pytest.raises(ValueError, match="TRAIN must contain normal"):
        inventory_mpdd_archive(archive)
