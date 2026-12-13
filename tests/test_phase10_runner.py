from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from industrialguard.benchmarking.phase10_dataset import discover_mpdd
from industrialguard.benchmarking.phase10_runner import (
    _bind_inventory_to_governance,
    _manifest_ids_by_role,
    main,
)


def _image(path: Path, color: tuple[int, int, int] = (20, 40, 60)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color).save(path)


def _valid_tree(root: Path) -> None:
    _image(root / "MPDD/bracket_black/train/good/train-a.png", (10, 20, 30))
    _image(root / "MPDD/bracket_black/validation/good/val-normal.png", (30, 20, 10))
    _image(root / "MPDD/bracket_black/validation/scratch/val-defect.png", (80, 20, 10))
    mask = root / "MPDD/bracket_black/ground_truth/scratch/val-defect_mask.png"
    mask.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (8, 6), 0).save(mask)
    with Image.open(mask) as source:
        source.putpixel((2, 2), 255)
        source.save(mask)


def test_inventory_is_deterministic_and_reads_explicit_train_validation(
    tmp_path: Path,
) -> None:
    _valid_tree(tmp_path)
    # This subtree is intentionally present and must not be traversed.
    (tmp_path / "MPDD/bracket_black/test").mkdir()
    inventory = discover_mpdd(tmp_path, categories=["bracket_black"])
    repeated = discover_mpdd(tmp_path, categories=["bracket_black"])
    assert inventory.fingerprint == repeated.fingerprint
    assert inventory.counts["bracket_black"] == {
        "train_normal": 1,
        "validation_normal": 1,
        "validation_anomalous": 1,
        "validation_masks": 1,
    }
    assert all("/test/" not in sample.image_ref for sample in inventory.samples)


def test_validation_path_cannot_alias_test(tmp_path: Path) -> None:
    _valid_tree(tmp_path)
    with pytest.raises(PermissionError, match="TEST/quarantine-like"):
        discover_mpdd(
            tmp_path,
            categories=["bracket_black"],
            validation_dir_pattern="MPDD/{category}/test",
        )


def test_configured_paths_must_keep_requested_category(tmp_path: Path) -> None:
    _valid_tree(tmp_path)
    with pytest.raises(PermissionError, match="requested category"):
        discover_mpdd(
            tmp_path,
            categories=["bracket_black"],
            train_dir_pattern="MPDD/bracket_brown/train/good",
        )


def test_missing_defect_mask_is_rejected(tmp_path: Path) -> None:
    _valid_tree(tmp_path)
    (tmp_path / "MPDD/bracket_black/ground_truth/scratch/val-defect_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="exact ground-truth mask"):
        discover_mpdd(tmp_path, categories=["bracket_black"])


def test_mismatched_mask_geometry_is_rejected(tmp_path: Path) -> None:
    _valid_tree(tmp_path)
    mask = tmp_path / "MPDD/bracket_black/ground_truth/scratch/val-defect_mask.png"
    Image.new("L", (4, 4), 255).save(mask)
    with pytest.raises(ValueError, match="dimensions differ"):
        discover_mpdd(tmp_path, categories=["bracket_black"])


def test_empty_anomaly_mask_is_rejected(tmp_path: Path) -> None:
    _valid_tree(tmp_path)
    mask = tmp_path / "MPDD/bracket_black/ground_truth/scratch/val-defect_mask.png"
    Image.new("L", (8, 6), 0).save(mask)
    with pytest.raises(ValueError, match="mask is empty"):
        discover_mpdd(tmp_path, categories=["bracket_black"])


def test_duplicate_image_content_across_roles_is_rejected(tmp_path: Path) -> None:
    _valid_tree(tmp_path)
    train = tmp_path / "MPDD/bracket_black/train/good/train-a.png"
    duplicate = tmp_path / "MPDD/bracket_black/validation/good/duplicate.png"
    duplicate.parent.mkdir(parents=True, exist_ok=True)
    duplicate.write_bytes(train.read_bytes())
    with pytest.raises(ValueError, match="Duplicate image content"):
        discover_mpdd(tmp_path, categories=["bracket_black"])


def test_unmatched_mask_is_rejected(tmp_path: Path) -> None:
    _valid_tree(tmp_path)
    mask = tmp_path / "MPDD/bracket_black/ground_truth/scratch/orphan_mask.png"
    Image.new("L", (8, 6), 255).save(mask)
    with pytest.raises(ValueError, match="Unmatched VALIDATION masks"):
        discover_mpdd(tmp_path, categories=["bracket_black"])


def test_governance_binding_requires_exact_hashes_and_role_membership(
    tmp_path: Path,
) -> None:
    _valid_tree(tmp_path)
    inventory = discover_mpdd(tmp_path, categories=["bracket_black"])
    role_map = {"train": "TRAIN", "validation": "DEVELOPMENT_TEST"}
    rows = []
    for sample in inventory.samples:
        role = role_map[sample.source_split]
        rows.append(
            {
                **sample.manifest_row(),
                "dataset_id": "mpdd",
                "role": role,
                "split": "train" if role == "TRAIN" else "development_test",
                "quarantined": False,
                "exposure_status": "UNEXPOSED_VERIFIED",
            }
        )
    manifest = {"dataset_id": "mpdd", "records": rows}
    with pytest.raises(
        PermissionError, match="No authorized records for required role"
    ):
        _bind_inventory_to_governance(inventory, manifest, "bracket_black")
    # A complete role assignment still fails closed on any content hash mismatch.
    rows[0]["role"] = "CALIBRATION"
    rows[0]["split"] = "calibration"
    rows[1]["role"] = "VALIDATION"
    rows[1]["split"] = "validation"
    # The anomalous development row remains explicit and the normal validation
    # record remains disjoint; add a second normal development record.
    normal = next(
        sample
        for sample in inventory.samples
        if sample.label == 0 and sample.source_split == "validation"
    )
    extra = next(row for row in rows if row["image_ref"] == normal.image_ref)
    extra["role"] = "DEVELOPMENT_TEST"
    extra["split"] = "development_test"
    # No TRAIN row remains after this rearrangement, so a malformed hash is
    # rejected before role completeness can be claimed.
    rows[0]["image_sha256"] = "0" * 64
    with pytest.raises(PermissionError, match="differs from the discovered bytes"):
        _bind_inventory_to_governance(inventory, manifest, "bracket_black")


def test_complete_governance_binding_keeps_train_calibration_validation_and_dev_disjoint(
    tmp_path: Path,
) -> None:
    _valid_tree(tmp_path)
    _image(
        tmp_path / "MPDD/bracket_black/train/good/train-calibration.png",
        (11, 21, 31),
    )
    _image(
        tmp_path / "MPDD/bracket_black/validation/good/val-development.png",
        (31, 21, 11),
    )
    inventory = discover_mpdd(tmp_path, categories=["bracket_black"])
    roles = {
        "train-a.png": "TRAIN",
        "train-calibration.png": "CALIBRATION",
        "val-normal.png": "VALIDATION",
        "val-development.png": "DEVELOPMENT_TEST",
        "val-defect.png": "DEVELOPMENT_TEST",
    }
    rows = []
    for sample in inventory.samples:
        role = next(
            role for suffix, role in roles.items() if sample.image_ref.endswith(suffix)
        )
        rows.append(
            {
                **sample.manifest_row(),
                "role": role,
                "split": role.lower(),
                "quarantined": False,
                "exposure_status": "UNEXPOSED_VERIFIED",
            }
        )
    bound, ids = _bind_inventory_to_governance(
        inventory, {"dataset_id": "mpdd", "records": rows}, "bracket_black"
    )
    assert len(bound) == len(inventory.samples)
    assert len(ids["TRAIN"]) == 1
    assert len(ids["CALIBRATION"]) == 1
    assert len(ids["VALIDATION"]) == 1
    assert len(ids["DEVELOPMENT_TEST"]) == 2
    assert len({sample_id for group in ids.values() for sample_id in group}) == len(
        inventory.samples
    )


def test_manifest_ids_are_partitioned_by_explicit_roles() -> None:
    manifest = {
        "records": [
            {"category": "bracket_black", "role": "TRAIN", "sample_id": "train-1"},
            {"category": "bracket_black", "role": "CALIBRATION", "sample_id": "cal-1"},
            {"category": "bracket_brown", "role": "TRAIN", "sample_id": "other"},
        ]
    }
    ids = _manifest_ids_by_role(manifest, "bracket_black")
    assert ids["TRAIN"] == ["train-1"]
    assert ids["CALIBRATION"] == ["cal-1"]


def test_validate_cli_writes_blocked_record_without_dataset(tmp_path: Path) -> None:
    output = tmp_path / "runs"
    exit_code = main(
        [
            "--validate-dataset",
            "--dataset-root",
            str(tmp_path / "missing"),
            "--category",
            "bracket_black",
            "--output-dir",
            str(output),
        ]
    )
    run_dirs = list(output.iterdir())
    assert exit_code == 2
    assert len(run_dirs) == 1
    status = json.loads((run_dirs[0] / "dataset_inventory.json").read_text())
    assert status["status"] == "blocked"
    assert status["test_or_quarantined_data_read"] is False


def test_model_gate_rejects_before_dataset_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import industrialguard.benchmarking.phase10_runner as runner

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_id": "mpdd",
                "records": [
                    {
                        "category": "bracket_black",
                        "role": role,
                        "sample_id": role.lower(),
                    }
                    for role in runner.ROLE_TO_USAGE
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        runner,
        "_authorize_roles",
        lambda **kwargs: (_ for _ in ()).throw(
            PermissionError("synthetic gate rejection")
        ),
    )
    monkeypatch.setattr(
        runner,
        "discover_mpdd",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("dataset discovery must not happen before authorization")
        ),
    )
    output = tmp_path / "runs"
    exit_code = main(
        [
            "--model",
            "padim",
            "--manifest",
            str(manifest),
            "--category",
            "bracket_black",
            "--output-dir",
            str(output),
        ]
    )
    assert exit_code == 2
    run_dir = next(output.iterdir())
    result = json.loads((run_dir / "benchmark_results.json").read_text())
    assert result["designation"].startswith("BLOCKED before image access")
    assert result["results"][0]["error"] == "synthetic gate rejection"


def test_symlink_escape_is_rejected_when_supported(tmp_path: Path) -> None:
    _valid_tree(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    try:
        target = tmp_path / "MPDD/bracket_black/validation/good/escape"
        target.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlink creation is unavailable on this host")
    with pytest.raises((PermissionError, ValueError)):
        discover_mpdd(tmp_path, categories=["bracket_black"])
