import csv
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch
from PIL import Image

import industrialguard.data.validation_manifest as validation_manifest_module
from industrialguard.data.transforms import MaskTransform
from industrialguard.data.validation_manifest import (
    ValidationManifestDataset,
    ValidationManifestError,
    create_validated_calibration_input,
    validate_validation_manifest,
)
from tests.governance_fixtures import issue_synthetic_test_authorization

BASE_FIELDS = (
    "sample_id",
    "dataset",
    "category",
    "label",
    "image_path",
    "mask_path",
)


def write_manifest(root, rows, fieldnames=BASE_FIELDS):
    path = root / "validation_manifest.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_rgb(path, color=(20, 30, 40)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 8), color).save(path)


def write_mask(path, *, positive=False, color=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = Image.new("L", (12, 8), color)
    if positive:
        mask.putpixel((3, 4), 255)
    mask.save(path)


def valid_rows(root):
    write_rgb(root / "images/normal.png")
    write_rgb(root / "images/defect.png", (50, 60, 70))
    write_mask(root / "masks/normal.png")
    write_mask(root / "masks/defect.png", positive=True)
    return [
        {
            "sample_id": "normal-001",
            "dataset": "mpdd-validation",
            "category": "bracket_black",
            "label": 0,
            "image_path": "images/normal.png",
            "mask_path": "masks/normal.png",
        },
        {
            "sample_id": "defect-001",
            "dataset": "mpdd-validation",
            "category": "bracket_black",
            "label": 1,
            "image_path": "images/defect.png",
            "mask_path": "masks/defect.png",
        },
    ]


def error_codes(report):
    return {item["code"] for item in report.errors}


def write_official_fixture(root):
    archive = root / "official.zip"
    members = {
        "MPDD/bracket_black/train/good/train.png": (90, 10, 10),
        "MPDD/bracket_black/test/good/official.png": (80, 90, 100),
        "MPDD/bracket_black/test/crack/defect.png": (10, 90, 10),
    }
    sources = root / "official-members"
    for index, (name, color) in enumerate(members.items()):
        path = sources / f"image-{index}.png"
        write_rgb(path, color)
        members[name] = path
    mask_path = sources / "defect-mask.png"
    write_mask(mask_path, positive=True)
    with zipfile.ZipFile(archive, "w") as output:
        for name, path in members.items():
            output.write(path, name)
        output.write(
            mask_path,
            "MPDD/bracket_black/ground_truth/crack/defect_mask.png",
        )
    config = root / "configs/dataset.json"
    config.parent.mkdir(exist_ok=True)
    config.write_text(
        json.dumps(
            {
                "datasets": {
                    "mpdd": {
                        "archive": str(archive),
                        "format": "zip",
                        "expected_root": "MPDD",
                        "categories": ["bracket_black"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    inventory = root / "reports/dataset_audit/mpdd_inventory.csv"
    inventory.parent.mkdir(parents=True, exist_ok=True)
    with inventory.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("dataset", "category", "image_path", "image_type", "split"),
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "dataset": "mpdd",
                    "category": "bracket_black",
                    "image_path": "MPDD/bracket_black/train/good/train.png",
                    "image_type": "normal",
                    "split": "train",
                },
                {
                    "dataset": "mpdd",
                    "category": "bracket_black",
                    "image_path": "MPDD/bracket_black/test/good/official.png",
                    "image_type": "normal",
                    "split": "test",
                },
                {
                    "dataset": "mpdd",
                    "category": "bracket_black",
                    "image_path": "MPDD/bracket_black/test/crack/defect.png",
                    "image_type": "anomalous",
                    "split": "test",
                },
            ]
        )
    return config, (sources / "image-1.png").read_bytes()


def write_provenance(root, records):
    fields = (
        "sample_id",
        "dataset",
        "category",
        "label",
        "image_path",
        "mask_path",
        "collection_source",
        "collection_evidence",
        "evidence_review_status",
        "evidence_reviewed_by",
        "evidence_reviewed_at",
        "collection_date",
        "original_filename",
        "original_path",
        "original_sha256",
        "transformation_history",
        "annotation_status",
    )
    path = root / "provenance.csv"
    rows = []
    for record in records:
        original_path = root / "originals" / f"{record['sample_id']}.png"
        original_path.parent.mkdir(parents=True, exist_ok=True)
        image_path = root / record["image_path"]
        original_path.write_bytes(image_path.read_bytes())
        evidence_path = root / "evidence" / f"{record['sample_id']}.txt"
        evidence_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path.write_text("synthetic fixture evidence", encoding="utf-8")
        rows.append(
            {
                **{field: record[field] for field in BASE_FIELDS},
                "collection_source": "synthetic-test-fixture",
                "collection_evidence": evidence_path.relative_to(root).as_posix(),
                "evidence_review_status": "accepted",
                "evidence_reviewed_by": "synthetic-reviewer",
                "evidence_reviewed_at": "2025-01-16",
                "collection_date": "2025-01-15",
                "original_filename": original_path.name,
                "original_path": original_path.relative_to(root).as_posix(),
                "original_sha256": hashlib.sha256(
                    original_path.read_bytes()
                ).hexdigest(),
                "transformation_history": "[]",
                "annotation_status": "reviewed"
                if str(record["label"]) == "0"
                else "adjudicated",
            }
        )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path, rows


def resize_history(input_sha256, output_path):
    output_sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return json.dumps(
        [
            {
                "operation": "resize",
                "version": "1",
                "parameters": {
                    "width": 10,
                    "height": 7,
                    "resampling": "bilinear",
                },
                "input_sha256": input_sha256,
                "output_sha256": output_sha256,
                "order": 1,
            }
        ]
    )


def prepared_calibration_fixture(root):
    rows = valid_rows(root)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(root, rows, BASE_FIELDS + ("partition",))
    config, _ = write_official_fixture(root)
    metadata, metadata_rows = write_provenance(root, rows)
    calibration = create_validated_calibration_input(
        manifest,
        metadata,
        root,
        categories={"bracket_black"},
        source_datasets={"mpdd"},
        dataset_config=config,
        image_size=16,
        authorization=issue_synthetic_test_authorization(),
    )
    return rows, manifest, metadata, metadata_rows, config, calibration


def test_valid_manifest_loads_images_masks_and_structured_report(tmp_path):
    manifest = write_manifest(tmp_path, valid_rows(tmp_path))
    report = validate_validation_manifest(manifest, tmp_path)
    dataset = ValidationManifestDataset(
        manifest,
        tmp_path,
        image_size=16,
        authorization=issue_synthetic_test_authorization(),
    )

    normal, anomalous = dataset[0], dataset[1]
    assert report.valid
    assert report.counts["valid_records"] == 2
    assert report.warnings[0]["code"] == "partition_unverified"
    assert len(dataset.data_sha256) == 64
    assert normal["sample_id"] == "normal-001"
    assert normal["image"].shape == (3, 16, 16)
    assert normal["mask"].shape == (1, 16, 16)
    assert int(normal["label"]) == 0
    assert torch.count_nonzero(normal["mask"]) == 0
    assert anomalous["sample_id"] == "defect-001"
    assert int(anomalous["label"]) == 1
    assert torch.count_nonzero(anomalous["mask"]) > 0
    assert normal["image_path"] == "images/normal.png"


def test_empty_normal_mask_path_is_allowed(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0]["mask_path"] = ""
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    dataset = ValidationManifestDataset(
        write_manifest(tmp_path, rows),
        tmp_path,
        image_size=16,
        authorization=issue_synthetic_test_authorization(),
    )
    assert report.valid
    assert dataset[0]["mask_path"] == ""
    assert torch.count_nonzero(dataset[0]["mask"]) == 0


def test_missing_columns_and_empty_manifest_are_reported(tmp_path):
    manifest = write_manifest(
        tmp_path,
        [{"sample_id": "normal"}],
        fieldnames=("sample_id",),
    )
    assert "missing_columns" in error_codes(
        validate_validation_manifest(manifest, tmp_path)
    )

    manifest = write_manifest(tmp_path, [])
    report = validate_validation_manifest(manifest, tmp_path)
    assert not report.valid
    assert "empty_manifest" in error_codes(report)
    assert report.counts["rows"] == 0


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            lambda rows: rows[1].update(sample_id=rows[0]["sample_id"]),
            "duplicate_sample_id",
        ),
        (lambda rows: rows[1].update(label="2"), "invalid_label"),
        (lambda rows: rows[1].update(label="1.0"), "invalid_label"),
        (lambda rows: rows[1].update(dataset="unknown"), "unknown_dataset"),
        (lambda rows: rows[1].update(category="bottle"), "dataset_category_mismatch"),
        (
            lambda rows: rows[1].update(image_path="images/normal.png"),
            "duplicate_image_path",
        ),
        (
            lambda rows: rows[1].update(mask_path="masks/normal.png"),
            "duplicate_mask_path",
        ),
        (lambda rows: rows[1].update(mask_path=""), "missing_mask"),
    ],
)
def test_manifest_reports_row_and_taxonomy_errors(tmp_path, change, expected):
    rows = valid_rows(tmp_path)
    change(rows)
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    assert expected in error_codes(report)
    assert not report.valid


def test_missing_and_unreadable_images_and_masks_are_reported(tmp_path):
    rows = valid_rows(tmp_path)
    rows[1]["image_path"] = "images/missing.png"
    rows[1]["mask_path"] = "masks/missing.png"
    codes = error_codes(
        validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    )
    assert {"missing_file"} <= codes

    rows = valid_rows(tmp_path)
    (tmp_path / "images/defect.png").write_bytes(b"not an image")
    (tmp_path / "masks/defect.png").write_bytes(b"not a mask")
    codes = error_codes(
        validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    )
    assert {"invalid_image", "invalid_mask"} <= codes


def test_masks_must_be_binary_nonempty_for_anomaly_and_match_image_dimensions(tmp_path):
    rows = valid_rows(tmp_path)
    write_mask(tmp_path / "masks/defect.png")
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    assert "empty_anomaly_mask" in error_codes(report)

    rows = valid_rows(tmp_path)
    Image.new("L", (2, 2), 0).save(tmp_path / "masks/defect.png")
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    assert "dimension_mismatch" in error_codes(report)

    rows = valid_rows(tmp_path)
    write_mask(tmp_path / "masks/defect.png", positive=True, color=128)
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    assert "non_binary_mask" in error_codes(report)


def test_partition_leakage_and_path_traversal_are_reported(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = "validation"
    rows[1]["partition"] = "official_test"
    fields = BASE_FIELDS + ("partition",)
    report = validate_validation_manifest(
        write_manifest(tmp_path, rows, fields), tmp_path
    )
    assert "partition_leakage" in error_codes(report)

    rows = valid_rows(tmp_path)
    rows[0]["image_path"] = "../outside.png"
    write_rgb(tmp_path.parent / "outside.png")
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    assert "path_traversal" in error_codes(report)


def test_image_and_mask_paths_cannot_reference_the_same_file(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0]["image_path"] = rows[1]["mask_path"]
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    assert "image_mask_path_collision" in error_codes(report)


def test_dataset_raises_with_structured_report_and_category_filter(tmp_path):
    rows = valid_rows(tmp_path)
    manifest = write_manifest(tmp_path, rows)
    with pytest.raises(ValidationManifestError) as caught:
        ValidationManifestDataset(
            manifest,
            tmp_path,
            categories={"bottle"},
            authorization=issue_synthetic_test_authorization(),
        )
    assert "no_selected_category" in error_codes(caught.value.report)
    assert caught.value.report.as_dict()["valid"] is False


def test_phase8_benchmark_requires_governance_manifest_before_execution(
    tmp_path,
):
    manifest = write_manifest(
        tmp_path,
        [{"sample_id": "invalid"}],
        fieldnames=("sample_id",),
    )
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "run_benchmark.py"),
            "--dataset",
            "mpdd",
            "--model",
            "padim",
            "--category",
            "bracket_black",
            "--validation-manifest",
            str(manifest),
            "--validation-root",
            str(tmp_path),
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert (
        "the following arguments are required: --governance-manifest" in result.stderr
    )


def test_phase8_benchmark_rejects_supervised_f1_threshold(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "run_benchmark.py"),
            "--dataset",
            "mpdd",
            "--model",
            "padim",
            "--category",
            "bracket_black",
            "--threshold-method",
            "f1",
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "invalid choice" in result.stderr


def test_evaluate_cli_requires_governance_manifest_before_model_loading(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    metadata = tmp_path / "provenance.csv"
    metadata.write_text("sample_id,wrong_column\n", encoding="utf-8")
    config = tmp_path / "f1-config.yaml"
    config.write_text(
        json.dumps(
            {
                "model": "padim",
                "dataset": "mpdd",
                "categories": ["bracket_black"],
                "threshold_method": "f1",
                "image_size": 64,
                "batch_size": 1,
                "seed": 42,
                "backbone": "resnet18",
            }
        ),
        encoding="utf-8",
    )
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts" / "evaluate_model.py"),
            "--config",
            str(config),
            "--validation-manifest",
            str(manifest),
            "--validation-root",
            str(tmp_path),
            "--provenance-metadata",
            str(metadata),
        ],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert (
        "the following arguments are required: --governance-manifest" in result.stderr
    )


def test_duplicate_content_and_cross_partition_content_are_rejected(tmp_path):
    rows = valid_rows(tmp_path)
    write_rgb(tmp_path / "images/normal_copy.png")
    rows.append(
        {
            **rows[0],
            "sample_id": "normal-copy",
            "image_path": "images/normal_copy.png",
            "partition": "validation",
        }
    )
    rows[0]["partition"] = "holdout"
    report = validate_validation_manifest(
        write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",)), tmp_path
    )
    assert {"duplicate_image_content", "cross_partition_content_overlap"} & error_codes(
        report
    )


def test_hard_link_duplicate_is_rejected_when_supported(tmp_path):
    rows = valid_rows(tmp_path)
    link = tmp_path / "images/normal_link.png"
    try:
        link.hardlink_to(tmp_path / "images/normal.png")
    except OSError:
        pytest.skip("hard links are unavailable on this filesystem")
    rows.append(
        {
            **rows[0],
            "sample_id": "linked-normal",
            "image_path": "images/normal_link.png",
        }
    )
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    assert "duplicate_file_identity" in error_codes(report)


def test_partition_and_split_must_agree_and_values_must_be_known(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0].update(partition="validation", split="test")
    rows[1].update(partition="mystery", split="mystery")
    report = validate_validation_manifest(
        write_manifest(tmp_path, rows, BASE_FIELDS + ("partition", "split")), tmp_path
    )
    assert {
        "partition_disagreement",
        "partition_leakage",
        "unknown_partition",
    } <= error_codes(report)


def test_supervised_policy_requires_nonblank_partition_and_archive_provenance(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = ""
    rows[1]["partition"] = "validation"
    report = validate_validation_manifest(
        write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",)),
        tmp_path,
        policy="supervised",
    )
    assert "partition_required" in error_codes(report)
    assert report.structural_valid
    assert not report.valid
    assert not report.calibration_eligible


def test_supervised_policy_detects_official_archive_copy_under_new_path(tmp_path):
    archive = tmp_path / "official.zip"
    official_image = tmp_path / "official.png"
    write_rgb(official_image, (111, 23, 45))
    with zipfile.ZipFile(archive, "w") as output:
        output.write(official_image, "MPDD/bracket_black/test/good/official.png")
    config = tmp_path / "configs/dataset.json"
    config.parent.mkdir()
    config.write_text(
        json.dumps(
            {
                "datasets": {
                    "mpdd": {
                        "archive": str(archive),
                        "format": "zip",
                        "expected_root": "MPDD",
                        "categories": ["bracket_black"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    inventory = tmp_path / "reports/dataset_audit/mpdd_inventory.csv"
    inventory.parent.mkdir(parents=True)
    with inventory.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("dataset", "category", "image_path", "image_type", "split"),
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset": "mpdd",
                "category": "bracket_black",
                "image_path": "MPDD/bracket_black/test/good/official.png",
                "image_type": "normal",
                "split": "test",
            }
        )
    rows = valid_rows(tmp_path)
    write_rgb(tmp_path / "images/copied-official.png", (111, 23, 45))
    rows[0].update(image_path="images/copied-official.png", partition="validation")
    rows[1]["partition"] = "validation"
    report = validate_validation_manifest(
        write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",)),
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
    )
    assert "official_content_overlap" in error_codes(report)
    assert not report.calibration_eligible


def test_supervised_policy_accepts_complete_external_provenance(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    config, _ = write_official_fixture(tmp_path)
    metadata, _ = write_provenance(tmp_path, rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert report.valid
    assert report.structural_valid
    assert report.calibration_eligible
    assert len(report.provenance_metadata_sha256) == 64


def test_supervised_policy_blocks_missing_provenance_metadata(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    config, _ = write_official_fixture(tmp_path)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
    )
    assert "provenance_metadata_required" in error_codes(report)
    assert report.structural_valid
    assert not report.valid
    assert not report.calibration_eligible


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("original_sha256", "not-a-hash", "provenance_metadata_invalid"),
        ("original_sha256", "0" * 64, "original_hash_mismatch"),
        ("collection_date", "2025-02-30", "invalid_collection_date"),
        ("annotation_status", "", "missing_annotation_metadata"),
    ],
)
def test_provenance_metadata_rejects_invalid_hash_date_and_annotation(
    tmp_path, field, value, expected
):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    config, _ = write_official_fixture(tmp_path)
    metadata, metadata_rows = write_provenance(tmp_path, rows)
    metadata_rows[0][field] = value
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert expected in error_codes(report)
    assert not report.calibration_eligible


def test_provenance_metadata_rejects_duplicate_original_identity(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    config, _ = write_official_fixture(tmp_path)
    metadata, metadata_rows = write_provenance(tmp_path, rows)
    for field in ("original_filename", "original_path", "original_sha256"):
        metadata_rows[1][field] = metadata_rows[0][field]
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert "duplicate_original_identity" in error_codes(report)


def test_transformed_external_copy_uses_preserved_original_identity(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    config, _ = write_official_fixture(tmp_path)
    metadata, metadata_rows = write_provenance(tmp_path, rows)
    original_path = tmp_path / metadata_rows[0]["original_path"]
    eval_image_path = tmp_path / rows[0]["image_path"]
    with Image.open(original_path) as original:
        original.resize((10, 7), Image.Resampling.BILINEAR).save(eval_image_path)
    Image.new("L", (10, 7), 0).save(tmp_path / rows[0]["mask_path"])
    metadata_rows[0]["transformation_history"] = resize_history(
        metadata_rows[0]["original_sha256"], eval_image_path
    )
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert report.valid
    assert (
        metadata_rows[0]["original_sha256"]
        != hashlib.sha256((tmp_path / rows[0]["image_path"]).read_bytes()).hexdigest()
    )


def test_transformed_copy_of_official_original_is_rejected_by_original_hash(
    tmp_path,
):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    config, official_bytes = write_official_fixture(tmp_path)
    metadata, metadata_rows = write_provenance(tmp_path, rows)
    original_path = tmp_path / metadata_rows[0]["original_path"]
    original_path.write_bytes(official_bytes)
    metadata_rows[0]["original_sha256"] = hashlib.sha256(official_bytes).hexdigest()
    eval_image_path = tmp_path / rows[0]["image_path"]
    with Image.open(original_path) as original:
        original.resize((10, 7), Image.Resampling.BILINEAR).save(eval_image_path)
    Image.new("L", (10, 7), 0).save(tmp_path / rows[0]["mask_path"])
    metadata_rows[0]["transformation_history"] = resize_history(
        metadata_rows[0]["original_sha256"], eval_image_path
    )
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert "official_original_overlap" in error_codes(report)
    assert not report.calibration_eligible


def test_provenance_rows_missing_extra_and_duplicate_ids_are_rejected(tmp_path):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    config, _ = write_official_fixture(tmp_path)
    metadata, metadata_rows = write_provenance(tmp_path, rows)

    for selected, expected in (
        (metadata_rows[:1], "missing_provenance_row"),
        (
            metadata_rows + [{**metadata_rows[0], "sample_id": "extra-id"}],
            "extra_provenance_row",
        ),
        (metadata_rows + [dict(metadata_rows[0])], "provenance_metadata_invalid"),
    ):
        with metadata.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
            writer.writeheader()
            writer.writerows(selected)
        report = validate_validation_manifest(
            manifest,
            tmp_path,
            dataset_config=config,
            policy="supervised",
            source_datasets={"mpdd"},
            provenance_metadata=metadata,
        )
        assert expected in error_codes(report)
        assert not report.calibration_eligible


@pytest.mark.parametrize("field", ["image_path", "mask_path"])
def test_provenance_identity_paths_must_match_relative_manifest_paths(tmp_path, field):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    config, _ = write_official_fixture(tmp_path)
    metadata, metadata_rows = write_provenance(tmp_path, rows)
    metadata_rows[0][field] = str((tmp_path / metadata_rows[0][field]).resolve())
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert "provenance_metadata_invalid" in error_codes(report)


@pytest.mark.parametrize("status", ["pending", "rejected"])
def test_evidence_review_pending_or_rejected_blocks_calibration(tmp_path, status):
    _rows, manifest, metadata, metadata_rows, config, _ = prepared_calibration_fixture(
        tmp_path
    )
    metadata_rows[0]["evidence_review_status"] = status
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert "evidence_review_pending" in error_codes(report)
    assert report.evidence_review_status == status
    assert not report.calibration_eligible


def test_invalid_or_nonexistent_collection_evidence_blocks(tmp_path):
    _rows, manifest, metadata, metadata_rows, config, _ = prepared_calibration_fixture(
        tmp_path
    )
    metadata_rows[0]["collection_evidence"] = "evidence/not-present.txt"
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert "invalid_evidence_reference" in error_codes(report)
    assert not report.calibration_eligible


@pytest.mark.parametrize(
    "history",
    [
        "[]",
        '["anything"]',
        '[{"operation":"unknown","version":"1","parameters":{},"input_sha256":"'
        + "0" * 64
        + '","output_sha256":"'
        + "1" * 64
        + '","order":1}]',
    ],
)
def test_changed_evaluation_image_rejects_empty_misleading_or_unknown_history(
    tmp_path, history
):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    config, _ = write_official_fixture(tmp_path)
    metadata, metadata_rows = write_provenance(tmp_path, rows)
    eval_path = tmp_path / rows[0]["image_path"]
    original_path = tmp_path / metadata_rows[0]["original_path"]
    with Image.open(original_path) as original:
        original.resize((10, 7), Image.Resampling.BILINEAR).save(eval_path)
    Image.new("L", (10, 7), 0).save(tmp_path / rows[0]["mask_path"])
    metadata_rows[0]["transformation_history"] = history
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert "invalid_transformation_chain" in error_codes(report)
    assert not report.calibration_eligible


@pytest.mark.parametrize("target_kind", ["image", "original", "metadata"])
def test_validated_calibration_input_detects_post_preflight_content_change(
    tmp_path, target_kind
):
    rows, _manifest, metadata, metadata_rows, _config, calibration = (
        prepared_calibration_fixture(tmp_path)
    )
    target = {
        "image": tmp_path / rows[0]["image_path"],
        "original": tmp_path / metadata_rows[0]["original_path"],
        "metadata": metadata,
    }[target_kind]
    original_stat = target.stat()
    content = bytearray(target.read_bytes())
    content[len(content) // 2] ^= 1
    target.write_bytes(content)
    os.utime(target, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    with pytest.raises(RuntimeError, match="preflight file changed"):
        calibration.verify_current()


def test_original_hash_change_during_read_fails_closed(tmp_path, monkeypatch):
    rows = valid_rows(tmp_path)
    rows[0]["partition"] = rows[1]["partition"] = "validation"
    manifest = write_manifest(tmp_path, rows, BASE_FIELDS + ("partition",))
    config, _ = write_official_fixture(tmp_path)
    metadata, metadata_rows = write_provenance(tmp_path, rows)
    original = (tmp_path / metadata_rows[0]["original_path"]).resolve()
    real_hash = validation_manifest_module._sha256
    changed = False

    def change_during_hash(path):
        nonlocal changed
        if Path(path).resolve() == original and not changed:
            changed = True
            path.write_bytes(path.read_bytes() + b"changed")
        return real_hash(path)

    monkeypatch.setattr(validation_manifest_module, "_sha256", change_during_hash)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert changed
    assert not report.calibration_eligible
    assert error_codes(report) & {
        "provenance_metadata_invalid",
        "snapshot_changed_during_validation",
    }


@pytest.mark.parametrize(
    "contents, expected",
    [
        (b"\xff\xfe", "malformed_csv"),
        (
            b"sample_id,sample_id,dataset,category,label,image_path,mask_path\n",
            "duplicate_columns",
        ),
        (
            b'sample_id,dataset,category,label,image_path,mask_path\n"unfinished,mpdd,bracket_black,0,x,\n',
            "malformed_csv",
        ),
    ],
)
def test_malformed_csv_is_structured(tmp_path, contents, expected):
    path = tmp_path / "bad.csv"
    path.write_bytes(contents)
    report = validate_validation_manifest(path, tmp_path)
    assert expected in error_codes(report)


def test_excess_csv_fields_and_symlink_escape_are_rejected(tmp_path):
    rows = valid_rows(tmp_path)
    manifest = write_manifest(tmp_path, rows)
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("extra,mpdd,bracket_black,0,images/normal.png,,too-many\n")
    assert "excess_fields" in error_codes(
        validate_validation_manifest(manifest, tmp_path)
    )
    outside = tmp_path.parent / "outside-image.png"
    write_rgb(outside)
    link = tmp_path / "images/escape.png"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable on this system")
    rows = valid_rows(tmp_path)
    rows[0]["image_path"] = "images/escape.png"
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    assert "path_traversal" in error_codes(report)


def test_symlink_alias_to_in_root_image_is_detected_as_duplicate(tmp_path):
    rows = valid_rows(tmp_path)
    alias = tmp_path / "images/normal-alias.png"
    try:
        alias.symlink_to(tmp_path / rows[0]["image_path"])
    except OSError:
        pytest.skip("symlinks are unavailable on this system")
    rows[1]["image_path"] = "images/normal-alias.png"
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    assert {
        "duplicate_file_identity",
        "duplicate_image_content",
        "duplicate_image_path",
    } & error_codes(report)


@pytest.mark.parametrize("field", ["original_path", "collection_evidence"])
def test_provenance_symlink_escape_is_rejected(tmp_path, field):
    _rows, manifest, metadata, metadata_rows, config, _ = prepared_calibration_fixture(
        tmp_path
    )
    outside = tmp_path.parent / f"outside-{field}.txt"
    outside.write_text("synthetic evidence", encoding="utf-8")
    link = tmp_path / (
        "originals/escape.png" if field == "original_path" else "evidence/escape.txt"
    )
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable on this system")
    metadata_rows[0][field] = link.relative_to(tmp_path).as_posix()
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert "path_traversal" in error_codes(report)
    assert not report.calibration_eligible


def test_anomalous_sample_requires_adjudicated_annotation(tmp_path):
    _rows, manifest, metadata, metadata_rows, config, _ = prepared_calibration_fixture(
        tmp_path
    )
    metadata_rows[1]["annotation_status"] = "reviewed"
    with metadata.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=metadata_rows[0].keys())
        writer.writeheader()
        writer.writerows(metadata_rows)
    report = validate_validation_manifest(
        manifest,
        tmp_path,
        dataset_config=config,
        policy="supervised",
        source_datasets={"mpdd"},
        provenance_metadata=metadata,
    )
    assert "missing_annotation_metadata" in error_codes(report)
    assert not report.calibration_eligible


def test_equivalent_manifest_row_and_column_order_has_same_fingerprint(tmp_path):
    rows = valid_rows(tmp_path)
    first = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    reordered = [dict(reversed(list(row.items()))) for row in reversed(rows)]
    second = validate_validation_manifest(
        write_manifest(tmp_path, reordered, tuple(reversed(BASE_FIELDS))), tmp_path
    )
    assert first.data_sha256 == second.data_sha256


def test_rgba_masks_have_explicit_binary_alpha_semantics(tmp_path):
    rows = valid_rows(tmp_path)
    rgba = Image.new("RGBA", (12, 8), (255, 255, 255, 0))
    rgba.putpixel((2, 2), (255, 255, 255, 255))
    rgba.save(tmp_path / "masks/defect.png")
    report = validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    assert report.valid
    tensor = MaskTransform((8, 12))(rgba)
    assert tensor[0, 2, 2] == 1
    rgba.putpixel((1, 1), (255, 255, 255, 128))
    rgba.save(tmp_path / "masks/defect.png")
    assert "invalid_mask" in error_codes(
        validate_validation_manifest(write_manifest(tmp_path, rows), tmp_path)
    )
