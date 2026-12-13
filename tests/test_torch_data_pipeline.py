import base64
import csv
import hashlib
import io
import json
import tarfile
import zipfile

import pytest
import torch
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PIL import Image, ImageDraw

from industrialguard.data.archive_reader import ArchiveReader
from industrialguard.data.cache_manager import CacheManager
from industrialguard.data.data_module import IndustrialDataModule
from industrialguard.data.dataset_audit import read_config, read_dataset_config
from industrialguard.data.discovery import ImageRecord, discover_images
from industrialguard.data.governance import (
    dataset_content_fingerprint,
    manifest_fingerprint,
    split_fingerprint,
)
from industrialguard.data.governance_enforcement import (
    authorize_execution,
    sample_ids_for_targets,
)
from industrialguard.data.governance_signatures import (
    build_signed_envelope,
    trust_registry_fingerprint,
)
from industrialguard.data.split_manager import assert_no_leakage, create_splits
from industrialguard.data.torch_dataset import IndustrialAnomalyDataset
from industrialguard.data.transforms import (
    ImageTransform,
    MaskTransform,
    PairedTransform,
    evaluation_transform,
)
from tests.governance_fixtures import issue_synthetic_test_authorization


def png_bytes(color=(80, 120, 160), *, mask=False):
    image = Image.new("L" if mask else "RGB", (24, 20), 0 if mask else color)
    if mask:
        ImageDraw.Draw(image).rectangle((5, 5, 12, 12), fill=255)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def unique_mask_png(offset):
    image = Image.new("L", (24, 20), 0)
    ImageDraw.Draw(image).rectangle((5 + offset, 5, 12 + offset, 12), fill=255)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def make_archive(path, dataset):
    category = "bracket_black" if dataset == "mpdd" else "bottle"
    prefix = f"MPDD/{category}" if dataset == "mpdd" else category
    files = {}
    for index in range(8):
        files[f"{prefix}/train/good/train_{index:03}.png"] = png_bytes((index, 80, 120))
    files[f"{prefix}/test/good/good_000.png"] = png_bytes()
    files[f"{prefix}/test/good/good_001.png"] = png_bytes((100, 100, 100))
    for index in range(2):
        files[f"{prefix}/test/dent/defect_{index:03}.png"] = png_bytes(
            (180 + index, 40, 30)
        )
        files[f"{prefix}/ground_truth/dent/defect_{index:03}_mask.png"] = (
            unique_mask_png(index)
        )
    if dataset == "mpdd":
        with zipfile.ZipFile(path, "w") as archive:
            for name, payload in files.items():
                archive.writestr(name, payload)
        archive_format, expected_root = "zip", "MPDD"
    else:
        with tarfile.open(path, "w:xz") as archive:
            for name, payload in files.items():
                member = tarfile.TarInfo(name)
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
        archive_format, expected_root = "tar.xz", None
    return files, archive_format, expected_root, category


def make_governance_authorization(
    project,
    dataset,
    category,
    records,
    files,
    *,
    usage="benchmark",
    omit_evidence_signature=False,
    tamper_evidence_signature=False,
    quarantine_test=False,
    sample_ids=None,
    calibration_paths=None,
):
    splits = create_splits(records, validation_fraction=0.25, seed=15)
    role_by_path = (
        {record.image_path: "TRAIN" for record in splits["train"]}
        | {record.image_path: "VALIDATION" for record in splits["validation"]}
        | {
            record.image_path: (
                "QUARANTINED" if quarantine_test else "DEVELOPMENT_TEST"
            )
            for record in splits["test"]
        }
    )
    for image_ref in calibration_paths or ():
        if image_ref not in role_by_path:
            raise ValueError(
                "Synthetic calibration path must belong to the archive inventory"
            )
        role_by_path[image_ref] = "CALIBRATION"
    rows = []
    for index, record in enumerate(records):
        mask_ref = record.mask_path or None
        rows.append(
            {
                "dataset_id": dataset,
                "category": category,
                "sample_id": f"fixture-{index:03}",
                "image_ref": record.image_path,
                "image_sha256": hashlib.sha256(files[record.image_path]).hexdigest(),
                "mask_ref": mask_ref,
                "mask_sha256": hashlib.sha256(files[mask_ref]).hexdigest()
                if mask_ref
                else None,
                "split": {
                    "TRAIN": "train",
                    "VALIDATION": "validation",
                    "CALIBRATION": "calibration",
                    "DEVELOPMENT_TEST": "development_test",
                    "QUARANTINED": "test",
                }[role_by_path[record.image_path]],
                "role": role_by_path[record.image_path],
                "label": int(record.image_type == "anomalous"),
                "acquisition_group": f"group-{index:03}",
                "provenance_ref": "evidence:fixture-evidence",
                "exposure_status": "UNEXPOSED_VERIFIED",
                "quarantined": role_by_path[record.image_path] == "QUARANTINED",
                "governance_status": "BENCHMARK_APPROVED",
            }
        )
    manifest = {
        "schema_name": "industrialguard.dataset_manifest",
        "schema_version": "1.0",
        "dataset_id": dataset,
        "dataset_version": "fixture-v1",
        "dataset_source": "synthetic test archive",
        "license_ref": "fixture-license",
        "governance_status": "BENCHMARK_APPROVED",
        "dataset_fingerprint": dataset_content_fingerprint(rows),
        "split_fingerprint": split_fingerprint(rows),
        "protocol": {"version": "fixture-v1", "status": "LOCKED"},
        "records": rows,
    }
    manifest["manifest_fingerprint"] = manifest_fingerprint(manifest)
    manifest_path = project / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    evidence_dir = project / "configs" / "governance" / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = evidence_dir / "review.txt"
    evidence_path.write_text("synthetic fixture evidence", encoding="utf-8")
    evidence = {
        "schema_name": "industrialguard.governance_evidence",
        "schema_version": "1.0",
        "evidence_id": "fixture-evidence",
        "evidence_type": "dataset_origin",
        "subject_dataset": dataset,
        "subject_sample": None,
        "source_type": "local_file",
        "source_ref": "review.txt",
        "content_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
        "verification_method": "local_sha256",
        "verification_status": "INTEGRITY_VERIFIED",
        "verified_at": None,
        "verifier": "synthetic-test",
        "related_decision": "fixture-only",
    }
    signing_key = Ed25519PrivateKey.generate()
    public_key = signing_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    trust_roots = {
        "schema_name": "industrialguard.trust_root_registry",
        "schema_version": "1.0",
        "policy_version": "synthetic-test-policy",
        "roots": [
            {
                "key_id": "synthetic-test-root",
                "key_version": "1",
                "algorithm": "Ed25519",
                "public_key": base64.b64encode(public_key).decode("ascii"),
                "issuer_id": "synthetic-test-issuer",
                "not_before": "2025-01-01T00:00:00Z",
                "not_after": "2027-01-01T00:00:00Z",
                "state": "active",
                "revoked_at": None,
                "allowed_purposes": ["dataset_evidence"],
            }
        ],
    }
    trust_roots_path = project / "configs" / "governance" / "trust_roots.json"
    trust_roots_path.write_text(json.dumps(trust_roots), encoding="utf-8")
    signed_evidence = build_signed_envelope(
        {
            "dataset_id": dataset,
            "dataset_version": "fixture-v1",
            "category": category,
            "evidence_id": "fixture-evidence",
            "evidence": evidence,
            "scope": {"categories": [category], "samples": "dataset"},
            "policy_version": "synthetic-test-policy",
            "issuer_id": "synthetic-test-issuer",
            "issued_at": "2026-11-30T12:00:00Z",
            "expires_at": "2027-01-01T00:00:00Z",
            "trust_root_id": "synthetic-test-root",
            "trust_root_version": "1",
        },
        private_key=signing_key,
        key_id="synthetic-test-root",
        key_version="1",
        purpose="dataset_evidence",
        issuer_id="synthetic-test-issuer",
        issued_at="2026-11-30T12:00:00Z",
        expires_at="2027-01-01T00:00:00Z",
    )
    if tamper_evidence_signature:
        signed_evidence["signature"] = "AAAA"
    registry_path = project / "configs" / "governance" / "dataset_governance.json"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(
            {
                "schema_name": "industrialguard.dataset_governance_registry",
                "schema_version": "1.0",
                "evaluation_protocol": {"version": "fixture-v1", "status": "LOCKED"},
                "datasets": {
                    dataset: {
                        "governance_status": "BENCHMARK_APPROVED",
                        "license_status": "NONCOMMERCIAL_RESEARCH_APPROVED",
                        "authorized_usages": [
                            "training",
                            "validation",
                            "calibration",
                            "benchmark",
                            "final_evaluation",
                        ],
                        "evidence_refs": ["fixture-evidence"],
                        "evidence_records": [evidence],
                        "evidence_signature_policy": "required",
                        "signed_evidence": []
                        if omit_evidence_signature
                        else [signed_evidence],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (registry_path.parent / "quarantine_registry.json").write_text(
        json.dumps(
            {
                "schema_name": "industrialguard.quarantine_registry",
                "schema_version": "1.0",
                "entries": [],
            }
        ),
        encoding="utf-8",
    )
    return authorize_execution(
        manifest_path,
        registry_path,
        usage=usage,
        categories=[category],
        sample_ids=(
            sample_ids
            if sample_ids is not None
            else sample_ids_for_targets(
                [manifest_path], targets={dataset: [category]}, usage=usage
            )[(dataset, category)]
        ),
        evidence_root=evidence_dir,
        trust_root_registry_path=trust_roots_path,
        expected_trust_root_registry_sha256=trust_registry_fingerprint(trust_roots),
    )


def authorize_existing_fixture(project, dataset, category, usage):
    scope = sample_ids_for_targets(
        [project / "manifest.json"],
        targets={dataset: [category]},
        usage=usage,
    )[(dataset, category)]
    return authorize_execution(
        project / "manifest.json",
        project / "configs" / "governance" / "dataset_governance.json",
        usage=usage,
        categories=[category],
        sample_ids=scope,
        evidence_root=project / "configs" / "governance" / "evidence",
        trust_root_registry_path=project
        / "configs"
        / "governance"
        / "trust_roots.json",
        expected_trust_root_registry_sha256=trust_registry_fingerprint(
            json.loads(
                (project / "configs" / "governance" / "trust_roots.json").read_text()
            )
        ),
    )


@pytest.mark.parametrize(
    ("omit_signature", "tamper_signature", "expected"),
    [
        (True, False, "missing its required signature"),
        (False, True, "signature failed"),
    ],
)
def test_required_signed_evidence_blocks_missing_or_tampered_signatures(
    tmp_path, omit_signature, tamper_signature, expected
):
    project = tmp_path / "signed-evidence-gate"
    (project / "configs").mkdir(parents=True)
    archive_path = tmp_path / "signed-evidence.zip"
    files, _, expected_root, category = make_archive(archive_path, "mpdd")
    records, _ = discover_images("mpdd", files, [category], expected_root)
    with pytest.raises(PermissionError, match=expected):
        make_governance_authorization(
            project,
            "mpdd",
            category,
            records,
            files,
            omit_evidence_signature=omit_signature,
            tamper_evidence_signature=tamper_signature,
        )


@pytest.mark.parametrize("dataset", ["mpdd", "mvtec"])
def test_discovery_dataset_loading_masks_and_split_leakage(tmp_path, dataset):
    archive_path = tmp_path / ("fixture.zip" if dataset == "mpdd" else "fixture.tar.xz")
    files, archive_format, expected_root, category = make_archive(archive_path, dataset)
    records, warnings = discover_images(dataset, files, [category], expected_root)
    assert not warnings
    splits = create_splits(records, validation_fraction=0.25, seed=37)
    assert_no_leakage(splits)
    assert all(
        item.image_type == "normal" and item.split == "train"
        for item in splits["train"]
    )
    assert all(item.split == "train" for item in splits["validation"])
    assert {item.split for item in splits["test"]} == {"test"}
    assert create_splits(records, 0.25, 37)["validation"] == splits["validation"]

    paths = CacheManager(tmp_path / "cache").materialize(
        ArchiveReader(archive_path, archive_format),
        dataset,
        archive_path,
        [record.image_path for record in records]
        + [record.mask_path for record in records if record.mask_path],
        expected_root,
    )
    synthetic_records = [
        ImageRecord(
            "synthetic",
            r.category,
            r.image_path,
            r.image_type,
            r.split,
            r.defect_type,
            r.mask_path,
        )
        for r in records
    ]
    evaluation = IndustrialAnomalyDataset(
        synthetic_records,
        paths,
        evaluation_transform(32),
        authorization=issue_synthetic_test_authorization(),
    )
    normal = evaluation[
        next(i for i, record in enumerate(records) if record.image_type == "normal")
    ]
    anomalous = evaluation[
        next(i for i, record in enumerate(records) if record.image_type == "anomalous")
    ]
    assert (
        normal["label"].item() == 0 and torch.count_nonzero(normal["mask"]).item() == 0
    )
    assert (
        anomalous["label"].item() == 1
        and torch.count_nonzero(anomalous["mask"]).item() > 0
    )
    assert set(torch.unique(anomalous["mask"]).tolist()) <= {0.0, 1.0}
    assert normal["image"].shape[-2:] == normal["mask"].shape[-2:] == (32, 32)
    assert anomalous["image"].shape[-2:] == anomalous["mask"].shape[-2:]
    assert {"sample_id", "category", "dataset"} <= anomalous.keys()


@pytest.mark.parametrize("dataset", ["mpdd", "mvtec"])
def test_data_module_cpu_loader_and_official_test_samples(tmp_path, dataset):
    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    (project / "reports" / "dataset_audit").mkdir(parents=True)
    archive_path = tmp_path / ("fixture.zip" if dataset == "mpdd" else "fixture.tar.xz")
    files, archive_format, expected_root, category = make_archive(archive_path, dataset)
    records, _ = discover_images(dataset, files, [category], expected_root)
    with (project / "reports" / "dataset_audit" / f"{dataset}_inventory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].as_dict()))
        writer.writeheader()
        writer.writerows(record.as_dict() for record in records)
    dataset_config = project / "configs" / "dataset.yaml"
    unselected_dataset = "mvtec" if dataset == "mpdd" else "mpdd"
    dataset_config.write_text(
        json.dumps(
            {
                "datasets": {
                    dataset: {
                        "archive": str(archive_path),
                        "format": archive_format,
                        "expected_root": expected_root,
                        "categories": [category],
                    },
                    unselected_dataset: {
                        "archive": "${INDUSTRIALGUARD_UNMOUNTED_ARCHIVE}",
                        "format": "zip",
                        "categories": ["unselected"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    experiment_config = project / "configs" / "experiment.yaml"
    experiment_config.write_text(
        json.dumps(
            {
                "dataset": dataset,
                "categories": [category],
                "image_size": 24,
                "batch_size": 4,
                "validation_fraction": 0.25,
                "cache_dir": ".cache/datasets",
                "seed": 15,
            }
        ),
        encoding="utf-8",
    )

    training_capability = make_governance_authorization(
        project, dataset, category, records, files, usage="training"
    )
    validation_capability = authorize_existing_fixture(
        project, dataset, category, "validation"
    )
    evaluation_capability = authorize_existing_fixture(
        project, dataset, category, "benchmark"
    )
    module = IndustrialDataModule(
        dataset,
        dataset_config=dataset_config,
        experiment_config=experiment_config,
        limit_per_split=4,
        num_workers=0,
        authorization=training_capability,
        validation_authorization=validation_capability,
        evaluation_authorization=evaluation_capability,
    )
    module.setup()
    first_trace = module.authorization.decision_trace()
    second_auth = authorize_existing_fixture(project, dataset, category, "training")
    second_trace = second_auth.decision_trace()
    assert first_trace["decision_id"] == second_trace["decision_id"]
    assert first_trace["issued_at_ns"] != second_trace["issued_at_ns"]
    assert first_trace["checks"]["manifest_valid"] is True
    assert first_trace["evidence_signatures"][0]["status"] == "VERIFIED_ACTIVE"
    serialized_trace = json.dumps(first_trace)
    assert '"source_ref":' not in serialized_trace
    assert '"source_ref_sha256":' in serialized_trace
    test_member_names = {
        member
        for record in module.split_records["test"]
        for member in (record.image_path, record.mask_path)
        if member
    }
    assert not test_member_names.intersection(module._cached_paths)
    assert not module._test_split_cached
    batch = next(iter(module.train_dataloader()))
    assert batch["image"].device.type == "cpu"
    assert batch["image"].shape == (4, 3, 24, 24)
    assert batch["mask"].shape == (4, 1, 24, 24)
    assert set(torch.unique(batch["mask"]).tolist()) <= {0.0, 1.0}
    test_batch = next(iter(module.test_dataloader()))
    assert test_member_names.issubset(module._cached_paths)
    assert module._test_split_cached
    assert set(test_batch["label"].tolist()) == {0, 1}
    assert all(
        path.startswith(("MPDD/", "bottle/")) for path in test_batch["image_path"]
    )
    if dataset == "mpdd":
        with zipfile.ZipFile(archive_path, "a") as archive:
            archive.writestr(
                "MPDD/bracket_black/test/good/unlisted.png", png_bytes((240, 50, 10))
            )
        stale_inventory_module = IndustrialDataModule(
            dataset,
            dataset_config=dataset_config,
            experiment_config=experiment_config,
            authorization=module.authorization,
        )
        with pytest.raises(
            PermissionError, match="Archive records differ from the audit inventory"
        ):
            stale_inventory_module.setup()

    # The bytes decoded by the dataset are re-hashed at use time, not merely at setup.
    train_path = module._cached_paths[module.split_records["train"][0].image_path]
    original = train_path.read_bytes()
    train_path.write_bytes(original + b"tampered-after-preflight")
    with pytest.raises(PermissionError, match="Consumed image bytes"):
        next(iter(module.train_dataloader()))

    # Authorization becomes stale when the manifest changes.
    manifest_path = project / "manifest.json"
    manifest_text = manifest_path.read_text(encoding="utf-8")
    manifest_path.write_text(manifest_text + " ", encoding="utf-8")
    with pytest.raises(PermissionError, match="changed after authorization"):
        module.authorization.verify_current()


def build_calibration_data_module(tmp_path, *, calibration_paths=None):
    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    inventory_dir = project / "reports" / "dataset_audit"
    inventory_dir.mkdir(parents=True)
    archive_path = tmp_path / "fixture.zip"
    files, archive_format, expected_root, category = make_archive(archive_path, "mpdd")
    records, warnings = discover_images("mpdd", files, [category], expected_root)
    assert not warnings
    inventory_path = inventory_dir / "mpdd_inventory.csv"
    with inventory_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].as_dict()))
        writer.writeheader()
        writer.writerows(record.as_dict() for record in records)
    dataset_config = project / "configs" / "dataset.yaml"
    dataset_config.write_text(
        json.dumps(
            {
                "datasets": {
                    "mpdd": {
                        "archive": str(archive_path),
                        "format": archive_format,
                        "expected_root": expected_root,
                        "categories": [category],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    experiment_config = project / "configs" / "experiment.yaml"
    experiment_config.write_text(
        json.dumps(
            {
                "dataset": "mpdd",
                "categories": [category],
                "image_size": 16,
                "batch_size": 2,
                "validation_fraction": 0.25,
                "cache_dir": ".cache/datasets",
                "seed": 15,
            }
        ),
        encoding="utf-8",
    )
    training = make_governance_authorization(
        project,
        "mpdd",
        category,
        records,
        files,
        usage="training",
        calibration_paths=calibration_paths,
    )
    validation = authorize_existing_fixture(project, "mpdd", category, "validation")
    calibration = authorize_existing_fixture(project, "mpdd", category, "calibration")
    evaluation = authorize_existing_fixture(project, "mpdd", category, "benchmark")
    module = IndustrialDataModule(
        "mpdd",
        [category],
        dataset_config=dataset_config,
        experiment_config=experiment_config,
        authorization=training,
        training_authorization=training,
        validation_authorization=validation,
        calibration_authorization=calibration,
        evaluation_authorization=evaluation,
    )
    return module, archive_path, inventory_path, records, files


def test_archive_backed_calibration_source_binds_inventory_and_yields_verified_samples(
    tmp_path,
):
    module, _archive, _inventory, _records, _files = build_calibration_data_module(
        tmp_path, calibration_paths={"MPDD/bracket_black/train/good/train_000.png"}
    )
    module.setup()
    source = module.calibration_source()
    samples = list(module.iter_calibration_samples(source))
    assert source.records
    assert source.expected_sample_ids == tuple(sample.sample_id for sample in samples)
    assert len(samples) == 1
    sample = samples[0]
    assert sample.role == "CALIBRATION"
    assert sample.label == 0
    assert sample.source is source
    assert sample.archive_ref == sample.inventory_ref
    sample.verify_tensor_integrity()
    assert not module._test_split_cached
    assert not any(
        "/test/" in str(path).replace("\\", "/")
        for path in module._cached_paths.values()
    )


def test_archive_backed_calibration_rejects_cached_file_change_after_binding(tmp_path):
    module, _archive, _inventory, _records, _files = build_calibration_data_module(
        tmp_path, calibration_paths={"MPDD/bracket_black/train/good/train_000.png"}
    )
    module.setup()
    source = module.calibration_source()
    cached_path = module._cached_paths[source.records[0]["image_ref"]]
    cached_path.write_bytes(cached_path.read_bytes() + b"tampered")
    with pytest.raises(PermissionError, match="identity changed|bytes differ"):
        list(module.iter_calibration_samples(source))


def test_test_inventory_record_cannot_be_relabelled_as_calibration(tmp_path):
    test_normal = "MPDD/bracket_black/test/good/good_000.png"
    module, *_ = build_calibration_data_module(
        tmp_path, calibration_paths={test_normal}
    )
    with pytest.raises(PermissionError, match="must be normal source training images"):
        module.prepare_splits()


def test_inventory_record_external_to_archive_is_rejected(tmp_path):
    module, _archive, inventory_path, records, _files = build_calibration_data_module(
        tmp_path, calibration_paths={"MPDD/bracket_black/train/good/train_000.png"}
    )
    external = ImageRecord(
        "mpdd",
        "bracket_black",
        "MPDD/bracket_black/train/good/external.png",
        "normal",
        "train",
        "good",
    )
    with inventory_path.open("a", newline="", encoding="utf-8") as stream:
        csv.DictWriter(stream, fieldnames=list(records[0].as_dict())).writerow(
            external.as_dict()
        )
    with pytest.raises(
        PermissionError, match="Archive records differ from the audit inventory"
    ):
        module.prepare_splits()


@pytest.mark.parametrize(
    "changed_file", ["registry", "quarantine", "evidence", "trust_roots"]
)
def test_authorization_invalidates_after_policy_quarantine_or_evidence_change(
    tmp_path, changed_file
):
    project = tmp_path / changed_file
    (project / "configs").mkdir(parents=True)
    archive_path = tmp_path / f"{changed_file}.zip"
    files, _archive_format, expected_root, category = make_archive(archive_path, "mpdd")
    records, _ = discover_images("mpdd", files, [category], expected_root)
    authorization = make_governance_authorization(
        project, "mpdd", category, records, files
    )
    governance = project / "configs" / "governance"
    target = {
        "registry": governance / "dataset_governance.json",
        "quarantine": governance / "quarantine_registry.json",
        "evidence": governance / "evidence" / "review.txt",
        "trust_roots": governance / "trust_roots.json",
    }[changed_file]
    target.write_bytes(target.read_bytes() + b" ")
    with pytest.raises(PermissionError, match="changed after authorization"):
        authorization.verify_current()


def test_data_module_fails_before_training_when_anomaly_mask_is_missing(tmp_path):
    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    (project / "reports" / "dataset_audit").mkdir(parents=True)
    image_name = "MPDD/bracket_black/test/scratch/defect.png"
    records, _ = discover_images(
        "mpdd",
        [image_name],
        ["bracket_black"],
        "MPDD",
    )
    record = records[0]
    assert record.image_type == "anomalous"
    with (project / "reports" / "dataset_audit" / "mpdd_inventory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record.as_dict()))
        writer.writeheader()
        writer.writerow(record.as_dict())
    dataset_config = project / "configs" / "dataset.yaml"
    dataset_config.write_text(
        json.dumps(
            {
                "datasets": {
                    "mpdd": {
                        "archive": str(tmp_path / "not-opened.zip"),
                        "format": "zip",
                        "expected_root": "MPDD",
                        "categories": ["bracket_black"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="governance authorization"):
        IndustrialDataModule(
            "mpdd",
            ["bracket_black"],
            dataset_config=dataset_config,
            image_size=32,
            batch_size=1,
        )


def test_cache_repairs_corruption_and_is_idempotent(tmp_path):
    archive_path = tmp_path / "fixture.zip"
    member = "MPDD/bracket_black/train/good/one.png"
    payload = png_bytes()
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(member, payload)
    manager = CacheManager(tmp_path / "cache")
    reader = ArchiveReader(archive_path, "zip")
    first = manager.materialize(reader, "mpdd", archive_path, [member], "MPDD")
    cached = first[member]
    stamp = cached.stat().st_mtime_ns
    second = manager.materialize(reader, "mpdd", archive_path, [member], "MPDD")
    assert second[member] == cached and cached.stat().st_mtime_ns == stamp
    cached.write_bytes(b"corrupt")
    repaired = manager.materialize(reader, "mpdd", archive_path, [member], "MPDD")
    assert repaired[member].read_bytes() == payload


@pytest.mark.parametrize(
    "member", ["../outside.png", "C:/outside.png", "\\\\server\\outside.png"]
)
def test_cache_rejects_unsafe_member_paths(member):
    with pytest.raises(ValueError, match="Unsafe archive member path"):
        CacheManager._safe_relative(member, None)


def test_environment_archive_paths_are_json_escaped(tmp_path, monkeypatch):
    config = tmp_path / "dataset.yaml"
    config.write_text(
        '{"archive": "${INDUSTRIALGUARD_TEST_ARCHIVE}"}', encoding="utf-8"
    )
    archive = r"D:\datasets\MPDD (1).zip"
    monkeypatch.setenv("INDUSTRIALGUARD_TEST_ARCHIVE", archive)
    assert read_config(config)["archive"] == archive


def test_selected_dataset_config_does_not_require_other_dataset_mounts(
    tmp_path, monkeypatch
):
    config = tmp_path / "dataset.yaml"
    config.write_text(
        json.dumps(
            {
                "datasets": {
                    "mpdd": {"archive": "${INDUSTRIALGUARD_MPDD_ARCHIVE}"},
                    "mvtec": {"archive": "${INDUSTRIALGUARD_MVTEC_ARCHIVE}"},
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("INDUSTRIALGUARD_MPDD_ARCHIVE", "/drive/MPDD.zip")
    monkeypatch.delenv("INDUSTRIALGUARD_MVTEC_ARCHIVE", raising=False)

    selected = read_dataset_config(config, "mpdd")
    assert selected["datasets"]["mpdd"]["archive"] == "/drive/MPDD.zip"
    assert selected["datasets"]["mvtec"]["archive"] == (
        "${INDUSTRIALGUARD_MVTEC_ARCHIVE}"
    )
    with pytest.raises(ValueError, match="INDUSTRIALGUARD_MVTEC_ARCHIVE"):
        read_config(config)


def test_image_transform_converts_grayscale_and_rgba_images_to_rgb():
    grayscale = Image.new("L", (2, 2), 128)
    converted = ImageTransform(2, normalize=False)(grayscale)
    assert converted.shape == (3, 2, 2)
    assert torch.equal(converted[0], converted[1])
    assert torch.equal(converted[1], converted[2])
    assert torch.allclose(converted[:, 0, 0], torch.full((3,), 128 / 255))

    rgba = Image.new("RGBA", (2, 2), (20, 80, 140, 30))
    converted_rgba = ImageTransform(2, normalize=False)(rgba)
    assert converted_rgba.shape == (3, 2, 2)
    assert torch.allclose(converted_rgba[:, 0, 0], torch.tensor([20, 80, 140]) / 255)


def test_mask_transform_binarizes_grayscale_and_uses_nearest_resize():
    source = Image.new("L", (2, 2), 0)
    source.putpixel((0, 0), 1)
    source.putpixel((1, 1), 255)
    result = MaskTransform((4, 4))(source)
    expected = torch.zeros((1, 4, 4))
    expected[0, :2, :2] = 1
    expected[0, 2:, 2:] = 1
    assert torch.equal(result, expected)
    assert set(torch.unique(result).tolist()) == {0.0, 1.0}


def test_rgba_dataset_mask_preserves_binary_alpha_semantics(tmp_path):
    image_path = tmp_path / "image.png"
    mask_path = tmp_path / "mask.png"
    Image.new("RGB", (3, 2), (20, 30, 40)).save(image_path)
    mask = Image.new("RGBA", (3, 2), (255, 255, 255, 0))
    mask.putpixel((2, 1), (255, 255, 255, 255))
    mask.save(mask_path)
    record = ImageRecord(
        "synthetic",
        "bracket_black",
        "test/scratch/image.png",
        "anomalous",
        "test",
        "scratch",
        "ground_truth/scratch/mask.png",
    )
    dataset = IndustrialAnomalyDataset(
        [record],
        {record.image_path: image_path, record.mask_path: mask_path},
        evaluation_transform((2, 3)),
        authorization=issue_synthetic_test_authorization(),
    )
    sample = dataset[0]
    assert sample["mask"].shape == (1, 2, 3)
    assert sample["mask"][0, 1, 2].item() == 1.0
    assert sample["mask"].sum().item() == 1


def test_dataset_rejects_source_image_mask_dimension_mismatch(tmp_path):
    image_path = tmp_path / "image.png"
    mask_path = tmp_path / "mask.png"
    Image.new("RGB", (4, 3)).save(image_path)
    Image.new("L", (3, 3), 255).save(mask_path)
    record = ImageRecord(
        "synthetic",
        "bracket_black",
        "test/scratch/image.png",
        "anomalous",
        "test",
        "scratch",
        "ground_truth/scratch/mask.png",
    )
    dataset = IndustrialAnomalyDataset(
        [record],
        {record.image_path: image_path, record.mask_path: mask_path},
        evaluation_transform(8),
        authorization=issue_synthetic_test_authorization(),
    )
    with pytest.raises(ValueError, match="source dimensions differ"):
        dataset[0]


def test_paired_flip_keeps_image_and_mask_geometry_aligned(monkeypatch):
    image = Image.new("RGB", (4, 3), (0, 0, 0))
    mask = Image.new("L", (4, 3), 0)
    image.putpixel((0, 1), (255, 255, 255))
    mask.putpixel((0, 1), 255)
    monkeypatch.setattr("industrialguard.data.transforms.random.random", lambda: 0.0)
    transform = PairedTransform(
        (3, 4), training=True, horizontal_flip=True, normalize=False
    )
    image_tensor, mask_tensor = transform(image, mask)
    image_positive = image_tensor[0] > 0.5
    mask_positive = mask_tensor[0] > 0.5
    assert torch.equal(image_positive, mask_positive)
    assert mask_positive.nonzero().tolist() == [[1, 3]]


def test_discovery_pairs_masks_by_category_defect_and_stem():
    names = [
        "MPDD/bracket_black/test/scratch/part.png",
        "MPDD/bracket_black/ground_truth/scratch/part_mask.png",
        "MPDD/bracket_black/test/hole/part.png",
        "MPDD/bracket_black/ground_truth/hole/part_mask.png",
        "MPDD/bracket_white/test/scratch/part.png",
        "MPDD/bracket_white/ground_truth/scratch/part_mask.png",
    ]
    records, warnings = discover_images(
        "mpdd", names, ["bracket_black", "bracket_white"], "MPDD"
    )
    assert not warnings
    paired = {record.image_path: record.mask_path for record in records}
    assert paired["MPDD/bracket_black/test/scratch/part.png"] == (
        "MPDD/bracket_black/ground_truth/scratch/part_mask.png"
    )
    assert paired["MPDD/bracket_black/test/hole/part.png"] == (
        "MPDD/bracket_black/ground_truth/hole/part_mask.png"
    )
    assert paired["MPDD/bracket_white/test/scratch/part.png"] == (
        "MPDD/bracket_white/ground_truth/scratch/part_mask.png"
    )


def test_discovery_rejects_duplicate_semantic_mask_keys_and_missing_pairs():
    image = "MPDD/bracket_black/test/scratch/part.png"
    names = [
        image,
        "MPDD/bracket_black/ground_truth/scratch/part_mask.png",
        "MPDD/bracket_black/ground_truth/scratch/part_mask.bmp",
    ]
    records, warnings = discover_images("mpdd", names, ["bracket_black"], "MPDD")
    assert records[0].mask_path == ""
    assert any("Duplicate semantic ground-truth mask key" in item for item in warnings)
    assert any("Missing or ambiguous ground-truth mask" in item for item in warnings)

    missing_records, missing_warnings = discover_images(
        "mpdd", [image], ["bracket_black"], "MPDD"
    )
    assert missing_records[0].mask_path == ""
    assert any(
        "Missing or ambiguous ground-truth mask" in item for item in missing_warnings
    )


def test_quarantined_archive_members_remain_inventory_only_and_are_never_materialized(
    tmp_path, monkeypatch
):
    project = tmp_path / "quarantine-project"
    (project / "configs").mkdir(parents=True)
    (project / "reports" / "dataset_audit").mkdir(parents=True)
    archive_path = tmp_path / "quarantined.zip"
    files, archive_format, expected_root, category = make_archive(archive_path, "mpdd")
    records, warnings = discover_images("mpdd", files, [category], expected_root)
    assert not warnings
    with (project / "reports" / "dataset_audit" / "mpdd_inventory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].as_dict()))
        writer.writeheader()
        writer.writerows(record.as_dict() for record in records)
    dataset_config = project / "configs" / "dataset.yaml"
    dataset_config.write_text(
        json.dumps(
            {
                "datasets": {
                    "mpdd": {
                        "archive": str(archive_path),
                        "format": archive_format,
                        "expected_root": expected_root,
                        "categories": [category],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    capability = make_governance_authorization(
        project,
        "mpdd",
        category,
        records,
        files,
        usage="training",
        quarantine_test=True,
    )
    module = IndustrialDataModule(
        "mpdd",
        [category],
        dataset_config=dataset_config,
        authorization=capability,
        image_size=24,
        batch_size=2,
        cache_dir=tmp_path / "cache",
    )
    materialized_members: list[str] = []
    original_materialize = CacheManager.materialize

    def recording_materialize(self, reader, dataset, archive, member_names, root=None):
        materialized_members.extend(member_names)
        return original_materialize(self, reader, dataset, archive, member_names, root)

    monkeypatch.setattr(CacheManager, "materialize", recording_materialize)
    module.setup()
    quarantine_refs = {
        record.image_path for record in records if record.split == "test"
    }
    assert quarantine_refs
    assert quarantine_refs.isdisjoint(module._cached_paths)
    assert quarantine_refs.isdisjoint(materialized_members)
    inventory_only_refs = {
        record.image_path for record in module.inventory_only_records
    }
    assert quarantine_refs.issubset(inventory_only_refs)
    with pytest.raises(PermissionError, match="No explicitly authorized"):
        module.test_dataloader()
    assert quarantine_refs.isdisjoint(materialized_members)


def test_explicit_sample_scope_materializes_only_authorized_training_ids(tmp_path):
    project = tmp_path / "sample-scope-project"
    (project / "configs").mkdir(parents=True)
    (project / "reports" / "dataset_audit").mkdir(parents=True)
    archive_path = tmp_path / "sample-scope.zip"
    files, archive_format, expected_root, category = make_archive(archive_path, "mpdd")
    records, warnings = discover_images("mpdd", files, [category], expected_root)
    assert not warnings
    train_records = create_splits(records, validation_fraction=0.25, seed=15)["train"]
    first_train = train_records[0]
    selected_id = f"fixture-{records.index(first_train):03}"
    with (project / "reports" / "dataset_audit" / "mpdd_inventory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].as_dict()))
        writer.writeheader()
        writer.writerows(record.as_dict() for record in records)
    dataset_config = project / "configs" / "dataset.yaml"
    dataset_config.write_text(
        json.dumps(
            {
                "datasets": {
                    "mpdd": {
                        "archive": str(archive_path),
                        "format": archive_format,
                        "expected_root": expected_root,
                        "categories": [category],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    capability = make_governance_authorization(
        project,
        "mpdd",
        category,
        records,
        files,
        usage="training",
        sample_ids=[selected_id],
    )
    module = IndustrialDataModule(
        "mpdd",
        [category],
        dataset_config=dataset_config,
        authorization=capability,
        image_size=24,
        batch_size=2,
        cache_dir=tmp_path / "cache",
    )
    splits = module.prepare_splits()
    assert [record.image_path for record in splits["train"]] == [first_train.image_path]
    module.setup()
    assert set(module._cached_paths) == {first_train.image_path}
    assert len(module.inventory_only_records) == len(records) - 1


def test_training_capability_rejects_validation_and_test_ids(tmp_path):
    project = tmp_path / "role-scope-project"
    (project / "configs").mkdir(parents=True)
    archive_path = tmp_path / "role-scope.zip"
    files, _, expected_root, category = make_archive(archive_path, "mpdd")
    records, warnings = discover_images("mpdd", files, [category], expected_root)
    assert not warnings
    split = create_splits(records, validation_fraction=0.25, seed=15)
    validation_id = f"fixture-{records.index(split['validation'][0]):03}"
    test_id = f"fixture-{records.index(split['test'][0]):03}"
    for index, forbidden in enumerate((validation_id, test_id, "missing-sample-id")):
        case_project = project / f"case-{index}"
        (case_project / "configs").mkdir(parents=True)
        with pytest.raises(PermissionError, match="not permitted|Unknown sample ID"):
            make_governance_authorization(
                case_project,
                "mpdd",
                category,
                records,
                files,
                usage="training",
                sample_ids=[forbidden],
            )


def test_train_and_validation_loaders_require_distinct_capabilities(tmp_path):
    project = tmp_path / "distinct-role-project"
    (project / "configs").mkdir(parents=True)
    (project / "reports" / "dataset_audit").mkdir(parents=True)
    archive_path = tmp_path / "distinct-role.zip"
    files, archive_format, expected_root, category = make_archive(archive_path, "mpdd")
    records, warnings = discover_images("mpdd", files, [category], expected_root)
    assert not warnings
    with (project / "reports" / "dataset_audit" / "mpdd_inventory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].as_dict()))
        writer.writeheader()
        writer.writerows(record.as_dict() for record in records)
    dataset_config = project / "configs" / "dataset.yaml"
    dataset_config.write_text(
        json.dumps(
            {
                "datasets": {
                    "mpdd": {
                        "archive": str(archive_path),
                        "format": archive_format,
                        "expected_root": expected_root,
                        "categories": [category],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    train_capability = make_governance_authorization(
        project, "mpdd", category, records, files, usage="training"
    )
    train_sample_id = train_capability.sample_ids[0]
    authorized_batch = {
        "sample_id": [train_sample_id],
        "dataset": ["mpdd"],
        "category": [category],
        "label": torch.zeros(1, dtype=torch.long),
    }
    train_capability.verify_batch(authorized_batch, usage_role="TRAIN")
    validation_ids = sample_ids_for_targets(
        [project / "manifest.json"],
        targets={"mpdd": [category]},
        usage="validation",
    )[("mpdd", category)]
    validation_capability = authorize_execution(
        project / "manifest.json",
        project / "configs" / "governance" / "dataset_governance.json",
        usage="validation",
        categories=[category],
        sample_ids=validation_ids,
        evidence_root=project / "configs" / "governance" / "evidence",
        trust_root_registry_path=project
        / "configs"
        / "governance"
        / "trust_roots.json",
        expected_trust_root_registry_sha256=trust_registry_fingerprint(
            json.loads(
                (project / "configs" / "governance" / "trust_roots.json").read_text()
            )
        ),
    )
    unauthorized_batch = dict(authorized_batch)
    unauthorized_batch["sample_id"] = [validation_capability.sample_ids[0]]
    with pytest.raises(PermissionError, match="outside capability scope"):
        train_capability.verify_batch(unauthorized_batch, usage_role="TRAIN")
    module = IndustrialDataModule(
        "mpdd",
        [category],
        dataset_config=dataset_config,
        authorization=train_capability,
        validation_authorization=validation_capability,
        image_size=24,
        batch_size=2,
        cache_dir=tmp_path / "cache",
    )
    module.setup()
    train_loader = module.train_dataloader()
    validation_loader = module.val_dataloader()
    assert train_loader.industrialguard_authorization is train_capability
    assert validation_loader.industrialguard_authorization is validation_capability
    from industrialguard.models.base import BaseAnomalyModel

    BaseAnomalyModel._require_training_authorization(
        train_loader, validation_loader, train_capability, validation_capability
    )
    forged_loader = type(
        "ForgedLoader",
        (),
        {
            "industrialguard_authorization": train_capability,
            "industrialguard_split": "train",
            "dataset": [],
        },
    )()
    with pytest.raises(PermissionError, match="exact archive-backed dataset"):
        BaseAnomalyModel._require_training_authorization(
            forged_loader,
            validation_loader,
            train_capability,
            validation_capability,
        )
    with pytest.raises(PermissionError, match="separate validation authorization"):
        BaseAnomalyModel._require_training_authorization(
            train_loader, validation_loader, train_capability, train_capability
        )
    with pytest.raises(PermissionError, match="No explicitly authorized"):
        module.test_dataloader()
