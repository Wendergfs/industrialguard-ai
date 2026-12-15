"""Synthetic-only regressions for the Phase 2 DVC pipeline."""

from __future__ import annotations

import json

import pytest
import torch

from industrialguard.benchmarking.synthetic_scope import SyntheticExperimentScope
from industrialguard.experiments.phase2_synthetic_pipeline import (
    ROOT_RELATIVE,
    _batches,
    _load_tensor_records,
    generate_data,
    preprocess,
    train,
    validate_data,
)


@pytest.fixture
def params():
    return {
        "generation": {
            "seed": 42,
            "image_size": 32,
            "samples": {
                "train_normal": 3,
                "calibration_normal": 2,
                "test_normal": 2,
                "test_anomalous": 3,
            },
        },
        "preprocessing": {"image_size": 32, "normalize": True},
        "model": {
            "name": "padim",
            "backbone": "resnet18",
            "pretrained": False,
            "feature_dim": 4,
            "covariance_epsilon": 0.0001,
            "patch_batch_size": 16,
            "smoothing_sigma": 1.0,
            "device": "cpu",
        },
        "evaluation": {"threshold_quantile": 0.95, "designation": "SYNTHETIC"},
    }


def _prepare(root, params):
    generate_data(root, params)
    validate_data(root)
    preprocess(root, params)


def test_synthetic_generation_and_preprocessing_are_deterministic(tmp_path, params):
    one, two = tmp_path / "one", tmp_path / "two"
    generate_data(one, params)
    generate_data(two, params)
    manifest_one = json.loads(
        (one / ROOT_RELATIVE / "raw" / "dataset_manifest.json").read_text()
    )
    manifest_two = json.loads(
        (two / ROOT_RELATIVE / "raw" / "dataset_manifest.json").read_text()
    )
    assert manifest_one == manifest_two
    assert manifest_one["data_designation"] == "SYNTHETIC"
    assert {row["split"] for row in manifest_one["records"]} == {
        "train",
        "calibration",
        "test",
    }
    validate_data(one)
    preprocess(one, params)
    validate_data(two)
    preprocess(two, params)
    prepared_one = json.loads(
        (one / ROOT_RELATIVE / "prepared" / "prepared_manifest.json").read_text()
    )
    prepared_two = json.loads(
        (two / ROOT_RELATIVE / "prepared" / "prepared_manifest.json").read_text()
    )
    assert prepared_one == prepared_two


def test_synthetic_validator_rejects_corrupted_image_bytes(tmp_path, params):
    raw = generate_data(tmp_path, params)
    row = json.loads((raw / "dataset_manifest.json").read_text())["records"][0]
    image_path = raw / row["image_path"]
    image_path.write_bytes(image_path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="digest mismatch"):
        validate_data(tmp_path)


def test_scope_binds_exact_train_calibration_and_test_tensor_records(tmp_path, params):
    _prepare(tmp_path, params)
    scope = SyntheticExperimentScope.from_manifests(
        tmp_path / ROOT_RELATIVE / "raw" / "dataset_manifest.json",
        tmp_path / ROOT_RELATIVE / "prepared" / "prepared_manifest.json",
    )
    _, rows = _load_tensor_records(tmp_path)
    scope.verify_loader(
        _batches([row for row in rows if row["split"] == "train"], scope.dataset_id),
        role="train",
    )
    scope.verify_loader(
        _batches(
            [row for row in rows if row["split"] == "calibration"], scope.dataset_id
        ),
        role="calibration",
    )

    with pytest.raises(PermissionError, match="authorized split"):
        scope.verify_loader(
            _batches([row for row in rows if row["split"] == "test"], scope.dataset_id),
            role="calibration",
        )


def test_scope_rejects_missing_duplicate_or_substituted_tensor(tmp_path, params):
    _prepare(tmp_path, params)
    scope = SyntheticExperimentScope.from_manifests(
        tmp_path / ROOT_RELATIVE / "raw" / "dataset_manifest.json",
        tmp_path / ROOT_RELATIVE / "prepared" / "prepared_manifest.json",
    )
    _, rows = _load_tensor_records(tmp_path)
    train_rows = [row for row in rows if row["split"] == "train"]
    batches = _batches(train_rows, scope.dataset_id)
    batches[0]["image"][0].add_(1.0)
    with pytest.raises(PermissionError, match="differs from its prepared manifest"):
        scope.verify_loader(batches, role="train")

    with pytest.raises(PermissionError, match="exactly once"):
        scope.verify_loader(_batches(train_rows[:-1], scope.dataset_id), role="train")

    duplicate = train_rows + [train_rows[0]]
    with pytest.raises((PermissionError, ValueError)):
        scope.verify_loader(_batches(duplicate, scope.dataset_id), role="train")


def test_scope_fails_if_manifest_changes_after_issuance(tmp_path, params):
    _prepare(tmp_path, params)
    source = tmp_path / ROOT_RELATIVE / "raw" / "dataset_manifest.json"
    prepared = tmp_path / ROOT_RELATIVE / "prepared" / "prepared_manifest.json"
    scope = SyntheticExperimentScope.from_manifests(source, prepared)
    source.write_text(source.read_text() + " ", encoding="utf-8")
    with pytest.raises(PermissionError, match="changed after scope issuance"):
        scope.verify_current()


def test_scope_cannot_be_constructed_without_private_issuer_token(tmp_path):
    with pytest.raises(TypeError, match="issued from pipeline manifests"):
        SyntheticExperimentScope(
            _issuer=object(),
            dataset_id="synthetic-invalid",
            source_manifest=tmp_path / "source.json",
            prepared_manifest=tmp_path / "prepared.json",
            source_fingerprint="0" * 64,
            records_by_split={"train": [], "calibration": [], "test": []},
        )


def test_repeated_synthetic_padim_fit_has_identical_model_state(tmp_path, params):
    states = []
    for name in ("fit-one", "fit-two"):
        root = tmp_path / name
        _prepare(root, params)
        output = train(root, params)
        checkpoint = torch.load(
            output / "padim_synthetic.pt", map_location="cpu", weights_only=True
        )
        states.append(checkpoint["state_dict"])
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(states[0][key], states[1][key]) for key in states[0])


def test_scope_rejects_non_finite_tensor(tmp_path, params):
    _prepare(tmp_path, params)
    scope = SyntheticExperimentScope.from_manifests(
        tmp_path / ROOT_RELATIVE / "raw" / "dataset_manifest.json",
        tmp_path / ROOT_RELATIVE / "prepared" / "prepared_manifest.json",
    )
    _, rows = _load_tensor_records(tmp_path)
    train_rows = [row for row in rows if row["split"] == "train"]
    batches = _batches(train_rows, scope.dataset_id)
    batches[0]["image"][0, 0, 0, 0] = float("nan")
    with pytest.raises(PermissionError, match="tensor values are invalid"):
        scope.verify_loader(batches, role="train")
