"""Synthetic regression coverage for the EfficientAD checkpoint contract."""

from __future__ import annotations

import copy
import hashlib

import pytest
import torch

from tests.governance_fixtures import issue_synthetic_test_authorization

pytest.importorskip("anomalib.models.image.efficient_ad.torch_model")

from industrialguard.models.checkpoint_metadata import CHECKPOINT_METADATA_KEY
from industrialguard.models.efficientad import (
    EFFICIENTAD_CHECKPOINT_FORMAT_VERSION,
    EfficientAD,
)


def make_fitted_model(*, smoothing_sigma: float = 1.5) -> EfficientAD:
    model = EfficientAD(
        model_size="s", teacher_out_channels=64, smoothing_sigma=smoothing_sigma
    )
    model.model_config["input_resolution"] = 256
    with torch.no_grad():
        model.network.mean_std["mean"].zero_()
        model.network.mean_std["std"].fill_(1.0)
        for name in ("ae", "st"):
            model.network.quantiles[f"qa_{name}"].fill_(0.0)
            model.network.quantiles[f"qb_{name}"].fill_(1.0)
    model.calibration_metadata = {
        "method": "normal_validation_pixel_map_quantiles",
        "lower_quantile": 0.90,
        "upper_quantile": 0.995,
        "interpolation": "linear",
        "minimum_samples": 2,
        "sample_count": 2,
        "fingerprint": "0" * 64,
        "range_tolerance_rule": "float32_epsilon_times_max(1,abs(lower),abs(upper))",
        "range_tolerances": {
            "student_teacher": torch.finfo(torch.float32).eps,
            "student_autoencoder": torch.finfo(torch.float32).eps,
        },
        "quantile_values": {
            "student_teacher": {"lower": 0.0, "upper": 1.0},
            "student_autoencoder": {"lower": 0.0, "upper": 1.0},
        },
    }
    model.model_config["map_calibration"] = model.calibration_metadata
    model.fitted = True
    return model


def save_payload(tmp_path, payload, name="checkpoint.pt"):
    path = tmp_path / name
    torch.save(payload, path)
    return path


def test_versioned_checkpoint_round_trip_preserves_predictions(tmp_path):
    torch.manual_seed(18)
    original = make_fitted_model()
    source = torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(3))
    expected = original.predict(source)
    path = tmp_path / "efficientad.pt"
    original.save_checkpoint(path, marker="synthetic")
    payload = torch.load(path, weights_only=True)
    assert payload["checkpoint_format_version"] == EFFICIENTAD_CHECKPOINT_FORMAT_VERSION
    assert payload[CHECKPOINT_METADATA_KEY]["schema_name"] == (
        "industrialguard.checkpoint_metadata"
    )
    assert payload[CHECKPOINT_METADATA_KEY]["model_name"] == "efficientad"
    assert payload["metadata"]["config"]["smoothing_sigma"] == 1.5
    assert "teacher_checkpoint_sha256" in payload["metadata"]["config"]

    restored = make_fitted_model()
    restored.fitted = False
    result = restored.load_state(path)
    actual = restored.predict(source)
    assert result["legacy_checkpoint"] is False
    assert restored.calibration_metadata == original.calibration_metadata
    assert torch.equal(expected.anomaly_map, actual.anomaly_map)
    assert torch.equal(expected.image_score, actual.image_score)
    assert not any(
        parameter.requires_grad for parameter in restored.network.teacher.parameters()
    )


def test_smoothing_configuration_must_match_exactly(tmp_path):
    make_fitted_model(smoothing_sigma=1.5).save_checkpoint(tmp_path / "model.pt")
    requested = make_fitted_model(smoothing_sigma=2.0)
    with pytest.raises(ValueError, match="smoothing_sigma"):
        requested.load_state(tmp_path / "model.pt")


def test_configured_teacher_source_must_match_checkpoint_fingerprint(tmp_path):
    source = make_fitted_model()
    source.teacher_checkpoint_sha256 = "a" * 64
    source.model_config["teacher_checkpoint_sha256"] = "a" * 64
    source.save_checkpoint(tmp_path / "with-teacher-identity.pt")

    teacher_file = tmp_path / "synthetic-teacher.bin"
    teacher_file.write_bytes(b"synthetic teacher fixture")
    assert len(hashlib.sha256(teacher_file.read_bytes()).hexdigest()) == 64
    requested = EfficientAD(
        model_size="s",
        teacher_out_channels=64,
        smoothing_sigma=1.5,
        teacher_checkpoint=teacher_file,
    )
    requested.model_config["input_resolution"] = 256
    with pytest.raises(ValueError, match="teacher_checkpoint_sha256"):
        requested.load_state(tmp_path / "with-teacher-identity.pt")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda payload: payload["metadata"]["config"].pop("smoothing_sigma"),
            "missing inference configuration",
        ),
        (
            lambda payload: payload["metadata"]["config"].pop("map_calibration"),
            "missing inference configuration",
        ),
        (
            lambda payload: payload["metadata"]["config"]["map_calibration"].pop(
                "sample_count"
            ),
            "map calibration metadata is incomplete",
        ),
        (
            lambda payload: payload["metadata"]["config"]["map_calibration"][
                "quantile_values"
            ]["student_teacher"].update(lower=0.25),
            "does not match its quantile tensors",
        ),
        (
            lambda payload: payload["metadata"]["config"].update(architecture="other"),
            "architecture",
        ),
        (
            lambda payload: payload["metadata"]["config"].update(
                anomalib_version="0.0"
            ),
            "anomalib_version",
        ),
        (
            lambda payload: payload["state_dict"].pop(
                next(iter(payload["state_dict"]))
            ),
            "state keys",
        ),
        (
            lambda payload: payload["state_dict"].update(
                {"network.mean_std.std": torch.ones(1, 1, 1, 1)}
            ),
            "shape/dtype",
        ),
        (
            lambda payload: payload["metadata"]["config"].update(
                smoothing_sigma=float("nan")
            ),
            "smoothing_sigma",
        ),
        (
            lambda payload: payload.update(checkpoint_format_version=999),
            "Unsupported EfficientAD checkpoint version",
        ),
    ],
)
def test_malformed_or_incompatible_checkpoints_are_rejected_without_mutation(
    tmp_path, mutation, message
):
    source = make_fitted_model()
    source.save_checkpoint(tmp_path / "source.pt")
    payload = torch.load(tmp_path / "source.pt", weights_only=True)
    mutation(payload)
    path = save_payload(tmp_path, payload)

    target = make_fitted_model()
    target.fitted = False
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ValueError, match=message):
        target.load_state(path)
    assert target.fitted is False
    assert all(
        torch.equal(before[name], value) for name, value in target.state_dict().items()
    )


def test_legacy_payload_requires_explicit_complete_inference_metadata(tmp_path):
    source = make_fitted_model()
    source.save_checkpoint(tmp_path / "versioned.pt")
    complete = torch.load(tmp_path / "versioned.pt", weights_only=True)
    complete.pop("checkpoint_format_version")
    complete.pop(CHECKPOINT_METADATA_KEY)
    accepted = save_payload(tmp_path, complete, "complete-legacy.pt")
    loaded = make_fitted_model()
    result = loaded.load_state(accepted)
    assert result["legacy_checkpoint"] is True
    assert result["checkpoint_format_version"] == 0

    incomplete = copy.deepcopy(complete)
    incomplete["metadata"]["config"].pop("smoothing_sigma")
    rejected = save_payload(tmp_path, incomplete, "incomplete-legacy.pt")
    with pytest.raises(ValueError, match="Legacy EfficientAD checkpoint is incomplete"):
        make_fitted_model().load_state(rejected)


def test_checkpoint_load_keeps_normal_only_fit_boundary(tmp_path, monkeypatch):
    model = make_fitted_model()
    model.save_checkpoint(tmp_path / "model.pt")
    restored = make_fitted_model()
    restored.load_state(tmp_path / "model.pt")
    before = {name: value.clone() for name, value in restored.state_dict().items()}

    def must_not_load_teacher():
        raise AssertionError("invalid batch must be rejected before fitting")

    monkeypatch.setattr(restored, "_load_teacher", must_not_load_teacher)
    batch = {"image": torch.rand(1, 3, 256, 256), "label": torch.tensor([1])}
    with pytest.raises(ValueError, match="normal-only training"):
        restored.fit(
            [batch],
            [batch],
            penalty_loader=[torch.rand(1, 3, 256, 256)],
            authorization=issue_synthetic_test_authorization(),
        )
    assert all(
        torch.equal(before[name], value)
        for name, value in restored.state_dict().items()
    )
