"""Synthetic tests for strict EfficientAD internal map calibration."""

from __future__ import annotations

import pytest
import torch
from torch import nn

pytest.importorskip("anomalib.models.image.efficient_ad.torch_model")

from industrialguard.models.base import BaseAnomalyModel
from industrialguard.models.efficientad import (
    _EFFICIENTAD_ARCHITECTURE,
    _EFFICIENTAD_PREPROCESSING,
    _MAP_CALIBRATION_LOWER_QUANTILE,
    _MAP_CALIBRATION_UPPER_QUANTILE,
    EfficientAD,
    _validate_quantile_parameters,
)


class SyntheticMapNetwork(nn.Module):
    def __init__(self, maps=None):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.quantiles = {
            "qa_st": torch.tensor(-10.0),
            "qb_st": torch.tensor(10.0),
            "qa_ae": torch.tensor(-20.0),
            "qb_ae": torch.tensor(20.0),
        }
        self.maps = maps
        self.calls = 0

    def get_maps(self, images, *, normalize):
        self.calls += 1
        assert normalize is False
        if callable(self.maps):
            return self.maps(images)
        return self.maps


def calibration_model(maps=None):
    model = object.__new__(EfficientAD)
    BaseAnomalyModel.__init__(model)
    model.network = SyntheticMapNetwork(maps)
    model.anomalib_version = "synthetic-anomalib"
    model.teacher_checkpoint_sha256 = None
    model.calibration_metadata = None
    model.smoothing_sigma = 1.0
    model.model_config = {
        "architecture": _EFFICIENTAD_ARCHITECTURE,
        "implementation": _EFFICIENTAD_ARCHITECTURE,
        "anomalib_version": model.anomalib_version,
        "model_size": "small",
        "teacher_out_channels": 1,
        "padding": False,
        "pad_maps": True,
        "smoothing_sigma": model.smoothing_sigma,
        "input_resolution": 2,
        "preprocessing": _EFFICIENTAD_PREPROCESSING.copy(),
        "teacher_checkpoint_sha256": None,
        "map_calibration": None,
    }
    return model


def valid_maps(images):
    batch = images.shape[0]
    base = torch.arange(batch * 4, dtype=torch.float32).reshape(batch, 1, 2, 2)
    return base, base * 2.0 + 0.25


def normal_batch(count=2, labels=None):
    if labels is None:
        labels = torch.zeros(count, dtype=torch.long)
    images = torch.zeros(count, 3, 2, 2)
    return {"image": images, "label": labels}


def quantile_state(model):
    return {key: value.clone() for key, value in model.network.quantiles.items()}


def assert_state_equal(left, model):
    assert all(torch.equal(left[key], model.network.quantiles[key]) for key in left)


def test_valid_calibration_handles_both_map_components_and_records_metadata():
    model = calibration_model(valid_maps)
    batch = normal_batch()
    before = quantile_state(model)
    model._set_map_quantiles([batch])

    student, autoencoder = valid_maps(batch["image"])
    assert torch.equal(
        model.network.quantiles["qa_st"],
        torch.quantile(student.flatten(), _MAP_CALIBRATION_LOWER_QUANTILE),
    )
    assert torch.equal(
        model.network.quantiles["qb_ae"],
        torch.quantile(autoencoder.flatten(), _MAP_CALIBRATION_UPPER_QUANTILE),
    )
    assert not torch.equal(before["qa_st"], model.network.quantiles["qa_st"])
    assert model.calibration_metadata["sample_count"] == 2
    assert (
        model.calibration_metadata["method"] == "normal_validation_pixel_map_quantiles"
    )
    assert model.calibration_metadata["quantile_values"]["student_teacher"] == {
        "lower": float(model.network.quantiles["qa_st"]),
        "upper": float(model.network.quantiles["qb_st"]),
    }
    assert len(model.calibration_metadata["fingerprint"]) == 64


def test_calibration_fingerprint_is_deterministic_for_identical_ordered_inputs():
    first = calibration_model(valid_maps)
    second = calibration_model(valid_maps)
    loader = [normal_batch()]
    first._set_map_quantiles(loader)
    second._set_map_quantiles(loader)
    assert first.calibration_metadata == second.calibration_metadata


def test_calibration_fingerprint_is_independent_of_batch_grouping():
    def indexed_maps(images):
        sample_ids = images[:, 0, 0, 0].reshape(-1, 1, 1, 1)
        offsets = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)
        student = sample_ids * 10.0 + offsets
        return student, student * 2.0 + 0.5

    images = torch.zeros(2, 3, 2, 2)
    images[:, 0, 0, 0] = torch.tensor([0.1, 0.7])
    single_batch = {"image": images, "label": torch.zeros(2, dtype=torch.long)}
    split_batches = [
        {"image": images[index : index + 1], "label": torch.zeros(1, dtype=torch.long)}
        for index in range(2)
    ]
    first = calibration_model(indexed_maps)
    second = calibration_model(indexed_maps)
    first._set_map_quantiles([single_batch])
    second._set_map_quantiles(split_batches)
    assert (
        first.calibration_metadata["fingerprint"]
        == second.calibration_metadata["fingerprint"]
    )
    assert (
        first.calibration_metadata["quantile_values"]
        == second.calibration_metadata["quantile_values"]
    )


@pytest.mark.parametrize(
    "bad_maps",
    [
        (torch.empty(2, 1, 0, 0), torch.empty(2, 1, 0, 0)),
        (torch.full((2, 1, 2, 2), float("nan")), torch.ones(2, 1, 2, 2)),
        (torch.full((2, 1, 2, 2), float("inf")), torch.ones(2, 1, 2, 2)),
        (torch.full((2, 1, 2, 2), float("-inf")), torch.ones(2, 1, 2, 2)),
        (torch.ones(2, 1, 2, 2), torch.full((2, 1, 2, 2), float("nan"))),
        (torch.ones(2, 2, 2, 2), torch.ones(2, 1, 2, 2)),
        (torch.ones(2, 1, 1, 2), torch.ones(2, 1, 1, 2)),
    ],
)
def test_empty_nonfinite_or_malformed_maps_are_rejected_atomically(bad_maps):
    model = calibration_model(bad_maps)
    before = quantile_state(model)
    with pytest.raises((ValueError, TypeError), match="calibration map"):
        model._set_map_quantiles([normal_batch()])
    assert_state_equal(before, model)
    assert model.calibration_metadata is None


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (lambda images: (torch.ones(2, 1, 2, 2), torch.ones(2, 1, 2, 2)), "degenerate"),
        (
            lambda images: (
                torch.linspace(0.0, 1e-8, 8).reshape(2, 1, 2, 2),
                torch.linspace(0.0, 1.0, 8).reshape(2, 1, 2, 2),
            ),
            "too small for float32 normalization",
        ),
    ],
)
def test_constant_and_near_zero_quantile_ranges_fail_closed(value, message):
    model = calibration_model(value)
    before = quantile_state(model)
    with pytest.raises(ValueError, match=message):
        model._set_map_quantiles([normal_batch()])
    assert_state_equal(before, model)
    assert model.calibration_metadata is None


def test_equal_lower_and_upper_quantiles_fail_even_with_nonconstant_map_values():
    def tied_quantiles(images):
        student = torch.ones(images.shape[0], 1, 32, 32)
        student[:, :, -1, -1] = 2.0
        autoencoder = student * 3.0
        return student, autoencoder

    model = calibration_model(tied_quantiles)
    images = torch.zeros(2, 3, 32, 32)
    batch = {"image": images, "label": torch.zeros(2, dtype=torch.long)}
    before = quantile_state(model)
    with pytest.raises(ValueError, match="degenerate"):
        model._set_map_quantiles([batch])
    assert_state_equal(before, model)
    assert model.calibration_metadata is None


def test_nonfinite_quantile_result_fails_before_committing_state(monkeypatch):
    model = calibration_model(valid_maps)
    before = quantile_state(model)

    def nonfinite_quantile(*args, **kwargs):
        return torch.tensor(float("nan"))

    monkeypatch.setattr(torch, "quantile", nonfinite_quantile)
    with pytest.raises(ValueError, match="produced non-finite quantiles"):
        model._set_map_quantiles([normal_batch()])
    assert_state_equal(before, model)
    assert model.calibration_metadata is None


@pytest.mark.parametrize(
    ("lower", "upper", "minimum"),
    [
        (-0.1, 0.9, 2),
        (0.9, 0.9, 2),
        (0.995, 0.9, 2),
        (0.9, 1.1, 2),
        (0.9, float("nan"), 2),
        (0.9, 0.995, 1),
    ],
)
def test_invalid_quantile_parameters_are_rejected(lower, upper, minimum):
    with pytest.raises(ValueError, match="calibration"):
        _validate_quantile_parameters(lower, upper, minimum)


def test_empty_loader_and_insufficient_sample_count_are_rejected():
    with pytest.raises(ValueError, match="loader is empty"):
        calibration_model(valid_maps)._set_map_quantiles([])
    with pytest.raises(ValueError, match="at least 2 normal validation images"):
        calibration_model(valid_maps)._set_map_quantiles([normal_batch(count=1)])


@pytest.mark.parametrize(
    "batch",
    [
        {"image": torch.zeros(2, 3, 2, 2), "label": torch.tensor([1, 1])},
        {"image": torch.zeros(2, 3, 2, 2), "label": torch.tensor([0, 1])},
        {"image": torch.zeros(2, 3, 2, 2)},
    ],
)
def test_anomalous_mixed_or_unlabeled_calibration_is_rejected_before_map_access(batch):
    model = calibration_model(valid_maps)
    before = quantile_state(model)
    with pytest.raises((TypeError, ValueError)):
        model._set_map_quantiles([batch])
    assert model.network.calls == 0
    assert_state_equal(before, model)
    assert model.calibration_metadata is None


def test_rejected_second_component_does_not_commit_first_component_quantiles():
    model = calibration_model(
        (torch.arange(8.0).reshape(2, 1, 2, 2), torch.ones(2, 1, 2, 2))
    )
    before = quantile_state(model)
    with pytest.raises(ValueError, match="student_autoencoder.*degenerate"):
        model._set_map_quantiles([normal_batch()])
    assert_state_equal(before, model)
    assert model.calibration_metadata is None
