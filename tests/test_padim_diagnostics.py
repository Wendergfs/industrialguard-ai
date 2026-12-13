from collections import OrderedDict

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from industrialguard.models.backbones import ResNetFeatureExtractor, aggregate_features
from industrialguard.models.padim import PaDiM
from industrialguard.models.postprocessing import gaussian_smooth, image_scores
from tests.governance_fixtures import issue_synthetic_test_authorization


class IdentityBackbone(nn.Module):
    def forward(self, images):
        return images


class HalfResolutionBackbone(nn.Module):
    def forward(self, images):
        return F.avg_pool2d(images, kernel_size=2)


def _train_batches():
    samples = torch.tensor(
        [
            [[[0.0, 1.0]], [[1.0, 0.0]]],
            [[[1.0, 2.0]], [[2.0, 1.0]]],
            [[[2.0, 3.0]], [[4.0, 2.0]]],
        ]
    )
    return [{"image": samples, "label": torch.zeros(3, dtype=torch.long)}]


def _model(*, diagnostics=False, backbone=None):
    return PaDiM(
        backbone=backbone or IdentityBackbone(),
        feature_dim=2,
        covariance_epsilon=1e-3,
        smoothing_sigma=0,
        seed=11,
        diagnostics_enabled=diagnostics,
        pretrained=False,
    )


def test_feature_aggregation_preserves_insertion_channel_order_and_alignment():
    first = torch.full((1, 2, 2, 2), 1.0)
    deeper = torch.full((1, 1, 1, 1), 7.0)
    result = aggregate_features(OrderedDict((("first", first), ("deeper", deeper))))
    assert result.shape == (1, 3, 2, 2)
    assert torch.equal(result[:, :2], first)
    assert torch.equal(result[:, 2], torch.full((1, 2, 2), 7.0))


@pytest.mark.parametrize("size", [64, 128])
def test_resnet18_named_feature_resolutions_without_pretrained_weights(size):
    pytest.importorskip("torchvision")
    model = ResNetFeatureExtractor("resnet18", pretrained=False).eval()
    with torch.inference_mode():
        features = model(torch.zeros(1, 3, size, size))
    assert tuple(features) == ("layer1", "layer2", "layer3")
    assert [tuple(value.shape[1:]) for value in features.values()] == [
        (64, size // 4, size // 4),
        (128, size // 8, size // 8),
        (256, size // 16, size // 16),
    ]


def test_seeded_feature_selection_and_gaussian_statistics_are_reproducible():
    first, second = _model(), _model()
    first.fit(_train_batches(), authorization=issue_synthetic_test_authorization())
    second.fit(_train_batches(), authorization=issue_synthetic_test_authorization())
    selected = first.projection_indices.tolist()
    assert selected == second.projection_indices.tolist()
    samples = _train_batches()[0]["image"].permute(0, 2, 3, 1).reshape(3, 2, 2)
    samples = samples[:, :, selected]
    expected_mean = samples.double().mean(dim=0)
    centered = samples.double() - expected_mean
    expected_covariance = torch.einsum("npi,npj->pij", centered, centered) / 2
    assert torch.allclose(first.mean.double(), expected_mean, atol=1e-6)
    assert torch.allclose(
        first.precision.double(),
        torch.linalg.inv(
            expected_covariance
            + 1e-3
            * expected_covariance.diagonal(dim1=-2, dim2=-1)
            .mean(dim=-1)
            .clamp_min(1e-3)[:, None, None]
            * torch.eye(2, dtype=torch.double)
        ),
        atol=1e-4,
    )
    assert torch.linalg.eigvalsh(torch.linalg.inv(first.precision.double())).min() > 0


def test_cholesky_jitter_fallback_is_recorded_and_distances_are_valid(monkeypatch):
    model = _model(diagnostics=True)
    original = torch.linalg.cholesky_ex
    calls = 0

    def fail_once(matrix, *args, **kwargs):
        nonlocal calls
        calls += 1
        factor, info = original(matrix, *args, **kwargs)
        if calls == 1:
            info = torch.ones_like(info)
        return factor, info

    monkeypatch.setattr(torch.linalg, "cholesky_ex", fail_once)
    model.fit(_train_batches(), authorization=issue_synthetic_test_authorization())
    diagnostic = model.diagnostics_snapshot()
    assert diagnostic["gaussian_model"]["jitter_attempts"] == 1
    assert diagnostic["gaussian_model"]["total_jitter_added"] == pytest.approx(0.01)
    output = model.predict(_train_batches()[0]["image"])
    assert torch.isfinite(output.anomaly_map).all()
    assert (output.anomaly_map >= 0).all()
    assert (
        diagnostic["feature_extraction"]["selected_feature_channels"]
        == model.projection_indices.tolist()
    )
    assert len(model.last_prediction_diagnostics) == 3


def test_diagnostics_do_not_change_predictions_or_max_score():
    plain, observed = _model(), _model(diagnostics=True)
    plain.fit(_train_batches(), authorization=issue_synthetic_test_authorization())
    observed.fit(_train_batches(), authorization=issue_synthetic_test_authorization())
    inputs = torch.tensor([[[[0.5, 1.5]], [[1.5, 0.5]]]])
    plain_output = plain.predict(inputs)
    observed_output = observed.predict(inputs)
    assert torch.equal(plain_output.anomaly_map, observed_output.anomaly_map)
    assert torch.equal(plain_output.image_score, observed_output.image_score)
    assert torch.equal(plain_output.image_score, image_scores(plain_output.anomaly_map))
    assert observed.last_prediction_diagnostics[0]["image_score"] == pytest.approx(
        observed_output.image_score.item()
    )
    peak = torch.zeros(1, 1, 9, 9)
    peak[0, 0, 4, 4] = 1
    smooth = gaussian_smooth(peak, sigma=1)
    assert smooth.shape == peak.shape
    assert smooth[0, 0, 4, 4] < 1
    assert torch.allclose(smooth, smooth.flip((-1,)))


def test_anomaly_map_uses_channel_spatial_order_and_aligned_interpolation():
    model = _model(backbone=HalfResolutionBackbone())
    train_images = torch.tensor(
        [
            [
                [[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]],
                [[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]],
            ],
            [
                [[1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 2.0, 2.0]],
                [[2.0, 2.0, 1.0, 1.0], [2.0, 2.0, 1.0, 1.0]],
            ],
            [
                [[2.0, 2.0, 3.0, 3.0], [2.0, 2.0, 3.0, 3.0]],
                [[4.0, 4.0, 2.0, 2.0], [4.0, 4.0, 2.0, 2.0]],
            ],
        ]
    )
    model.fit(
        [{"image": train_images, "label": torch.zeros(3, dtype=torch.long)}],
        authorization=issue_synthetic_test_authorization(),
    )
    sample = torch.tensor(
        [
            [
                [[0.5, 0.5, 1.5, 1.5], [0.5, 0.5, 1.5, 1.5]],
                [[1.5, 1.5, 0.5, 0.5], [1.5, 1.5, 0.5, 0.5]],
            ]
        ]
    )
    output = model.predict(sample)
    feature_map = HalfResolutionBackbone()(sample)
    selected = (
        feature_map[:, model.projection_indices].permute(0, 2, 3, 1).reshape(1, 2, 2)
    )
    delta = selected - model.mean.unsqueeze(0)
    distance = torch.einsum("bpi,pij,bpj->bp", delta, model.precision, delta)
    expected = F.interpolate(
        distance.reshape(1, 1, 1, 2), size=(2, 4), mode="bilinear", align_corners=False
    )
    assert torch.allclose(output.anomaly_map, expected)
    assert torch.allclose(output.image_score, expected.flatten(1).amax(dim=1))


def test_checkpoint_round_trip_preserves_padim_outputs(tmp_path):
    model = _model()
    model.fit(_train_batches(), authorization=issue_synthetic_test_authorization())
    sample = torch.tensor([[[[0.5, 1.5]], [[1.5, 0.5]]]])
    expected = model.predict(sample)
    checkpoint = tmp_path / "padim.pt"
    model.save_checkpoint(checkpoint, marker="synthetic")
    restored = _model()
    metadata = restored.load_state(checkpoint)
    actual = restored.predict(sample)
    assert metadata["extra"] == {"marker": "synthetic"}
    assert torch.equal(expected.image_score, actual.image_score)
    assert torch.equal(expected.anomaly_map, actual.anomaly_map)
