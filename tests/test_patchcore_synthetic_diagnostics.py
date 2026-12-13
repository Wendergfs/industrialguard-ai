"""Synthetic-only regression coverage for PatchCore's engineering behavior."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

import industrialguard.models.patchcore as patchcore_module
from industrialguard.models.checkpoint_metadata import CHECKPOINT_METADATA_KEY
from industrialguard.models.patchcore import (
    PatchCore,
    greedy_coreset,
    sanitize_diagnostic_value,
    serialize_diagnostic_json,
)
from tests.governance_fixtures import issue_synthetic_test_authorization


class FirstChannelBackbone(nn.Module):
    """Expose one image channel as a deterministic synthetic feature map."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images[:, :1]


def _image_batch(offset: float, *, size: int = 4) -> dict[str, torch.Tensor]:
    values = torch.arange(size * size, dtype=torch.float32).reshape(1, 1, size, size)
    image = values + offset
    return {
        "image": image.repeat(1, 3, 1, 1),
        "label": torch.zeros(1, dtype=torch.long),
    }


def _capture_candidates(monkeypatch: pytest.MonkeyPatch, cap: int, seed: int):
    captured: list[torch.Tensor] = []

    def capture(features: torch.Tensor, size: int, seed: int) -> torch.Tensor:
        del seed
        captured.append(features.clone())
        return torch.arange(size, device=features.device)

    monkeypatch.setattr(patchcore_module, "_greedy_coreset_indices", capture)
    model = PatchCore(
        backbone=FirstChannelBackbone(),
        coreset_ratio=1.0,
        max_memory_bank=cap,
        max_candidates=cap,
        patch_stride=1,
        seed=seed,
    )
    return model, captured


def test_candidate_sampling_is_repeatable_for_fixed_order_and_seed(monkeypatch):
    batches = [_image_batch(0), _image_batch(100), _image_batch(200)]
    first, first_capture = _capture_candidates(monkeypatch, cap=8, seed=13)
    first.fit(batches, authorization=issue_synthetic_test_authorization())
    second, second_capture = _capture_candidates(monkeypatch, cap=8, seed=13)
    second.fit(batches, authorization=issue_synthetic_test_authorization())

    assert first_capture[0].shape == (8, 1)
    assert torch.equal(first_capture[0], second_capture[0])


def test_candidate_subsampling_is_order_and_seed_sensitive(monkeypatch):
    batches = [_image_batch(0), _image_batch(100), _image_batch(200)]
    _, original_capture = _capture_candidates(monkeypatch, cap=8, seed=13)
    PatchCore(
        backbone=FirstChannelBackbone(),
        coreset_ratio=1.0,
        max_memory_bank=8,
        max_candidates=8,
        patch_stride=1,
        seed=13,
    ).fit(batches, authorization=issue_synthetic_test_authorization())
    original = original_capture[0]

    _, reordered_capture = _capture_candidates(monkeypatch, cap=8, seed=13)
    PatchCore(
        backbone=FirstChannelBackbone(),
        coreset_ratio=1.0,
        max_memory_bank=8,
        max_candidates=8,
        patch_stride=1,
        seed=13,
    ).fit(list(reversed(batches)), authorization=issue_synthetic_test_authorization())
    reordered = reordered_capture[0]

    _, other_seed_capture = _capture_candidates(monkeypatch, cap=8, seed=14)
    PatchCore(
        backbone=FirstChannelBackbone(),
        coreset_ratio=1.0,
        max_memory_bank=8,
        max_candidates=8,
        patch_stride=1,
        seed=14,
    ).fit(batches, authorization=issue_synthetic_test_authorization())
    other_seed = other_seed_capture[0]

    assert len(original) == len(reordered) == len(other_seed) == 8
    assert not torch.equal(original, reordered)
    assert not torch.equal(original, other_seed)


def test_reservoir_sampling_represents_batches_when_priorities_are_balanced(
    monkeypatch,
):
    priorities = [
        [0.99, 0.96, 0.93, *([0.05] * 13)],
        [0.98, 0.95, 0.92, *([0.04] * 13)],
        [0.97, 0.94, 0.91, *([0.03] * 13)],
    ]
    next_batch = iter(priorities)

    def controlled_priorities(size, **kwargs):
        values = next(next_batch)
        assert size == len(values)
        return torch.tensor(values, device=kwargs["device"])

    monkeypatch.setattr(patchcore_module.torch, "rand", controlled_priorities)
    model, captured = _capture_candidates(monkeypatch, cap=9, seed=9)
    model.fit(
        [_image_batch(0), _image_batch(100), _image_batch(200)],
        authorization=issue_synthetic_test_authorization(),
    )

    sources = captured[0][:, 0] // 100
    assert torch.bincount(sources.long(), minlength=3).tolist() == [3, 3, 3]


@pytest.mark.parametrize(
    ("ratio", "bank_cap", "expected"),
    [(0.25, 20, 4), (0.25, 3, 3), (0.001, 20, 1)],
)
def test_memory_bank_size_rounding_and_bounds(monkeypatch, ratio, bank_cap, expected):
    observed_sizes: list[int] = []

    def capture_indices(features: torch.Tensor, size: int, seed: int) -> torch.Tensor:
        del seed
        observed_sizes.append(size)
        return torch.arange(size, device=features.device)

    monkeypatch.setattr(patchcore_module, "_greedy_coreset_indices", capture_indices)
    model = PatchCore(
        backbone=FirstChannelBackbone(),
        coreset_ratio=ratio,
        max_memory_bank=bank_cap,
        max_candidates=16,
        patch_stride=1,
    )
    model.fit([_image_batch(0)], authorization=issue_synthetic_test_authorization())

    assert observed_sizes == [expected]
    assert len(model.memory_bank) == expected


def test_candidate_pool_is_capped_and_sampled_only_from_seen_features(monkeypatch):
    model, captured = _capture_candidates(monkeypatch, cap=7, seed=21)
    model.fit(
        [_image_batch(0), _image_batch(100), _image_batch(200)],
        authorization=issue_synthetic_test_authorization(),
    )
    candidates = captured[0][:, 0]

    assert len(candidates) == 7
    assert torch.unique(candidates).numel() == 7
    assert torch.all((candidates >= 0) & (candidates < 216))


def test_small_dataset_keeps_every_observed_candidate(monkeypatch):
    model, captured = _capture_candidates(monkeypatch, cap=20, seed=4)
    model.fit([_image_batch(0)], authorization=issue_synthetic_test_authorization())

    assert captured[0].shape == (16, 1)
    assert captured[0][:, 0].tolist() == list(map(float, range(16)))


def test_reservoir_storage_never_exceeds_candidate_limit(monkeypatch):
    model, _ = _capture_candidates(monkeypatch, cap=5, seed=4)
    observed_sizes = []
    update = model._reservoir_add

    def track_update(*args, **kwargs):
        state = update(*args, **kwargs)
        observed_sizes.append(len(state[0]))
        return state

    monkeypatch.setattr(model, "_reservoir_add", track_update)
    model.fit(
        [_image_batch(offset) for offset in range(0, 1000, 100)],
        authorization=issue_synthetic_test_authorization(),
    )

    assert len(observed_sizes) == 10
    assert all(size <= 5 for size in observed_sizes)


def test_fit_rejects_invalid_backbone_feature_rank():
    class InvalidBackbone(nn.Module):
        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return images[:, 0]

    model = PatchCore(backbone=InvalidBackbone())
    with pytest.raises(ValueError, match="non-empty NCHW features"):
        model.fit([_image_batch(0)], authorization=issue_synthetic_test_authorization())


def test_greedy_coreset_is_deterministic_and_returns_original_scale():
    features = torch.randn(64, 8, generator=torch.Generator().manual_seed(8))
    selected = greedy_coreset(features, 9, seed=23)
    repeated = greedy_coreset(features, 9, seed=23)
    scaled = greedy_coreset(features * 7, 9, seed=23)

    assert torch.equal(selected, repeated)
    assert torch.allclose(scaled / 7, selected)
    assert len(torch.unique(selected, dim=0)) == 9


def test_greedy_coreset_follows_seeded_farthest_first_order():
    features = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [3.0, -1.0]]
    )
    seed = 17
    generator = torch.Generator().manual_seed(seed)
    projection = torch.randn((2, 2), generator=generator)
    projected = torch.nn.functional.normalize(features @ projection, dim=1)
    first = torch.randint(len(features), (1,), generator=generator).item()
    distances = torch.full((len(features),), torch.inf)
    expected_indices = [first]
    for _ in range(2):
        distances = torch.minimum(
            distances,
            torch.sum((projected - projected[expected_indices[-1]]) ** 2, dim=1),
        )
        expected_indices.append(int(torch.argmax(distances)))

    selected = greedy_coreset(features, 3, seed=seed)

    assert torch.equal(selected, features[expected_indices])


def test_coreset_coverage_statistics_are_finite_and_nonnegative():
    features = torch.randn(80, 6, generator=torch.Generator().manual_seed(3))
    bank = greedy_coreset(features, 10, seed=5)
    nearest = (features[:, None, :] - bank[None, :, :]).norm(dim=-1).min(dim=1).values

    assert torch.isfinite(nearest).all()
    assert torch.all(nearest >= 0)
    assert torch.count_nonzero(nearest == 0) == len(torch.unique(bank, dim=0))
    assert nearest.max() >= nearest.mean() >= 0


@pytest.mark.parametrize(
    "features",
    [torch.empty(0, 4), torch.empty(3, 0, 4)],
)
def test_greedy_coreset_rejects_empty_or_non_matrix_candidates(features):
    with pytest.raises(ValueError, match="non-empty matrix"):
        greedy_coreset(features, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"coreset_ratio": 0},
        {"coreset_ratio": 1.1},
        {"max_memory_bank": 0},
        {"max_candidates": 0},
        {"patch_stride": 0},
        {"query_chunk_size": 0},
    ],
)
def test_patchcore_rejects_invalid_capacity_and_stride(kwargs):
    with pytest.raises(ValueError, match="must be positive"):
        PatchCore(backbone=FirstChannelBackbone(), **kwargs)


def test_patchcore_fit_rejects_empty_candidates():
    model = PatchCore(backbone=FirstChannelBackbone())
    with pytest.raises(ValueError, match="no training patches"):
        model.fit([], authorization=issue_synthetic_test_authorization())


def test_chunked_nearest_neighbors_match_direct_reference():
    bank = torch.tensor([[0.0, 0.0], [3.0, 4.0], [-2.0, 1.0]])
    queries = torch.tensor([[1.0, 1.0], [3.0, 3.0], [-2.0, 0.0], [8.0, 8.0]])
    actual_chunks = [
        torch.cdist(queries[start : start + 2], bank).min(dim=1).values
        for start in range(0, len(queries), 2)
    ]
    expected = torch.stack(
        [torch.sqrt(((bank - query) ** 2).sum(dim=1)).min() for query in queries]
    )

    assert torch.allclose(torch.cat(actual_chunks), expected)


class IdentityMapBackbone(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images[:, :1]


def test_prediction_chunk_size_preserves_map_and_scores():
    image = torch.zeros(1, 3, 16, 16)
    image[:, :, 8, 8] = 3
    outputs = []
    for chunk in (1, 5, 256):
        model = PatchCore(
            backbone=IdentityMapBackbone(),
            coreset_ratio=1,
            max_memory_bank=2,
            max_candidates=2,
            patch_stride=2,
            query_chunk_size=chunk,
            smoothing_sigma=1,
        )
        model.memory_bank = torch.zeros(1, 1)
        model.fitted = True
        outputs.append(model.predict(image))

    for output in outputs[1:]:
        assert torch.allclose(output.anomaly_map, outputs[0].anomaly_map)
        assert torch.allclose(output.image_score, outputs[0].image_score)
    assert outputs[0].anomaly_map.shape == (1, 1, 16, 16)


def test_predict_bounds_pairwise_distance_matrix_by_query_chunk(monkeypatch):
    original_cdist = torch.cdist
    observed_shapes: list[tuple[int, int]] = []

    def record_cdist(queries: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
        observed_shapes.append((len(queries), len(bank)))
        return original_cdist(queries, bank)

    monkeypatch.setattr(patchcore_module.torch, "cdist", record_cdist)
    model = PatchCore(
        backbone=IdentityMapBackbone(),
        coreset_ratio=1,
        max_memory_bank=3,
        max_candidates=3,
        patch_stride=2,
        query_chunk_size=5,
        smoothing_sigma=0,
    )
    model.memory_bank = torch.tensor([[0.0], [1.0]])
    model.fitted = True
    model.predict(torch.ones(1, 3, 16, 16))

    assert sum(query_count for query_count, _ in observed_shapes) == 64
    assert max(query_count for query_count, _ in observed_shapes) <= 5
    assert all(bank_count == 2 for _, bank_count in observed_shapes)
    # Float32 pairwise distance workspace is bounded at 5 * 2 * 4 = 40 bytes.
    assert (
        max(query_count * bank_count * 4 for query_count, bank_count in observed_shapes)
        <= 40
    )


def test_fixed_threshold_and_smoothing_preserve_synthetic_anomaly_signal():
    image = torch.zeros(1, 3, 16, 16)
    image[:, :, 8, 8] = 4
    model = PatchCore(
        backbone=IdentityMapBackbone(),
        coreset_ratio=1,
        max_memory_bank=1,
        max_candidates=1,
        patch_stride=2,
        query_chunk_size=3,
        smoothing_sigma=1,
    )
    model.memory_bank = torch.zeros(1, 1)
    model.fitted = True

    output = model.predict(image)
    binary = output.anomaly_map >= 1.0

    assert output.anomaly_map.shape[-2:] == image.shape[-2:]
    assert torch.isfinite(output.anomaly_map).all()
    assert binary.any()
    assert output.image_score.item() == pytest.approx(output.anomaly_map.max().item())


def test_checkpoint_round_trip_preserves_memory_bank(tmp_path):
    config = {
        "backbone_name": "resnet18",
        "pretrained": False,
        "coreset_ratio": 0.5,
        "max_memory_bank": 8,
        "max_candidates": 16,
        "patch_stride": 1,
        "query_chunk_size": 2,
        "smoothing_sigma": 0,
        "seed": 10,
    }
    model = PatchCore(backbone=FirstChannelBackbone(), **config)
    model.memory_bank = torch.tensor([[0.0], [1.0], [2.0]])
    model.fitted = True
    checkpoint = tmp_path / "synthetic-patchcore.pt"
    model.save_checkpoint(checkpoint)

    restored = PatchCore(backbone=FirstChannelBackbone(), **config)
    metadata = restored.load_state(checkpoint)

    assert torch.equal(restored.memory_bank, model.memory_bank)
    assert restored.fitted
    assert metadata["metadata"]["config"]["backbone_name"] == "resnet18"
    assert metadata["checkpoint_format_version"] == 2


def test_synthetic_fit_checkpoint_load_preserves_predictions(tmp_path):
    """Exercise the complete synthetic fit/save/load/predict integration path."""
    config = {
        "backbone_name": "resnet18",
        "pretrained": False,
        "coreset_ratio": 0.5,
        "max_memory_bank": 8,
        "max_candidates": 16,
        "patch_stride": 1,
        "query_chunk_size": 3,
        "smoothing_sigma": 0.5,
        "seed": 17,
    }
    training = [_image_batch(0), _image_batch(100)]
    query = _image_batch(7)["image"]
    fitted = PatchCore(backbone=FirstChannelBackbone(), **config).fit(
        training, authorization=issue_synthetic_test_authorization()
    )
    expected = fitted.predict(query)
    checkpoint = tmp_path / "synthetic-fit-roundtrip.pt"
    fitted.save_checkpoint(checkpoint)

    restored = PatchCore(backbone=FirstChannelBackbone(), **config)
    metadata = restored.load_state(checkpoint)
    actual = restored.predict(query)

    assert metadata["checkpoint_format_version"] == 2
    assert torch.equal(actual.image_score, expected.image_score)
    assert torch.equal(actual.anomaly_map, expected.anomaly_map)


def test_benchmark_config_propagates_patchcore_diagnostics_flag(tmp_path):
    """Resolve the CLI flag into effective config without starting a run."""
    from types import SimpleNamespace

    from scripts.run_benchmark import _make_run_config

    args = SimpleNamespace(
        config=None,
        model="patchcore",
        image_size=None,
        batch_size=None,
        seed=42,
        device="cpu",
        validation_fraction=0.1,
        threshold_method="normal_quantile",
        threshold_quantile=None,
        mad_multiplier=None,
        run_kind="benchmark",
        diagnostic_policy="representative",
        patchcore_diagnostics=True,
    )

    effective = _make_run_config(
        "patchcore", "synthetic", "fixture", args, tmp_path / "attempt"
    )

    assert effective["collect_diagnostics"] is True
    assert effective["seed"] == 42

    args.patchcore_diagnostics = False
    defaulted = _make_run_config(
        "patchcore", "synthetic", "fixture", args, tmp_path / "attempt-default"
    )
    assert defaulted["collect_diagnostics"] is False


def test_checkpoint_rejects_wrong_model_type(tmp_path):
    checkpoint = tmp_path / "wrong-model.pt"
    torch.save(
        {
            "metadata": {"model": "not-patchcore", "config": {}, "fitted": True},
            "state_dict": {},
            "extra": {},
        },
        checkpoint,
    )
    model = PatchCore(backbone=FirstChannelBackbone())

    with pytest.raises(ValueError, match="cannot load"):
        model.load_state(checkpoint)


def test_checkpoint_rejects_malformed_payload(tmp_path):
    checkpoint = tmp_path / "malformed.pt"
    torch.save({"metadata": {"model": "patchcore"}}, checkpoint)
    model = PatchCore(backbone=FirstChannelBackbone())

    with pytest.raises(ValueError, match="lacks model configuration"):
        model.load_state(checkpoint)


def test_checkpoint_rejects_corrupt_file(tmp_path):
    checkpoint = tmp_path / "corrupt.pt"
    checkpoint.write_bytes(b"not a torch checkpoint")

    with pytest.raises(ValueError, match="Could not read PatchCore checkpoint"):
        PatchCore(backbone=FirstChannelBackbone()).load_state(checkpoint)


def test_checkpoint_requires_explicit_fitted_state(tmp_path):
    model = PatchCore(backbone=FirstChannelBackbone(), pretrained=False)
    model.memory_bank = torch.ones(1, 1)
    model.fitted = True
    checkpoint = tmp_path / "missing-fitted-state.pt"
    model.save_checkpoint(checkpoint)
    payload = torch.load(checkpoint, weights_only=True)
    payload["metadata"].pop("fitted")
    torch.save(payload, checkpoint)

    with pytest.raises(TypeError, match="declare a boolean fitted state"):
        PatchCore(backbone=FirstChannelBackbone(), pretrained=False).load_state(
            checkpoint
        )


def test_checkpoint_allows_pretrained_flag_difference_for_embedded_weights(tmp_path):
    model = PatchCore(backbone=FirstChannelBackbone(), pretrained=True)
    model.memory_bank = torch.ones(1, 1)
    model.fitted = True
    checkpoint = tmp_path / "embedded-backbone.pt"
    model.save_checkpoint(checkpoint)
    restored = PatchCore(backbone=FirstChannelBackbone(), pretrained=False)

    restored.load_state(checkpoint)

    assert torch.equal(restored.memory_bank, model.memory_bank)


def test_checkpoint_rejects_patchcore_backbone_mismatch(tmp_path):
    original = PatchCore(
        backbone=FirstChannelBackbone(), backbone_name="resnet18", pretrained=False
    )
    checkpoint = tmp_path / "backbone-mismatch.pt"
    original.save_checkpoint(checkpoint)
    requested = PatchCore(
        backbone=FirstChannelBackbone(), backbone_name="resnet50", pretrained=False
    )

    with pytest.raises(ValueError, match="backbone"):
        requested.load_state(checkpoint)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"patch_stride": 2}, "patch_stride"),
        ({"smoothing_sigma": 3.0}, "smoothing_sigma"),
        ({"query_chunk_size": 7}, "query_chunk_size"),
    ],
)
def test_checkpoint_rejects_inference_configuration_mismatch(
    tmp_path, override, message
):
    original = PatchCore(
        backbone=FirstChannelBackbone(),
        pretrained=False,
        patch_stride=1,
        smoothing_sigma=0.0,
        query_chunk_size=2,
    )
    original.memory_bank = torch.tensor([[0.0], [1.0]])
    original.fitted = True
    checkpoint = tmp_path / "config-mismatch.pt"
    original.save_checkpoint(checkpoint)
    requested_config = {
        "pretrained": False,
        "patch_stride": 1,
        "smoothing_sigma": 0.0,
        "query_chunk_size": 2,
    }
    requested_config.update(override)
    requested = PatchCore(backbone=FirstChannelBackbone(), **requested_config)

    with pytest.raises(ValueError, match=message):
        requested.load_state(checkpoint)


def test_checkpoint_rejects_memory_bank_dimensions_and_unsupported_version(tmp_path):
    model = PatchCore(backbone=FirstChannelBackbone(), pretrained=False)
    model.memory_bank = torch.ones(2, 3)
    model.fitted = True
    checkpoint = tmp_path / "bad-feature-dimension.pt"
    model.save_checkpoint(checkpoint)
    payload = torch.load(checkpoint, weights_only=True)
    payload["metadata"]["config"]["feature_dim"] = 4
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="dimension disagrees"):
        PatchCore(backbone=FirstChannelBackbone(), pretrained=False).load_state(
            checkpoint
        )

    payload["checkpoint_format_version"] = 999
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="Unsupported PatchCore checkpoint version"):
        PatchCore(backbone=FirstChannelBackbone(), pretrained=False).load_state(
            checkpoint
        )


def test_legacy_checkpoint_is_accepted_only_with_complete_explicit_config(tmp_path):
    model = PatchCore(backbone=FirstChannelBackbone(), pretrained=False)
    model.memory_bank = torch.tensor([[0.0], [1.0]])
    model.fitted = True
    versioned = tmp_path / "versioned.pt"
    model.save_checkpoint(versioned)
    payload = torch.load(versioned, weights_only=True)
    payload.pop("checkpoint_format_version")
    payload.pop(CHECKPOINT_METADATA_KEY)
    config = payload["metadata"]["config"]
    config["backbone"] = config.pop("backbone_name")
    config.pop("feature_dim")
    legacy = tmp_path / "legacy.pt"
    torch.save(payload, legacy)
    restored = PatchCore(backbone=FirstChannelBackbone(), pretrained=False)

    result = restored.load_state(legacy)
    assert result["legacy_checkpoint"] is True
    assert result["checkpoint_format_version"] == 1
    assert torch.equal(restored.memory_bank, model.memory_bank)

    config.pop("patch_stride")
    torch.save(payload, legacy)
    with pytest.raises(ValueError, match="Legacy PatchCore checkpoint is incomplete"):
        PatchCore(backbone=FirstChannelBackbone(), pretrained=False).load_state(legacy)


def test_diagnostics_are_optional_and_json_safe():
    model = PatchCore(
        backbone=IdentityMapBackbone(),
        diagnostics_enabled=False,
        smoothing_sigma=0,
    )
    model.memory_bank = torch.zeros(1, 1)
    model.fitted = True
    model.predict(torch.ones(1, 3, 8, 8))
    assert model.last_prediction_diagnostics is None
    assert model.diagnostics_snapshot() == {"schema_version": 1}


@pytest.mark.parametrize("non_finite", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_per_image_diagnostics_export_as_strict_json(non_finite):
    import json

    model = PatchCore(
        backbone=FirstChannelBackbone(),
        pretrained=False,
        diagnostics_enabled=True,
        smoothing_sigma=0,
    )
    model.memory_bank = torch.zeros(1, 1)
    model.fitted = True
    model.predict(torch.full((1, 3, 2, 2), non_finite))

    diagnostic = model.last_prediction_diagnostics[0]
    encoded = serialize_diagnostic_json({"rows": [diagnostic]})
    restored = json.loads(encoded)

    assert restored["rows"][0]["image_max_score"] is None
    assert restored["rows"][0]["anomaly_map"]["non_finite_count"] == 4
    assert model.diagnostics_snapshot()["inference"]["numerical_failure_count"] > 0
    json.dumps(model.diagnostics_snapshot(), allow_nan=False)
    # These mirror the training metadata and evaluation per-image export shapes.
    json.loads(
        serialize_diagnostic_json(
            {"patchcore_diagnostics": model.diagnostics_snapshot()}
        )
    )


def test_diagnostic_sanitizer_handles_nested_numpy_and_tensor_values():
    import json

    source = {
        "finite": 1.25,
        "nested": [
            np.float32(2.5),
            np.int64(7),
            torch.tensor(3.75),
            {"nan": np.float64(np.nan), "positive": torch.tensor(float("inf"))},
            -float("inf"),
        ],
    }

    result = sanitize_diagnostic_value(source)

    assert result == {
        "finite": 1.25,
        "nested": [2.5, 7, 3.75, {"nan": None, "positive": None}, None],
    }
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_aggregate_diagnostics_snapshot_is_strict_json_and_preserves_counters():
    import json

    model = PatchCore(backbone=FirstChannelBackbone(), diagnostics_enabled=True)
    model._diagnostics["synthetic"] = {
        "values": [float("nan"), float("inf"), -float("inf"), 4.0],
        "invalid_count": 3,
    }

    result = model.diagnostics_snapshot()

    assert result["synthetic"] == {
        "values": [None, None, None, 4.0],
        "invalid_count": 3,
    }
    assert json.loads(serialize_diagnostic_json(result)) == result


def test_diagnostics_disabled_snapshot_remains_unchanged():
    model = PatchCore(backbone=FirstChannelBackbone(), diagnostics_enabled=False)
    before = model.diagnostics_snapshot()

    assert before == {"schema_version": 1}
    assert model.last_prediction_diagnostics is None


def test_fit_and_prediction_diagnostics_are_structured_and_reproducible():
    batches = [_image_batch(0), _image_batch(100)]
    model = PatchCore(
        backbone=FirstChannelBackbone(),
        coreset_ratio=0.5,
        max_memory_bank=4,
        max_candidates=8,
        patch_stride=1,
        query_chunk_size=3,
        smoothing_sigma=1,
        seed=12,
        diagnostics_enabled=True,
    )
    model.fit(batches, authorization=issue_synthetic_test_authorization())
    fit = model.diagnostics_snapshot()["fit"]
    assert fit["candidate_collection"]["total_observed"] == 32
    assert fit["candidate_collection"]["retained"] == 8
    assert fit["candidate_collection"]["sampling_method"].startswith("seeded_random")
    assert fit["coreset"]["memory_bank_size"] == 4
    assert fit["coreset"]["coverage_nearest_distance"]["finite_count"] == 8
    assert len(fit["coreset"]["selected_stream_indices"]) == 4

    model.predict(torch.ones(2, 3, 8, 8))
    snapshot = model.diagnostics_snapshot()["inference"]
    assert snapshot["query_count"] == 128
    assert snapshot["memory_bank_size"] == 4
    assert snapshot["query_chunk_size"] == 3
    assert snapshot["nearest_neighbor_distance"]["finite_count"] == 128
    assert snapshot["numerical_failure_count"] == 0
    assert snapshot["map_dimensions"] == [8, 8]
    assert len(snapshot["per_image"]) == 2
    assert snapshot["per_image"][0]["image_max_score"] >= 0

    # Snapshot serialization contains no tensor payload and is stable on repeat.
    import json

    assert (
        json.loads(serialize_diagnostic_json(model.diagnostics_snapshot()))
        == model.diagnostics_snapshot()
    )


def test_enabling_diagnostics_does_not_change_synthetic_predictions():
    image = _image_batch(2)["image"]
    outputs = []
    for enabled in (False, True):
        model = PatchCore(
            backbone=FirstChannelBackbone(),
            coreset_ratio=0.5,
            max_memory_bank=4,
            max_candidates=8,
            patch_stride=1,
            smoothing_sigma=1,
            seed=6,
            diagnostics_enabled=enabled,
        )
        model.fit(
            [_image_batch(0), _image_batch(100)],
            authorization=issue_synthetic_test_authorization(),
        )
        outputs.append(model.predict(image))

    assert torch.equal(outputs[0].anomaly_map, outputs[1].anomaly_map)
    assert torch.equal(outputs[0].image_score, outputs[1].image_score)
