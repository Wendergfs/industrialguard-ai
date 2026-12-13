"""Synthetic regression coverage for Phase 11 calibration and explanation logic."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from industrialguard.anomaly.calibration import (
    ScoreCalibration,
    fit_global_score_calibration,
    fit_score_calibration,
    load_calibration,
    save_calibration,
)
from industrialguard.anomaly.postprocessing import (
    classify_with_uncertainty,
    extract_regions,
    fuse_maps,
    predict_multiscale,
)
from industrialguard.api.config import APISettings
from industrialguard.api.inference.base import InferenceInput
from industrialguard.api.inference.torch_provider import Phase11InferenceProvider

_DIGEST = "a" * 64


def _calibration(
    *,
    model: str = "padim",
    category: str = "bracket_black",
    scale: tuple[float, ...] = (1.0,),
) -> ScoreCalibration:
    return fit_score_calibration(
        model_name=model,
        category=category,
        image_scores=[1, 2, 3, 4, 5],
        anomaly_maps=[
            np.full((4, 4), value, dtype=np.float32) for value in range(1, 6)
        ],
        sample_ids=[f"normal-{index}" for index in range(5)],
        quantile=0.8,
        dataset_fingerprint=_DIGEST,
        archive_sha256=_DIGEST,
        inference_scales=scale,
    )


def test_calibration_is_category_specific_robust_and_round_trips_strict_json(
    tmp_path: Path,
):
    calibration = _calibration()
    assert calibration.image_scale_method == "median_mad"
    assert calibration.normalize_image(3.0) == 0.0
    assert calibration.image_threshold_raw == pytest.approx(4.2)
    target = tmp_path / "calibration.json"
    save_calibration(calibration, target)
    assert load_calibration(target) == calibration
    with pytest.raises(FileExistsError):
        save_calibration(calibration, target)
    target.write_text(
        target.read_text(encoding="utf-8").replace("4.2", "NaN"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Non-standard JSON"):
        load_calibration(target)


def test_calibration_rejects_small_nonfinite_and_duplicate_samples():
    with pytest.raises(ValueError, match="five"):
        fit_score_calibration(
            model_name="padim",
            category="x",
            image_scores=[1, 2],
            anomaly_maps=[np.ones((2, 2))] * 2,
            sample_ids=["a", "b"],
            quantile=0.9,
            dataset_fingerprint=_DIGEST,
            archive_sha256=_DIGEST,
        )
    with pytest.raises(ValueError, match="finite"):
        fit_score_calibration(
            model_name="padim",
            category="x",
            image_scores=[1, 2, 3, 4, np.nan],
            anomaly_maps=[np.ones((2, 2))] * 5,
            sample_ids=list("abcde"),
            quantile=0.9,
            dataset_fingerprint=_DIGEST,
            archive_sha256=_DIGEST,
        )
    with pytest.raises(ValueError, match="unique"):
        fit_score_calibration(
            model_name="padim",
            category="x",
            image_scores=[1, 2, 3, 4, 5],
            anomaly_maps=[np.ones((2, 2))] * 5,
            sample_ids=["a"] * 5,
            quantile=0.9,
            dataset_fingerprint=_DIGEST,
            archive_sha256=_DIGEST,
        )


def test_global_calibration_pools_only_explicit_normal_records():
    global_calibration = fit_global_score_calibration(
        model_name="padim",
        category_data={
            "a": (
                [1, 2, 3, 4, 5],
                [np.ones((2, 2), dtype=np.float32)] * 5,
                list("abcde"),
            ),
            "b": (
                [2, 3, 4, 5, 6],
                [np.full((2, 2), 2, dtype=np.float32)] * 5,
                list("fghij"),
            ),
        },
        quantile=0.9,
        dataset_fingerprint=_DIGEST,
        archive_sha256=_DIGEST,
    )
    assert global_calibration.category == "__global__"
    assert global_calibration.sample_count == 10


class _SyntheticModel:
    def __init__(self):
        self.shapes: list[tuple[int, int]] = []

    def predict(self, images: torch.Tensor):
        from industrialguard.models.base import AnomalyOutput

        self.shapes.append(tuple(images.shape[-2:]))
        anomaly_map = images[:, :1].mean(dim=1, keepdim=True)
        return AnomalyOutput(anomaly_map.flatten(1).amax(1), anomaly_map)


def test_multiscale_runs_fixed_input_shape_and_returns_aligned_map():
    model = _SyntheticModel()
    image = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8).repeat(1, 3, 1, 1)
    output = predict_multiscale(model, image, scales=(0.75, 1.0, 1.25))
    assert model.shapes == [(8, 8)] * 3
    assert tuple(output.anomaly_map.shape) == (1, 1, 8, 8)
    assert torch.isfinite(output.anomaly_map).all()


def test_weighted_map_fusion_and_tiny_component_boxes():
    fused = fuse_maps((np.ones((5, 7)), np.full((5, 7), 3)), (0.25, 0.75))
    assert np.allclose(fused, 2.5)
    anomaly = np.zeros((8, 9), dtype=np.float32)
    anomaly[2, 3] = 2.0
    anomaly[5:7, 6:8] = 3.0
    regions = extract_regions(anomaly, pixel_threshold=1.0, minimum_area=1)
    assert [
        (item.x, item.y, item.width, item.height, item.area) for item in regions
    ] == [
        (3, 2, 1, 1, 1),
        (6, 5, 2, 2, 4),
    ]
    assert extract_regions(anomaly, pixel_threshold=1.0, minimum_area=2)[0].area == 4


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0.0, "NORMAL"), (0.5, "UNCERTAIN"), (1.0, "DEFECTIVE")],
)
def test_threshold_distance_uncertainty_is_not_probability(score: float, expected: str):
    decision, is_anomaly, uncertainty = classify_with_uncertainty(
        score, 0.5, margin=0.1
    )
    assert decision == expected
    assert is_anomaly is (score >= 0.5)
    assert "not a probability" in uncertainty["uncertainty_method"]


def test_provider_category_result_metadata_and_checkpoint_identity(
    tmp_path: Path, monkeypatch
):
    artifact_root = tmp_path / "artifacts"
    model_dir = artifact_root / "padim" / "bracket_black"
    model_dir.mkdir(parents=True)
    checkpoint = model_dir / "model.pt"
    checkpoint.write_bytes(b"synthetic checkpoint placeholder")
    import hashlib

    result = {
        "status": "completed",
        "category": "bracket_black",
        "performance": {
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        },
    }
    (model_dir / "results.json").write_text(json.dumps(result), encoding="utf-8")
    calibration_root = tmp_path / "calibrations"
    save_calibration(
        _calibration(), calibration_root / "single" / "padim" / "bracket_black.json"
    )
    settings = APISettings(
        inference_provider="padim",
        phase11_artifact_root=artifact_root,
        phase11_calibration_root=calibration_root,
        phase11_ensemble_config=Path("configs/inference/phase11_ensemble.json"),
        phase11_scales=(1.0,),
        phase11_uncertainty_margin=1.25,
    )
    provider = Phase11InferenceProvider(settings, model_kind="padim")
    assert provider.is_available()
    monkeypatch.setattr(
        provider,
        "_predict_one",
        lambda model_name, category, tensor: (
            3.0,
            np.full((8, 8), 5.0, dtype=np.float32),
        ),
    )
    prediction = provider.predict(
        InferenceInput(
            pixels=np.zeros((8, 8, 3), dtype=np.float32),
            width=8,
            height=8,
            metadata={"category": "bracket_black"},
        )
    )
    assert prediction.synthetic is False
    assert prediction.anomaly_map is not None
    assert prediction.anomaly_map_metadata["decision"] == "UNCERTAIN"
    assert prediction.anomaly_map_metadata["regions"]
    assert prediction.anomaly_map[0][0] == pytest.approx(
        _calibration().normalize_map(np.asarray([[5.0]], dtype=np.float32))[0, 0]
    )
    assert prediction.anomaly_map_metadata["score_space"].startswith(
        "robust normal-calibration z-score"
    )
