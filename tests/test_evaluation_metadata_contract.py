"""Synthetic tests for the shared evaluation metadata envelope."""

from __future__ import annotations

import json

import pytest
import torch

from industrialguard.evaluation.metadata_contract import (
    EVALUATION_METADATA_SCHEMA_VERSION,
    adapt_efficientad_metadata,
    adapt_padim_metadata,
    adapt_patchcore_metadata,
    build_evaluation_metadata,
    serialize_evaluation_metadata,
)
from industrialguard.evaluation.runner import evaluate_model
from industrialguard.models.base import AnomalyOutput
from tests.governance_fixtures import issue_synthetic_test_authorization


class MetadataOnlyModel:
    def __init__(self, name, config):
        self.model_name = name
        self.config = config
        self.predict_calls = 0

    def metadata(self):
        return {"model": self.model_name, "config": self.config, "fitted": True}

    def predict(self, images):
        self.predict_calls += 1
        raise AssertionError("metadata construction must not run inference")


def test_padim_and_patchcore_adapters_map_only_known_fields():
    shape = (3, 128, 160)
    padim_backbone, padim_preprocessing = adapt_padim_metadata(
        {"backbone": "resnet18", "feature_dim": 50}, shape
    )
    patchcore_backbone, patchcore_preprocessing = adapt_patchcore_metadata(
        {"backbone_name": "wide_resnet50_2", "coreset_ratio": 0.1}, shape
    )

    assert padim_backbone == "resnet18"
    assert patchcore_backbone == "wide_resnet50_2"
    assert padim_preprocessing["resize"]["height"] == 128
    assert padim_preprocessing["resize"]["width"] == 160
    assert patchcore_preprocessing["normalization"]["mean"] == [0.485, 0.456, 0.406]
    assert adapt_padim_metadata({}, None) == (None, None)


def test_efficientad_adapter_preserves_internal_calibration_separately():
    calibration = {
        "method": "normal_validation_pixel_map_quantiles",
        "fingerprint": "a" * 64,
        "quantile_values": {"student_teacher": {"lower": 1.0, "upper": 4.0}},
    }
    backbone, preprocessing, internal = adapt_efficientad_metadata(
        {"preprocessing": {"color": "RGB"}, "map_calibration": calibration},
        (3, 256, 256),
    )
    assert backbone is None
    assert preprocessing == {"color": "RGB"}
    assert internal == calibration


@pytest.mark.parametrize("model_name", ["padim", "patchcore", "efficientad"])
def test_canonical_metadata_serialization_is_stable_and_does_not_predict(model_name):
    config = {
        "model_version": "1",
        "backbone": "resnet18",
        "backbone_name": "resnet18",
        "model_size": "small",
        "preprocessing": {"input_color_space": "RGB"},
        "map_calibration": {"method": "normal-only", "fingerprint": "b" * 64},
    }
    model = MetadataOnlyModel(model_name, config)
    thresholds = {
        "fixture": {
            "image": 1.25,
            "pixel": 2.5,
            "selection": "normal_quantile",
            "quantile": 0.995,
            "mad_multiplier": None,
            "validation_image_curve": [{"threshold": 0.0}],
        }
    }
    provenance = {
        "source_commit_sha": "c" * 40,
        "source_worktree_dirty": True,
        "package_sha256": "d" * 64,
        "ignored_extra": "not copied",
    }
    built = build_evaluation_metadata(
        model,
        input_shape=(3, 256, 256),
        thresholds=thresholds,
        threshold_source="normal validation only",
        provenance=provenance,
    )
    first = serialize_evaluation_metadata(built)
    second = serialize_evaluation_metadata(built)
    payload = json.loads(first)

    assert first == second
    assert payload["schema_version"] == EVALUATION_METADATA_SCHEMA_VERSION
    assert payload["model_name"] == model_name
    assert payload["model_config"] == config
    assert payload["evaluation_thresholds"]["fixture"]["image"] == {
        "value": 1.25,
        "method": "normal_quantile",
        "source": "normal validation only",
        "quantile": 0.995,
        "mad_multiplier": None,
    }
    assert "validation_image_curve" not in payload["evaluation_thresholds"]["fixture"]
    assert payload["source_revision"] == "c" * 40
    assert payload["source_dirty"] is True
    assert payload["package_fingerprint"] == "d" * 64
    assert payload["dataset_fingerprint"] is None
    assert model.predict_calls == 0
    if model_name == "efficientad":
        assert payload["internal_calibration"] == config["map_calibration"]
        assert payload["evaluation_thresholds"]["fixture"]["image"]["value"] != 1.0


def test_missing_optional_metadata_is_null_and_strict_json_rejects_nonfinite():
    model = MetadataOnlyModel("padim", {})
    metadata = build_evaluation_metadata(
        model,
        input_shape=None,
        thresholds={},
        provenance={},
    )
    value = metadata.to_dict()
    assert value["model_version"] is None
    assert value["backbone"] is None
    assert value["preprocessing"] is None
    assert value["internal_calibration"] is None
    assert value["source_revision"] is None
    assert value["source_dirty"] is None
    assert value["package_fingerprint"] is None
    assert value["dataset_fingerprint"] is None

    model.config["bad"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        build_evaluation_metadata(
            model, input_shape=None, thresholds={}, provenance=None
        )


def test_anomaly_output_type_and_fields_remain_unchanged():
    score = torch.tensor([0.5])
    anomaly_map = torch.zeros(1, 1, 2, 2)
    output = AnomalyOutput(score, anomaly_map)
    assert output.image_score is score
    assert output.anomaly_map is anomaly_map


def test_evaluation_report_includes_metadata_without_extra_inference():
    class EvalModel(MetadataOnlyModel):
        def __init__(self):
            super().__init__("padim", {"backbone": "resnet18", "model_version": "1"})

        def eval(self):
            return self

        def predict(self, images):
            self.predict_calls += 1
            maps = images[:, :1]
            return AnomalyOutput(maps.flatten(1).amax(1), maps)

    def batch(labels, values):
        images = (
            torch.tensor(values, dtype=torch.float32)
            .view(-1, 1, 1, 1)
            .expand(-1, 3, 2, 2)
        )
        return {
            "image": images,
            "mask": torch.tensor(labels, dtype=torch.float32)
            .view(-1, 1, 1, 1)
            .expand(-1, 1, 2, 2),
            "label": torch.tensor(labels, dtype=torch.long),
            "category": ["fixture"] * len(labels),
            "sample_id": [f"sample-{index}" for index in range(len(labels))],
        }

    class DataModule:
        dataset_name = "synthetic"
        categories = ("fixture",)
        batch_size = 2
        authorization = issue_synthetic_test_authorization()

        def val_dataloader(self):
            return [batch([0, 0], [0.1, 0.2])]

        def test_dataloader(self):
            return [batch([0, 1], [0.15, 0.8])]

    model = EvalModel()
    report = evaluate_model(
        model,
        DataModule(),
        threshold_method="normal_quantile",
        threshold_quantile=0.5,
    )
    metadata = report["evaluation_metadata"]
    assert metadata["model_name"] == "padim"
    assert metadata["input_shape"] == [3, 2, 2]
    assert metadata["backbone"] == "resnet18"
    assert metadata["evaluation_thresholds"]["fixture"]["image"][
        "value"
    ] == pytest.approx(0.15)
    assert metadata["internal_calibration"] is None
    # 1 validation + 1 test collection + 23 existing runtime-profile calls.
    assert model.predict_calls == 25
    assert report["per_category"][0]["test_images"] == 2


def test_invalid_provenance_hashes_remain_unknown():
    model = MetadataOnlyModel("padim", {})
    metadata = build_evaluation_metadata(
        model,
        input_shape=(3, 8, 8),
        thresholds={},
        provenance={
            "source_commit_sha": "not-a-revision",
            "source_worktree_dirty": "false",
            "package_sha256": "secret-like-invalid-value",
        },
        dataset_fingerprint="not-a-sha256",
    ).to_dict()
    assert metadata["source_revision"] is None
    assert metadata["source_dirty"] is None
    assert metadata["package_fingerprint"] is None
    assert metadata["dataset_fingerprint"] is None
