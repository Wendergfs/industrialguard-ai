"""Synthetic regression tests for canonical per-image evaluation records."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from industrialguard.evaluation.diagnostic_contract import (
    PER_IMAGE_DIAGNOSTIC_SCHEMA_VERSION,
    build_per_image_diagnostic,
    serialize_per_image_diagnostic,
)
from industrialguard.evaluation.runner import evaluate_model
from industrialguard.models.base import AnomalyOutput
from tests.governance_fixtures import issue_synthetic_test_authorization


@pytest.mark.parametrize("model_name", ["padim", "patchcore", "efficientad"])
def test_model_adapters_preserve_native_diagnostics(model_name):
    native = {"numerically_valid": True, "component": {"mean": 0.25}}
    record = build_per_image_diagnostic(
        model_name=model_name,
        sample_id="synthetic-1",
        image_score=np.float32(0.75),
        input_shape=(3, 32, 48),
        anomaly_map_shape=(32, 48),
        thresholds={"image": 0.5, "pixel": 0.9, "selection": "normal_quantile"},
        threshold_source="normal validation only",
        ground_truth_available=True,
        model_diagnostic=native,
    )

    payload = record.to_dict()
    assert payload["schema_version"] == PER_IMAGE_DIAGNOSTIC_SCHEMA_VERSION
    assert payload["diagnostic_metadata"] == {model_name: native}
    assert payload["prediction"] == 1
    assert payload["image_score"] == pytest.approx(0.75)


def test_missing_identity_and_thresholds_remain_explicitly_unknown():
    record = build_per_image_diagnostic(
        model_name="padim",
        sample_id=None,
        image_score=0.2,
        input_shape=None,
        anomaly_map_shape=(8, 8),
        thresholds=None,
        threshold_source=None,
        ground_truth_available=False,
    ).to_dict()

    assert record["sample_id"] is None
    assert record["prediction"] is None
    assert record["input_shape"] is None
    assert record["ground_truth_available"] is False
    assert record["diagnostic_metadata"] is None
    assert record["thresholds"] == {
        "image": {"value": None, "source": None, "scope": "image", "method": None},
        "pixel": {"value": None, "source": None, "scope": "pixel", "method": None},
    }


def test_image_and_pixel_thresholds_keep_distinct_scopes_and_source():
    record = build_per_image_diagnostic(
        model_name="patchcore",
        sample_id="id-1",
        image_score=0.3,
        input_shape=(3, 16, 16),
        anomaly_map_shape=(16, 16),
        thresholds={"image": 0.2, "pixel": 0.7, "selection": "mad"},
        threshold_source="normal validation only",
        ground_truth_available=True,
    ).to_dict()

    assert record["thresholds"]["image"] == {
        "value": 0.2,
        "source": "normal validation only",
        "scope": "image",
        "method": "mad",
    }
    assert record["thresholds"]["pixel"] == {
        "value": 0.7,
        "source": "normal validation only",
        "scope": "pixel",
        "method": "mad",
    }


@pytest.mark.parametrize(
    ("score", "expected_count"),
    [(float("nan"), 1), (float("inf"), 1), (float("-inf"), 1)],
)
def test_non_finite_values_become_null_and_are_counted(score, expected_count):
    record = build_per_image_diagnostic(
        model_name="efficientad",
        sample_id="id-2",
        image_score=score,
        input_shape=(3, 8, 8),
        anomaly_map_shape=(8, 8),
        thresholds={"image": 0.5, "pixel": 0.8},
        threshold_source="normal validation only",
        ground_truth_available=True,
        model_diagnostic={"score_summary": {"mean": np.float64(float("nan"))}},
    )
    payload = json.loads(serialize_per_image_diagnostic(record))

    assert payload["image_score"] is None
    assert payload["prediction"] is None
    assert (
        payload["diagnostic_metadata"]["efficientad"]["score_summary"]["mean"] is None
    )
    assert payload["non_finite_count"] == expected_count + 1
    assert "NaN" not in serialize_per_image_diagnostic(record)
    assert "Infinity" not in serialize_per_image_diagnostic(record)


def test_non_finite_threshold_is_null_and_counted():
    record = build_per_image_diagnostic(
        model_name="padim",
        sample_id="id-3",
        image_score=0.5,
        input_shape=(3, 8, 8),
        anomaly_map_shape=(8, 8),
        thresholds={"image": float("inf"), "pixel": 0.8},
        threshold_source="unknown",
        ground_truth_available=True,
    ).to_dict()
    assert record["thresholds"]["image"]["value"] is None
    assert record["prediction"] is None
    assert record["non_finite_count"] == 1


def test_serialization_is_deterministic_and_rejects_raw_image_or_map_payloads():
    common = {
        "model_name": "padim",
        "sample_id": "stable-id",
        "image_score": torch.tensor(0.125),
        "input_shape": (3, 8, 8),
        "anomaly_map_shape": (8, 8),
        "thresholds": {"image": 0.1, "pixel": 0.2},
        "threshold_source": "normal validation only",
        "ground_truth_available": True,
        "model_diagnostic": {"summary": {"min": 0.0, "max": 1.0}},
    }
    record = build_per_image_diagnostic(**common)
    assert serialize_per_image_diagnostic(record) == serialize_per_image_diagnostic(
        record
    )
    with pytest.raises(ValueError, match="raw 'image'"):
        build_per_image_diagnostic(
            **{**common, "model_diagnostic": {"image": "synthetic-pixels"}}
        )
    with pytest.raises(ValueError, match="full anomaly maps"):
        build_per_image_diagnostic(
            **{**common, "model_diagnostic": {"map_values": np.zeros((2, 2))}}
        )
    with pytest.raises(ValueError, match="full anomaly maps"):
        build_per_image_diagnostic(
            **{**common, "model_diagnostic": {"anomaly_map": [[0.0, 1.0]]}}
        )
    with pytest.raises(ValueError, match="credential fields"):
        build_per_image_diagnostic(
            **{**common, "model_diagnostic": {"api_token": "synthetic-placeholder"}}
        )
    with pytest.raises(ValueError, match="absolute local paths"):
        build_per_image_diagnostic(
            **{**common, "model_diagnostic": {"source": r"C:\Users\local\private"}}
        )
    with pytest.raises(ValueError, match="input_shape"):
        build_per_image_diagnostic(**{**common, "input_shape": (3, 0, 8)})


def test_efficientad_last_inference_snapshot_is_not_an_evaluation_record():
    with pytest.raises(ValueError, match="not evaluation collection records"):
        build_per_image_diagnostic(
            model_name="efficientad",
            sample_id=None,
            image_score=0.1,
            input_shape=(3, 8, 8),
            anomaly_map_shape=(8, 8),
            thresholds=None,
            threshold_source=None,
            ground_truth_available=False,
            model_diagnostic={
                "schema": "industrialguard.efficientad.diagnostics",
                "snapshot_scope": {"kind": "last_inference_call"},
            },
        )


def test_mapping_serializer_rejects_forged_raw_diagnostic_payloads():
    record = build_per_image_diagnostic(
        model_name="padim",
        sample_id="safe-id",
        image_score=0.3,
        input_shape=(3, 8, 8),
        anomaly_map_shape=(8, 8),
        thresholds=None,
        threshold_source=None,
        ground_truth_available=False,
    ).to_dict()
    record["diagnostic_metadata"] = {"padim": {"raw_image": [1, 2, 3]}}
    with pytest.raises(ValueError, match="raw 'raw_image'"):
        serialize_per_image_diagnostic(record)


def test_runner_adds_canonical_record_without_changing_legacy_identity_or_inference():
    def batch(labels, scores, sample_ids_marker=True):
        images = (
            torch.tensor(scores, dtype=torch.float32)
            .view(-1, 1, 1, 1)
            .expand(-1, 3, 2, 2)
        )
        value = {
            "image": images,
            "mask": torch.tensor(labels, dtype=torch.float32)
            .view(-1, 1, 1, 1)
            .expand(-1, 1, 2, 2),
            "label": torch.tensor(labels, dtype=torch.long),
            "category": ["fixture"] * len(labels),
        }
        if sample_ids_marker:
            value["sample_id"] = [f"id-{index}" for index in range(len(labels))]
        return value

    class Model:
        model_name = "efficientad"
        diagnostics_enabled = True

        def __init__(self):
            self.predict_calls = 0
            self.last_prediction_diagnostics = None

        def eval(self):
            return self

        def metadata(self):
            return {"model": self.model_name, "config": {}}

        def diagnostics_snapshot(self):
            raise AssertionError("runner must not consume last-inference snapshots")

        def predict(self, images, sample_ids=None):
            self.predict_calls += 1
            anomaly_map = images[:, :1]
            self.last_prediction_diagnostics = [
                {
                    "sample_id": sample_ids[index] if sample_ids else None,
                    "numerically_valid": True,
                    "smoothed_map": {"mean": float(anomaly_map[index].mean())},
                    "diagnostic_record": {"spoofed": True},
                }
                for index in range(len(images))
            ]
            return AnomalyOutput(anomaly_map.flatten(1).amax(1), anomaly_map)

    class DataModule:
        dataset_name = "synthetic"
        categories = ("fixture",)
        batch_size = 2
        authorization = issue_synthetic_test_authorization()

        def val_dataloader(self):
            return [batch([0, 0], [0.1, 0.2])]

        def test_dataloader(self):
            return [batch([0, 1], [0.15, 0.8], sample_ids_marker=False)]

    model = Model()
    report = evaluate_model(
        model, DataModule(), threshold_method="normal_quantile", threshold_quantile=0.5
    )
    rows = report["per_category"][0]["per_image"]

    # EfficientAD's native diagnostic row has always supplied this legacy field.
    assert rows[0]["sample_id"] is None
    assert rows[0]["diagnostic_record"]["sample_id"] is None
    assert rows[0]["diagnostic_record"]["schema_version"] == 1
    assert rows[0]["diagnostic_record"]["ground_truth_available"] is True
    adapted = rows[0]["diagnostic_record"]["diagnostic_metadata"]["efficientad"]
    assert adapted["sample_id"] is None
    assert adapted["numerically_valid"] is True
    assert adapted["smoothed_map"]["mean"] == pytest.approx(0.15)
    assert model.predict_calls == 25  # unchanged validation, test and runtime passes
    snapshot_before = json.dumps(
        report["per_category"][0]["diagnostic_snapshot"], sort_keys=True
    )
    model.predict(torch.full((1, 3, 2, 2), 12.0), sample_ids=["later-visualization"])
    assert (
        json.dumps(report["per_category"][0]["diagnostic_snapshot"], sort_keys=True)
        == snapshot_before
    )
