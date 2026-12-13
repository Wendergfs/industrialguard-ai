"""Synthetic tests for immutable collection-scoped diagnostic snapshots."""

from __future__ import annotations

import json

import pytest

from industrialguard.evaluation.collection_snapshot import (
    COLLECTION_SNAPSHOT_SCHEMA_NAME,
    COLLECTION_SNAPSHOT_SCHEMA_VERSION,
    CollectionSnapshot,
    build_collection_snapshot,
)


def _record(sample_id, score, prediction=0, diagnostic=None, non_finite=0):
    return {
        "schema_version": 1,
        "sample_id": sample_id,
        "model_name": "padim",
        "image_score": score,
        "prediction": prediction,
        "input_shape": [3, 32, 32],
        "anomaly_map_shape": [32, 32],
        "thresholds": {
            "image": {
                "value": 0.5,
                "source": "normal validation only",
                "scope": "image",
            },
            "pixel": {
                "value": 0.8,
                "source": "normal validation only",
                "scope": "pixel",
            },
        },
        "ground_truth_available": True,
        "diagnostic_metadata": diagnostic,
        "non_finite_count": non_finite,
    }


def _build(records):
    return build_collection_snapshot(
        records,
        dataset="synthetic",
        category="fixture",
        split="test",
        model_name="padim",
        model_version="1",
        provenance={"source_revision": None, "dataset_fingerprint": None},
    )


def test_snapshot_aggregates_records_and_preserves_missing_values():
    snapshot = _build(
        [
            _record("sample-a", 0.25, 0, {"padim": {"map_mean": 0.1}}),
            _record(None, None, None, {"padim": {"map_mean": 0.3}}, non_finite=1),
            _record("sample-a", 0.75, 1, {"padim": {"map_mean": None}}),
        ]
    ).to_dict()

    assert snapshot["schema_name"] == COLLECTION_SNAPSHOT_SCHEMA_NAME
    assert snapshot["schema_version"] == COLLECTION_SNAPSHOT_SCHEMA_VERSION
    assert snapshot["sample_count"] == 3
    assert snapshot["sample_id_counts"] == {
        "present": 2,
        "missing": 1,
        "duplicate_records": 1,
    }
    assert snapshot["diagnostic_namespaces"] == ["padim"]
    assert snapshot["aggregate"]["image_level"]["image_score"] == {
        "count": 2,
        "missing_count": 1,
        "min": 0.25,
        "max": 0.75,
        "mean": 0.5,
    }
    assert snapshot["aggregate"]["image_level"]["prediction_counts"] == {
        "0": 1,
        "1": 1,
        "unavailable": 1,
    }
    assert snapshot["aggregate"]["pixel_level"]["anomaly_map_shape_counts"] == {
        "32x32": 3
    }
    assert snapshot["non_finite_value_count"] == 1
    assert snapshot["provenance_references"]["source_revision"] is None
    assert snapshot["creation_metadata"]["created_at_utc"] is None
    assert snapshot["records"][1]["sample_id"] is None


def test_empty_snapshot_is_explicit_and_deterministic():
    first, second = _build([]), _build([])
    assert first.serialize() == second.serialize()
    payload = first.to_dict()
    assert payload["sample_count"] == 0
    assert payload["records"] == []
    assert payload["sample_id_counts"] == {
        "present": 0,
        "missing": 0,
        "duplicate_records": 0,
    }
    assert payload["aggregate"]["image_level"]["image_score"]["mean"] is None


def test_snapshot_isolated_from_caller_mutation_and_later_inference():
    model_last_prediction = {"score": 0.25}
    record = _record("sample-1", 0.25, diagnostic={"padim": model_last_prediction})
    snapshot = _build([record])
    frozen_content = snapshot.serialize()

    # Simulate a later prediction, visualization, and mutation of returned views.
    model_last_prediction["score"] = 99.0
    view = snapshot.to_dict()
    view["records"][0]["image_score"] = 100.0

    assert snapshot.serialize() == frozen_content
    assert snapshot.to_dict()["records"][0]["diagnostic_metadata"]["padim"] == {
        "score": 0.25
    }


def test_fingerprint_and_aggregates_are_independent_of_input_order():
    records = [_record("a", 0.2), _record("b", 0.8)]
    forward, reverse = (
        _build(records).to_dict(),
        _build(list(reversed(records))).to_dict(),
    )
    assert (
        forward["collection_fingerprint_sha256"]
        == reverse["collection_fingerprint_sha256"]
    )
    assert forward["aggregate"] == reverse["aggregate"]
    # Record order remains the actual evaluator order in the serialized snapshot.
    assert [row["sample_id"] for row in forward["records"]] == ["a", "b"]
    assert [row["sample_id"] for row in reverse["records"]] == ["b", "a"]


def test_snapshot_json_round_trip_is_strict_and_stable():
    snapshot = _build([_record("sample-1", 0.4)])
    decoded = CollectionSnapshot.deserialize(snapshot.serialize())
    assert decoded.serialize() == snapshot.serialize()
    with pytest.raises(ValueError, match="strict JSON"):
        CollectionSnapshot.deserialize('{"x": NaN}')
    with pytest.raises(ValueError, match="schema_version"):
        CollectionSnapshot.deserialize(
            json.dumps(
                {"schema_name": COLLECTION_SNAPSHOT_SCHEMA_NAME, "schema_version": 999}
            )
        )


def test_mixed_models_and_invalid_records_fail_closed():
    with pytest.raises(ValueError, match="mixed model identities"):
        _build([_record("a", 1.0), {**_record("b", 2.0), "model_name": "patchcore"}])
    with pytest.raises(ValueError, match="unsupported schema"):
        _build([{**_record("a", 1.0), "schema_version": 2}])
