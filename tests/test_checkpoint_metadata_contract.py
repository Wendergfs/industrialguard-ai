"""Synthetic regression tests for shared checkpoint metadata envelopes."""

from __future__ import annotations

import json

import pytest

from industrialguard.models.checkpoint_metadata import (
    CHECKPOINT_METADATA_SCHEMA_NAME,
    CHECKPOINT_METADATA_SCHEMA_VERSION,
    build_checkpoint_metadata,
    serialize_checkpoint_metadata,
    validate_checkpoint_metadata,
)


@pytest.mark.parametrize(
    ("model_name", "configuration", "backbone"),
    [
        ("padim", {"backbone": "resnet18", "pretrained": True}, "resnet18"),
        (
            "patchcore",
            {"backbone_name": "wide_resnet50_2", "pretrained": False},
            "wide_resnet50_2",
        ),
        (
            "efficientad",
            {
                "architecture": "anomalib.EfficientAdModel",
                "input_resolution": 256,
                "preprocessing": {"color": "RGB"},
                "map_calibration": {"method": "synthetic-normal-only"},
                "teacher_checkpoint_sha256": "a" * 64,
            },
            None,
        ),
    ],
)
def test_shared_checkpoint_envelope_round_trip_is_deterministic(
    model_name, configuration, backbone
):
    metadata = build_checkpoint_metadata(model_name, configuration)
    encoded = serialize_checkpoint_metadata(metadata)
    restored = json.loads(encoded)

    assert serialize_checkpoint_metadata(restored) == encoded
    assert restored["schema_name"] == CHECKPOINT_METADATA_SCHEMA_NAME
    assert restored["schema_version"] == CHECKPOINT_METADATA_SCHEMA_VERSION
    assert restored["model_name"] == model_name
    assert restored["backbone_name"] == backbone
    assert restored["configuration"] == configuration
    assert restored["source_provenance"] is None
    assert restored["created_at"] is None
    assert (
        validate_checkpoint_metadata(
            restored, model_name=model_name, configuration=configuration
        )
        == restored
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_name", "other.schema", "schema_name"),
        ("schema_version", 999, "schema_version"),
        ("model_name", "padim", "model_name"),
        ("backbone_name", "other-backbone", "backbone_name"),
        ("input_resolution", 512, "input_resolution"),
        ("preprocessing", {"color": "BGR"}, "preprocessing"),
        ("calibration", {"method": "wrong"}, "calibration"),
    ],
)
def test_contradictory_checkpoint_envelope_fails_closed(field, value, message):
    config = {
        "backbone_name": "resnet18",
        "input_resolution": 256,
        "preprocessing": {"color": "RGB"},
        "calibration": {"method": "normal-only"},
    }
    metadata = build_checkpoint_metadata("patchcore", config)
    metadata[field] = value
    with pytest.raises((ValueError, TypeError), match=message):
        validate_checkpoint_metadata(
            metadata, model_name="patchcore", configuration=config
        )


@pytest.mark.parametrize(
    "configuration",
    [
        {"smoothing_sigma": float("nan")},
        {"api_token": "synthetic-secret-placeholder"},
        {"cache_path": r"C:\Users\private\cache"},
    ],
)
def test_nonfinite_credentials_and_absolute_paths_are_not_serialized(configuration):
    with pytest.raises(ValueError):
        build_checkpoint_metadata("padim", configuration)
