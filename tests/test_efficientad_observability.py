"""EfficientAD loss-observability and strict-JSON unit tests."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from industrialguard.models.efficientad import (
    EfficientAD,
    _loss_step_record,
    ensure_efficientad_diagnostic_paths_are_new,
    sanitize_efficientad_diagnostic,
    serialize_efficientad_diagnostics,
)


def test_loss_tracking_is_detached_and_does_not_change_gradients_or_updates():
    def update(track: bool):
        parameter = torch.nn.Parameter(torch.tensor(0.4))
        optimizer = torch.optim.SGD([parameter], lr=0.05)
        components = (
            parameter.square(),
            (parameter - 1.0).square(),
            0.5 * parameter.square(),
        )
        record = _loss_step_record(components, step=1, epoch=0) if track else None
        total = components[0] + components[1] + components[2]
        total.backward()
        gradient = parameter.grad.detach().clone()
        optimizer.step()
        return gradient, parameter.detach().clone(), record

    baseline_gradient, baseline_parameter, _ = update(False)
    tracked_gradient, tracked_parameter, record = update(True)
    assert torch.equal(baseline_gradient, tracked_gradient)
    assert torch.equal(baseline_parameter, tracked_parameter)
    assert record["step"] == 1 and record["epoch"] == 0
    assert all(isinstance(value, float) for value in record["components"].values())
    assert not any(isinstance(value, torch.Tensor) for value in record.values())


def test_loss_record_preserves_nonfinite_counters_without_nan_json_tokens():
    values = (
        torch.tensor(float("nan")),
        torch.tensor(float("inf")),
        torch.tensor(-2.0),
    )
    record = _loss_step_record(values, step=3, epoch=1)
    assert record["components"] == {
        "student_teacher": None,
        "autoencoder": None,
        "student_autoencoder": -2.0,
    }
    assert record["non_finite_components"] == ["student_teacher", "autoencoder"]
    serialized = serialize_efficientad_diagnostics(record)
    assert "NaN" not in serialized and "Infinity" not in serialized
    assert json.loads(serialized) == sanitize_efficientad_diagnostic(record)


def test_nested_numpy_and_tensor_values_are_sanitized_recursively():
    payload = {
        "nested": [
            {"finite": np.float32(1.25), "nan": np.float64(float("nan"))},
            torch.tensor([float("inf"), -float("inf"), 2.0]),
        ]
    }
    sanitized = sanitize_efficientad_diagnostic(payload)
    assert sanitized == {"nested": [{"finite": 1.25, "nan": None}, [None, None, 2.0]]}
    text = serialize_efficientad_diagnostics(sanitized)
    assert json.loads(text) == sanitized
    assert "NaN" not in text and "Infinity" not in text


def test_unsupported_diagnostic_object_fails_instead_of_stringifying():
    with pytest.raises(TypeError, match="Unsupported EfficientAD diagnostic"):
        sanitize_efficientad_diagnostic(object())


def test_diagnostic_path_guard_preserves_existing_artifact(tmp_path):
    new_path = tmp_path / "new.json"
    existing_path = tmp_path / "historical.json"
    existing_path.write_text('{"preserve": true}', encoding="utf-8")

    with pytest.raises(FileExistsError, match="create-only"):
        ensure_efficientad_diagnostic_paths_are_new([new_path, existing_path])

    assert not new_path.exists()
    assert existing_path.read_text(encoding="utf-8") == '{"preserve": true}'


def test_evaluation_snapshot_preserves_missing_ids_and_empty_collection():
    record = {
        "sample_id": None,
        "image_score": np.float32(0.75),
        "student_teacher_map": {"shape": [1, 2, 2], "non_finite_count": 0},
        "student_autoencoder_map": {"shape": [1, 2, 2], "non_finite_count": 0},
        "combined_map": {"shape": [1, 2, 2], "non_finite_count": 0},
        "smoothed_map": {"shape": [1, 2, 2], "non_finite_count": 0},
        "prediction_status": "valid",
        "numerically_valid": True,
    }
    snapshot = EfficientAD.build_evaluation_snapshot(
        [record], dataset="synthetic", category="fixture"
    )
    assert snapshot["per_image"][0]["sample_id"] is None
    assert snapshot["summary"]["missing_sample_id_count"] == 1
    assert json.loads(serialize_efficientad_diagnostics(snapshot)) == snapshot

    empty = EfficientAD.build_evaluation_snapshot(
        [], dataset="synthetic", category="fixture"
    )
    assert empty["snapshot_scope"]["record_count"] == 0
    assert empty["per_image"] == []
    assert empty["summary"]["numerically_valid_count"] == 0
