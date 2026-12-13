"""One-step, synthetic-only EfficientAD lifecycle integration test."""

from __future__ import annotations

import json

import pytest
import torch

from tests.governance_fixtures import issue_synthetic_test_authorization

pytest.importorskip("anomalib.models.image.efficient_ad.torch_model")

from industrialguard.evaluation.runner import _collect
from industrialguard.models.efficientad import EfficientAD, _as_raw
from industrialguard.models.postprocessing import gaussian_smooth, image_scores


def test_efficientad_synthetic_fit_checkpoint_predict_and_json_export(
    tmp_path, monkeypatch
):
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    teacher_source = EfficientAD(teacher_out_channels=64, smoothing_sigma=1.0)
    teacher_path = tmp_path / "synthetic_teacher.pt"
    torch.save(teacher_source.network.teacher.state_dict(), teacher_path)

    model = EfficientAD(
        teacher_checkpoint=teacher_path,
        teacher_out_channels=64,
        smoothing_sigma=1.0,
        diagnostics_enabled=True,
    )
    model.model_config["input_resolution"] = 256

    loss_components = []
    original_forward = model.network.forward

    def observe_losses(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        if isinstance(result, tuple):
            loss_components.append(tuple(value.detach().clone() for value in result))
        return result

    monkeypatch.setattr(model.network, "forward", observe_losses)
    student_before = {
        key: value.detach().clone()
        for key, value in model.network.student.state_dict().items()
    }
    autoencoder_before = {
        key: value.detach().clone()
        for key, value in model.network.ae.state_dict().items()
    }
    teacher_expected = {
        key: value.detach().clone()
        for key, value in teacher_source.network.teacher.state_dict().items()
    }
    train_loader = [
        {
            "image": torch.randn(2, 3, 256, 256),
            "label": torch.zeros(2, dtype=torch.long),
        }
    ]
    validation_loader = [
        {
            "image": torch.randn(2, 3, 256, 256),
            "label": torch.zeros(2, dtype=torch.long),
        }
    ]
    penalty_loader = [torch.rand(2, 3, 256, 256)]
    model.fit(
        train_loader,
        validation_loader,
        penalty_loader=penalty_loader,
        max_steps=1,
        authorization=issue_synthetic_test_authorization(),
    )

    assert model.fitted is True
    assert len(loss_components) == 1 and len(loss_components[0]) == 3
    assert all(
        value.numel() == 1 and torch.isfinite(value) for value in loss_components[0]
    )
    assert len(model.training_losses) == 1 and torch.isfinite(
        torch.tensor(model.training_losses[0])
    )
    assert len(model.training_loss_components) == 1
    loss_record = model.training_loss_components[0]
    assert loss_record["step"] == 1 and loss_record["epoch"] == 0
    assert loss_record["weights"] == {
        "student_teacher": 1.0,
        "autoencoder": 1.0,
        "student_autoencoder": 1.0,
    }
    assert all(
        isinstance(value, float) and torch.isfinite(torch.tensor(value))
        for value in loss_record["components"].values()
    )
    assert not any(
        isinstance(value, torch.Tensor)
        for record in model.training_loss_components
        for value in record.values()
    )
    assert not any(
        parameter.requires_grad for parameter in model.network.teacher.parameters()
    )
    assert all(
        torch.equal(teacher_expected[key], value)
        for key, value in model.network.teacher.state_dict().items()
    )
    assert any(
        not torch.equal(student_before[key], value)
        for key, value in model.network.student.state_dict().items()
    )
    assert any(
        not torch.equal(autoencoder_before[key], value)
        for key, value in model.network.ae.state_dict().items()
    )
    assert torch.isfinite(model.network.mean_std["mean"]).all()
    assert torch.isfinite(model.network.mean_std["std"]).all()
    assert torch.all(model.network.mean_std["std"] > 0)
    calibration = model.calibration_metadata
    assert calibration["sample_count"] == 2
    assert set(calibration["quantile_values"]) == {
        "student_teacher",
        "student_autoencoder",
    }

    sample = torch.randn(1, 3, 256, 256)
    model.network.eval()
    with torch.inference_mode():
        component_maps = model.network.get_maps(
            _as_raw(sample.to(model.device), normalized=True), normalize=True
        )
        expected_combined = 0.5 * component_maps[0] + 0.5 * component_maps[1]
        expected_map = gaussian_smooth(expected_combined, model.smoothing_sigma)
        expected_scores = image_scores(expected_map)
    before = model.predict(sample, sample_ids=["synthetic-sample-0"])
    assert torch.equal(before.anomaly_map, expected_map)
    assert torch.equal(before.image_score, expected_scores)
    recorded_maps = model.get_last_prediction_maps()
    assert set(recorded_maps) == {
        "student_teacher",
        "student_autoencoder",
        "combined",
    }
    assert all(value.device.type == "cpu" for value in recorded_maps.values())
    assert torch.equal(recorded_maps["student_teacher"], component_maps[0].cpu())
    assert torch.equal(recorded_maps["student_autoencoder"], component_maps[1].cpu())
    assert torch.equal(recorded_maps["combined"], expected_combined.cpu())
    recorded_maps["combined"].zero_()
    assert torch.equal(
        model.get_last_prediction_maps()["combined"], expected_combined.cpu()
    )
    assert model.last_prediction_diagnostics[0]["sample_id"] == "synthetic-sample-0"
    assert model.last_prediction_diagnostics[0]["prediction_status"] == "valid"
    collected = _collect(
        model,
        [
            {
                "image": sample,
                "label": torch.zeros(1, dtype=torch.long),
                "mask": torch.zeros(1, 1, 256, 256),
                "category": ["synthetic"],
                "sample_id": ["runner-synthetic-id"],
            }
        ],
        "cpu",
    )
    assert (
        collected["synthetic"]["diagnostics"][0]["sample_id"] == "runner-synthetic-id"
    )
    evaluation_records = collected["synthetic"]["diagnostics"]
    evaluation_snapshot = model.build_evaluation_snapshot(
        evaluation_records,
        dataset="synthetic",
        category="synthetic",
        split="test",
    )
    # Match evaluation script ordering: visualization calls predict again before export.
    model.predict(sample)
    post_visualization_snapshot = model.build_evaluation_snapshot(
        evaluation_records,
        dataset="synthetic",
        category="synthetic",
        split="test",
    )
    assert post_visualization_snapshot == evaluation_snapshot
    assert evaluation_snapshot["snapshot_scope"]["kind"] == "evaluation_collection"
    assert evaluation_snapshot["per_image"][0]["sample_id"] == "runner-synthetic-id"
    assert (
        model.diagnostics_snapshot()["snapshot_scope"]["kind"] == "last_inference_call"
    )
    assert model.diagnostics_snapshot()["last_inference"]["sample_id"] is None
    evaluation_snapshot_path = model.export_evaluation_snapshot(
        tmp_path / "synthetic_evaluation_snapshot.json",
        evaluation_records,
        dataset="synthetic",
        category="synthetic",
    )
    snapshot_text = evaluation_snapshot_path.read_text(encoding="utf-8")
    assert "NaN" not in snapshot_text and "Infinity" not in snapshot_text
    assert json.loads(snapshot_text) == evaluation_snapshot
    model.predict(sample, sample_ids=["synthetic-sample-0"])
    assert [
        loss_record["components"][name]
        for name in ("student_teacher", "autoencoder", "student_autoencoder")
    ] == [float(component) for component in loss_components[0]]
    checkpoint = tmp_path / "efficientad_synthetic.pt"
    model.save_checkpoint(checkpoint)

    restored = EfficientAD(teacher_out_channels=64, smoothing_sigma=1.0)
    restored.model_config["input_resolution"] = 256
    load_result = restored.load_state(checkpoint)
    after = restored.predict(sample)
    assert load_result["checkpoint_format_version"] == 1
    assert restored.calibration_metadata == calibration
    assert torch.equal(before.anomaly_map, after.anomaly_map)
    assert torch.equal(before.image_score, after.image_score)
    assert restored.diagnostics_enabled is False
    assert restored.last_prediction_diagnostics is None
    assert restored.last_prediction_maps is None
    assert not any(
        parameter.requires_grad for parameter in restored.network.teacher.parameters()
    )
    with pytest.raises(RuntimeError, match="diagnostics are disabled"):
        restored.get_last_prediction_maps()

    diagnostic_path = model.export_diagnostics(
        tmp_path / "efficientad_diagnostics.json"
    )
    loss_history_path = model.export_loss_history(
        tmp_path / "efficientad_loss_history.json"
    )
    diagnostic_payload = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    loss_payload = json.loads(loss_history_path.read_text(encoding="utf-8"))
    assert diagnostic_payload["schema"] == "industrialguard.efficientad.diagnostics"
    assert diagnostic_payload["component_maps"]["available"] is True
    assert diagnostic_payload["component_maps"]["shapes"]["combined"] == [
        1,
        1,
        256,
        256,
    ]
    assert (
        "values are not serialized" in diagnostic_payload["component_maps"]["storage"]
    )
    assert diagnostic_payload["per_image"][0]["sample_id"] == "synthetic-sample-0"
    assert diagnostic_payload["last_prediction"]["student_teacher_map"]["shape"] == [
        1,
        1,
        256,
        256,
    ]
    assert loss_payload["schema"] == "industrialguard.efficientad.loss_history"
    assert loss_payload["step_count"] == 1
    assert loss_payload["summary"]["student_teacher"]["finite_count"] == 1
    assert "synthetic-sample-0" in diagnostic_path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        model.export_diagnostics(diagnostic_path)

    # Caller IDs are optional and absent IDs remain explicitly null.
    model.predict(sample)
    assert model.last_prediction_diagnostics[0]["sample_id"] is None

    # Non-finite inference maps are reported, never turned into invalid JSON.
    nonfinite_st = torch.zeros(1, 1, 256, 256)
    nonfinite_st[0, 0, 0, 0] = float("nan")
    nonfinite_ae = torch.zeros(1, 1, 256, 256)
    nonfinite_ae[0, 0, -1, -1] = float("inf")
    monkeypatch.setattr(
        model.network,
        "get_maps",
        lambda images, normalize: (nonfinite_st, nonfinite_ae),
    )
    invalid_prediction = model.predict(sample, sample_ids=["synthetic-nonfinite"])
    assert not torch.isfinite(invalid_prediction.anomaly_map).all()
    assert model.last_prediction_diagnostics[0]["numerically_valid"] is False
    assert (
        model.last_prediction_diagnostics[0]["student_teacher_map"]["non_finite_count"]
        > 0
    )
    nonfinite_export = model.export_diagnostics(
        tmp_path / "efficientad_nonfinite_diagnostics.json"
    )
    nonfinite_text = nonfinite_export.read_text(encoding="utf-8")
    assert "NaN" not in nonfinite_text and "Infinity" not in nonfinite_text
    nonfinite_payload = json.loads(nonfinite_text)
    assert nonfinite_payload["per_image"][0]["student_teacher_map"]["min"] == 0.0
    assert (
        nonfinite_payload["per_image"][0]["student_teacher_map"]["non_finite_count"]
        == 1
    )


def test_loss_observability_preserves_full_synthetic_fit_updates(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(714)
    teacher_source = EfficientAD(teacher_out_channels=8)
    teacher_path = tmp_path / "tracked_comparison_teacher.pt"
    torch.save(teacher_source.network.teacher.state_dict(), teacher_path)

    torch.manual_seed(715)
    untracked = EfficientAD(
        teacher_checkpoint=teacher_path,
        teacher_out_channels=8,
        diagnostics_enabled=False,
    )
    initial_state = {
        key: value.detach().clone() for key, value in untracked.state_dict().items()
    }
    tracked = EfficientAD(
        teacher_checkpoint=teacher_path,
        teacher_out_channels=8,
        diagnostics_enabled=True,
    )
    tracked.load_state_dict(initial_state)
    untracked.model_config["input_resolution"] = 256
    tracked.model_config["input_resolution"] = 256

    generator = torch.Generator().manual_seed(716)
    train_batch = {
        "image": torch.randn(2, 3, 256, 256, generator=generator),
        "label": torch.zeros(2, dtype=torch.long),
    }
    validation_batch = {
        "image": torch.randn(2, 3, 256, 256, generator=generator),
        "label": torch.zeros(2, dtype=torch.long),
    }
    penalty_batch = torch.rand(2, 3, 256, 256, generator=generator)

    torch.manual_seed(717)
    untracked.fit(
        [train_batch],
        [validation_batch],
        penalty_loader=[penalty_batch],
        authorization=issue_synthetic_test_authorization(),
    )
    torch.manual_seed(717)
    tracked.fit(
        [train_batch],
        [validation_batch],
        penalty_loader=[penalty_batch],
        authorization=issue_synthetic_test_authorization(),
    )

    assert untracked.training_loss_components == []
    assert len(tracked.training_loss_components) == 1
    assert untracked.training_losses == tracked.training_losses
    assert untracked.calibration_metadata == tracked.calibration_metadata
    assert all(
        torch.equal(untracked.state_dict()[key], tracked.state_dict()[key])
        for key in untracked.state_dict()
    )
    assert tracked.training_loss_components[0]["total"] == tracked.training_losses[0]
    assert tracked.last_prediction_maps is None
    with torch.inference_mode():
        probe = torch.rand(1, 3, 256, 256, generator=generator)
    assert torch.equal(
        untracked.predict(probe).anomaly_map,
        tracked.predict(probe).anomaly_map,
    )
