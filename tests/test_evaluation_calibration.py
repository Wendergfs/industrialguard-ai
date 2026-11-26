import pytest
import torch

import industrialguard.evaluation.runner as runner_module
from industrialguard.data.validation_manifest import (
    ValidatedCalibrationInput,
    ValidationManifestReport,
)
from industrialguard.evaluation.runner import evaluate_model
from industrialguard.models.base import AnomalyOutput


def batch(scores, labels, sample_ids):
    images = torch.tensor(scores, dtype=torch.float32).view(-1, 1, 1, 1)
    masks = torch.tensor(labels, dtype=torch.float32).view(-1, 1, 1, 1)
    return {
        "image": images,
        "mask": masks,
        "label": torch.tensor(labels, dtype=torch.long),
        "category": ["bracket_black"] * len(scores),
        "sample_id": sample_ids,
    }


class SingleBatchLoader:
    def __init__(self, value):
        self.value = value
        self.iterated = False

    def __iter__(self):
        self.iterated = True
        yield self.value


class ThresholdModel:
    def __init__(self):
        self.calls = 0

    def eval(self):
        return self

    def predict(self, images):
        self.calls += 1
        scores = images.flatten(start_dim=1).mean(dim=1)
        return AnomalyOutput(scores, images)

    def metadata(self):
        return {"model": "synthetic"}


class SyntheticDataModule:
    dataset_name = "mpdd"

    def __init__(self, calibration_loader, test_batch):
        self.calibration_loader = calibration_loader
        self.test_loader = SingleBatchLoader(test_batch)

    def val_dataloader(self):
        raise AssertionError("Independent calibration loader should be used")

    def test_dataloader(self):
        assert self.calibration_loader.iterated, "test was opened before calibration"
        return self.test_loader


def test_f1_rejects_ordinary_loader_before_model_inference():
    calibration = SingleBatchLoader(
        batch(
            [0.1, 0.2, 0.8, 0.9],
            [0, 0, 1, 1],
            ["val-normal-1", "val-normal-2", "val-defect-1", "val-defect-2"],
        )
    )
    test = batch([0.05, 0.95], [0, 1], ["test-normal", "test-defect"])
    model = ThresholdModel()
    with pytest.raises(ValueError, match="ordinary calibration_loader"):
        evaluate_model(
            model,
            SyntheticDataModule(calibration, test),
            calibration_loader=calibration,
            threshold_method="f1",
            device="cpu",
        )
    assert model.calls == 0


def test_f1_rejects_missing_validated_input_before_model_inference():
    model = ThresholdModel()
    with pytest.raises(ValueError, match="ValidatedCalibrationInput"):
        evaluate_model(
            model,
            SyntheticDataModule(None, batch([0.2], [0], ["test"])),
            threshold_method="f1",
            device="cpu",
        )
    assert model.calls == 0


def test_superficially_forged_report_cannot_create_calibration_capability():
    report = ValidationManifestReport(
        manifest="manifest.csv",
        root=".",
        valid=True,
        structural_valid=True,
        validation_policy="supervised",
        provenance_sha256="0" * 64,
        records=[],
        errors=[],
        warnings=[],
        counts={},
        calibration_eligible=True,
        original_hashes_verified=True,
        archive_exclusion_verified=True,
        evidence_review_status="accepted",
        transformation_chain_verified=True,
    )
    with pytest.raises(TypeError, match="create_validated_calibration_input"):
        ValidatedCalibrationInput(report, 64, token=None)


def test_normal_threshold_selection_sees_validation_normals_only(monkeypatch):
    validation = SingleBatchLoader(
        batch([0.1, 0.2], [0, 0], ["train-normal-1", "train-normal-2"])
    )
    test = batch([0.3, 0.9], [0, 1], ["test-normal", "test-defect"])

    class DataModule:
        dataset_name = "mpdd"
        categories = ("bracket_black",)
        batch_size = 2

        def val_dataloader(self):
            return validation

        def test_dataloader(self):
            return SingleBatchLoader(test)

    selected_labels = []
    original_select_threshold = runner_module.select_threshold

    def capture(labels, scores, **kwargs):
        selected_labels.append(torch.as_tensor(labels).tolist())
        return original_select_threshold(labels, scores, **kwargs)

    monkeypatch.setattr(runner_module, "select_threshold", capture)
    result = evaluate_model(
        ThresholdModel(),
        DataModule(),
        threshold_method="normal_quantile",
        threshold_quantile=0.5,
        device="cpu",
    )
    assert selected_labels == [[0, 0], [0, 0]]
    assert result["thresholds_by_category"]["bracket_black"]["image"] == pytest.approx(
        0.15, abs=1e-7
    )
