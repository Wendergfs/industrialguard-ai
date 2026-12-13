"""Cross-model evaluation/checkpoint integration using synthetic tensors only."""

from __future__ import annotations

import torch
from torch import nn

import industrialguard.evaluation.runner as runner_module
from industrialguard.models.efficientad import EfficientAD
from industrialguard.models.padim import PaDiM
from industrialguard.models.patchcore import PatchCore
from tests.governance_fixtures import issue_synthetic_test_authorization


class TinyFeatureBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Conv2d(3, 4, 3, stride=2, padding=1)
        self.layer2 = nn.Conv2d(4, 4, 3, stride=2, padding=1)
        self.layer3 = nn.Conv2d(4, 4, 3, stride=2, padding=1)

    def forward(self, images):
        first = self.layer1(images).relu()
        second = self.layer2(first).relu()
        third = self.layer3(second).relu()
        return {"layer1": first, "layer2": second, "layer3": third}


class FirstChannelBackbone(nn.Module):
    def forward(self, images):
        return images[:, :1]


def _efficientad_fitted_fixture() -> EfficientAD:
    model = EfficientAD(
        model_size="small",
        teacher_out_channels=64,
        smoothing_sigma=1.0,
        diagnostics_enabled=True,
    )
    model.model_config["input_resolution"] = 256
    with torch.no_grad():
        model.network.mean_std["mean"].zero_()
        model.network.mean_std["std"].fill_(1.0)
        for branch in ("ae", "st"):
            model.network.quantiles[f"qa_{branch}"].fill_(0.0)
            model.network.quantiles[f"qb_{branch}"].fill_(1.0)
    model.calibration_metadata = {
        "method": "normal_validation_pixel_map_quantiles",
        "lower_quantile": 0.90,
        "upper_quantile": 0.995,
        "interpolation": "linear",
        "minimum_samples": 2,
        "sample_count": 2,
        "fingerprint": "e" * 64,
        "range_tolerance_rule": "float32_epsilon_times_max(1,abs(lower),abs(upper))",
        "range_tolerances": {
            "student_teacher": torch.finfo(torch.float32).eps,
            "student_autoencoder": torch.finfo(torch.float32).eps,
        },
        "quantile_values": {
            "student_teacher": {"lower": 0.0, "upper": 1.0},
            "student_autoencoder": {"lower": 0.0, "upper": 1.0},
        },
    }
    model.model_config["map_calibration"] = model.calibration_metadata
    model.fitted = True
    return model


def _evaluation_batch(images, labels, ids):
    masks = torch.zeros(len(labels), 1, *images.shape[-2:])
    for index, label in enumerate(labels):
        if label:
            masks[index, 0, 2, 2] = 1.0
    return {
        "image": images,
        "label": torch.tensor(labels, dtype=torch.long),
        "mask": masks,
        "category": ["synthetic_category"] * len(labels),
        "sample_id": ids,
    }


def test_three_models_share_evaluation_snapshot_and_checkpoint_contracts(
    tmp_path, monkeypatch
):
    torch.manual_seed(8906)
    torch.set_num_threads(1)
    monkeypatch.setattr(
        runner_module,
        "measure_inference",
        lambda model, images: {"latency_ms_per_image": None, "fps": None},
    )
    train = torch.rand(2, 3, 32, 32)
    evaluation_resolution = 32
    test_images = torch.rand(2, 3, evaluation_resolution, evaluation_resolution)
    models = [
        PaDiM(
            backbone=TinyFeatureBackbone(),
            backbone_name="resnet18",
            pretrained=False,
            feature_dim=3,
            patch_batch_size=8,
            smoothing_sigma=0.0,
            diagnostics_enabled=True,
        ).fit(
            [{"image": train, "label": torch.zeros(2, dtype=torch.long)}],
            authorization=issue_synthetic_test_authorization(),
        ),
        PatchCore(
            backbone=FirstChannelBackbone(),
            pretrained=False,
            coreset_ratio=0.5,
            max_memory_bank=8,
            max_candidates=32,
            patch_stride=4,
            smoothing_sigma=0.0,
            diagnostics_enabled=True,
        ).fit(
            [{"image": train, "label": torch.zeros(2, dtype=torch.long)}],
            authorization=issue_synthetic_test_authorization(),
        ),
        _efficientad_fitted_fixture(),
    ]

    for model in models:
        resolution = 256 if model.model_name == "efficientad" else evaluation_resolution
        images = (
            torch.rand(2, 3, resolution, resolution)
            if model.model_name == "efficientad"
            else test_images
        )
        expected = model.predict(images[:1])
        checkpoint_path = tmp_path / f"{model.model_name}.pt"
        model.save_checkpoint(checkpoint_path)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        envelope = payload["industrialguard_checkpoint_metadata"]
        assert envelope["schema_version"] == 1
        assert envelope["model_name"] == model.model_name

        if model.model_name == "padim":
            config = {key: value for key, value in model.model_config.items()}
            config.pop("backbone", None)
            restored = PaDiM(backbone=TinyFeatureBackbone(), **config)
        elif model.model_name == "patchcore":
            config = {key: value for key, value in model.model_config.items()}
            restored = PatchCore(backbone=FirstChannelBackbone(), **config)
            restored.diagnostics_enabled = True
        else:
            restored = EfficientAD(
                model_size="small",
                teacher_out_channels=64,
                smoothing_sigma=1.0,
                diagnostics_enabled=True,
            )
            restored.model_config["input_resolution"] = 256
        restored.load_state(checkpoint_path)
        actual = restored.predict(images[:1])
        assert torch.equal(expected.image_score, actual.image_score)
        assert torch.equal(expected.anomaly_map, actual.anomaly_map)
        assert actual.image_score.shape == (1,)
        assert actual.anomaly_map.shape == (1, 1, resolution, resolution)

        calibration_images = images[:2]
        labels = [0, 0]
        test_batch = _evaluation_batch(images, [0, 1], ["test-normal", "test-defect"])

        class DataModule:
            dataset_name = "synthetic"
            categories = ("synthetic_category",)
            batch_size = 2
            authorization = issue_synthetic_test_authorization()

            def __init__(self, validation_images, validation_labels, evaluation_batch):
                self.validation_images = validation_images
                self.validation_labels = validation_labels
                self.evaluation_batch = evaluation_batch

            def val_dataloader(self):
                return [
                    _evaluation_batch(
                        self.validation_images,
                        self.validation_labels,
                        ["validation-normal-0", "validation-normal-1"],
                    )
                ]

            def test_dataloader(self):
                return [self.evaluation_batch]

        report = runner_module.evaluate_model(
            restored,
            DataModule(calibration_images, labels, test_batch),
            threshold_method="normal_quantile",
            threshold_quantile=0.5,
        )
        category = report["per_category"][0]
        assert report["evaluation_metadata"]["model_name"] == model.model_name
        assert category["diagnostic_snapshot"]["sample_count"] == 2
        assert category["diagnostic_snapshot"]["diagnostic_namespaces"] == [
            model.model_name
        ]
        assert len(category["per_image"]) == 2
        assert all(
            row["diagnostic_record"]["model_name"] == model.model_name
            for row in category["per_image"]
        )
        assert (
            model.model_name
            in category["per_image"][0]["diagnostic_record"]["diagnostic_metadata"]
        )
