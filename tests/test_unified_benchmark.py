"""Synthetic-only unit and integration coverage for Phase 10 benchmarking."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from industrialguard.benchmarking.contracts import (
    BENCHMARK_SCHEMA_VERSION,
    canonical_json,
    fingerprint_json,
    validate_benchmark_result,
)
from industrialguard.benchmarking.engine import (
    SyntheticBenchmarkRunner,
    SyntheticSample,
)
from industrialguard.benchmarking.error_analysis import (
    summarize_errors,
    write_error_report,
)
from industrialguard.benchmarking.metrics import (
    binary_confusion,
    image_metrics,
    pixel_metrics,
)
from industrialguard.benchmarking.performance import measure_predict
from industrialguard.benchmarking.reporting import (
    write_benchmark_report,
    write_selection_report,
)
from industrialguard.benchmarking.selection import ModelSelectionPolicy, select_models
from tests.governance_fixtures import issue_synthetic_test_authorization


class SyntheticModel:
    """Minimal predict contract fixture, not a PaDiM/PatchCore/EfficientAD model."""

    def __init__(self, model_name: str = "padim"):
        self.model_name = model_name
        self.model_config = {"seed": 42, "fixture": True}
        self.fitted = True
        self.diagnostics_enabled = False
        self.calls = 0

    def eval(self):
        return self

    def predict(self, images, **kwargs):
        from industrialguard.models.base import AnomalyOutput

        self.calls += 1
        return AnomalyOutput(
            image_score=images.mean(dim=(1, 2, 3)), anomaly_map=images[:, :1]
        )


def _samples():
    return [
        SyntheticSample("cal-0", torch.full((3, 4, 4), 0.1), 0, torch.zeros(4, 4)),
        SyntheticSample("cal-1", torch.full((3, 4, 4), 0.2), 0, torch.zeros(4, 4)),
    ], [
        SyntheticSample(
            "eval-normal", torch.full((3, 4, 4), 0.05), 0, torch.zeros(4, 4)
        ),
        SyntheticSample(
            "eval-defect",
            torch.cat((torch.full((3, 4, 4), 0.1),), dim=0)
            if False
            else torch.full((3, 4, 4), 0.9),
            1,
            torch.ones(4, 4),
        ),
    ]


def test_contract_strict_json_nulls_and_stable_fingerprints():
    text = canonical_json({"b": np.int64(2), "a": np.float64(float("nan"))})
    assert text == '{"a":null,"b":2}'
    assert fingerprint_json({"a": 1, "b": 2}) == fingerprint_json({"b": 2, "a": 1})
    with pytest.raises(ValueError):
        json.dumps({"bad": float("nan")}, allow_nan=False)


def test_result_schema_rejects_unknown_fields_and_versions():
    result = SyntheticBenchmarkRunner().run(
        SyntheticModel(),
        *_samples(),
        authorization=issue_synthetic_test_authorization(),
        created_at="2026-01-01T00:00:00Z",
    )
    payload = result.to_dict()
    assert payload["schema_version"] == BENCHMARK_SCHEMA_VERSION
    assert payload["data_designation"] == "synthetic"
    validate_benchmark_result(payload)
    with pytest.raises(ValueError, match="Unsupported"):
        validate_benchmark_result({**payload, "schema_version": 99})
    with pytest.raises(ValueError, match="fields mismatch"):
        validate_benchmark_result({**payload, "unapproved": True})
    assert "NaN" not in result.to_json()


def test_model_configuration_is_preserved_without_secrets_or_absolute_paths():
    calibration, evaluation = _samples()
    model = SyntheticModel()
    model.model_config = {
        "seed": 7,
        "architecture": "synthetic",
        "api_token": "synthetic-secret-value",
        "local_path": r"C:\Users\Private\weights.pt",
        "device": "cpu",
    }
    result = SyntheticBenchmarkRunner(threshold_quantile=0.5).run(
        model,
        calibration,
        evaluation,
        authorization=issue_synthetic_test_authorization(),
        performance={
            "api_token": "integration-secret",
            "stage": "synthetic",
            "source_path": r"C:\Users\Private\log",
        },
    )
    assert result.model_configuration == {
        "seed": 7,
        "architecture": "synthetic",
        "device": "cpu",
    }
    encoded = result.to_json()
    assert "synthetic-secret-value" not in encoded
    assert "C:\\Users" not in encoded
    assert "integration-secret" not in encoded


def test_thresholds_are_calibrated_from_normal_calibration_only():
    calibration, evaluation = _samples()
    auth = issue_synthetic_test_authorization()
    model_a = SyntheticModel()
    result_a = SyntheticBenchmarkRunner(threshold_quantile=0.5).run(
        model_a, calibration, evaluation, authorization=auth
    )
    changed_labels = [
        evaluation[0],
        SyntheticSample("eval-defect", evaluation[1].image, 0, torch.zeros(4, 4)),
    ]
    result_b = SyntheticBenchmarkRunner(threshold_quantile=0.5).run(
        SyntheticModel(), calibration, changed_labels, authorization=auth
    )
    for level in ("image", "pixel"):
        for key in (
            "value",
            "type",
            "quantile",
            "source",
            "split",
            "sample_count",
            "dataset_id",
            "sample_fingerprint",
            "calibration_run_id",
        ):
            assert (
                result_a.threshold_provenance[level][key]
                == result_b.threshold_provenance[level][key]
            )
    assert result_a.threshold_provenance["image"]["sample_count"] == len(calibration)
    assert (
        result_a.threshold_provenance["image"]["source"]
        == "synthetic normal-only calibration"
    )
    assert (
        model_a.calls == 2
    )  # One prediction call per calibration/evaluation collection.
    repeat = SyntheticBenchmarkRunner(threshold_quantile=0.5).run(
        SyntheticModel(),
        calibration,
        evaluation,
        authorization=auth,
        created_at="2026-01-01T00:00:00Z",
    )
    assert result_a.results_fingerprint == repeat.results_fingerprint
    assert result_a.run_id != repeat.run_id


def test_efficientad_last_inference_state_is_not_collection_diagnostic():
    class DiagnosticEfficientAD(SyntheticModel):
        def __init__(self):
            super().__init__("efficientad")
            self.diagnostics_enabled = True
            self.last_prediction_diagnostics = []

        def predict(self, images, *, sample_ids):
            self.last_prediction_diagnostics = [
                {"score_summary": {"mean": float(image.mean())}} for image in images
            ]
            return super().predict(images)

        def diagnostics_snapshot(self):
            return {
                "snapshot_scope": {"kind": "last_inference_call"},
                "last_inference": {"private_mutable_state": True},
                "per_image": list(self.last_prediction_diagnostics),
                "loss_history": [{"step": 1, "total": 0.5}],
            }

    calibration, evaluation = _samples()
    result = SyntheticBenchmarkRunner(threshold_quantile=0.5).run(
        DiagnosticEfficientAD(),
        calibration,
        evaluation,
        authorization=issue_synthetic_test_authorization(),
    )
    assert result.diagnostics["native"]["efficientad"] == {
        "scope": "model summary; mutable last-inference fields excluded",
        "values": {"loss_history": [{"step": 1, "total": 0.5}]},
    }
    assert (
        "efficientad"
        in result.diagnostics["per_image"][0]["diagnostic_record"][
            "diagnostic_metadata"
        ]
    )


def test_runner_rejects_bad_authority_anomalous_calibration_overlap_and_masks():
    calibration, evaluation = _samples()
    with pytest.raises(PermissionError):
        SyntheticBenchmarkRunner().run(
            SyntheticModel(), calibration, evaluation, authorization=True
        )
    with pytest.raises(ValueError, match="normal samples only"):
        SyntheticBenchmarkRunner().run(
            SyntheticModel(),
            [calibration[0], SyntheticSample("bad", calibration[1].image, 1)],
            evaluation,
            authorization=issue_synthetic_test_authorization(),
        )
    with pytest.raises(ValueError, match="overlap"):
        SyntheticBenchmarkRunner().run(
            SyntheticModel(),
            calibration,
            [
                evaluation[0],
                SyntheticSample("cal-1", evaluation[1].image, 1, evaluation[1].mask),
            ],
            authorization=issue_synthetic_test_authorization(),
        )
    bad_mask = SyntheticSample("eval-defect", evaluation[1].image, 1, torch.zeros(4, 4))
    with pytest.raises(ValueError, match="non-empty mask"):
        SyntheticBenchmarkRunner().run(
            SyntheticModel(),
            calibration,
            [evaluation[0], bad_mask],
            authorization=issue_synthetic_test_authorization(),
        )
    with pytest.raises(ValueError, match="binary"):
        SyntheticBenchmarkRunner().run(
            SyntheticModel(),
            [
                SyntheticSample(
                    "cal-bool", calibration[0].image, True, torch.zeros(4, 4)
                )
            ],
            evaluation,
            authorization=issue_synthetic_test_authorization(),
        )
    with pytest.raises(ValueError, match="content overlap"):
        SyntheticBenchmarkRunner().run(
            SyntheticModel(),
            calibration,
            [
                SyntheticSample(
                    "eval-copy", calibration[0].image, 0, torch.zeros(4, 4)
                ),
                evaluation[1],
            ],
            authorization=issue_synthetic_test_authorization(),
        )


def test_runner_handles_missing_masks_and_rejects_missing_checkpoint(tmp_path):
    calibration, evaluation = _samples()
    evaluation[1] = SyntheticSample("eval-defect", evaluation[1].image, 1, None)
    result = SyntheticBenchmarkRunner(threshold_quantile=0.5).run(
        SyntheticModel(),
        calibration,
        evaluation,
        authorization=issue_synthetic_test_authorization(),
    )
    assert result.pixel_metrics["auroc"] is None
    assert result.diagnostics["missing_mask_sample_ids"] == ["eval-defect"]
    assert any("Pixel metrics" in warning for warning in result.warnings)
    with pytest.raises(FileNotFoundError, match="Checkpoint fingerprint source"):
        SyntheticBenchmarkRunner().run(
            SyntheticModel(),
            calibration,
            _samples()[1],
            authorization=issue_synthetic_test_authorization(),
            checkpoint_path=tmp_path / "absent.pt",
        )


def test_image_metric_edge_cases_and_positive_score_direction():
    perfect = image_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.5)
    assert perfect["auroc"] == 1.0
    assert perfect["average_precision"] == 1.0
    assert perfect["confusion"] == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}
    inverted = image_metrics([0, 1], [0.9, 0.1], 0.5)
    assert inverted["auroc"] == 0.0
    assert image_metrics([0, 0], [0.1, 0.2], 0.5)["auroc"] is None
    assert image_metrics([1, 1], [0.7, 0.8], 0.5)["average_precision"] is None
    invalid = image_metrics([0, 1], [float("nan"), 0.8], 0.5)
    assert invalid["non_finite_score_count"] == 1
    assert invalid["confusion"]["tp"] == 1
    assert binary_confusion([0, 1], [0, 1]) == {"tp": 1, "fp": 0, "tn": 1, "fn": 0}


@pytest.mark.parametrize(
    ("mask", "prediction", "expected"),
    [
        (np.array([[0, 0], [0, 1]]), np.array([[0, 0], [0, 1]]), (1, 0, 0, 3)),
        (np.zeros((2, 2), bool), np.ones((2, 2), bool), (0, 4, 0, 0)),
        (np.ones((2, 2), bool), np.zeros((2, 2), bool), (0, 0, 4, 0)),
        (np.zeros((2, 2), bool), np.zeros((2, 2), bool), (0, 0, 0, 4)),
    ],
)
def test_pixel_metric_perfect_empty_full_single_pixel(mask, prediction, expected):
    scores = np.where(prediction, 1.0, 0.0)
    metrics = pixel_metrics([mask], [scores], 0.5)
    confusion = metrics["confusion"]
    assert (
        confusion["tp"],
        confusion["fp"],
        confusion["fn"],
        confusion["tn"],
    ) == expected


def test_pixel_metrics_support_ragged_dimensions_and_nonfinite_values():
    masks = [np.array([[1]], dtype=bool), np.zeros((2, 3), dtype=bool)]
    maps = [np.array([[0.9]]), np.array([[float("nan"), 0.1, 0.1], [0.1, 0.1, 0.1]])]
    metrics = pixel_metrics(masks, maps, 0.5)
    assert metrics["non_finite_score_count"] == 1
    assert metrics["aupro"] is None
    with pytest.raises(ValueError, match="dimensions differ"):
        pixel_metrics([np.zeros((2, 2))], [np.zeros((3, 3))], 0.5)


def test_error_analysis_uses_result_rows_and_refuses_overwrite(tmp_path):
    result = (
        SyntheticBenchmarkRunner()
        .run(
            SyntheticModel(),
            *_samples(),
            authorization=issue_synthetic_test_authorization(),
            created_at="2026-01-01T00:00:00Z",
        )
        .to_dict()
    )
    summary = summarize_errors(result)
    assert summary["sample_count"] == 2
    paths = write_error_report(result, tmp_path / "errors")
    assert set(paths) == {
        "error_summary.json",
        "per_image_errors.csv",
        "error_analysis.md",
    }
    with pytest.raises(FileExistsError):
        write_error_report(result, tmp_path / "errors")


def test_reporting_and_selection_never_claim_real_winner(tmp_path):
    auth = issue_synthetic_test_authorization()
    calibration, evaluation = _samples()
    runner = SyntheticBenchmarkRunner(threshold_quantile=0.5)
    left = runner.run(
        SyntheticModel("padim"),
        calibration,
        evaluation,
        authorization=auth,
        created_at="2026-01-01T00:00:00Z",
    )
    right = runner.run(
        SyntheticModel("patchcore"),
        calibration,
        evaluation,
        authorization=auth,
        created_at="2026-01-01T00:00:00Z",
    )
    paths = write_benchmark_report(left, tmp_path / "benchmark")
    assert (
        json.loads((tmp_path / "benchmark" / "benchmark_result.json").read_text())[
            "data_designation"
        ]
        == "synthetic"
    )
    policy = ModelSelectionPolicy(objectives={"image_metrics.auroc": "max"})
    selection = select_models([left.to_dict(), right.to_dict()], policy)
    assert selection["decision"] == "NO_REAL_DATA_SELECTION"
    assert selection["synthetic_status"] == "BEST_ON_SYNTHETIC_VALIDATION"
    selected_paths = write_selection_report(selection, tmp_path / "selection")
    assert set(paths) == {"benchmark_result.json", "benchmark_report.md"}
    assert set(selected_paths) == {"model_selection.json", "model_selection.md"}
    assert (
        "SYNTHETIC ONLY" in (tmp_path / "selection" / "model_selection.md").read_text()
    )
    with pytest.raises(ValueError, match="not comparable"):
        select_models(
            [left.to_dict(), {**right.to_dict(), "dataset_fingerprint": "0" * 64}],
            policy,
        )


def test_performance_measurement_reports_small_sample_and_nullable_gpu():
    calls = 0

    def predict():
        nonlocal calls
        calls += 1
        return torch.zeros(1)

    measured = measure_predict(
        predict, batch_size=2, device="cpu", warmup_iterations=1, measured_iterations=3
    )
    assert measured["designation"] == "synthetic_measurement"
    assert measured["small_sample_warning"] is True
    assert measured["gpu_peak_allocated_bytes"] is None
    assert measured["latency_ms_per_image"]["mean"] >= 0
    assert calls == 4


def test_training_helper_requires_synthetic_auth_and_normal_only_batches():
    class FitSpy(SyntheticModel):
        def __init__(self):
            super().__init__()
            self.fit_called = False

        def fit(self, train, validation, **kwargs):
            self.fit_called = True
            assert kwargs["authorization"].usage == "synthetic_test"
            return self

    model = FitSpy()
    runner = SyntheticBenchmarkRunner()
    train = [
        {
            "image": torch.zeros(2, 3, 4, 4),
            "label": torch.zeros(2, dtype=torch.long),
            "dataset": "synthetic-fixture",
        }
    ]
    runner.fit(model, train, authorization=issue_synthetic_test_authorization())
    assert model.fit_called
    rejected = [{"image": torch.zeros(2, 3, 4, 4), "label": torch.tensor([0, 1])}]
    model.fit_called = False
    with pytest.raises(ValueError, match="normal-only"):
        runner.fit(model, rejected, authorization=issue_synthetic_test_authorization())
    assert not model.fit_called


def test_synthetic_fit_seed_is_reproducible_and_restores_caller_rng():
    class RandomFit(SyntheticModel):
        def fit(self, train, validation, **kwargs):
            self.observed = (
                torch.rand(1).item(),
                np.random.rand(),
                __import__("random").random(),
            )
            return self

    batch = [{"image": torch.zeros(1, 3, 4, 4), "label": torch.zeros(1)}]
    runner = SyntheticBenchmarkRunner(seed=91)
    auth = issue_synthetic_test_authorization()
    python_before = __import__("random").getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.random.get_rng_state().clone()
    first = runner.fit(RandomFit(), batch, authorization=auth)
    second = runner.fit(RandomFit(), batch, authorization=auth)
    assert first.observed == second.observed
    assert __import__("random").getstate() == python_before
    assert np.array_equal(np.random.get_state()[1], numpy_before[1])
    assert torch.equal(torch.random.get_rng_state(), torch_before)


def test_actual_padim_patchcore_efficientad_predict_contracts():
    """Exercise native model outputs through the shared runner on synthetic tensors."""
    from torch import nn

    from industrialguard.models.padim import PaDiM
    from industrialguard.models.patchcore import PatchCore
    from tests.test_cross_model_synthetic_integration import _efficientad_fitted_fixture

    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Conv2d(3, 4, 3, stride=2, padding=1)
            self.second = nn.Conv2d(4, 4, 3, stride=2, padding=1)
            self.third = nn.Conv2d(4, 4, 3, stride=2, padding=1)

        def forward(self, images):
            one = self.first(images).relu()
            two = self.second(one).relu()
            three = self.third(two).relu()
            return {"layer1": one, "layer2": two, "layer3": three}

    class FirstChannel(nn.Module):
        def forward(self, images):
            return images[:, :1]

    torch.manual_seed(1042)
    torch.set_num_threads(1)
    auth = issue_synthetic_test_authorization()
    training = torch.rand(2, 3, 32, 32)
    normal_batch = [{"image": training, "label": torch.zeros(2, dtype=torch.long)}]
    padim = PaDiM(
        backbone=TinyBackbone(),
        pretrained=False,
        feature_dim=3,
        patch_batch_size=8,
        smoothing_sigma=0.0,
    )
    SyntheticBenchmarkRunner().fit(padim, normal_batch, authorization=auth)
    patchcore = PatchCore(
        backbone=FirstChannel(),
        pretrained=False,
        coreset_ratio=0.5,
        max_memory_bank=8,
        max_candidates=32,
        patch_stride=4,
        smoothing_sigma=0.0,
    )
    SyntheticBenchmarkRunner().fit(patchcore, normal_batch, authorization=auth)

    # Existing Phase 8.8 synthetic lifecycle coverage exercises native fit and
    # checkpointing; this test reuses that fitted fixture for shared inference.
    efficientad = _efficientad_fitted_fixture()

    for model, resolution in ((padim, 32), (patchcore, 32), (efficientad, 256)):
        calibration = [
            SyntheticSample(
                "cal-0",
                torch.rand(3, resolution, resolution) * 0.1,
                0,
                torch.zeros(resolution, resolution),
            ),
            SyntheticSample(
                "cal-1",
                torch.rand(3, resolution, resolution) * 0.1,
                0,
                torch.zeros(resolution, resolution),
            ),
        ]
        image_ok = torch.rand(3, resolution, resolution) * 0.1
        image_defect = torch.rand(3, resolution, resolution) * 0.1
        evaluation = [
            SyntheticSample(
                "eval-normal", image_ok, 0, torch.zeros(resolution, resolution)
            ),
            SyntheticSample(
                "eval-defect", image_defect, 1, torch.ones(resolution, resolution)
            ),
        ]
        result = SyntheticBenchmarkRunner(threshold_quantile=0.5).run(
            model,
            calibration,
            evaluation,
            authorization=auth,
            created_at="2026-01-01T00:00:00Z",
        )
        assert result.model_name == model.model_name
        assert result.data_designation == "synthetic"
        assert result.sample_count == 2
        assert all(
            row["diagnostic_record"]["schema_version"] == 1
            for row in result.diagnostics["per_image"]
        )
