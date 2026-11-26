from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from industrialguard.mlops.reproducibility import seed_everything
from industrialguard.mlops.tracking import (
    benchmark_run_parameters,
    configure_local_mlflow,
    dataset_model_macro_rows,
    experiment_id,
    latest_attempt_state,
    metric_scalars,
    next_attempt_number,
    redact_config,
    tracking_uri,
)


def test_experiment_identifier_is_stable_and_configuration_sensitive():
    common = {
        "dataset": "mpdd",
        "category": "bracket_black",
        "model": "padim",
        "seed": 42,
    }
    first = experiment_id(**common, config={"image_size": 256})
    assert first == experiment_id(**common, config={"image_size": 256})
    assert first != experiment_id(**common, config={"image_size": 512})


def test_redaction_removes_local_resource_paths_and_secrets():
    clean = redact_config(
        {
            "teacher_checkpoint": "C:/Users/person/private.pth",
            "hyperparameters": {"learning_rate": 1e-4},
            "api_token": "secret-value",
        }
    )
    assert "person" not in json.dumps(clean)
    assert "secret-value" not in json.dumps(clean)
    assert clean["hyperparameters"]["learning_rate"] == 1e-4


def test_checkpoint_resume_never_overwrites_prior_attempts(tmp_path: Path):
    experiment = tmp_path / "stable-id"
    assert latest_attempt_state(experiment) is None
    attempt = experiment / "attempt-001"
    attempt.mkdir(parents=True)
    (attempt / "status.json").write_text('{"state":"failed"}', encoding="utf-8")
    assert latest_attempt_state(experiment) == "failed"
    assert next_attempt_number(experiment) == 2
    (attempt / "status.json").write_text('{"state":"completed"}', encoding="utf-8")
    assert latest_attempt_state(experiment) == "completed"
    (experiment / "attempt-004").mkdir()
    assert next_attempt_number(experiment) == 5
    (experiment / "attempt-1000").mkdir()
    (experiment / "attempt-1000" / "status.json").write_text(
        '{"state":"failed"}', encoding="utf-8"
    )
    assert latest_attempt_state(experiment) == "failed"
    assert next_attempt_number(experiment) == 1001


def test_category_selection_uses_eight_priorities_and_validates_explicit_choices():
    from industrialguard.mlops.tracking import select_benchmark_categories

    dataset_categories = {
        "mpdd": [
            "bracket_black",
            "bracket_brown",
            "bracket_white",
            "connector",
            "metal_plate",
            "tubes",
        ],
        "mvtec": ["bottle", "screw", "metal_nut"],
    }
    priorities = {
        "mpdd": dataset_categories["mpdd"],
        "mvtec": ["screw", "metal_nut"],
    }
    assert select_benchmark_categories(
        "mvtec",
        None,
        all_categories=True,
        dataset_categories=dataset_categories,
        prioritized_categories=priorities,
    ) == ["screw", "metal_nut"]
    assert select_benchmark_categories(
        "mpdd",
        ["tubes"],
        all_categories=False,
        dataset_categories=dataset_categories,
        prioritized_categories=priorities,
    ) == ["tubes"]
    with pytest.raises(ValueError, match="Unknown mvtec categories"):
        select_benchmark_categories(
            "mvtec",
            ["not-a-category"],
            all_categories=False,
            dataset_categories=dataset_categories,
            prioritized_categories=priorities,
        )


def test_phase8_priority_config_has_exact_eight_requested_categories():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs" / "benchmark.yaml").read_text())
    assert config["categories"] == {
        "mpdd": [
            "bracket_black",
            "bracket_brown",
            "bracket_white",
            "connector",
            "metal_plate",
            "tubes",
        ],
        "mvtec": ["screw", "metal_nut"],
    }
    assert config["threshold_method"] == "normal_quantile"


def test_benchmark_preflight_checks_dataset_roles_before_mlflow(tmp_path, monkeypatch):
    from scripts import run_benchmark

    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    inventory_dir = project / "reports" / "dataset_audit"
    inventory_dir.mkdir(parents=True)
    archive = project / "fixture.zip"
    archive.write_bytes(b"synthetic archive placeholder")
    dataset_config = project / "configs" / "dataset.yaml"
    dataset_config.write_text(
        json.dumps(
            {
                "datasets": {
                    "mpdd": {
                        "archive": str(archive),
                        "format": "zip",
                        "expected_root": "MPDD",
                        "categories": ["bracket_black"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    inventory = inventory_dir / "mpdd_inventory.csv"
    fields = ["dataset", "category", "image_path", "image_type", "split", "mask_path"]
    rows = [
        {
            "dataset": "mpdd",
            "category": "bracket_black",
            "image_path": "train/1.png",
            "image_type": "normal",
            "split": "train",
            "mask_path": "",
        },
        {
            "dataset": "mpdd",
            "category": "bracket_black",
            "image_path": "train/2.png",
            "image_type": "normal",
            "split": "train",
            "mask_path": "",
        },
        {
            "dataset": "mpdd",
            "category": "bracket_black",
            "image_path": "test/good/1.png",
            "image_type": "normal",
            "split": "test",
            "mask_path": "",
        },
        {
            "dataset": "mpdd",
            "category": "bracket_black",
            "image_path": "test/crack/1.png",
            "image_type": "anomalous",
            "split": "test",
            "mask_path": "ground_truth/crack/1_mask.png",
        },
    ]
    with inventory.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(run_benchmark, "ROOT", project)
    monkeypatch.setattr(run_benchmark, "DATASET_CONFIG", dataset_config)
    run_benchmark._preflight_dataset_availability(["mpdd"], {"mpdd": ["bracket_black"]})

    rows[-1]["image_path"] = rows[0]["image_path"]
    with inventory.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="train/test path leakage"):
        run_benchmark._preflight_dataset_availability(
            ["mpdd"], {"mpdd": ["bracket_black"]}
        )


def test_mpdd_benchmark_preflight_does_not_require_unselected_mvtec_mount(
    tmp_path, monkeypatch
):
    from scripts import run_benchmark

    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    inventory_dir = project / "reports" / "dataset_audit"
    inventory_dir.mkdir(parents=True)
    archive = project / "mpdd.zip"
    archive.write_bytes(b"synthetic archive placeholder")
    config = project / "configs" / "dataset.yaml"
    config.write_text(
        json.dumps(
            {
                "datasets": {
                    "mpdd": {
                        "archive": "${INDUSTRIALGUARD_MPDD_ARCHIVE}",
                        "format": "zip",
                        "expected_root": "MPDD",
                        "categories": ["bracket_black"],
                    },
                    "mvtec": {
                        "archive": "${INDUSTRIALGUARD_MVTEC_ARCHIVE}",
                        "format": "tar.xz",
                        "categories": ["screw"],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("INDUSTRIALGUARD_MPDD_ARCHIVE", str(archive))
    monkeypatch.delenv("INDUSTRIALGUARD_MVTEC_ARCHIVE", raising=False)
    fields = ["dataset", "category", "image_path", "image_type", "split", "mask_path"]
    rows = [
        {
            "dataset": "mpdd",
            "category": "bracket_black",
            "image_path": "train/1.png",
            "image_type": "normal",
            "split": "train",
            "mask_path": "",
        },
        {
            "dataset": "mpdd",
            "category": "bracket_black",
            "image_path": "train/2.png",
            "image_type": "normal",
            "split": "train",
            "mask_path": "",
        },
        {
            "dataset": "mpdd",
            "category": "bracket_black",
            "image_path": "test/good/1.png",
            "image_type": "normal",
            "split": "test",
            "mask_path": "",
        },
        {
            "dataset": "mpdd",
            "category": "bracket_black",
            "image_path": "test/crack/1.png",
            "image_type": "anomalous",
            "split": "test",
            "mask_path": "ground_truth/crack/1_mask.png",
        },
    ]
    with (inventory_dir / "mpdd_inventory.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    monkeypatch.setattr(run_benchmark, "ROOT", project)
    monkeypatch.setattr(run_benchmark, "DATASET_CONFIG", config)

    run_benchmark._preflight_dataset_availability(["mpdd"], {"mpdd": ["bracket_black"]})


def test_mlflow_parameter_builder_includes_observed_counts_thresholds_and_config():
    params = benchmark_run_parameters(
        config={
            "model": "padim",
            "backbone": "resnet18",
            "pretrained": True,
            "seed": 11,
            "image_size": 256,
            "batch_size": 8,
            "threshold_method": "normal_quantile",
            "hyperparameters": {"feature_dim": 50},
        },
        config_sha256="a" * 64,
        training_samples=90,
        validation_samples=10,
        test_samples=28,
        image_threshold=0.75,
        pixel_threshold=0.62,
    )
    assert params == {
        "seed": 11,
        "architecture": "padim",
        "input_resolution": 256,
        "batch_size": 8,
        "threshold_method": "normal_quantile",
        "training_samples": 90,
        "validation_samples": 10,
        "test_samples": 28,
        "image_threshold": 0.75,
        "pixel_threshold": 0.62,
        "config_sha256": "a" * 64,
        "hyperparameters": '{"feature_dim":50}',
        "pretrained": True,
        "backbone": "resnet18",
    }


def test_mlflow_logs_to_persistent_local_store(tmp_path: Path):
    mlflow = pytest.importorskip("mlflow")
    uri = configure_local_mlflow(
        tmp_path,
        mlflow,
        experiment_name="IndustrialGuard-Phase8-Multi-Category-Benchmark",
    )
    assert uri.startswith("sqlite:///")
    assert Path(uri.removeprefix("sqlite:///")).is_file()
    artifact = tmp_path / "metrics.json"
    artifact.write_text('{"image_auroc":0.9}', encoding="utf-8")
    with mlflow.start_run(run_name="unit-test-run"):
        mlflow.log_params({"dataset": "mpdd", "seed": 42})
        mlflow.log_metric("image_auroc", 0.9)
        mlflow.log_artifact(str(artifact))
    experiment = mlflow.get_experiment_by_name(
        "IndustrialGuard-Phase8-Multi-Category-Benchmark"
    )
    run = mlflow.search_runs(experiment_ids=[experiment.experiment_id]).iloc[0]
    assert run["params.dataset"] == "mpdd"
    assert run["metrics.image_auroc"] == pytest.approx(0.9)


def test_metric_logging_skips_undefined_values():
    assert metric_scalars(
        {"image_auroc": 0.75, "pixel_auroc": None, "test_images": 5}
    ) == {"image_auroc": 0.75}


def test_seed_everything_repeats_torch_values():
    import torch

    seed_everything(7)
    first = torch.rand(4)
    seed_everything(7)
    assert torch.equal(first, torch.rand(4))


def test_dvc_metadata_is_not_ignored_and_archives_are_not_targets():
    root = Path(__file__).resolve().parents[1]
    ignored = (root / ".gitignore").read_text(encoding="utf-8")
    lines = [line.strip() for line in ignored.splitlines()]
    assert "*.dvc" not in lines
    assert ".dvc/" not in lines
    setup_script = (root / "scripts" / "setup_dvc.py").read_text(encoding="utf-8")
    assert '"reports/dataset_audit"' in setup_script
    assert '"configs"' in setup_script
    assert "*.zip" not in setup_script
    assert "*.tar.xz" not in setup_script


def test_tracking_uri_is_project_local(tmp_path: Path):
    uri = tracking_uri(tmp_path)
    assert uri.startswith("sqlite:///")
    assert str(tmp_path).replace("\\", "/") in uri


def test_macro_aggregation_keeps_datasets_separate_and_skips_undefined():
    rows = [
        {
            "dataset": "mpdd",
            "model_name": "padim",
            "category": "a",
            "image_auroc": 0.8,
            "pixel_aupro": None,
        },
        {
            "dataset": "mpdd",
            "model_name": "padim",
            "category": "b",
            "image_auroc": 1.0,
            "pixel_aupro": 0.4,
        },
        {
            "dataset": "mvtec",
            "model_name": "padim",
            "category": "screw",
            "image_auroc": 0.5,
            "pixel_aupro": 0.2,
        },
    ]
    result = dataset_model_macro_rows(rows)
    assert len(result) == 2
    mpdd = next(row for row in result if row["dataset"] == "mpdd")
    mvtec = next(row for row in result if row["dataset"] == "mvtec")
    assert mpdd["category_count"] == 2
    assert mpdd["image_auroc"] == pytest.approx(0.9)
    assert mpdd["pixel_aupro"] == pytest.approx(0.4)
    assert mvtec["image_auroc"] == pytest.approx(0.5)


def test_initialized_dvc_config_has_no_remote():
    root = Path(__file__).resolve().parents[1]
    config = root / ".dvc" / "config"
    if config.exists():
        contents = config.read_text(encoding="utf-8")
        assert "[remote" not in contents
        assert "analytics = false" in contents
