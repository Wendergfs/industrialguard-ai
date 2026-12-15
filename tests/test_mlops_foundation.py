from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from industrialguard.mlops.reproducibility import (
    canonical_torch_device,
    seed_everything,
)
from industrialguard.mlops.tracking import (
    benchmark_run_parameters,
    dataset_model_macro_rows,
    experiment_id,
    latest_attempt_state,
    metric_scalars,
    next_attempt_number,
    redact_config,
    tracking_uri,
)

_benchmark_spec = importlib.util.spec_from_file_location(
    "industrialguard_run_benchmark",
    Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py",
)
assert _benchmark_spec is not None and _benchmark_spec.loader is not None
_benchmark_module = importlib.util.module_from_spec(_benchmark_spec)
_benchmark_spec.loader.exec_module(_benchmark_module)
environment_metadata = _benchmark_module.environment_metadata
device_metadata = _benchmark_module.device_metadata

_evaluation_spec = importlib.util.spec_from_file_location(
    "industrialguard_evaluate_model",
    Path(__file__).resolve().parents[1] / "scripts" / "evaluate_model.py",
)
assert _evaluation_spec is not None and _evaluation_spec.loader is not None
_evaluation_module = importlib.util.module_from_spec(_evaluation_spec)
_evaluation_spec.loader.exec_module(_evaluation_module)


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
    run_benchmark = _benchmark_module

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
    run_benchmark = _benchmark_module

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
            "device": "cuda",
            "threshold_quantile": 0.995,
            "preprocessing": {"mask_resize": "nearest"},
            "diagnostic_policy": "representative",
            "validation_fraction": 0.1,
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
        "requested_device": "cuda",
        "threshold_quantile": 0.995,
        "diagnostic_policy": "representative",
        "validation_fraction": 0.1,
        "export_manifest_schema_version": 1,
        "training_samples": 90,
        "validation_samples": 10,
        "test_samples": 28,
        "image_threshold": 0.75,
        "pixel_threshold": 0.62,
        "config_sha256": "a" * 64,
        "hyperparameters": '{"feature_dim":50}',
        "preprocessing": '{"mask_resize":"nearest"}',
        "pretrained": True,
        "backbone": "resnet18",
    }


def test_environment_metadata_records_requested_and_resolved_device(tmp_path: Path):
    metadata = environment_metadata([], seed=42, requested_device="auto")
    device = metadata["torch_device_capability"]
    assert device["requested_device"] == "auto"
    assert device["resolved_device_type"] in {"cpu", "cuda"}
    assert device["device_observed_during_execution"] is False
    assert metadata["source_provenance_schema_version"] == 1
    assert metadata["source_commit_sha"] == metadata["git_commit_sha"]
    assert metadata["source_worktree_dirty"] == metadata["git_worktree_dirty"]
    assert isinstance(metadata["runtime_git_available"], bool)
    assert "package_sha256" in metadata


@pytest.mark.parametrize(
    ("requested", "actual", "resolved_type", "ordinal"),
    [
        ("auto", None, "cuda", 0),
        ("cpu", None, "cpu", None),
        ("cuda", None, "cuda", 0),
        ("cuda:0", None, "cuda", 0),
        ("auto", "cuda:1", "cuda", 1),
    ],
)
def test_device_metadata_resolves_requested_and_observed_devices(
    requested, actual, resolved_type, ordinal
):
    import torch

    properties = SimpleNamespace(
        name="Synthetic GPU",
        total_memory=8 * 1024**3,
        major=8,
        minor=6,
    )
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        current_device=lambda: 0,
        get_device_properties=lambda index: properties,
    )
    fake_torch = SimpleNamespace(cuda=fake_cuda, device=torch.device)
    metadata = device_metadata(requested, actual, torch_module=fake_torch)
    assert metadata["resolved_device_type"] == resolved_type
    assert metadata["resolved_cuda_device_ordinal"] == ordinal
    assert metadata["device_observed_during_execution"] is (actual is not None)
    if resolved_type == "cuda":
        assert metadata["resolved_cuda_device_name"] == "Synthetic GPU"
        assert metadata["gpu_memory_bytes"] == 8 * 1024**3
        assert metadata["compute_capability"] == [8, 6]
    else:
        assert metadata["resolved_cuda_device_name"] is None


def test_device_metadata_does_not_claim_gpu_when_cpu_was_selected():
    import torch

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            current_device=lambda: 0,
            get_device_properties=lambda _index: pytest.fail(
                "CPU selection must not be reported as GPU execution"
            ),
        ),
        device=torch.device,
    )
    metadata = device_metadata("cpu", "cpu", torch_module=fake_torch)
    assert metadata["cuda_available"] is True
    assert metadata["resolved_device_type"] == "cpu"
    assert metadata["resolved_cuda_device_name"] is None


def test_canonical_torch_device_includes_cuda_ordinal():
    assert canonical_torch_device("cpu") == "cpu"
    if __import__("torch").cuda.is_available():
        assert canonical_torch_device("cuda").startswith("cuda:")


def test_diagnostic_policy_selects_representative_or_all_rows():
    rows = [{"sample": index} for index in range(7)]
    select = _evaluation_module.select_diagnostic_items
    assert select(rows, "representative") == rows[:5]
    assert select(rows, "all") == rows
    with pytest.raises(ValueError, match="Unknown diagnostic policy"):
        select(rows, "unknown")


def test_mlflow_logs_to_persistent_local_store(tmp_path: Path):
    """Exercise MLflow against isolated SQLite as a unit-test fixture only."""
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{(tmp_path / 'unit-test.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(
        "synthetic-unit-test",
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    mlflow.set_experiment("synthetic-unit-test")
    assert uri.startswith("sqlite:///")
    assert Path(uri.removeprefix("sqlite:///")).is_file()
    artifact = tmp_path / "metrics.json"
    artifact.write_text('{"image_auroc":0.9}', encoding="utf-8")
    with mlflow.start_run(run_name="unit-test-run"):
        mlflow.log_params({"dataset": "mpdd", "seed": 42})
        mlflow.log_metric("image_auroc", 0.9)
        mlflow.log_artifact(str(artifact))
    experiment = mlflow.get_experiment_by_name("synthetic-unit-test")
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


def test_tracking_uri_is_the_shared_dagshub_endpoint(tmp_path: Path):
    assert (
        tracking_uri(tmp_path)
        == "https://dagshub.com/Wendergfs/industrialguard-ai.mlflow"
    )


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
