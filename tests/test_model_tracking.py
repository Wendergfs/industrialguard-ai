from __future__ import annotations

import json

import mlflow

from industrialguard.mlops.model_tracking import (
    configure_phase12_tracking,
    log_imported_version,
)


def test_isolated_local_mlflow_round_trip(tmp_path):
    uri = configure_phase12_tracking(tmp_path, mlflow)
    assert uri.startswith("sqlite:///")
    experiment = mlflow.get_experiment_by_name(
        "IndustrialGuard-Phase12-Model-Lifecycle"
    )
    assert experiment is not None
    manifest_path = tmp_path / "manifest.json"
    manifest = {
        "registry_key": "padim:bracket_black:single",
        "model_name": "padim",
        "model_version": "1",
        "category": "bracket_black",
        "profile": "single",
        "inference_scales": [1.0],
        "image_size": 256,
        "calibration_quantile": 0.995,
        "calibration_sample_count": 3,
        "random_seed": 42,
        "checkpoint_artifacts": [{"sha256": "a" * 64}],
        "calibration_artifact": {"sha256": "b" * 64},
        "configuration_fingerprint": "c" * 64,
        "source_execution_run_id": "phase10-existing",
        "evaluation_designation": "EXPLORATORY_TEST_REUSED_NOT_INDEPENDENT_VALIDATION",
        "lifecycle_status": "imported_existing_checkpoint",
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    run_id = log_imported_version(
        mlflow,
        manifest=manifest,
        metrics={"image_auroc": 0.7},
        manifest_path=manifest_path,
    )
    run = mlflow.get_run(run_id)
    assert run.data.params["checkpoint_sha256"] == "a" * 64
    assert run.data.metrics["image_auroc"] == 0.7
    assert run.data.tags["metrics_are_historical_exploratory_test_results"] == "true"
    client = mlflow.tracking.MlflowClient()
    assert {item.path for item in client.list_artifacts(run_id)} == {
        "historical",
        "model_version",
    }
    assert (
        log_imported_version(
            mlflow,
            manifest=manifest,
            metrics={"image_auroc": 0.7},
            manifest_path=manifest_path,
        )
        == run_id
    )
