from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest

from industrialguard.mlops.model_tracking import (
    PHASE12_EXPERIMENT,
    _log_model_package,
    _verify_remote_model_package,
    log_imported_version,
    preflight_dagshub_registry_migration,
    register_dagshub_model_version,
)


def test_isolated_local_mlflow_round_trip(tmp_path):
    """Test logging mechanics with a synthetic, isolated local tracking store."""
    uri = f"sqlite:///{(tmp_path / 'isolated.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment(
        PHASE12_EXPERIMENT,
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )
    mlflow.set_experiment(PHASE12_EXPERIMENT)
    assert uri.startswith("sqlite:///")
    experiment = mlflow.get_experiment_by_name(PHASE12_EXPERIMENT)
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


def test_historical_registry_migration_preflight_and_version_registration():
    manifest = {
        "model_name": "padim",
        "model_version": "1",
        "registry_key": "padim:bracket_black:single",
        "checkpoint_artifacts": [{"sha256": "a" * 64}],
        "calibration_artifact": {"sha256": "b" * 64},
    }

    class Client:
        def __init__(self):
            self.versions = []
            self.created_registered_models = []

        def search_model_versions(self, query):
            assert query == "name='padim'"
            return self.versions

        def create_registered_model(self, name):
            self.created_registered_models.append(name)

        def create_model_version(self, *, name, source, run_id, tags):
            assert name == "padim"
            assert source == "runs:/synthetic-run/model_package"
            assert run_id == "synthetic-run"
            item = SimpleNamespace(name=name, version="1", run_id=run_id, tags=tags)
            self.versions.append(item)
            return item

        def wait_until_model_version_ready(self, name, version):
            assert (name, version) == ("padim", "1")

    client = Client()
    mlflow_module = SimpleNamespace(
        tracking=SimpleNamespace(MlflowClient=lambda: client)
    )
    preflight_dagshub_registry_migration(mlflow_module, [manifest])
    assert (
        register_dagshub_model_version(
            mlflow_module, manifest=manifest, run_id="synthetic-run"
        )
        == "1"
    )
    assert client.created_registered_models == ["padim"]
    assert (
        register_dagshub_model_version(
            mlflow_module, manifest=manifest, run_id="synthetic-run"
        )
        == "1"
    )
    assert len(client.versions) == 1


def test_historical_registry_migration_refuses_remote_version_conflict():
    manifest = {
        "model_name": "padim",
        "model_version": "1",
        "registry_key": "padim:bracket_black:single",
        "checkpoint_artifacts": [{"sha256": "a" * 64}],
        "calibration_artifact": {"sha256": "b" * 64},
    }
    conflicting = SimpleNamespace(
        version="1",
        tags={
            "industrialguard.registry_key": "other-key",
            "industrialguard.artifact_sha256": ",".join(["a" * 64, "b" * 64]),
        },
    )
    client = SimpleNamespace(search_model_versions=lambda query: [conflicting])
    mlflow_module = SimpleNamespace(
        tracking=SimpleNamespace(MlflowClient=lambda: client)
    )
    with pytest.raises(RuntimeError, match="conflicts with the historical catalog"):
        preflight_dagshub_registry_migration(mlflow_module, [manifest])


def test_import_uploads_only_manifest_files_and_reads_remote_hashes_back(tmp_path):
    from pathlib import PurePosixPath

    checkpoint = tmp_path / "reports" / "model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic checkpoint bytes")
    calibration = tmp_path / "reports" / "calibration.json"
    calibration.write_text('{"synthetic": true}\n', encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text('{"synthetic_manifest": true}\n', encoding="utf-8")
    manifest = {
        "checkpoint_artifacts": [
            {
                "path": "reports/model.pt",
                "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            }
        ],
        "calibration_artifact": {
            "path": "reports/calibration.json",
            "sha256": hashlib.sha256(calibration.read_bytes()).hexdigest(),
        },
    }

    class UploadClient:
        def __init__(self):
            self.paths = {}

        def log_artifact(self, run_id, local_path, artifact_path):
            relative = (PurePosixPath(artifact_path) / Path(local_path).name).as_posix()
            self.paths[relative] = Path(local_path).read_bytes()

        def download_artifacts(self, run_id, artifact_path, dst_path):
            target = Path(dst_path) / artifact_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.paths[artifact_path])
            return str(target)

    client = UploadClient()
    _log_model_package(client, "remote-run", tmp_path, manifest)
    client.log_artifact("remote-run", str(manifest_path), artifact_path="model_version")
    _verify_remote_model_package(client, "remote-run", manifest, manifest_path)
    assert set(client.paths) == {
        "model_package/reports/model.pt",
        "model_package/reports/calibration.json",
        "model_version/manifest.json",
    }

    class CorruptClient(UploadClient):
        def download_artifacts(self, run_id, artifact_path, dst_path):
            target = Path(dst_path) / artifact_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"tampered")
            return str(target)

    with pytest.raises(RuntimeError, match="SHA-256 verification failed"):
        _verify_remote_model_package(
            CorruptClient(), "remote-run", manifest, manifest_path
        )
