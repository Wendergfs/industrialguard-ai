from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from industrialguard.mlops.synthetic_tracking import (
    REGISTRY_NAMES,
    configure_phase3_remote,
    load_verified_model_state,
    log_synthetic_run,
    register_synthetic_model,
    validate_synthetic_record,
    verify_downloaded_checkpoint,
)


def _record(model: str = "padim"):
    return {
        "data_designation": "SYNTHETIC",
        "dataset_id": "synthetic-phase2-industrial-v1",
        "model_name": model,
        "dataset_fingerprint": "a" * 64,
        "configuration_fingerprint": "b" * 64,
        "dvc_lock_sha256": "c" * 64,
        "checkpoint_sha256": "d" * 64,
        "params": {"seed": 42, "optimizer": "not_applicable"},
        "metrics": {"image.auroc": 0.5, "training.duration_seconds": 0.2},
    }


class FakeClient:
    def __init__(self):
        self.artifacts = []
        self.registry = []
        self.files = {}
        self.run_data = SimpleNamespace(params={}, metrics={}, tags={})
        self.created_versions = []

    def log_artifact(self, run_id, path, artifact_path=None):
        self.artifacts.append((run_id, Path(path).name, artifact_path))
        key = Path(Path(artifact_path or "") / Path(path).name).as_posix()
        self.files[(run_id, key)] = Path(path).read_bytes()

    def get_run(self, run_id):
        return SimpleNamespace(
            info=SimpleNamespace(run_id=run_id),
            data=self.run_data,
        )

    def download_artifacts(self, run_id, artifact_path, dst_path):
        target = Path(dst_path) / artifact_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.files[(run_id, artifact_path)])
        return str(target)

    def search_registered_models(self, filter_string):
        return self.registry

    def search_model_versions(self, filter_string):
        return []

    def create_registered_model(self, name, tags):
        self.registry.append(SimpleNamespace(name=name, tags=tags))

    def create_model_version(self, **kwargs):
        self.created_versions.append(kwargs)
        return SimpleNamespace(
            version="1", run_id=kwargs["run_id"], tags=kwargs["tags"]
        )


class FakeMlflow:
    def __init__(self):
        self.client = FakeClient()
        self.params = []
        self.metrics = []
        self.tags = []
        self.text = []
        self.tracking = SimpleNamespace(MlflowClient=lambda: self.client)

    @contextmanager
    def start_run(self, experiment_id, run_name):
        assert experiment_id == "exp-3"
        assert run_name.startswith("phase3-")
        yield SimpleNamespace(info=SimpleNamespace(run_id="synthetic-run-1"))

    def log_params(self, params):
        self.params.append(params)
        self.client.run_data.params.update(params)

    def log_metrics(self, metrics):
        self.metrics.append(metrics)
        self.client.run_data.metrics.update(metrics)

    def set_tags(self, tags):
        self.tags.append(tags)
        self.client.run_data.tags.update(tags)

    def log_text(self, text, artifact_file):
        self.text.append((text, artifact_file))


def test_rejects_non_synthetic_dataset_and_unknown_model():
    record = _record()
    record["dataset_id"] = "mpdd"
    with pytest.raises(ValueError, match="synthetic dataset"):
        validate_synthetic_record(record)
    record = _record()
    record["model_name"] = "efficientad"
    with pytest.raises(ValueError, match="Unsupported"):
        validate_synthetic_record(record)


def test_rejects_nonfinite_metrics():
    record = _record()
    record["metrics"]["bad"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_synthetic_record(record)


def test_rejects_invalid_fingerprints_secrets_and_absolute_paths():
    record = _record()
    record["checkpoint_sha256"] = "unknown"
    with pytest.raises(ValueError, match="SHA-256"):
        validate_synthetic_record(record)
    record = _record()
    record["params"]["api_token"] = "should-not-log"
    with pytest.raises(ValueError, match="Sensitive"):
        validate_synthetic_record(record)
    record = _record()
    record["params"]["path"] = r"C:\Users\private\dataset"
    with pytest.raises(ValueError, match="absolute local paths"):
        validate_synthetic_record(record)


def test_logs_synthetic_run_and_retrieves_it(tmp_path):
    artifact = tmp_path / "metrics.json"
    artifact.write_text('{"data_designation":"SYNTHETIC"}', encoding="utf-8")
    mlflow = FakeMlflow()
    run_id = log_synthetic_run(
        mlflow,
        experiment_id="exp-3",
        record=_record(),
        artifact_files={"evaluation/metrics.json": artifact},
    )
    assert run_id == "synthetic-run-1"
    assert mlflow.params[0]["dataset_fingerprint"] == "a" * 64
    assert mlflow.metrics == [{"image.auroc": 0.5, "training.duration_seconds": 0.2}]
    assert mlflow.tags[0]["industrialguard.data_designation"] == "SYNTHETIC"
    assert mlflow.client.artifacts == [(run_id, "metrics.json", "evaluation")]
    assert '"data_designation": "SYNTHETIC"' in mlflow.text[0][0]


def test_refuses_missing_or_unsafe_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError):
        log_synthetic_run(
            FakeMlflow(),
            experiment_id="exp-3",
            record=_record(),
            artifact_files={"model/model.pt": tmp_path / "missing.pt"},
        )
    artifact = tmp_path / "safe.txt"
    artifact.write_text("synthetic", encoding="utf-8")
    with pytest.raises(ValueError, match="relative"):
        log_synthetic_run(
            FakeMlflow(),
            experiment_id="exp-3",
            record=_record(),
            artifact_files={"../secret": artifact},
        )


def test_synthetic_registry_uses_separate_names_and_links_run():
    client = FakeClient()
    name = REGISTRY_NAMES["padim"]
    version = register_synthetic_model(
        client,
        model_name=name,
        run_id="synthetic-run-1",
        checkpoint_sha256="e" * 64,
    )
    assert version == "1"
    assert client.registry[0].name == name
    assert client.created_versions[0]["run_id"] == "synthetic-run-1"
    assert client.created_versions[0]["source"] == "runs:/synthetic-run-1/model"
    assert (
        client.created_versions[0]["tags"]["industrialguard.data_designation"]
        == "SYNTHETIC"
    )


def test_registry_rejects_historical_or_unmarked_names():
    with pytest.raises(ValueError, match="namespace"):
        register_synthetic_model(
            FakeClient(),
            model_name="padim",
            run_id="run",
            checkpoint_sha256="e" * 64,
        )


def test_registry_rejects_existing_unmarked_registry_model():
    client = FakeClient()
    client.registry.append(
        SimpleNamespace(name="industrialguard-padim-synthetic-phase3", tags={})
    )
    with pytest.raises(RuntimeError, match="not verified as synthetic"):
        register_synthetic_model(
            client,
            model_name="industrialguard-padim-synthetic-phase3",
            run_id="run",
            checkpoint_sha256="e" * 64,
        )


def test_registry_rejects_non_synthetic_existing_version():
    client = FakeClient()
    client.registry.append(
        SimpleNamespace(
            name="industrialguard-padim-synthetic-phase3",
            tags={"industrialguard.data_designation": "SYNTHETIC"},
        )
    )
    client.search_model_versions = lambda _: [SimpleNamespace(tags={})]
    with pytest.raises(RuntimeError, match="non-synthetic version"):
        register_synthetic_model(
            client,
            model_name="industrialguard-padim-synthetic-phase3",
            run_id="run",
            checkpoint_sha256="e" * 64,
        )


def test_downloaded_checkpoint_is_hash_verified(tmp_path):
    artifact = tmp_path / "source.pt"
    artifact.write_bytes(b"synthetic checkpoint")
    expected = hashlib.sha256(artifact.read_bytes()).hexdigest()

    class DownloadClient:
        def download_artifacts(self, run_id, artifact_path, dst_path):
            destination = Path(dst_path) / artifact_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(artifact.read_bytes())
            return str(destination)

    result = verify_downloaded_checkpoint(
        DownloadClient(),
        run_id="synthetic-run-1",
        artifact_path="model/model.pt",
        expected_sha256=expected,
        destination=tmp_path / "download",
    )
    assert result.read_bytes() == artifact.read_bytes()
    with pytest.raises(RuntimeError, match="SHA-256"):
        verify_downloaded_checkpoint(
            DownloadClient(),
            run_id="synthetic-run-1",
            artifact_path="model/model.pt",
            expected_sha256="0" * 64,
            destination=tmp_path / "download2",
        )

    class Model:
        fitted = False

        def load_state(self, path, map_location):
            assert path.read_bytes() == artifact.read_bytes()
            assert map_location == "cpu"
            self.fitted = True
            return {"loaded": True}

    model = Model()
    metadata = load_verified_model_state(
        DownloadClient(),
        model,
        run_id="synthetic-run-1",
        artifact_path="model/model.pt",
        expected_sha256=expected,
        destination=tmp_path / "model-load",
    )
    assert metadata == {"loaded": True}
    assert model.fitted is True


def test_remote_setup_fails_closed_without_credentials(tmp_path, monkeypatch):
    for name in (
        "INDUSTRIALGUARD_MLFLOW_BACKEND",
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_USERNAME",
        "MLFLOW_TRACKING_PASSWORD",
    ):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="DagsHub MLflow configuration"):
        configure_phase3_remote(tmp_path, FakeMlflow())


def test_remote_setup_never_selects_local_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("INDUSTRIALGUARD_MLFLOW_BACKEND", "local")
    with pytest.raises(ValueError, match="must be 'dagshub'"):
        configure_phase3_remote(tmp_path, FakeMlflow())
