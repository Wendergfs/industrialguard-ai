from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from scripts.smoke_test_dagshub_mlflow import ARTIFACT_TEXT, run_smoke_test


class FakeClient:
    def __init__(self, owner):
        self.owner = owner

    def search_runs(self, experiment_ids, *, filter_string, max_results):
        assert experiment_ids == ["smoke-experiment"]
        assert "industrialguard-ai-remote-smoke-test" in filter_string
        return []

    def get_run(self, run_id):
        assert run_id == "synthetic-run"
        return self.owner.run

    def list_artifacts(self, run_id):
        assert run_id == "synthetic-run"
        return [SimpleNamespace(path="synthetic-smoke.txt")]

    def download_artifacts(self, run_id, path, dst_path):
        assert (run_id, path) == ("synthetic-run", "synthetic-smoke.txt")
        destination = Path(dst_path) / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(self.owner.artifact_text.encode("utf-8"))
        return str(destination)


class FakeMlflow:
    def __init__(self):
        self.experiment = SimpleNamespace(
            experiment_id="smoke-experiment",
            artifact_location="mlflow-artifacts:/remote-test",
        )
        self.artifact_text = ARTIFACT_TEXT
        self.params = {}
        self.metrics = {}
        self.tags = {}
        self.run = SimpleNamespace(
            info=SimpleNamespace(run_id="synthetic-run"),
            data=SimpleNamespace(
                params=self.params, metrics=self.metrics, tags=self.tags
            ),
        )
        self.tracking = SimpleNamespace(MlflowClient=lambda: FakeClient(self))

    def set_tracking_uri(self, uri):
        assert uri == "https://dagshub.com/Wendergfs/industrialguard-ai.mlflow"

    def set_registry_uri(self, uri):
        assert uri == "https://dagshub.com/Wendergfs/industrialguard-ai.mlflow"

    def get_experiment_by_name(self, name):
        assert name == "industrialguard-ai-remote-smoke-test"
        return self.experiment

    def set_experiment(self, *, experiment_id):
        assert experiment_id == "smoke-experiment"

    @contextmanager
    def start_run(self, *, run_name):
        assert run_name == "industrialguard-ai-remote-smoke-test"
        yield SimpleNamespace(info=SimpleNamespace(run_id="synthetic-run"))

    def set_tags(self, values):
        self.tags.update(values)

    def log_param(self, name, value):
        self.params[name] = value

    def log_metric(self, name, value):
        self.metrics[name] = value

    def log_artifact(self, path):
        assert Path(path).read_text(encoding="utf-8") == ARTIFACT_TEXT


def test_smoke_helper_retrieves_synthetic_run_and_verifies_sha(monkeypatch):
    from industrialguard.mlops import tracking

    monkeypatch.setattr(tracking, "_initialize_dagshub_once", lambda: None)
    monkeypatch.setenv("INDUSTRIALGUARD_MLFLOW_BACKEND", "dagshub")
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI", "https://dagshub.com/Wendergfs/industrialguard-ai.mlflow"
    )
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "synthetic-user")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "synthetic-token")
    monkeypatch.delenv("MLFLOW_EXPERIMENT_ID", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    mlflow = FakeMlflow()
    result = run_smoke_test(mlflow)
    assert result["run_id"] == "synthetic-run"
    assert result["retrieval"] == "verified"
    assert (
        result["artifact_sha256"] == hashlib.sha256(ARTIFACT_TEXT.encode()).hexdigest()
    )
    assert mlflow.params == {"smoke_test": "true"}
    assert mlflow.metrics == {"synthetic_metric": 1.0}
    assert mlflow.tags["synthetic"] == "true"
