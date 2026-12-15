import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from industrialguard.mlops.tracking import (
    DAGSHUB_PASSWORD_ENV,
    DAGSHUB_TRACKING_URI,
    DAGSHUB_TRACKING_URI_ENV,
    DAGSHUB_USERNAME_ENV,
    MLFLOW_BACKEND_ENV,
    PHASE8_EXPERIMENT_NAME,
    TEAM_MEMBER_ENV,
    configure_dagshub_client,
    configure_mlflow_backend,
    redact_mlflow_error,
    select_mlflow_backend,
    team_member_tag,
)


def remote_environment(**overrides):
    env = {
        MLFLOW_BACKEND_ENV: "dagshub",
        DAGSHUB_TRACKING_URI_ENV: DAGSHUB_TRACKING_URI,
        DAGSHUB_USERNAME_ENV: "member_fixture",
        DAGSHUB_PASSWORD_ENV: "synthetic-token-value-never-real",
    }
    env.update(overrides)
    return env


class FakeMlflow:
    def __init__(self, experiment=None):
        self.experiment = experiment
        self.tracking_uris = []
        self.registry_uris = []
        self.created = []
        self.selected = []

    def set_tracking_uri(self, uri):
        self.tracking_uris.append(uri)

    def set_registry_uri(self, uri):
        self.registry_uris.append(uri)

    def get_experiment_by_name(self, name):
        return self.experiment

    def create_experiment(self, name, **kwargs):
        self.created.append((name, kwargs))
        self.experiment = SimpleNamespace(
            experiment_id="remote-exp-1",
            artifact_location="mlflow-artifacts:/remote-uuid",
        )
        return "remote-exp-1"

    def set_experiment(self, *args, **kwargs):
        self.selected.append({"experiment_name": args[0], **kwargs} if args else kwargs)


def test_backend_defaults_to_dagshub_and_rejects_local_selection():
    assert select_mlflow_backend({}) == "dagshub"
    with pytest.raises(ValueError, match="local MLflow backends are disabled"):
        select_mlflow_backend({MLFLOW_BACKEND_ENV: "local"})


def test_local_backend_request_fails_without_creating_local_storage(tmp_path):
    env = remote_environment(**{MLFLOW_BACKEND_ENV: "local"})
    mlflow = FakeMlflow()
    with pytest.raises(ValueError, match="local MLflow backends are disabled"):
        configure_mlflow_backend(tmp_path, mlflow, environ=env)
    assert not mlflow.tracking_uris
    assert not (tmp_path / "runs" / "mlflow").exists()


def test_legacy_local_configurator_cannot_fall_back(tmp_path):
    from industrialguard.mlops.tracking import configure_local_mlflow

    with pytest.raises(RuntimeError, match="Local MLflow configuration is disabled"):
        configure_local_mlflow(tmp_path, FakeMlflow())
    assert not (tmp_path / "runs" / "mlflow").exists()


def test_dagshub_initializer_runs_once_per_process(monkeypatch):
    from industrialguard.mlops import tracking

    calls = []
    fake = SimpleNamespace(init=lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(tracking, "_DAGSHUB_INITIALIZED", False)
    monkeypatch.setattr(tracking.importlib, "import_module", lambda name: fake)
    tracking._initialize_dagshub_once()
    tracking._initialize_dagshub_once()
    assert calls == [
        {
            "repo_owner": "Wendergfs",
            "repo_name": "industrialguard-ai",
            "mlflow": True,
        }
    ]


def test_registry_transport_configuration_does_not_select_or_create_experiment():
    class TransportOnly(FakeMlflow):
        def get_experiment_by_name(self, name):
            pytest.fail(
                "Registry transport setup must not query/initialize an experiment"
            )

        def create_experiment(self, name, **kwargs):
            pytest.fail("Registry transport setup must not create an experiment")

    mlflow = TransportOnly()
    uri = configure_dagshub_client(mlflow, environ=remote_environment())
    assert uri == DAGSHUB_TRACKING_URI
    assert mlflow.tracking_uris == [DAGSHUB_TRACKING_URI]
    assert mlflow.registry_uris == [DAGSHUB_TRACKING_URI]


def test_compose_passes_dagshub_credentials_only_to_backend():
    compose = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text(
        encoding="utf-8"
    )
    services = compose.split("services:", 1)[1].split("\nvolumes:\n", 1)[0]
    backend = services.split("  backend:", 1)[1].split("  frontend:", 1)[0]
    before_backend = services.split("  backend:", 1)[0]
    frontend = services.split("  frontend:", 1)[1]
    assert "MLFLOW_TRACKING_USERNAME:" in backend
    assert "MLFLOW_TRACKING_PASSWORD:" in backend
    assert (
        "MLFLOW_TRACKING_URI: https://dagshub.com/Wendergfs/industrialguard-ai.mlflow"
        in backend
    )
    assert "MLFLOW_TRACKING_USERNAME" not in before_backend + frontend
    assert "MLFLOW_TRACKING_PASSWORD" not in before_backend + frontend
    assert "mlflow_data" not in compose


def test_dagshub_selects_shared_experiment_and_managed_artifact_uri(tmp_path):
    managed = SimpleNamespace(
        experiment_id="remote-exp-7",
        artifact_location="mlflow-artifacts:/remote-uuid",
    )
    mlflow = FakeMlflow(managed)
    uri = configure_mlflow_backend(
        tmp_path,
        mlflow,
        experiment_name=PHASE8_EXPERIMENT_NAME,
        environ=remote_environment(),
    )
    assert uri == DAGSHUB_TRACKING_URI
    assert mlflow.tracking_uris == [DAGSHUB_TRACKING_URI]
    assert mlflow.registry_uris == [DAGSHUB_TRACKING_URI]
    assert mlflow.selected == [{"experiment_id": "remote-exp-7"}]
    assert not mlflow.created
    assert not (tmp_path / "runs" / "mlflow").exists()


def test_remote_experiment_creation_is_explicit_and_uses_server_default_artifacts(
    tmp_path,
):
    mlflow = FakeMlflow()
    uri = configure_mlflow_backend(
        tmp_path,
        mlflow,
        initialize_remote_experiment=True,
        environ=remote_environment(),
    )
    assert uri == DAGSHUB_TRACKING_URI
    assert mlflow.created == [(PHASE8_EXPERIMENT_NAME, {})]
    assert mlflow.selected == [{"experiment_id": "remote-exp-1"}]
    assert not (tmp_path / "runs" / "mlflow").exists()


def test_missing_remote_experiment_does_not_create_or_fall_back(tmp_path):
    mlflow = FakeMlflow()
    with pytest.raises(RuntimeError, match="explicit --initialize-remote-experiment"):
        configure_mlflow_backend(tmp_path, mlflow, environ=remote_environment())
    assert mlflow.tracking_uris == [DAGSHUB_TRACKING_URI]
    assert not mlflow.created
    assert not (tmp_path / "runs" / "mlflow").exists()


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("MLFLOW_TRACKING_TOKEN", "stale-token", "MLFLOW_TRACKING_TOKEN"),
        ("MLFLOW_TRACKING_INSECURE_TLS", "true", "INSECURE_TLS"),
    ],
)
def test_remote_rejects_unsafe_stale_auth_settings_before_connecting(
    tmp_path, name, value, message
):
    mlflow = FakeMlflow()
    with pytest.raises(ValueError, match=message):
        configure_mlflow_backend(
            tmp_path, mlflow, environ=remote_environment(**{name: value})
        )
    assert not mlflow.tracking_uris
    assert not (tmp_path / "runs" / "mlflow").exists()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MLFLOW_EXPERIMENT_NAME", "unrelated-experiment"),
        ("MLFLOW_EXPERIMENT_ID", "unrelated-id"),
    ],
)
def test_remote_rejects_stale_experiment_selectors(tmp_path, name, value):
    experiment = SimpleNamespace(
        experiment_id="remote-exp-7",
        artifact_location="mlflow-artifacts:/remote-uuid",
    )
    mlflow = FakeMlflow(experiment)
    with pytest.raises(ValueError, match="conflicts"):
        configure_mlflow_backend(
            tmp_path, mlflow, environ=remote_environment(**{name: value})
        )
    assert mlflow.selected == []


@pytest.mark.parametrize(
    "missing",
    [DAGSHUB_TRACKING_URI_ENV, DAGSHUB_USERNAME_ENV, DAGSHUB_PASSWORD_ENV],
)
def test_each_required_remote_setting_is_checked_before_mlflow_configuration(
    tmp_path, missing
):
    env = remote_environment()
    env.pop(missing)
    mlflow = FakeMlflow()
    with pytest.raises(ValueError, match=missing):
        configure_mlflow_backend(tmp_path, mlflow, environ=env)
    assert not mlflow.tracking_uris
    assert not (tmp_path / "runs" / "mlflow").exists()


@pytest.mark.parametrize(
    "uri",
    [
        "http://dagshub.com/Wendergfs/industrialguard-ai.mlflow",
        "https://example.invalid/Wendergfs/industrialguard-ai.mlflow",
        "https://dagshub.com/other/repository.mlflow",
        "https://user:password@dagshub.com/Wendergfs/industrialguard-ai.mlflow",
    ],
)
def test_invalid_remote_uri_is_rejected_without_echoing_it(tmp_path, uri):
    mlflow = FakeMlflow()
    with pytest.raises(ValueError, match="configured HTTPS DagsHub endpoint") as error:
        configure_mlflow_backend(
            tmp_path,
            mlflow,
            environ=remote_environment(**{DAGSHUB_TRACKING_URI_ENV: uri}),
        )
    assert "password" not in str(error.value)
    assert not mlflow.tracking_uris


def test_remote_mode_rejects_local_artifact_uri(tmp_path):
    mlflow = FakeMlflow(
        SimpleNamespace(
            experiment_id="remote-exp", artifact_location="file:///tmp/mlruns"
        )
    )
    with pytest.raises(RuntimeError, match="not DagsHub-managed"):
        configure_mlflow_backend(tmp_path, mlflow, environ=remote_environment())
    assert not (tmp_path / "runs" / "mlflow").exists()


def test_remote_configuration_errors_never_silently_use_local_backend(tmp_path):
    mlflow = FakeMlflow()
    with pytest.raises(ValueError, match=DAGSHUB_PASSWORD_ENV):
        configure_mlflow_backend(
            tmp_path,
            mlflow,
            environ=remote_environment(**{DAGSHUB_PASSWORD_ENV: ""}),
        )
    assert mlflow.tracking_uris == []
    assert mlflow.created == []
    assert not (tmp_path / "runs" / "mlflow").exists()


def test_remote_preflight_exception_is_sanitized(tmp_path):
    class FailingMlflow(FakeMlflow):
        def get_experiment_by_name(self, name):
            raise RuntimeError(
                "authorization failed for synthetic-token-value-never-real"
            )

    mlflow = FailingMlflow()
    with pytest.raises(RuntimeError) as error:
        configure_mlflow_backend(tmp_path, mlflow, environ=remote_environment())
    assert "synthetic-token-value-never-real" not in str(error.value)
    assert re.search(r"credentials were omitted", str(error.value), re.IGNORECASE)
    assert not (tmp_path / "runs" / "mlflow").exists()


def test_credential_redaction_and_optional_member_tag():
    message = redact_mlflow_error(
        RuntimeError("bad auth: synthetic-token-value-never-real"),
        remote_environment(),
    )
    assert "synthetic-token-value-never-real" not in message
    assert "<redacted>" in message
    assert "Authorization: Bearer <redacted>" in redact_mlflow_error(
        RuntimeError("Authorization: Bearer syntheticbearervalue123456"), {}
    )
    assert "stale-token-value" not in redact_mlflow_error(
        RuntimeError("token=stale-token-value"),
        {"MLFLOW_TRACKING_TOKEN": "stale-token-value"},
    )
    assert team_member_tag({TEAM_MEMBER_ENV: "collaborator-1"}) == {
        "team_member": "collaborator-1"
    }
    with pytest.raises(ValueError, match="non-secret identifier"):
        team_member_tag({TEAM_MEMBER_ENV: "contains a space"})


def test_benchmark_retains_parent_and_nested_child_runs():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_benchmark.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    run_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "start_run"
    ]
    assert any(
        not any(keyword.arg == "nested" for keyword in call.keywords)
        for call in run_calls
    )
    assert any(
        any(
            keyword.arg == "nested" and keyword.value.value is True
            for keyword in call.keywords
        )
        for call in run_calls
    )


def test_shared_phase8_experiment_name_is_stable():
    assert PHASE8_EXPERIMENT_NAME == "IndustrialGuard-Phase8-Multi-Category-Benchmark"


def test_colab_notebook_defaults_to_preflight_without_execution_or_export():
    import json

    notebook = (
        Path(__file__).resolve().parents[1]
        / "notebooks"
        / "colab"
        / "03_phase8_padim_mpdd_bracket_black.ipynb"
    )
    payload = json.loads(notebook.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in payload["cells"]
        if cell.get("cell_type") == "code"
    )
    # This release keeps the execution-bearing local notebook out of Git; test
    # only the defaults present in the committed notebook snapshot here.
    assert "RUN_BENCHMARK = False" in code
    assert "EXPORT_TO_DRIVE = False" in code
