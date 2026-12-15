from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_pipeline_dockerfile_is_runtime_only_and_non_root():
    dockerfile = (ROOT / "Dockerfile.pipeline").read_text(encoding="utf-8")
    assert dockerfile.startswith("FROM python:3.11")
    assert ".[mlops,orchestration,evaluation]" in dockerfile
    assert '"torchvision>=0.25.0"' in dockerfile
    assert "dvc init --no-scm --quiet" in dockerfile
    assert "USER industrialguard:industrialguard" in dockerfile
    assert (
        'ENTRYPOINT ["python", "-m", "industrialguard.orchestration.docker_entrypoint"]'
    ) in dockerfile
    assert ".[dev]" not in dockerfile
    assert "COPY . ." not in dockerfile


def test_pipeline_compose_has_one_shot_safe_service_and_persistent_volumes():
    compose = yaml.safe_load(
        (ROOT / "docker-compose.pipeline.yml").read_text(encoding="utf-8")
    )
    assert set(compose["services"]) == {"pipeline"}
    pipeline = compose["services"]["pipeline"]
    assert pipeline["restart"] == "no"
    assert pipeline["command"] == [
        "--mode",
        "\u0024{INDUSTRIALGUARD_MODE:-full}",
    ]
    assert pipeline["environment"]["PREFECT_LOGGING_LEVEL"] == (
        "\u0024{PREFECT_LOGGING_LEVEL:-INFO}"
    )
    volume_targets = {
        volume["target"] if isinstance(volume, dict) else volume.split(":")[-1]
        for volume in pipeline["volumes"]
    }
    assert "/var/lib/industrialguard/dvc-cache" in volume_targets
    assert "/app/.cache/phase2_synthetic" in volume_targets
    assert "/app/.cache/phase3_synthetic" in volume_targets
    assert "/app/reports/experiments/phase4" in volume_targets
    assert "/var/lib/industrialguard/logs" in volume_targets
    assert "db" not in compose["services"]
    assert not any(
        "MLFLOW_TRACKING_PASSWORD" in str(value) for value in pipeline.values()
    )
    params_mount = next(
        volume
        for volume in pipeline["volumes"]
        if isinstance(volume, dict) and volume["target"] == "/app/params.yaml"
    )
    lock_mount = next(
        volume
        for volume in pipeline["volumes"]
        if isinstance(volume, dict) and volume["target"] == "/app/dvc.lock"
    )
    assert params_mount["read_only"] is True
    assert "read_only" not in lock_mount


def test_prefect_deployment_template_uses_phase5_image():
    deployment = yaml.safe_load((ROOT / "prefect.yaml").read_text(encoding="utf-8"))
    job_variables = deployment["deployments"][0]["work_pool"]["job_variables"]
    assert job_variables["image"] == "industrialguard-ai-pipeline:phase5"


def test_dockerignore_excludes_secrets_data_and_generated_outputs():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for required in (
        ".dvc",
        ".env",
        ".aws",
        ".cache",
        "data",
        "datasets",
        "checkpoints",
        "reports",
    ):
        assert required in ignored


def test_docker_log_wrapper_streams_output_and_preserves_exit_code(
    tmp_path, monkeypatch, capsys
):
    from industrialguard.orchestration import docker_entrypoint

    calls = {}

    class FakeProcess:
        stdout = iter(("prefect started\n", "flow failed\n"))

        def wait(self):
            return 7

    def fake_popen(command, **kwargs):
        calls["command"] = command
        calls["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(docker_entrypoint.subprocess, "Popen", fake_popen)
    log_file = tmp_path / "logs" / "pipeline.log"
    exit_code = docker_entrypoint.run_cli(["--mode", "phase2"], log_file)

    assert exit_code == 7
    assert calls["command"] == [
        docker_entrypoint.sys.executable,
        "-m",
        "industrialguard.orchestration.cli",
        "--mode",
        "phase2",
    ]
    assert calls["kwargs"]["stderr"] == docker_entrypoint.subprocess.STDOUT
    assert log_file.read_text(encoding="utf-8") == "prefect started\nflow failed\n"
    assert capsys.readouterr().out == "prefect started\nflow failed\n"
