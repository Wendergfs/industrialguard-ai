from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from industrialguard.orchestration import tasks
from industrialguard.orchestration.flows import training


def _params(tmp_path: Path, **updates):
    payload = {
        "generation": {"seed": 42},
        "preprocessing": {"image_size": 64},
        "model": {"name": "padim"},
        "evaluation": {"designation": "SYNTHETIC", "threshold_quantile": 0.95},
        "phase3": {
            "tracking": {
                "enabled": False,
                "initialize_remote_experiment": False,
            }
        },
    }
    payload.update(updates)
    path = tmp_path / "params.yaml"
    import yaml

    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_configuration_validation_defaults_to_synthetic_targets(tmp_path):
    params = _params(tmp_path)
    result = tasks.validate_synthetic_configuration.fn(tmp_path, params, "full")
    assert result["data_designation"] == "SYNTHETIC"
    assert result["tracking_enabled"] is False
    assert result["targets"] == ["export", "phase3_synthetic_baselines"]


def test_configuration_rejects_invalid_mode_before_dvc(tmp_path):
    params = _params(tmp_path)
    with pytest.raises(ValueError, match="mode must be"):
        tasks.validate_synthetic_configuration.fn(tmp_path, params, "all")


@pytest.mark.parametrize("dataset_id", ["mpdd", "mvtec"])
def test_configuration_rejects_real_dataset_ids(tmp_path, dataset_id):
    params = _params(tmp_path, dataset_id=dataset_id)
    with pytest.raises(PermissionError, match="dataset ID"):
        tasks.validate_synthetic_configuration.fn(tmp_path, params, "phase2")


def test_configuration_rejects_missing_marker_and_legacy_bypass(tmp_path):
    params = _params(tmp_path, evaluation={"designation": "REAL"})
    with pytest.raises(PermissionError, match="SYNTHETIC"):
        tasks.validate_synthetic_configuration.fn(tmp_path, params, "phase2")
    params = _params(tmp_path, governance={"skip_governance": True})
    with pytest.raises(PermissionError, match="bypass"):
        tasks.validate_synthetic_configuration.fn(tmp_path, params, "phase2")


def test_missing_scope_fails_when_required(tmp_path):
    with pytest.raises(FileNotFoundError, match="manifests"):
        tasks.validate_synthetic_dataset_scope.fn(tmp_path, required=True)
    assert (
        tasks.validate_synthetic_dataset_scope.fn(tmp_path, required=False)["status"]
        == "not_materialized_yet"
    )


def test_dvc_command_failure_preserves_result_and_has_no_retry(monkeypatch, tmp_path):
    invoked = {}

    def fake_run(*args, **kwargs):
        invoked["command"] = args[0]
        return type(
            "Completed",
            (),
            {"returncode": 3, "stdout": "stage output", "stderr": "failed stage"},
        )()

    monkeypatch.setattr(
        tasks.subprocess,
        "run",
        fake_run,
    )
    with pytest.raises(tasks.DvcExecutionError, match="failed stage") as raised:
        tasks.run_dvc_pipeline.fn(tmp_path, ["phase3_synthetic_baselines"])
    assert raised.value.result["exit_code"] == 3
    assert invoked["command"] == [
        tasks.sys.executable,
        "-m",
        "dvc",
        "repro",
        "phase3_synthetic_baselines",
    ]
    assert raised.value.result["command"] == [
        "python",
        "-m",
        "dvc",
        "repro",
        "phase3_synthetic_baselines",
    ]
    assert tasks.run_dvc_pipeline.retries == 0
    with pytest.raises(ValueError, match="allow-list"):
        tasks.run_dvc_pipeline.fn(tmp_path, ["push"])


def test_dvc_timeout_preserves_partial_output(monkeypatch, tmp_path):
    def timeout(*args, **kwargs):
        raise tasks.subprocess.TimeoutExpired(
            cmd=args[0],
            timeout=kwargs["timeout"],
            output=b"partial stdout",
            stderr=b"partial stderr",
        )

    monkeypatch.setattr(tasks.subprocess, "run", timeout)
    with pytest.raises(tasks.DvcExecutionError, match="timed out") as raised:
        tasks.run_dvc_pipeline.fn(tmp_path, ["export"])
    assert raised.value.result["exit_code"] is None
    assert "partial stdout" in raised.value.result["stdout"]


def test_local_dvc_status_requires_up_to_date_result(monkeypatch, tmp_path):
    monkeypatch.setattr(
        tasks.subprocess,
        "run",
        lambda *args, **kwargs: type(
            "Completed",
            (),
            {
                "returncode": 0,
                "stdout": "Data and pipelines are up to date.",
                "stderr": "",
            },
        )(),
    )
    assert tasks.verify_local_dvc_state.fn(tmp_path)["exit_code"] == 0
    monkeypatch.setattr(
        tasks.subprocess,
        "run",
        lambda *args, **kwargs: type(
            "Completed",
            (),
            {"returncode": 0, "stdout": "changed: params.yaml", "stderr": ""},
        )(),
    )
    with pytest.raises(RuntimeError, match="changed or untracked"):
        tasks.verify_local_dvc_state.fn(tmp_path)


def test_artifact_missing_and_checksum_mismatch_are_rejected(tmp_path):
    directory = tmp_path / "artifact"
    directory.mkdir()
    manifest = directory / "checksums.json"
    manifest.write_text(
        json.dumps(
            {
                "data_designation": "SYNTHETIC",
                "algorithm": "SHA-256",
                "files": {"output.json": "0" * 64},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing"):
        tasks._verify_checksum_manifest(directory, manifest)
    output = directory / "output.json"
    output.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        tasks._verify_checksum_manifest(directory, manifest)
    correct = hashlib.sha256(output.read_bytes()).hexdigest()
    manifest.write_text(
        json.dumps(
            {
                "data_designation": "SYNTHETIC",
                "algorithm": "SHA-256",
                "files": {"output.json": correct},
            }
        ),
        encoding="utf-8",
    )
    assert tasks._verify_checksum_manifest(directory, manifest) == 1


def test_mlflow_disabled_and_requested_failure(tmp_path):
    assert tasks.verify_mlflow_outcome.fn(tmp_path, False) == {
        "status": "disabled",
        "runs": 0,
        "registry_versions": 0,
    }
    with pytest.raises(FileNotFoundError, match="status artifact"):
        tasks.verify_mlflow_outcome.fn(tmp_path, True)


def test_workflow_report_is_append_only(tmp_path):
    report = {"state": "completed", "data_designation": "SYNTHETIC"}
    path = tasks.write_workflow_report.fn(tmp_path, report, "workflow-test.json")
    assert json.loads((tmp_path / path).read_text(encoding="utf-8")) == report
    with pytest.raises(FileExistsError, match="overwrite"):
        tasks.write_workflow_report.fn(tmp_path, report, "workflow-test.json")


def test_workflow_report_directory_is_configurable_but_confined(tmp_path, monkeypatch):
    monkeypatch.setenv("INDUSTRIALGUARD_REPORT_DIR", "persistent/reports")
    relative = tasks.write_workflow_report.fn(
        tmp_path, {"state": "completed"}, "relative.json"
    )
    assert relative == "persistent/reports/relative.json"
    assert (tmp_path / relative).is_file()

    monkeypatch.setenv("INDUSTRIALGUARD_REPORT_DIR", "../outside")
    with pytest.raises(ValueError, match="inside project root"):
        tasks.write_workflow_report.fn(
            tmp_path, {"state": "completed"}, "rejected.json"
        )


def test_complete_prefect_flow_uses_tasks_and_writes_success_report(
    tmp_path, monkeypatch
):
    params = _params(tmp_path)
    monkeypatch.setattr(
        training,
        "validate_synthetic_configuration",
        lambda root, params_file, mode: {
            "mode": mode,
            "dataset_id": "synthetic-phase2-industrial-v1",
            "data_designation": "SYNTHETIC",
            "tracking_enabled": False,
            "targets": ["export", "phase3_synthetic_baselines"],
        },
    )
    monkeypatch.setattr(
        training,
        "validate_synthetic_dataset_scope",
        lambda root, required: {"status": "validated", "data_designation": "SYNTHETIC"},
    )
    monkeypatch.setattr(
        training,
        "run_dvc_pipeline",
        lambda root, targets: {"exit_code": 0, "command": ["dvc", "repro", *targets]},
    )
    monkeypatch.setattr(
        training,
        "verify_local_dvc_state",
        lambda root: {"exit_code": 0, "stdout": "Data and pipelines are up to date."},
    )
    monkeypatch.setattr(
        training,
        "verify_workflow_artifacts",
        lambda root, mode, tracking_enabled: {
            "data_designation": "SYNTHETIC",
            "artifacts": {},
        },
    )
    monkeypatch.setattr(
        training,
        "verify_mlflow_outcome",
        lambda root, enabled: {"status": "disabled", "runs": 0, "registry_versions": 0},
    )
    report = training.industrialguard_training_flow(
        project_root=tmp_path, params_file=params, mode="full"
    )
    assert report["state"] == "completed"
    assert report["mlflow"]["status"] == "disabled"
    assert (tmp_path / report["report_path"]).is_file()
