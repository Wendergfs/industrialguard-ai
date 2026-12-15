"""Static safety checks for the Phase 6 GitHub Actions workflows."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = ROOT / ".github/workflows"
PINNED_ACTION = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}$")


def _workflow(name: str) -> dict:
    return yaml.load(
        (WORKFLOW_DIR / name).read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )


def test_all_external_actions_are_pinned_to_full_commit_shas():
    for path in WORKFLOW_DIR.glob("*.yml"):
        payload = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        for job in payload.get("jobs", {}).values():
            for step in job.get("steps", []):
                action = step.get("uses", "")
                if action and not action.startswith("./"):
                    assert PINNED_ACTION.fullmatch(action), (path.name, action)


def test_ci_keeps_quality_test_governance_and_informational_notebook_jobs():
    workflow = _workflow("ci.yml")
    assert "workflow_call" in workflow["on"]
    assert workflow["permissions"] == {"contents": "read"}
    assert {"tests", "lint", "types", "dependency-check", "governance"}.issubset(
        workflow["jobs"]
    )
    assert workflow["jobs"]["tests"]["steps"][-1]["uses"].startswith(
        "actions/upload-artifact@"
    )
    notebook = workflow["jobs"]["notebook-quality"]
    assert notebook["continue-on-error"] == "true"
    assert "ruff check notebooks/" in str(notebook["steps"])


def test_governance_ci_uses_non_approved_synthetic_fixtures():
    workflow = _workflow("ci.yml")
    governance_steps = workflow["jobs"]["governance"]["steps"]
    commands = "\n".join(step.get("run", "") for step in governance_steps)
    assert "tests.ci_config_fixtures" in commands
    assert "test_governance_signatures.py" in commands
    assert "test_governance_enforcement.py" in commands
    assert "test_cli_governance_gate.py" in commands
    assert "dvc pull" not in commands.lower()
    assert "MLFLOW_TRACKING_PASSWORD" not in commands


def test_api_smoke_uses_only_noncredential_mlflow_interpolation_sentinels():
    workflow = _workflow("ci.yml")
    smoke = workflow["jobs"]["deployment-smoke"]
    assert smoke["env"] == {
        "MLFLOW_TRACKING_USERNAME": "ci-placeholder-not-a-credential",
        "MLFLOW_TRACKING_PASSWORD": "ci-placeholder-not-a-token",
    }
    commands = "\n".join(step.get("run", "") for step in smoke["steps"])
    assert "deployment_smoke_test.py" in commands
    assert "dagshub" not in commands.lower()


def test_docker_full_pipeline_is_opt_in_and_reports_persisted_outputs():
    workflow = _workflow("docker-ci.yml")
    assert workflow["on"]["workflow_dispatch"]["inputs"]["run_full_pipeline"][
        "default"
    ] == "false"
    full = workflow["jobs"]["full-synthetic-pipeline"]
    assert "workflow_dispatch" in full["if"]
    assert "workflow_call" in full["if"]
    commands = "\n".join(step.get("run", "") for step in full["steps"])
    assert "--mode full" in commands
    assert "verify_workflow_artifacts.fn" in commands
    assert '"status": "disabled"' in commands
    assert "docker-compose.pipeline.yml down" in commands
    assert "down -v" not in commands


def test_image_publish_is_default_branch_gated_and_permissions_are_scoped():
    workflow = _workflow("publish-image.yml")
    publish = workflow["jobs"]["publish"]
    expected_guard = "github.ref == format('refs/heads/{0}', github.event.repository.default_branch)"
    assert publish["if"] == expected_guard
    assert workflow["jobs"]["ci"]["if"] == expected_guard
    assert workflow["jobs"]["docker-validation"]["if"] == expected_guard
    assert "ci" in publish["needs"] and "docker-validation" in publish["needs"]
    assert publish["permissions"] == {"contents": "read", "packages": "write"}
    assert workflow["permissions"] == {"contents": "read"}
    assert "${{ secrets.GITHUB_TOKEN }}" in str(publish["steps"])
    assert "DAGSHUB_TOKEN" not in str(workflow)
