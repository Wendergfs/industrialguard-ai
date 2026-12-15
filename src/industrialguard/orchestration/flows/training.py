"""Prefect flow for the existing synthetic-only DVC/MLflow workflow."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prefect import flow
from prefect.context import get_run_context

from industrialguard.orchestration.tasks import (
    DvcExecutionError,
    run_dvc_pipeline,
    validate_synthetic_configuration,
    validate_synthetic_dataset_scope,
    verify_local_dvc_state,
    verify_mlflow_outcome,
    verify_workflow_artifacts,
    write_workflow_report,
)

LOGGER = logging.getLogger("industrialguard.orchestration")


def _flow_run_id() -> str:
    try:
        context = get_run_context()
        run_id = getattr(getattr(context, "flow_run", None), "id", None)
        return str(run_id) if run_id else str(uuid.uuid4())
    except Exception:  # noqa: BLE001 - direct local CLI still has a run context.
        return str(uuid.uuid4())


@flow(name="industrialguard_training_flow", retries=0, timeout_seconds=10800)
def industrialguard_training_flow(
    *,
    project_root: Path | str | None = None,
    params_file: Path | str = Path("params.yaml"),
    mode: str = "full",
) -> dict[str, Any]:
    """Run Phase 2, Phase 3, or both through the DVC CLI and verify results.

    No Prefect server is required for direct local invocation. DVC remote commands
    are never called. DagsHub remains controlled solely by Phase 3 YAML opt-in.
    """
    root = Path(project_root or Path.cwd()).resolve()
    params = Path(params_file)
    run_id = _flow_run_id()
    started_at = datetime.now(UTC)
    dvc_result: dict[str, Any] | None = None
    scope_before: dict[str, Any] | None = None
    scope_after: dict[str, Any] | None = None
    artifact_report: dict[str, Any] | None = None
    dvc_state: dict[str, Any] | None = None
    tracking_report: dict[str, Any] | None = None
    state = "failed"
    error: str | None = None
    try:
        config = validate_synthetic_configuration(root, params, mode)
        scope_before = validate_synthetic_dataset_scope(root, required=False)
        dvc_result = run_dvc_pipeline(root, config["targets"])
        dvc_state = verify_local_dvc_state(root)
        scope_after = validate_synthetic_dataset_scope(root, required=True)
        tracking_enabled = bool(
            config["tracking_enabled"] and mode in {"phase3", "full"}
        )
        artifact_report = verify_workflow_artifacts(root, mode, tracking_enabled)
        tracking_report = verify_mlflow_outcome(root, tracking_enabled)
        state = "completed"
        LOGGER.info("Synthetic workflow completed: flow_run_id=%s", run_id)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, DvcExecutionError):
            dvc_result = exc.result
        LOGGER.exception("Synthetic workflow failed: flow_run_id=%s", run_id)
    finished_at = datetime.now(UTC)
    report = {
        "schema_version": 1,
        "flow_name": "industrialguard_training_flow",
        "flow_run_id": run_id,
        "state": state,
        "mode": mode,
        "data_designation": "SYNTHETIC",
        "project_root": root.name,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": (finished_at - started_at).total_seconds(),
        "dvc": dvc_result,
        "dvc_post_run_status": dvc_state,
        "scope_before_dvc": scope_before,
        "scope_after_dvc": scope_after,
        "artifacts": artifact_report,
        "mlflow": tracking_report,
        "error": error,
    }
    report_name = f"workflow-{run_id}.json"
    report_path = write_workflow_report(root, report, report_name)
    report["report_path"] = report_path
    if state != "completed":
        raise RuntimeError(
            f"Synthetic workflow failed; auditable report: {report_path}; {error}"
        )
    return report
