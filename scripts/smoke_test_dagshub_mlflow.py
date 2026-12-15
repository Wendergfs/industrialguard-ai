"""Create one explicit synthetic DagsHub MLflow smoke run and verify retrieval."""

from __future__ import annotations

import hashlib
import importlib
import tempfile
from pathlib import Path

from industrialguard.mlops.tracking import (
    configure_mlflow_backend,
    redact_mlflow_error,
)

EXPERIMENT = "industrialguard-ai-remote-smoke-test"
RUN_NAME = "industrialguard-ai-remote-smoke-test"
ARTIFACT_TEXT = "IndustrialGuard AI DagsHub synthetic connectivity check.\n"


def run_smoke_test(mlflow_module=None) -> dict[str, str]:
    """Write a synthetic run remotely, retrieve it, and verify its artifact hash."""
    mlflow = mlflow_module or importlib.import_module("mlflow")
    configure_mlflow_backend(
        Path.cwd(),
        mlflow,
        experiment_name=EXPERIMENT,
        backend="dagshub",
        initialize_remote_experiment=True,
    )
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or not str(experiment.artifact_location).startswith(
        "mlflow-artifacts:/"
    ):
        raise RuntimeError(
            "Smoke-test experiment is not using DagsHub-managed artifacts"
        )
    expected_hash = hashlib.sha256(ARTIFACT_TEXT.encode("utf-8")).hexdigest()
    client = mlflow.tracking.MlflowClient()
    existing = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{RUN_NAME}'",
        max_results=1,
    )
    if existing:
        raise RuntimeError(
            "A DagsHub smoke-test run with this name already exists; refusing to create a duplicate"
        )
    with tempfile.TemporaryDirectory(prefix="industrialguard-dagshub-smoke-") as tmp:
        artifact = Path(tmp) / "synthetic-smoke.txt"
        artifact.write_bytes(ARTIFACT_TEXT.encode("utf-8"))
        with mlflow.start_run(run_name=RUN_NAME) as active:
            mlflow.set_tags(
                {
                    "industrialguard.operation": "synthetic_remote_smoke_test",
                    "synthetic": "true",
                }
            )
            mlflow.log_param("smoke_test", "true")
            mlflow.log_metric("synthetic_metric", 1.0)
            mlflow.log_artifact(str(artifact))
            run_id = active.info.run_id
        retrieved = client.get_run(run_id)
        artifact_dir = Path(tmp) / "download"
        downloaded = Path(
            client.download_artifacts(run_id, artifact.name, dst_path=str(artifact_dir))
        )
        observed_hash = hashlib.sha256(downloaded.read_bytes()).hexdigest()
        listed = {item.path for item in client.list_artifacts(run_id)}
        if observed_hash != expected_hash or artifact.name not in listed:
            raise RuntimeError(
                "DagsHub smoke artifact retrieval or SHA-256 verification failed"
            )
        if (
            retrieved.data.params.get("smoke_test") != "true"
            or retrieved.data.metrics.get("synthetic_metric") != 1.0
            or retrieved.data.tags.get("synthetic") != "true"
        ):
            raise RuntimeError("DagsHub smoke run metadata could not be retrieved")
        return {
            "experiment_name": EXPERIMENT,
            "experiment_id": str(experiment.experiment_id),
            "run_id": run_id,
            "artifact_uri_scheme": "mlflow-artifacts",
            "artifact_sha256": observed_hash,
            "retrieval": "verified",
        }


def main() -> int:
    try:
        result = run_smoke_test()
    except Exception as exc:  # noqa: BLE001 - SDK errors may contain request context.
        print(f"DagsHub smoke test failed: {redact_mlflow_error(exc)}")
        return 1
    for name, value in result.items():
        print(f"{name}={value}")
    print("Verify the run is visible in the DagsHub experiment UI.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
