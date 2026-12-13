"""Explicitly initialize the shared DagsHub MLflow experiment, without a run."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from industrialguard.mlops.tracking import (
    PHASE8_EXPERIMENT_NAME,
    configure_mlflow_backend,
)


def main() -> int:
    """Create the remote experiment only when explicitly invoked by an operator."""
    try:
        import mlflow
    except ImportError as exc:
        raise SystemExit(
            "MLflow is required; install the project's declared mlops extra first."
        ) from exc

    tracking_uri = configure_mlflow_backend(
        Path(__file__).resolve().parents[1],
        mlflow,
        experiment_name=PHASE8_EXPERIMENT_NAME,
        backend="dagshub",
        initialize_remote_experiment=True,
    )
    print(f"Initialized shared MLflow experiment: {PHASE8_EXPERIMENT_NAME}")
    print(f"Tracking URI: {tracking_uri}")
    print("DagsHub-managed artifact URI validation passed.")
    print("No MLflow run was created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
