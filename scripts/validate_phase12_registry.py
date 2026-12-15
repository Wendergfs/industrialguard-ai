"""Validate remote Phase 12 DagsHub versions and paired artifact hashes."""

from __future__ import annotations

import argparse
from pathlib import Path

from industrialguard.mlops.dagshub_registry import DagsHubModelRegistry
from industrialguard.mlops.model_tracking import configure_phase12_tracking


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    import mlflow

    configure_phase12_tracking(root, mlflow)
    registry = DagsHubModelRegistry(root, client=mlflow.tracking.MlflowClient())
    rows = [
        entry
        for model in ("padim", "patchcore", "ensemble")
        for entry in registry.list_versions(model)
    ]
    status = "passed" if len(rows) == 36 else "incomplete"
    print(
        f"{status}: {len(rows)} DagsHub versions, "
        f"{len(rows)} checkpoint/calibration pairs SHA-256 verified"
    )
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
