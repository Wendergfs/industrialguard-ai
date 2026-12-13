"""Export only Phase 12 local MLflow model-version runs and historical references."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mlflow

from industrialguard.mlops.model_tracking import (
    PHASE12_EXPERIMENT,
    configure_phase12_tracking,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    configure_phase12_tracking(root, mlflow)
    experiment = mlflow.get_experiment_by_name(PHASE12_EXPERIMENT)
    client = mlflow.tracking.MlflowClient()
    runs = (
        client.search_runs(
            [experiment.experiment_id], order_by=["attributes.start_time ASC"]
        )
        if experiment
        else []
    )
    rows = []
    for run in runs:
        rows.append(
            {
                "run_id": run.info.run_id,
                **run.data.params,
                **run.data.metrics,
                **{f"tag_{key}": value for key, value in run.data.tags.items()},
            }
        )
    historical_path = root / "reports/phase11/phase11_comparison.json"
    historical = (
        json.loads(historical_path.read_text(encoding="utf-8"))
        if historical_path.exists()
        else None
    )
    output = root / "reports/phase12"
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "source_experiment": PHASE12_EXPERIMENT,
        "tracking_backend": "local_sqlite",
        "runs": rows,
        "phase11_historical_reference": historical,
    }
    (output / "experiment_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    fields = sorted({key for row in rows for key in row}) or ["run_id"]
    with (output / "experiment_comparison.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Exported {len(rows)} local Phase 12 MLflow runs; historical Phase 11 reference included"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
