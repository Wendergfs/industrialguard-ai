"""Command-line entrypoint for local Prefect execution."""

from __future__ import annotations

import argparse
from pathlib import Path

from industrialguard.orchestration.flows.training import industrialguard_training_flow


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run IndustrialGuard synthetic MLOps flow"
    )
    parser.add_argument("--mode", choices=("phase2", "phase3", "full"), default="full")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--params-file", type=Path, default=Path("params.yaml"))
    arguments = parser.parse_args()
    report = industrialguard_training_flow(
        project_root=arguments.project_root,
        params_file=arguments.params_file,
        mode=arguments.mode,
    )
    print(
        f"Flow {report['flow_run_id']} {report['state']}; "
        f"report={report['report_path']}"
    )


if __name__ == "__main__":
    main()
