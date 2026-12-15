"""Run the existing orchestration CLI while teeing output to a persistent log."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def run_cli(arguments: list[str], log_path: Path) -> int:
    """Execute the Prefect CLI and preserve combined output and its exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "industrialguard.orchestration.cli",
        *arguments,
    ]
    with log_path.open("a", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError("Unable to capture orchestration process output")
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        return process.wait()


def main() -> None:
    log_path = Path(
        os.environ.get(
            "INDUSTRIALGUARD_LOG_FILE",
            "/var/lib/industrialguard/logs/pipeline.log",
        )
    )
    raise SystemExit(run_cli(sys.argv[1:], log_path))


if __name__ == "__main__":
    main()
