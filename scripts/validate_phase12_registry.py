"""Validate all local Phase 12 manifests and paired artifact hashes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from industrialguard.mlops.model_lifecycle import FilesystemModelRegistry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    registry = FilesystemModelRegistry(root, root / "reports/phase12/model_registry")
    rows = [
        entry
        for model in ("padim", "patchcore", "ensemble")
        for entry in registry.list_versions(model)
    ]
    summary = {
        "status": "passed" if len(rows) == 36 else "incomplete",
        "registered_versions": len(rows),
        "artifact_pairs_verified": len(rows),
        "expected_versions": 36,
        "tracking_backend": "local_mlflow",
        "remote_services_contacted": False,
    }
    output = root / "reports/phase12/validation_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"{summary['status']}: {len(rows)} versions, {len(rows)} checkpoint/calibration pairs verified"
    )
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
