"""Validate a labeled independent-validation CSV without running a model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from industrialguard.data.validation_manifest import validate_validation_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="CSV manifest path")
    parser.add_argument("--root", required=True, help="Root for relative data paths")
    parser.add_argument(
        "--category",
        action="append",
        help="Limit selected records; repeat for multiple benchmark categories",
    )
    parser.add_argument(
        "--dataset-config",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "dataset.yaml"),
    )
    parser.add_argument(
        "--policy",
        choices=("structural", "supervised"),
        default="structural",
        help="supervised requires official archives configured for provenance checks",
    )
    parser.add_argument(
        "--provenance-metadata",
        help="Companion CSV with collection and preserved-original metadata",
    )
    args = parser.parse_args()
    report = validate_validation_manifest(
        args.manifest,
        args.root,
        categories=set(args.category) if args.category else None,
        dataset_config=args.dataset_config,
        policy=args.policy,
        provenance_metadata=args.provenance_metadata,
    )
    print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
