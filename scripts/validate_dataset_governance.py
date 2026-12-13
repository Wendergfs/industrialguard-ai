"""Validate a governed execution manifest or produce a readiness decision."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from industrialguard.data.governance import (
    evaluate_readiness,
    load_json_object,
    validate_governance_manifest,
)
from industrialguard.data.governance_enforcement import (
    authorize_execution,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "configs" / "governance" / "dataset_governance.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser(
        "validate", help="Validate schema and fingerprints only"
    )
    validate.add_argument("--manifest", required=True)
    gate = subparsers.add_parser(
        "gate", help="Evaluate readiness for one dataset/category"
    )
    gate.add_argument("--manifest", required=True)
    gate.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    gate.add_argument("--trust-root-registry")
    gate.add_argument("--trust-root-registry-sha256")
    gate.add_argument("--category", required=True)
    gate.add_argument(
        "--sample-id",
        action="append",
        required=True,
        help="Explicit sample ID in the manifest; repeat to authorize a set.",
    )
    gate.add_argument(
        "--usage",
        required=True,
        choices=(
            "training",
            "validation",
            "calibration",
            "benchmark",
            "final_evaluation",
            "commercial",
        ),
    )
    args = parser.parse_args()
    try:
        manifest = load_json_object(args.manifest)
        if args.command == "validate":
            result = validate_governance_manifest(manifest)
        else:
            registry = load_json_object(args.registry)
            quarantine_path = Path(args.registry).with_name("quarantine_registry.json")
            if quarantine_path.is_file():
                registry["quarantine_registry"] = load_json_object(str(quarantine_path))
            explicit_ids = set(args.sample_id)
            result = evaluate_readiness(
                manifest,
                registry,
                usage=args.usage,
                category=args.category,
                sample_ids=explicit_ids,
            )
            if result.get("decision") == "GO":
                try:
                    capability = authorize_execution(
                        args.manifest,
                        args.registry,
                        usage=args.usage,
                        categories=[args.category],
                        sample_ids=explicit_ids,
                        evidence_root=Path(args.registry).resolve().parent / "evidence",
                        trust_root_registry_path=args.trust_root_registry,
                        expected_trust_root_registry_sha256=args.trust_root_registry_sha256,
                    )
                    result["execution_authorization"] = capability.decision_trace()
                except (OSError, ValueError, PermissionError) as exc:
                    result["decision"] = "NO_GO"
                    result.setdefault("failed_checks", []).append(
                        {
                            "code": "runtime_authorization_failed",
                            "message": f"Runtime authorization failed: {type(exc).__name__}",
                        }
                    )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"Governance validation failed: {type(exc).__name__}")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result.get("valid", result.get("decision") == "GO") else 2


if __name__ == "__main__":
    raise SystemExit(main())
