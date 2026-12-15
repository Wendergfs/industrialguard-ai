"""Regression checks for the non-authoritative owner-review evidence ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "docs" / "governance" / "authorization_evidence_registry.json"
SCHEMA = ROOT / "schemas" / "authorization_evidence_registry.schema.json"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def test_owner_ledger_schema_and_records_are_complete() -> None:
    ledger = _read_json(LEDGER)
    schema = _read_json(SCHEMA)
    assert ledger["schema_name"] == schema["properties"]["schema_name"]["const"]
    assert ledger["schema_version"] == "1.0"
    assert ledger["registry_role"] == "owner_review_ledger_not_runtime_authorization"
    assert {item["dataset_id"] for item in ledger["datasets"]} == {"mpdd", "mvtec"}

    required = set(schema["$defs"]["dataset"]["required"])
    evidence_required = set(schema["$defs"]["evidence_file"]["required"])
    for dataset in ledger["datasets"]:
        assert required == set(dataset)
        assert dataset["authorization_status"] in {
            "PENDING",
            "UNDER_REVIEW",
            "PERMISSION_REQUESTED",
            "AUTHORIZED",
            "REJECTED",
            "EXPIRED",
            "QUARANTINED",
        }
        assert dataset["authorization_status"] == "PENDING"
        assert dataset["reviewer"] is None
        assert dataset["permission_request_date"] is None
        assert dataset["permission_response_date"] is None
        for evidence in dataset["evidence_files"]:
            assert evidence_required == set(evidence)
            evidence_path = ROOT / evidence["path"]
            digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
            assert digest == evidence["evidence_sha256"]


def test_production_registries_remain_non_authorizing_and_quarantined() -> None:
    production = _read_json(ROOT / "configs" / "governance" / "dataset_governance.json")
    quarantine = _read_json(
        ROOT / "configs" / "governance" / "quarantine_registry.json"
    )

    assert production["evaluation_protocol"]["status"] == "BLOCKED"
    assert set(production["datasets"]) == {"mpdd", "mvtec"}
    for dataset in production["datasets"].values():
        assert dataset["governance_status"] == "AUDIT_PENDING"
        assert dataset["authorized_usages"] == []

    by_scope = {
        (item["dataset"], item["category"], item["split"]): item
        for item in quarantine["entries"]
    }
    assert by_scope[("mpdd", "bracket_black", "test")]["quarantined"] is True
    assert by_scope[("mvtec", "screw", "test")]["quarantined"] is True
    assert by_scope[("mvtec", "metal_nut", "test")]["quarantined"] is True


def test_owner_declaration_is_not_treated_as_permission() -> None:
    attestation = _read_json(
        ROOT
        / "reports"
        / "experiments"
        / "phase11"
        / "governance"
        / "project_owner_usage_attestation.json"
    )
    assert attestation["status"] == "UNSIGNED_OWNER_DECLARATION"
    assert attestation["dataset_owner_permission"] is False
    assert attestation["identity_verified"] is False
