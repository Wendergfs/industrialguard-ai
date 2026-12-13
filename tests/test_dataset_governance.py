"""Synthetic-only tests for Phase 9 dataset governance and readiness gates."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from industrialguard.data.governance import (
    dataset_content_fingerprint,
    evaluate_readiness,
    manifest_fingerprint,
    split_fingerprint,
    validate_governance_manifest,
)


def _row(
    sample_id: str,
    role: str,
    split: str,
    image_hash: str,
    *,
    label: int = 0,
    group: str | None = None,
) -> dict:
    return {
        "dataset_id": "synthetic-set",
        "category": "part_a",
        "sample_id": sample_id,
        "image_ref": f"images/{sample_id}.png",
        "image_sha256": image_hash * 64,
        "mask_ref": f"masks/{sample_id}.png" if label else None,
        "mask_sha256": ("f" if image_hash != "f" else "e") * 64 if label else None,
        "split": split,
        "role": role,
        "label": label,
        "acquisition_group": group,
        "provenance_ref": "evidence:synthetic-fixture",
        "exposure_status": "UNEXPOSED_VERIFIED",
        "quarantined": False,
        "governance_status": "BENCHMARK_APPROVED",
        "perceptual_fingerprint": None,
    }


def _manifest(rows: list[dict] | None = None) -> dict:
    records = rows or [
        _row("train-1", "TRAIN", "train", "1", group="batch-1"),
        _row("val-1", "VALIDATION", "validation", "2", group="batch-2"),
        _row("cal-1", "CALIBRATION", "calibration", "3", group="batch-3"),
        _row(
            "dev-1",
            "DEVELOPMENT_TEST",
            "development_test",
            "4",
            label=1,
            group="batch-4",
        ),
    ]
    result = {
        "schema_name": "industrialguard.dataset_manifest",
        "schema_version": "1.0",
        "dataset_id": "synthetic-set",
        "dataset_version": "fixture-v1",
        "dataset_source": "synthetic test fixture",
        "license_ref": "evidence:synthetic-permission",
        "governance_status": "BENCHMARK_APPROVED",
        "dataset_fingerprint": dataset_content_fingerprint(records),
        "split_fingerprint": split_fingerprint(records),
        "protocol": {"version": "phase10-v1.0", "status": "LOCKED"},
        "records": records,
    }
    result["manifest_fingerprint"] = manifest_fingerprint(result)
    return result


def _registry(**overrides) -> dict:
    entry = {
        "governance_status": "BENCHMARK_APPROVED",
        "license_status": "NONCOMMERCIAL_RESEARCH_APPROVED",
        "authorized_usages": [
            "training",
            "validation",
            "calibration",
            "benchmark",
            "final_evaluation",
        ],
        "evidence_refs": ["evidence:synthetic-reviewed"],
    }
    entry.update(overrides)
    return {
        "schema_name": "industrialguard.dataset_governance_registry",
        "schema_version": "1.0",
        "evaluation_protocol": {"version": "phase10-v1.0", "status": "LOCKED"},
        "datasets": {"synthetic-set": entry},
        "quarantine_registry": {
            "schema_name": "industrialguard.quarantine_registry",
            "schema_version": "1.0",
            "entries": [],
        },
    }


def _evaluate_explicit(manifest: dict, registry: dict, **kwargs):
    """Scope fixture rows to the role policy under test."""
    if "sample_ids" not in kwargs:
        category = kwargs.get("category")
        roles_by_usage = {
            "training": {"TRAIN"},
            "validation": {"VALIDATION"},
            "calibration": {"CALIBRATION"},
            "benchmark": {"DEVELOPMENT_TEST"},
            "final_evaluation": {"SEALED_HOLDOUT"},
            "commercial": {
                "TRAIN",
                "VALIDATION",
                "CALIBRATION",
                "DEVELOPMENT_TEST",
                "SEALED_HOLDOUT",
            },
        }
        roles = roles_by_usage.get(kwargs.get("usage"), set())
        kwargs["sample_ids"] = {
            row["sample_id"]
            for row in manifest.get("records", [])
            if category is None or row.get("category") == category
            if row.get("role") in roles
        }
    return evaluate_readiness(manifest, registry, **kwargs)


def _refresh(manifest: dict) -> None:
    records = manifest["records"]
    manifest["dataset_fingerprint"] = dataset_content_fingerprint(records)
    manifest["split_fingerprint"] = split_fingerprint(records)
    manifest["manifest_fingerprint"] = manifest_fingerprint(manifest)


def test_valid_synthetic_manifest_and_benchmark_gate_pass():
    manifest = _manifest()
    assert validate_governance_manifest(manifest)["valid"]
    decision = _evaluate_explicit(
        manifest, _registry(), usage="benchmark", category="part_a"
    )
    assert decision["decision"] == "GO"
    assert decision["checks"]["manifest_valid"]


def test_readiness_fails_closed_without_an_explicit_sample_scope():
    result = evaluate_readiness(
        _manifest(), _registry(), usage="benchmark", category="part_a"
    )
    assert result["decision"] == "NO_GO"
    assert "sample_scope_required" in {
        issue["code"] for issue in result["failed_checks"]
    }


def test_documented_conditional_limitation_returns_non_authorizing_conditional_go():
    result = _evaluate_explicit(
        _manifest(),
        _registry(
            conditional_limitations=["Human reviewer must confirm the mock source."]
        ),
        usage="benchmark",
        category="part_a",
    )
    assert result["decision"] == "CONDITIONAL_GO"
    assert result["warnings"]


def test_manifest_fingerprints_are_stable_under_record_order_and_generation_time():
    first = _manifest()
    second = copy.deepcopy(first)
    second["records"] = list(reversed(second["records"]))
    second["generated_at"] = "2099-01-01T00:00:00Z"
    _refresh(second)
    assert dataset_content_fingerprint(first["records"]) == dataset_content_fingerprint(
        second["records"]
    )
    assert split_fingerprint(first["records"]) == split_fingerprint(second["records"])
    assert manifest_fingerprint(first) == manifest_fingerprint(second)


@pytest.mark.parametrize(
    "mutation,code",
    [
        (
            lambda m: m["records"].append(copy.deepcopy(m["records"][0])),
            "duplicate_sample_id",
        ),
        (
            lambda m: m["records"][1].update(
                image_sha256=m["records"][0]["image_sha256"]
            ),
            "cross_role_duplicate_hash",
        ),
        (
            lambda m: m["records"][1].update(
                acquisition_group=m["records"][0]["acquisition_group"]
            ),
            "group_leakage",
        ),
        (lambda m: m["records"][0].update(image_ref="../outside.png"), "unsafe_path"),
        (
            lambda m: m["records"][0].update(image_sha256="not-a-hash"),
            "invalid_image_hash",
        ),
        (lambda m: m["records"][0].update(sample_id=""), "sample_identity"),
        (
            lambda m: m["records"][0].update(governance_status="MADE_UP"),
            "record_governance_status",
        ),
        (lambda m: m.update(schema_version="9.0"), "schema_version"),
        (
            lambda m: m["records"][0].update(role="TRAIN", split="test"),
            "role_split_mismatch",
        ),
    ],
)
def test_invalid_manifest_fails_closed(mutation, code):
    manifest = _manifest()
    mutation(manifest)
    report = validate_governance_manifest(manifest)
    assert not report["valid"]
    assert code in {item["code"] for item in report["errors"]}


def test_same_sample_cannot_be_reused_for_calibration_and_test():
    manifest = _manifest()
    duplicate = copy.deepcopy(manifest["records"][2])
    duplicate.update(split="development_test", role="DEVELOPMENT_TEST")
    manifest["records"].append(duplicate)
    _refresh(manifest)
    codes = {item["code"] for item in validate_governance_manifest(manifest)["errors"]}
    assert "duplicate_sample_id" in codes
    assert "cross_role_duplicate_hash" in codes


def test_quarantined_test_record_is_rejected_even_with_approved_manifest():
    manifest = _manifest()
    manifest["records"][-1]["split"] = "test"
    manifest["records"][-1]["role"] = "DEVELOPMENT_TEST"
    manifest["records"][-1]["quarantined"] = True
    _refresh(manifest)
    result = _evaluate_explicit(
        manifest,
        _registry(),
        usage="benchmark",
        category="part_a",
    )
    assert result["decision"] == "NO_GO"
    assert "sample_quarantined" in {item["code"] for item in result["failed_checks"]}


def test_unknown_exposure_and_unverified_sealed_holdout_are_rejected():
    manifest = _manifest()
    manifest["records"][-1]["exposure_status"] = "EXPOSURE_UNKNOWN"
    _refresh(manifest)
    result = _evaluate_explicit(
        manifest, _registry(), usage="benchmark", category="part_a"
    )
    assert "exposure_unverified" in {item["code"] for item in result["failed_checks"]}
    manifest = _manifest()
    manifest["records"][-1].update(role="SEALED_HOLDOUT", split="sealed_holdout")
    _refresh(manifest)
    result = _evaluate_explicit(
        manifest,
        _registry(),
        usage="benchmark",
        category="part_a",
        sample_ids={manifest["records"][-1]["sample_id"]},
    )
    assert "role_not_authorized" in {item["code"] for item in result["failed_checks"]}


def test_calibration_is_normal_only_and_disjoint():
    manifest = _manifest()
    result = _evaluate_explicit(
        manifest, _registry(), usage="calibration", category="part_a"
    )
    assert result["decision"] == "GO"
    manifest = _manifest([_row("cal-1", "CALIBRATION", "calibration", "a", label=1)])
    result = _evaluate_explicit(
        manifest, _registry(), usage="calibration", category="part_a"
    )
    assert "normal_only_role" in {item["code"] for item in result["failed_checks"]}
    assert "calibration_not_normal_only" in {
        item["code"] for item in result["failed_checks"]
    }


def test_license_and_missing_evidence_block_research_or_commercial_use():
    manifest = _manifest()
    restricted = _registry(
        governance_status="COMMERCIAL_RESTRICTED",
        license_status="CC-BY-NC-SA-4.0-reported",
    )
    result = _evaluate_explicit(
        manifest, restricted, usage="benchmark", category="part_a"
    )
    assert "governance_not_approved" in {
        item["code"] for item in result["failed_checks"]
    }
    commercial = _evaluate_explicit(
        manifest, _registry(), usage="commercial", category="part_a"
    )
    codes = {item["code"] for item in commercial["failed_checks"]}
    assert {"governance_not_approved", "commercial_rights_missing"} <= codes
    no_evidence = _evaluate_explicit(
        manifest, _registry(evidence_refs=[]), usage="benchmark", category="part_a"
    )
    assert "evidence_missing" in {item["code"] for item in no_evidence["failed_checks"]}


def test_manifest_fingerprint_conflict_protocol_and_malformed_json_fail_closed():
    manifest = _manifest()
    manifest["manifest_fingerprint"] = "0" * 64
    assert "manifest_fingerprint_mismatch" in {
        e["code"] for e in validate_governance_manifest(manifest)["errors"]
    }
    manifest = _manifest()
    manifest["protocol"]["status"] = "DRAFT"
    _refresh(manifest)
    result = _evaluate_explicit(
        manifest, _registry(), usage="benchmark", category="part_a"
    )
    assert "protocol_not_locked" in {item["code"] for item in result["failed_checks"]}
    manifest = _manifest()
    manifest["bad_float"] = float("nan")
    assert "manifest_not_strict_json" in {
        e["code"] for e in validate_governance_manifest(manifest)["errors"]
    }


def test_registry_category_split_quarantine_applies_by_manifest_split(tmp_path):
    from industrialguard.data.governance import require_readiness_for_targets

    manifest = _manifest()
    manifest["records"][-1]["split"] = "test"
    _refresh(manifest)
    registry = _registry()
    registry_path = tmp_path / "dataset_governance.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    (tmp_path / "quarantine_registry.json").write_text(
        json.dumps(
            {
                "schema_name": "industrialguard.quarantine_registry",
                "schema_version": "1.0",
                "entries": [
                    {
                        "dataset": "synthetic-set",
                        "category": "part_a",
                        "split": "test",
                        "sample_id": None,
                        "quarantined": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="registry_quarantine"):
        require_readiness_for_targets(
            [str(manifest_path)],
            str(registry_path),
            targets={"synthetic-set": ["part_a"]},
            sample_ids_by_target={("synthetic-set", "part_a"): {"dev-1"}},
            usage="benchmark",
        )


def test_missing_or_malformed_quarantine_registry_fails_closed():
    manifest = _manifest()
    registry = _registry()
    registry.pop("quarantine_registry")
    result = _evaluate_explicit(
        manifest, registry, usage="benchmark", category="part_a"
    )
    assert "quarantine_registry_invalid" in {
        item["code"] for item in result["failed_checks"]
    }
    registry["quarantine_registry"] = {
        "schema_name": "wrong",
        "schema_version": "9",
        "entries": [],
    }
    result = _evaluate_explicit(
        manifest, registry, usage="benchmark", category="part_a"
    )
    assert "quarantine_registry_invalid" in {
        item["code"] for item in result["failed_checks"]
    }


@pytest.mark.parametrize(
    ("dataset_id", "category"),
    [("mpdd", "bracket_black"), ("mvtec", "screw"), ("mvtec", "metal_nut")],
)
def test_checked_in_dataset_registry_remains_no_go(dataset_id, category):
    root = Path(__file__).resolve().parents[1]
    registry = json.loads(
        (root / "configs/governance/dataset_governance.json").read_text(
            encoding="utf-8"
        )
    )
    registry["quarantine_registry"] = json.loads(
        (root / "configs/governance/quarantine_registry.json").read_text(
            encoding="utf-8"
        )
    )
    manifest = _manifest(
        [_row("dev-sample", "DEVELOPMENT_TEST", "development_test", "a", label=1)]
    )
    manifest["dataset_id"] = dataset_id
    manifest["records"][0]["dataset_id"] = dataset_id
    manifest["records"][0]["category"] = category
    _refresh(manifest)
    result = _evaluate_explicit(
        manifest, registry, usage="benchmark", category=category
    )
    assert result["decision"] == "NO_GO"
    codes = {item["code"] for item in result["failed_checks"]}
    assert "governance_not_approved" in codes
    assert "license_usage_not_authorized" in codes


def test_training_cli_requires_governance_manifest_before_model_or_data_access():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "train_model.py"),
            "--config",
            str(root / "configs" / "models" / "padim.yaml"),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert (
        "the following arguments are required: --governance-manifest" in result.stderr
    )
