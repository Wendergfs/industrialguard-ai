"""CLI regression tests for fail-closed governance preflight ordering.

Fixtures are synthetic and live under pytest temporary directories. The tests
call CLI ``main`` functions directly so sentinels can prove that governance
rejection precedes any model, checkpoint, data, subprocess, or MLflow work.
"""

from __future__ import annotations

import base64
import builtins
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from industrialguard.data.governance import (
    dataset_content_fingerprint,
    manifest_fingerprint,
    split_fingerprint,
)
from industrialguard.data.governance_signatures import (
    build_signed_envelope,
    trust_registry_fingerprint,
)

DATASET = "mpdd"
CATEGORY = "bracket_black"
EVIDENCE_ID = "synthetic-cli-evidence"
ISSUED_AT = "2026-12-01T00:00:00Z"


def _load_cli(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _record(sample_id: str, role: str, split: str, index: int) -> dict:
    return {
        "dataset_id": DATASET,
        "category": CATEGORY,
        "sample_id": sample_id,
        "image_ref": f"images/{sample_id}.png",
        "image_sha256": f"{index:064x}",
        "mask_ref": None,
        "mask_sha256": None,
        "split": split,
        "role": role,
        "label": 0,
        "acquisition_group": f"group-{sample_id}",
        "provenance_ref": f"evidence:{EVIDENCE_ID}",
        "exposure_status": "UNEXPOSED_VERIFIED",
        "quarantined": False,
        "governance_status": "BENCHMARK_APPROVED",
        "perceptual_fingerprint": None,
    }


def _refresh_fingerprints(manifest: dict) -> None:
    manifest["dataset_fingerprint"] = dataset_content_fingerprint(manifest["records"])
    manifest["split_fingerprint"] = split_fingerprint(manifest["records"])
    manifest["manifest_fingerprint"] = manifest_fingerprint(manifest)


def create_synthetic_governance_files(root: Path) -> dict[str, Path]:
    """Create a valid, synthetic signed governance package for CLI gate tests."""
    root.mkdir(parents=True, exist_ok=True)
    evidence_root = root / "evidence"
    evidence_root.mkdir()
    evidence_path = evidence_root / "source.txt"
    evidence_path.write_text("synthetic test evidence only", encoding="utf-8")
    evidence = {
        "schema_name": "industrialguard.governance_evidence",
        "schema_version": "1.0",
        "evidence_id": EVIDENCE_ID,
        "evidence_type": "dataset_origin",
        "subject_dataset": DATASET,
        "subject_sample": None,
        "source_type": "local_file",
        "source_ref": "source.txt",
        "content_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
        "verification_method": "local_sha256",
        "verification_status": "INTEGRITY_VERIFIED",
        "verified_at": ISSUED_AT,
        "verifier": "synthetic-test",
        "related_decision": "synthetic-fixture-only",
    }

    private_key = Ed25519PrivateKey.generate()
    public_key = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    trust_registry = {
        "schema_name": "industrialguard.trust_root_registry",
        "schema_version": "1.0",
        "policy_version": "9.8.1",
        "roots": [
            {
                "key_id": "synthetic-cli-key",
                "key_version": "1",
                "algorithm": "Ed25519",
                "public_key": base64.b64encode(public_key).decode("ascii"),
                "issuer_id": "synthetic-cli-issuer",
                "not_before": "2026-01-01T00:00:00Z",
                "not_after": "2027-01-01T00:00:00Z",
                "state": "active",
                "revoked_at": None,
                "allowed_purposes": ["dataset_evidence"],
            }
        ],
    }
    payload = {
        "schema_name": evidence["schema_name"],
        "schema_version": evidence["schema_version"],
        "evidence_id": EVIDENCE_ID,
        "dataset_id": DATASET,
        "dataset_version": "synthetic-v1",
        "category": CATEGORY,
        "sample_id": None,
        "source_ref": evidence["source_ref"],
        "content_sha256": evidence["content_sha256"],
        "verification_method": evidence["verification_method"],
        "issuer_id": "synthetic-cli-issuer",
        "issued_at": ISSUED_AT,
        "expires_at": None,
        "trust_root_id": "synthetic-cli-key",
        "trust_root_version": "1",
        "policy_version": trust_registry["policy_version"],
        "evidence": evidence,
    }
    envelope = build_signed_envelope(
        payload,
        private_key=private_key,
        key_id="synthetic-cli-key",
        key_version="1",
        purpose="dataset_evidence",
        issuer_id="synthetic-cli-issuer",
        issued_at=ISSUED_AT,
        expires_at=None,
    )

    records = [
        _record("train-sample", "TRAIN", "train", 1),
        _record("validation-sample", "VALIDATION", "validation", 2),
        _record("calibration-sample", "CALIBRATION", "calibration", 3),
        _record("development-sample", "DEVELOPMENT_TEST", "development_test", 4),
        _record("sealed-sample", "SEALED_HOLDOUT", "sealed_holdout", 5),
    ]
    manifest = {
        "schema_name": "industrialguard.dataset_manifest",
        "schema_version": "1.0",
        "dataset_id": DATASET,
        "dataset_version": "synthetic-v1",
        "dataset_source": "synthetic CLI gate fixture",
        "license_ref": f"evidence:{EVIDENCE_ID}",
        "governance_status": "BENCHMARK_APPROVED",
        "dataset_fingerprint": "0" * 64,
        "split_fingerprint": "0" * 64,
        "manifest_fingerprint": "0" * 64,
        "protocol": {"version": "phase10-v1.0", "status": "LOCKED"},
        "records": records,
    }
    _refresh_fingerprints(manifest)

    registry = {
        "schema_name": "industrialguard.dataset_governance_registry",
        "schema_version": "1.0",
        "evaluation_protocol": {"version": "phase10-v1.0", "status": "LOCKED"},
        "datasets": {
            DATASET: {
                "governance_status": "BENCHMARK_APPROVED",
                "license_status": "NONCOMMERCIAL_RESEARCH_APPROVED",
                "authorized_usages": [
                    "training",
                    "validation",
                    "calibration",
                    "benchmark",
                    "final_evaluation",
                ],
                "evidence_refs": [EVIDENCE_ID],
                "evidence_signature_policy": "required",
                "evidence_records": [evidence],
                "signed_evidence": [envelope],
            }
        },
    }
    quarantine = {
        "schema_name": "industrialguard.quarantine_registry",
        "schema_version": "1.0",
        "entries": [],
    }

    paths = {
        "manifest": root / "manifest.json",
        "registry": root / "dataset_governance.json",
        "quarantine": root / "quarantine_registry.json",
        "trust": root / "trust_roots.json",
        "config": root / "config.yaml",
    }
    paths["manifest"].write_text(json.dumps(manifest), encoding="utf-8")
    paths["registry"].write_text(json.dumps(registry), encoding="utf-8")
    paths["quarantine"].write_text(json.dumps(quarantine), encoding="utf-8")
    paths["trust"].write_text(json.dumps(trust_registry), encoding="utf-8")
    paths["pin"] = Path(trust_registry_fingerprint(trust_registry))
    paths["config"].write_text(
        json.dumps(
            {
                "model": "padim",
                "dataset": DATASET,
                "categories": [CATEGORY],
                "threshold_method": "normal_quantile",
                "image_size": 64,
                "batch_size": 1,
                "seed": 42,
                "backbone": "resnet18",
            }
        ),
        encoding="utf-8",
    )
    return paths


def _apply_invalid_case(paths: dict[str, Path], case: str) -> str:
    if case == "missing_manifest":
        paths["manifest"].unlink()
        return "required: --governance-manifest"
    if case == "malformed_manifest_json":
        paths["manifest"].write_text("{", encoding="utf-8")
        return "manifest is unavailable or malformed"
    if case == "invalid_signature":
        registry = json.loads(paths["registry"].read_text(encoding="utf-8"))
        registry["datasets"][DATASET]["signed_evidence"][0]["signature"] = (
            base64.b64encode(bytes(64)).decode("ascii")
        )
        paths["registry"].write_text(json.dumps(registry), encoding="utf-8")
        return "Evidence signature failed"
    if case == "dataset_binding_mismatch":
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        manifest["records"][0]["dataset_id"] = "other-dataset"
        _refresh_fingerprints(manifest)
        paths["manifest"].write_text(json.dumps(manifest), encoding="utf-8")
        return "dataset_identity_mismatch"
    if case == "manifest_fingerprint_mismatch":
        manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        manifest["manifest_fingerprint"] = "f" * 64
        paths["manifest"].write_text(json.dumps(manifest), encoding="utf-8")
        return "manifest_fingerprint_mismatch"
    if case == "invalid_registry_json":
        paths["registry"].write_text("{", encoding="utf-8")
        return "Expecting property name enclosed in double quotes"
    if case == "unapproved_registry":
        registry = json.loads(paths["registry"].read_text(encoding="utf-8"))
        registry["datasets"][DATASET]["governance_status"] = "AUDIT_PENDING"
        paths["registry"].write_text(json.dumps(registry), encoding="utf-8")
        return "governance_not_approved"
    raise AssertionError(f"Unknown invalid fixture case: {case}")


def _arguments(cli_name: str, paths: dict[str, Path], case: str) -> list[str]:
    if cli_name == "benchmark":
        args = [
            "--dataset",
            DATASET,
            "--model",
            "padim",
            "--category",
            CATEGORY,
        ]
    else:
        args = ["--config", str(paths["config"])]
    if case != "missing_manifest":
        args.extend(["--governance-manifest", str(paths["manifest"])])
    args.extend(
        [
            "--governance-registry",
            str(paths["registry"]),
            "--trust-root-registry",
            str(paths["trust"]),
            "--trust-root-registry-sha256",
            str(paths["pin"]),
        ]
    )
    return args


def _install_forbidden_operation_sentinels(
    monkeypatch: pytest.MonkeyPatch, cli_name: str, module: ModuleType
) -> list[str]:
    reached: list[str] = []

    def forbidden(name: str):
        def fail(*_args, **_kwargs):
            reached.append(name)
            raise AssertionError(f"Sensitive operation reached before gate: {name}")

        return fail

    if cli_name == "evaluate":
        for name in (
            "create_model",
            "IndustrialDataModule",
            "create_validated_calibration_input",
            "evaluate_model",
        ):
            monkeypatch.setattr(module, name, forbidden(name))
        monkeypatch.setattr(module.Image, "open", forbidden("image access"))
        monkeypatch.setattr(module.torch, "load", forbidden("checkpoint load"))
    else:
        for name in ("configure_mlflow_backend", "_preflight_dataset_availability"):
            monkeypatch.setattr(module, name, forbidden(name))
        monkeypatch.setattr(module.subprocess, "run", forbidden("benchmark subprocess"))
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name == "mlflow" or name.startswith("mlflow."):
                return forbidden("MLflow import/initialization")()
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", guarded_import)

    return reached


@pytest.mark.parametrize("cli_name", ["evaluate", "benchmark"])
@pytest.mark.parametrize(
    "case",
    [
        "missing_manifest",
        "malformed_manifest_json",
        "invalid_signature",
        "dataset_binding_mismatch",
        "manifest_fingerprint_mismatch",
        "invalid_registry_json",
        "unapproved_registry",
    ],
)
def test_cli_rejects_invalid_governance_before_sensitive_operations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_name: str,
    case: str,
) -> None:
    paths = create_synthetic_governance_files(tmp_path / cli_name / case)
    expected_error = _apply_invalid_case(paths, case)
    project_root = Path(__file__).resolve().parents[1]
    script_path = (
        project_root
        / "scripts"
        / ("evaluate_model.py" if cli_name == "evaluate" else "run_benchmark.py")
    )
    module = _load_cli(f"_test_{cli_name}_cli_{case}", script_path)
    reached = _install_forbidden_operation_sentinels(monkeypatch, cli_name, module)
    monkeypatch.setattr(
        sys, "argv", [str(script_path), *_arguments(cli_name, paths, case)]
    )

    with pytest.raises(SystemExit) as caught:
        module.main()

    captured = capsys.readouterr()
    assert caught.value.code == 2
    assert expected_error in captured.err
    assert reached == []


def test_evaluate_cli_rejects_external_normal_calibration_manifest_early(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = create_synthetic_governance_files(tmp_path / "external-calibration")
    project_root = Path(__file__).resolve().parents[1]
    script_path = project_root / "scripts" / "evaluate_model.py"
    module = _load_cli("_test_evaluate_external_calibration_cli", script_path)
    reached = _install_forbidden_operation_sentinels(monkeypatch, "evaluate", module)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script_path),
            *_arguments("evaluate", paths, "valid"),
            "--validation-manifest",
            str(tmp_path / "external-calibration.csv"),
            "--validation-root",
            str(tmp_path / "external-calibration-root"),
        ],
    )

    with pytest.raises(SystemExit) as caught:
        module.main()

    captured = capsys.readouterr()
    assert caught.value.code == 2
    assert "Normal-only calibration" in captured.err
    assert reached == []
