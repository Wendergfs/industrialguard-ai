"""Synthetic-only adversarial tests for runtime governance and evidence integrity."""

from __future__ import annotations

import hashlib
import json

import pytest
import torch

from industrialguard.data.governance_enforcement import (
    canonical_sample_identity,
    verify_evidence_record,
)
from industrialguard.models.padim import PaDiM


def evidence_record(path, *, source_type="local_file", source_ref="license.txt"):
    payload_hash = (
        hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    )
    return {
        "schema_name": "industrialguard.governance_evidence",
        "schema_version": "1.0",
        "evidence_id": "fixture-license",
        "evidence_type": "license",
        "subject_dataset": "synthetic-set",
        "subject_sample": None,
        "source_type": source_type,
        "source_ref": source_ref,
        "content_sha256": payload_hash,
        "verification_method": "local_sha256"
        if source_type == "local_file"
        else "unverified_remote",
        "verification_status": "INTEGRITY_VERIFIED",
        "verified_at": None,
        "verifier": "synthetic-test",
        "related_decision": "fixture-only",
    }


def test_local_evidence_integrity_is_separate_from_authenticity_and_truth(tmp_path):
    document = tmp_path / "license.txt"
    document.write_text("synthetic license evidence", encoding="utf-8")
    result = verify_evidence_record(
        evidence_record(document), dataset_id="synthetic-set", evidence_root=tmp_path
    )
    assert result.status == "INTEGRITY_VERIFIED"
    assert result.integrity_verified
    assert not result.source_authenticated
    assert not result.substantively_reviewed


def test_changed_evidence_document_fails_closed(tmp_path):
    document = tmp_path / "license.txt"
    document.write_text("original synthetic evidence", encoding="utf-8")
    record = evidence_record(document)
    document.write_text("changed synthetic evidence", encoding="utf-8")
    result = verify_evidence_record(
        record, dataset_id="synthetic-set", evidence_root=tmp_path
    )
    assert result.status == "INVALID"
    assert "content fingerprint mismatch" in result.errors


@pytest.mark.parametrize(
    "mutation,expected",
    [
        (lambda row: row.update(evidence_type="unknown"), "unsupported evidence_type"),
        (
            lambda row: row.update(content_sha256="bad"),
            "local evidence requires a lowercase SHA-256",
        ),
        (
            lambda row: row.update(verification_method="made_up"),
            "unsupported verification method",
        ),
        (
            lambda row: row.update(subject_dataset="other-set"),
            "subject_dataset mismatch",
        ),
        (lambda row: row.update(related_decision=""), "related_decision is required"),
    ],
)
def test_malformed_or_misbound_evidence_is_invalid(tmp_path, mutation, expected):
    document = tmp_path / "license.txt"
    document.write_text("fixture", encoding="utf-8")
    record = evidence_record(document)
    mutation(record)
    result = verify_evidence_record(
        record, dataset_id="synthetic-set", evidence_root=tmp_path
    )
    assert result.status == "INVALID"
    assert expected in result.errors


def test_remote_evidence_remains_unverified_without_network_access(tmp_path):
    record = evidence_record(
        tmp_path / "absent",
        source_type="remote_reference",
        source_ref="https://example.invalid/license",
    )
    record["content_sha256"] = None
    result = verify_evidence_record(
        record, dataset_id="synthetic-set", evidence_root=tmp_path
    )
    assert result.status == "UNVERIFIED"
    assert not result.exists
    assert not result.integrity_verified
    assert not result.source_authenticated


def test_path_traversal_evidence_is_not_opened(tmp_path):
    outside = tmp_path.parent / "outside-evidence.txt"
    outside.write_text("do not read", encoding="utf-8")
    record = evidence_record(outside, source_ref="../outside-evidence.txt")
    result = verify_evidence_record(
        record, dataset_id="synthetic-set", evidence_root=tmp_path
    )
    assert result.status == "UNVERIFIED"
    assert not result.exists


def test_evidence_result_serializes_as_strict_json(tmp_path):
    document = tmp_path / "license.txt"
    document.write_text("fixture", encoding="utf-8")
    result = verify_evidence_record(
        evidence_record(document), dataset_id="synthetic-set", evidence_root=tmp_path
    )
    assert (
        json.loads(json.dumps(result.to_dict(), allow_nan=False))["status"]
        == "INTEGRITY_VERIFIED"
    )


def test_direct_model_fit_without_authorization_is_rejected_before_feature_extraction():
    model = PaDiM(pretrained=False, feature_dim=2)
    with pytest.raises(
        PermissionError, match="validator-issued execution authorization"
    ):
        model.fit(
            [
                {
                    "image": torch.rand(1, 3, 32, 32),
                    "label": torch.zeros(1, dtype=torch.long),
                }
            ]
        )


def test_canonical_sample_identity_is_stable_and_includes_authorized_semantics():
    manifest = {"dataset_id": "synthetic-set", "dataset_version": "v1"}
    record = {
        "category": "part-a",
        "sample_id": "sample-1",
        "split": "train",
        "role": "TRAIN",
        "image_ref": "images/sample.png",
        "mask_ref": None,
        "acquisition_group": "group-1",
        "image_sha256": "a" * 64,
        "mask_sha256": None,
        "provenance_ref": "evidence:origin-1",
    }
    first = canonical_sample_identity(manifest, record)
    assert first == canonical_sample_identity(dict(manifest), dict(record))
    changed = dict(record, split="validation")
    assert first != canonical_sample_identity(manifest, changed)
    changed = dict(record, image_sha256="b" * 64)
    assert first != canonical_sample_identity(manifest, changed)
