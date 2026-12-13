"""Ephemeral-key tests for strict governance signature verification."""

from __future__ import annotations

import base64
from copy import deepcopy
from datetime import UTC, datetime

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from industrialguard.data.governance_signatures import (
    SignatureVerificationError,
    build_signed_envelope,
    canonical_json_bytes,
    parse_strict_json,
    trust_registry_fingerprint,
    validate_trust_root_registry,
    verify_signed_envelope,
)

NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
ISSUED = "2026-11-30T11:00:00Z"


def setup_signed(*, state="active", revoked_at=None, purposes=None):
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    registry = {
        "schema_name": "industrialguard.trust_root_registry",
        "schema_version": "1.0",
        "policy_version": "9.8.1",
        "roots": [
            {
                "key_id": "synthetic-ci-key",
                "key_version": "1",
                "algorithm": "Ed25519",
                "public_key": base64.b64encode(public).decode("ascii"),
                "issuer_id": "synthetic-ci-issuer",
                "not_before": "2026-01-01T00:00:00Z",
                "not_after": "2027-01-01T00:00:00Z",
                "state": state,
                "revoked_at": revoked_at,
                "allowed_purposes": purposes or ["dataset_evidence"],
            }
        ],
    }
    payload = {
        "schema_name": "industrialguard.governance_evidence",
        "schema_version": "1.0",
        "evidence_id": "evidence-synthetic-01",
        "dataset_id": "synthetic-fixture",
        "dataset_version": "v1",
        "category": "fixture",
        "sample_id": None,
        "source_ref": "evidence/license.txt",
        "content_sha256": "a" * 64,
        "verification_method": "local_sha256",
        "issuer_id": "synthetic-ci-issuer",
        "issued_at": ISSUED,
        "expires_at": None,
        "trust_root_id": "synthetic-ci-key",
        "trust_root_version": "1",
        "policy_version": "9.8.1",
    }
    envelope = build_signed_envelope(
        payload,
        private_key=key,
        key_id="synthetic-ci-key",
        key_version="1",
        purpose="dataset_evidence",
        issuer_id="synthetic-ci-issuer",
        issued_at=ISSUED,
        expires_at=None,
    )
    return key, registry, payload, envelope, trust_registry_fingerprint(registry)


def verify(envelope, registry, pin, **kwargs):
    now = kwargs.pop("now", NOW)
    return verify_signed_envelope(
        envelope,
        registry,
        expected_purpose="dataset_evidence",
        expected_dataset_id="synthetic-fixture",
        expected_evidence_id="evidence-synthetic-01",
        expected_trust_registry_sha256=pin,
        now=now,
        **kwargs,
    )


def test_ed25519_round_trip_and_canonical_serialization_are_stable():
    _, registry, _, envelope, pin = setup_signed()
    assert canonical_json_bytes({"b": 2, "a": "é"}) == canonical_json_bytes(
        {"a": "é", "b": 2}
    )
    assert verify(envelope, registry, pin).status == "VERIFIED_ACTIVE"
    reordered = dict(reversed(list(envelope.items())))
    assert (
        verify(reordered, registry, pin).payload_sha256
        == verify(envelope, registry, pin).payload_sha256
    )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda e: e["payload"].update(content_sha256="b" * 64),
        lambda e: e.update(signature="%%%"),
        lambda e: e.update(schema_version="99"),
        lambda e: e.update(purpose="commercial"),
        lambda e: e["payload"].update(dataset_id="other"),
        lambda e: e["payload"].update(evidence_id="other"),
        lambda e: e.update(extra="unexpected"),
    ],
)
def test_tampering_and_binding_mismatches_fail(mutate):
    _, registry, _, envelope, pin = setup_signed()
    changed = deepcopy(envelope)
    mutate(changed)
    with pytest.raises(SignatureVerificationError):
        verify(changed, registry, pin)


def test_unknown_key_and_unpinned_or_replaced_registry_fail():
    _, registry, _, envelope, pin = setup_signed()
    changed_registry = deepcopy(registry)
    changed_registry["roots"][0]["key_id"] = "different-key"
    with pytest.raises(SignatureVerificationError, match="Unknown trust-root"):
        verify(envelope, changed_registry, trust_registry_fingerprint(changed_registry))
    with pytest.raises(SignatureVerificationError, match="pin mismatch"):
        verify(envelope, changed_registry, pin)


def test_dataset_version_and_category_scope_are_bound_when_requested():
    _, registry, _, envelope, pin = setup_signed()
    with pytest.raises(SignatureVerificationError, match="version mismatch"):
        verify_signed_envelope(
            envelope,
            registry,
            expected_purpose="dataset_evidence",
            expected_dataset_id="synthetic-fixture",
            expected_dataset_version="another-version",
            expected_evidence_id="evidence-synthetic-01",
            expected_trust_registry_sha256=pin,
            now=NOW,
        )
    with pytest.raises(SignatureVerificationError, match="category binding"):
        verify_signed_envelope(
            envelope,
            registry,
            expected_purpose="dataset_evidence",
            expected_dataset_id="synthetic-fixture",
            expected_categories={"different-category"},
            expected_evidence_id="evidence-synthetic-01",
            expected_trust_registry_sha256=pin,
            now=NOW,
        )


def test_revoked_key_rejected_for_authorization_but_auditable_historically():
    _, registry, _, envelope, _ = setup_signed()
    registry["roots"][0]["state"] = "revoked"
    registry["roots"][0]["revoked_at"] = "2026-12-01T00:00:00Z"
    pin = trust_registry_fingerprint(registry)
    with pytest.raises(SignatureVerificationError, match="revoked"):
        verify(envelope, registry, pin)
    assert verify(envelope, registry, pin, historical_audit=True).historical_only


def test_key_rotation_selects_explicit_key_version():
    first_key, registry, payload, first_envelope, _ = setup_signed()
    second_key = Ed25519PrivateKey.generate()
    second_public = second_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    second_root = deepcopy(registry["roots"][0])
    second_root.update(
        key_version="2",
        public_key=base64.b64encode(second_public).decode("ascii"),
    )
    registry["roots"].append(second_root)
    second_payload = deepcopy(payload)
    second_payload["trust_root_version"] = "2"
    second_envelope = build_signed_envelope(
        second_payload,
        private_key=second_key,
        key_id="synthetic-ci-key",
        key_version="2",
        purpose="dataset_evidence",
        issuer_id="synthetic-ci-issuer",
        issued_at=ISSUED,
        expires_at=None,
    )
    pin = trust_registry_fingerprint(registry)
    assert verify(first_envelope, registry, pin).key_version == "1"
    assert verify(second_envelope, registry, pin).key_version == "2"
    del first_key


def test_expired_signed_envelope_is_rejected():
    key, registry, payload, _, _ = setup_signed()
    payload["expires_at"] = "2026-11-30T11:30:00Z"
    envelope = build_signed_envelope(
        payload,
        private_key=key,
        key_id="synthetic-ci-key",
        key_version="1",
        purpose="dataset_evidence",
        issuer_id="synthetic-ci-issuer",
        issued_at=ISSUED,
        expires_at="2026-11-30T11:30:00Z",
    )
    with pytest.raises(SignatureVerificationError, match="envelope has expired"):
        verify(envelope, registry, trust_registry_fingerprint(registry))


@pytest.mark.parametrize(
    ("state", "not_after", "issued_at", "now", "message"),
    [
        ("active", "2026-11-30T11:30:00Z", ISSUED, NOW, "expired"),
        (
            "active",
            "2027-01-01T00:00:00Z",
            ISSUED,
            datetime(2025, 1, 1, tzinfo=UTC),
            "not yet valid",
        ),
    ],
)
def test_expired_or_not_yet_valid_roots_are_rejected(
    state, not_after, issued_at, now, message
):
    key, registry, payload, _, _ = setup_signed()
    registry["roots"][0]["not_after"] = not_after
    envelope = build_signed_envelope(
        payload,
        private_key=key,
        key_id="synthetic-ci-key",
        key_version="1",
        purpose="dataset_evidence",
        issuer_id="synthetic-ci-issuer",
        issued_at=issued_at,
        expires_at=None,
    )
    pin = trust_registry_fingerprint(registry)
    with pytest.raises(SignatureVerificationError, match=message):
        verify(envelope, registry, pin, now=now)


def test_wrong_purpose_key_and_invalid_registry_rejected():
    _, registry, _, envelope, pin = setup_signed(purposes=["authorization"])
    with pytest.raises(SignatureVerificationError, match="not allowed"):
        verify(envelope, registry, pin)
    broken = deepcopy(registry)
    broken["roots"][0]["algorithm"] = "RSA"
    with pytest.raises(SignatureVerificationError, match="Unsupported algorithm"):
        validate_trust_root_registry(broken)


def test_strict_json_rejects_duplicate_keys_nonfinite_and_numeric_payloads():
    with pytest.raises(SignatureVerificationError, match="Duplicate"):
        parse_strict_json('{"a":1,"a":2}')
    with pytest.raises(SignatureVerificationError, match="Non-finite"):
        parse_strict_json('{"x":NaN}')
    with pytest.raises(SignatureVerificationError, match="strict JSON"):
        canonical_json_bytes({"x": float("inf")})
