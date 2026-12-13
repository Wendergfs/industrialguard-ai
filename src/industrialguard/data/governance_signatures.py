"""Ed25519 signatures for governance evidence and authorization envelopes.

This module verifies signatures; it does not establish organizational trust.
The trust-root registry must be provisioned out of band and its canonical SHA-256
must be pinned by a trusted deployment configuration. Private keys never belong
in this package.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
except (
    ImportError
) as exc:  # pragma: no cover - exercised in installations without extra
    raise ImportError(
        "Governance signatures require the optional 'governance' dependencies "
        "(cryptography>=41)."
    ) from exc

TRUST_ROOT_SCHEMA = "industrialguard.trust_root_registry"
TRUST_ROOT_SCHEMA_VERSION = "1.0"
SIGNED_ENVELOPE_SCHEMA = "industrialguard.signed_governance_payload"
SIGNED_ENVELOPE_SCHEMA_VERSION = "1.0"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_KEY_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{2,127}$")


class SignatureVerificationError(ValueError):
    """A signed payload or trust-root registry failed a specific check."""


@dataclass(frozen=True)
class SignatureVerification:
    valid: bool
    status: str
    key_id: str | None
    key_version: str | None
    purpose: str | None
    payload_sha256: str | None
    issuer_id: str | None
    historical_only: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "status": self.status,
            "key_id": self.key_id,
            "key_version": self.key_version,
            "purpose": self.purpose,
            "payload_sha256": self.payload_sha256,
            "issuer_id": self.issuer_id,
            "historical_only": self.historical_only,
        }


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize JSON deterministically using UTF-8 and strict finite numbers."""
    try:
        rendered = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise SignatureVerificationError(
            "Signed payload is not strict JSON serializable"
        ) from exc
    return rendered.encode("utf-8", errors="strict")


def parse_strict_json(text: str) -> Any:
    """Parse JSON while rejecting duplicate object keys and non-finite values."""

    def pairs_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise SignatureVerificationError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    try:
        return json.loads(
            text,
            object_pairs_hook=pairs_no_duplicates,
            parse_constant=lambda token: (_ for _ in ()).throw(
                SignatureVerificationError(f"Non-finite JSON number: {token}")
            ),
        )
    except json.JSONDecodeError as exc:
        raise SignatureVerificationError("Malformed JSON payload") from exc


def trust_registry_fingerprint(registry: Mapping[str, Any]) -> str:
    """Return SHA-256 of the canonical public trust registry representation."""
    return hashlib.sha256(canonical_json_bytes(registry)).hexdigest()


def load_trust_root_registry(
    path: str | Path, *, expected_sha256: str
) -> dict[str, Any]:
    """Load a trust registry only when its canonical digest matches an external pin."""
    if not _SHA256.fullmatch(expected_sha256):
        raise SignatureVerificationError(
            "A lowercase pinned trust-registry SHA-256 is required"
        )
    try:
        value = parse_strict_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        raise SignatureVerificationError("Trust-root registry is unreadable") from exc
    validate_trust_root_registry(value)
    if trust_registry_fingerprint(value) != expected_sha256:
        raise SignatureVerificationError(
            "Trust-root registry fingerprint differs from the out-of-band pin"
        )
    return value


def validate_trust_root_registry(registry: Any) -> None:
    """Validate public key records and lifecycle metadata without trusting them."""
    if not isinstance(registry, Mapping) or set(registry) != {
        "schema_name",
        "schema_version",
        "policy_version",
        "roots",
    }:
        raise SignatureVerificationError("Trust-root registry fields are invalid")
    if (
        registry.get("schema_name") != TRUST_ROOT_SCHEMA
        or registry.get("schema_version") != TRUST_ROOT_SCHEMA_VERSION
        or not isinstance(registry.get("policy_version"), str)
    ):
        raise SignatureVerificationError("Unsupported trust-root registry schema")
    roots = registry.get("roots")
    if not isinstance(roots, list):
        raise SignatureVerificationError("Trust-root registry roots must be a list")
    seen: set[tuple[str, str]] = set()
    allowed = {
        "key_id",
        "key_version",
        "algorithm",
        "public_key",
        "issuer_id",
        "not_before",
        "not_after",
        "state",
        "revoked_at",
        "allowed_purposes",
    }
    for root in roots:
        if not isinstance(root, Mapping) or set(root) != allowed:
            raise SignatureVerificationError("Trust-root entry fields are invalid")
        key_id = root.get("key_id")
        version = root.get("key_version")
        if not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id):
            raise SignatureVerificationError("Trust-root key_id is invalid")
        if not isinstance(version, str) or not version.strip():
            raise SignatureVerificationError(f"Key version is missing for {key_id}")
        identity = (key_id, version)
        if identity in seen:
            raise SignatureVerificationError("Duplicate trust-root key identity")
        seen.add(identity)
        if root.get("algorithm") != "Ed25519":
            raise SignatureVerificationError(f"Unsupported algorithm for key {key_id}")
        try:
            raw_key = base64.b64decode(str(root.get("public_key")), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise SignatureVerificationError(
                f"Malformed public key for {key_id}"
            ) from exc
        if len(raw_key) != 32:
            raise SignatureVerificationError(
                f"Invalid Ed25519 public key length for {key_id}"
            )
        if not isinstance(root.get("issuer_id"), str) or not root["issuer_id"].strip():
            raise SignatureVerificationError(f"Issuer identity is missing for {key_id}")
        _parse_time(root.get("not_before"), f"not_before for {key_id}")
        _parse_time(root.get("not_after"), f"not_after for {key_id}")
        if root["not_before"] >= root["not_after"]:
            raise SignatureVerificationError(f"Invalid validity interval for {key_id}")
        if root.get("state") not in {"active", "inactive", "revoked"}:
            raise SignatureVerificationError(f"Invalid lifecycle state for {key_id}")
        revoked_at = root.get("revoked_at")
        if revoked_at is not None:
            _parse_time(revoked_at, f"revoked_at for {key_id}")
        if root["state"] == "revoked" and revoked_at is None:
            raise SignatureVerificationError(
                f"Revoked key {key_id} requires revoked_at"
            )
        purposes = root.get("allowed_purposes")
        if (
            not isinstance(purposes, list)
            or not purposes
            or any(not isinstance(item, str) or not item.strip() for item in purposes)
            or len(set(purposes)) != len(purposes)
        ):
            raise SignatureVerificationError(
                f"Allowed purposes are invalid for {key_id}"
            )


def _parse_time(value: Any, field: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise SignatureVerificationError(f"{field} must be UTC RFC3339 ending in Z")
    try:
        result = datetime.fromisoformat(value)
    except ValueError as exc:
        raise SignatureVerificationError(f"{field} is invalid") from exc
    if result.tzinfo != UTC:
        raise SignatureVerificationError(f"{field} must be UTC")
    return result


def build_signed_envelope(
    payload: Mapping[str, Any],
    *,
    private_key: Any,
    key_id: str,
    key_version: str,
    purpose: str,
    issuer_id: str,
    issued_at: str,
    expires_at: str | None,
) -> dict[str, Any]:
    """Sign the complete canonical envelope body using a caller-held Ed25519 key."""
    if not isinstance(payload, Mapping) or not payload:
        raise SignatureVerificationError("Signed payload must be a non-empty object")
    _parse_time(issued_at, "issued_at")
    if expires_at is not None and _parse_time(expires_at, "expires_at") <= _parse_time(
        issued_at, "issued_at"
    ):
        raise SignatureVerificationError("expires_at must be after issued_at")
    body = {
        "schema_name": SIGNED_ENVELOPE_SCHEMA,
        "schema_version": SIGNED_ENVELOPE_SCHEMA_VERSION,
        "payload": dict(payload),
        "issuer_id": issuer_id,
        "issued_at": issued_at,
        "expires_at": expires_at,
        "key_id": key_id,
        "key_version": key_version,
        "algorithm": "Ed25519",
        "purpose": purpose,
    }
    signature = private_key.sign(canonical_json_bytes(body))
    return {**body, "signature": base64.b64encode(signature).decode("ascii")}


def verify_signed_envelope(
    envelope: Any,
    registry: Mapping[str, Any],
    *,
    expected_purpose: str,
    expected_dataset_id: str | None = None,
    expected_dataset_version: str | None = None,
    expected_categories: set[str] | None = None,
    expected_evidence_id: str | None = None,
    expected_trust_registry_sha256: str,
    now: datetime | None = None,
    historical_audit: bool = False,
) -> SignatureVerification:
    """Verify canonical Ed25519 signature, trust pin, lifecycle, time and bindings."""
    if not _SHA256.fullmatch(expected_trust_registry_sha256):
        raise SignatureVerificationError(
            "An out-of-band trust-registry fingerprint pin is required"
        )
    validate_trust_root_registry(registry)
    if trust_registry_fingerprint(registry) != expected_trust_registry_sha256:
        raise SignatureVerificationError("Trust-root registry pin mismatch")
    required = {
        "schema_name",
        "schema_version",
        "payload",
        "issuer_id",
        "issued_at",
        "expires_at",
        "key_id",
        "key_version",
        "algorithm",
        "purpose",
        "signature",
    }
    if not isinstance(envelope, Mapping) or set(envelope) != required:
        raise SignatureVerificationError("Signed envelope fields are invalid")
    if (
        envelope.get("schema_name") != SIGNED_ENVELOPE_SCHEMA
        or envelope.get("schema_version") != SIGNED_ENVELOPE_SCHEMA_VERSION
    ):
        raise SignatureVerificationError("Unsupported signed envelope schema")
    if envelope.get("algorithm") != "Ed25519":
        raise SignatureVerificationError("Unsupported signature algorithm")
    if envelope.get("purpose") != expected_purpose:
        raise SignatureVerificationError(
            "Signature purpose does not match requested operation"
        )
    payload = envelope.get("payload")
    if not isinstance(payload, Mapping):
        raise SignatureVerificationError("Signed payload must be an object")
    if (
        expected_dataset_id is not None
        and payload.get("dataset_id") != expected_dataset_id
    ):
        raise SignatureVerificationError("Signed payload dataset binding mismatch")
    if (
        expected_dataset_version is not None
        and payload.get("dataset_version") != expected_dataset_version
    ):
        raise SignatureVerificationError("Signed payload dataset version mismatch")
    if expected_categories is not None:
        category = payload.get("category")
        if category is not None and category not in expected_categories:
            raise SignatureVerificationError("Signed payload category binding mismatch")
    if (
        expected_evidence_id is not None
        and payload.get("evidence_id") != expected_evidence_id
    ):
        raise SignatureVerificationError("Signed payload evidence ID mismatch")
    issued = _parse_time(envelope.get("issued_at"), "issued_at")
    expires_value = envelope.get("expires_at")
    expires = (
        _parse_time(expires_value, "expires_at") if expires_value is not None else None
    )
    if expires is not None and expires <= issued:
        raise SignatureVerificationError("Signature expiry must be after issuance")
    if payload.get("policy_version") != registry["policy_version"]:
        raise SignatureVerificationError(
            "Signed payload governance policy version mismatch"
        )
    current = now or datetime.now(UTC)
    if current.tzinfo is None:
        raise SignatureVerificationError("Verification time must be timezone-aware")
    key_id, key_version = envelope.get("key_id"), envelope.get("key_version")
    if expected_purpose == "dataset_evidence" and (
        payload.get("issuer_id") != envelope.get("issuer_id")
        or payload.get("issued_at") != envelope.get("issued_at")
        or payload.get("expires_at") != envelope.get("expires_at")
        or payload.get("trust_root_id") != key_id
        or payload.get("trust_root_version") != key_version
    ):
        raise SignatureVerificationError(
            "Signed evidence issuer, time, or trust-root bindings do not match the envelope"
        )
    matches = [
        root
        for root in registry["roots"]
        if root["key_id"] == key_id and root["key_version"] == key_version
    ]
    if len(matches) != 1:
        raise SignatureVerificationError("Unknown trust-root key or key version")
    root = matches[0]
    if envelope.get("issuer_id") != root["issuer_id"]:
        raise SignatureVerificationError("Envelope issuer does not match trust root")
    if expected_purpose not in root["allowed_purposes"]:
        raise SignatureVerificationError(
            "Trust root is not allowed to sign this purpose"
        )
    valid_from = _parse_time(root["not_before"], "not_before")
    valid_until = _parse_time(root["not_after"], "not_after")
    if issued < valid_from or issued > valid_until:
        raise SignatureVerificationError("Signature issuance is outside key validity")
    revoked_at = (
        _parse_time(root["revoked_at"], "revoked_at") if root["revoked_at"] else None
    )
    historical_only = False
    if root["state"] != "active":
        if not (
            historical_audit
            and root["state"] == "revoked"
            and revoked_at is not None
            and issued < revoked_at
        ):
            raise SignatureVerificationError("Trust root is inactive or revoked")
        historical_only = True
    if not historical_only:
        if current < valid_from:
            raise SignatureVerificationError("Trust root is not yet valid")
        if current > valid_until:
            raise SignatureVerificationError("Trust root has expired")
        if expires is not None and current >= expires:
            raise SignatureVerificationError("Signed envelope has expired")
    signature_value = envelope.get("signature")
    try:
        signature_bytes = base64.b64decode(str(signature_value), validate=True)
        public_bytes = base64.b64decode(root["public_key"], validate=True)
        public_key = Ed25519PublicKey.from_public_bytes(public_bytes)
        body = {key: value for key, value in envelope.items() if key != "signature"}
        public_key.verify(signature_bytes, canonical_json_bytes(body))
    except (binascii.Error, ValueError, InvalidSignature) as exc:
        raise SignatureVerificationError(
            "Ed25519 signature is malformed or invalid"
        ) from exc
    payload_digest = hashlib.sha256(canonical_json_bytes(payload)).hexdigest()
    return SignatureVerification(
        valid=True,
        status="VERIFIED_HISTORICAL_ONLY" if historical_only else "VERIFIED_ACTIVE",
        key_id=str(key_id),
        key_version=str(key_version),
        purpose=expected_purpose,
        payload_sha256=payload_digest,
        issuer_id=str(envelope["issuer_id"]),
        historical_only=historical_only,
    )
