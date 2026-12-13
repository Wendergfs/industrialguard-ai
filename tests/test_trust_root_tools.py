"""Synthetic-only tests for the owner trust-root utilities."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from industrialguard.data import trust_root_tools as tools
from industrialguard.data.governance_signatures import (
    SignatureVerificationError,
    trust_registry_fingerprint,
    validate_trust_root_registry,
)


@pytest.fixture
def acl_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "inspect_windows_acl", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tools, "_secure_windows_acl", lambda *_args, **_kwargs: None)


def _utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _make_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str, str]:
    monkeypatch.setattr(tools, "inspect_windows_acl", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(tools, "_secure_windows_acl", lambda *_args, **_kwargs: None)
    info = tools.generate_owner_key(tmp_path / "private", "synthetic-passphrase-42")
    return Path(info["private_key_path"]), info["key_id"], info["public_key_sha256"]


def test_key_generation_writes_encrypted_pkcs8_and_metadata_only(
    tmp_path: Path, acl_mock: None
) -> None:
    result = tools.generate_owner_key(tmp_path / "private", "synthetic-passphrase-42")
    key_path = Path(result["private_key_path"])
    metadata_path = Path(result["metadata_path"])
    private_bytes = key_path.read_bytes()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    assert key_path.parent == tmp_path / "private"
    assert private_bytes.startswith(b"-----BEGIN ENCRYPTED PRIVATE KEY-----")
    assert b"synthetic-passphrase-42" not in private_bytes
    assert metadata["key_id"] == result["key_id"]
    assert metadata["public_key_sha256"] == result["public_key_sha256"]
    assert "private_key" not in metadata
    assert "passphrase" not in json.dumps(metadata).lower()
    assert len(result["public_key_sha256"]) == 64


def test_key_generation_rejects_short_passphrase_and_existing_directory_acl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(tools.TrustRootToolError, match="12 characters"):
        tools.generate_owner_key(tmp_path / "private", "short")

    directory = tmp_path / "already-there"
    directory.mkdir()
    monkeypatch.setattr(
        tools,
        "inspect_windows_acl",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            tools.TrustRootToolError("unsafe ACL")
        ),
    )
    with pytest.raises(tools.TrustRootToolError, match="unsafe ACL"):
        tools.generate_owner_key(directory, "synthetic-passphrase-42")


def test_wrong_passphrase_is_rejected_without_returning_key_material(
    tmp_path: Path, acl_mock: None
) -> None:
    info = tools.generate_owner_key(tmp_path / "private", "synthetic-passphrase-42")
    with pytest.raises(tools.TrustRootToolError, match="wrong passphrase"):
        tools.inspect_encrypted_key(
            Path(info["private_key_path"]), "incorrect-synthetic-passphrase"
        )


def test_public_export_is_raw_key_base64_and_uses_raw_sha256(
    tmp_path: Path, acl_mock: None
) -> None:
    info = tools.generate_owner_key(tmp_path / "private", "synthetic-passphrase-42")
    output = tmp_path / "public.json"
    exported = tools.export_public_key(
        Path(info["private_key_path"]), "synthetic-passphrase-42", output
    )
    raw = base64.b64decode(exported["public_key_raw_base64"], validate=True)

    assert len(raw) == 32
    assert hashlib.sha256(raw).hexdigest() == exported["public_key_sha256"]
    assert exported["public_key_sha256"] == info["public_key_sha256"]
    assert "PRIVATE" not in output.read_text(encoding="utf-8")
    with pytest.raises(tools.TrustRootToolError, match="32 bytes"):
        tools.public_key_fingerprint(raw[:-1])
    with pytest.raises(FileExistsError):
        tools.export_public_key(
            Path(info["private_key_path"]), "synthetic-passphrase-42", output
        )


def test_fingerprint_is_stable_and_matches_runtime_canonicalizer(
    tmp_path: Path, acl_mock: None
) -> None:
    info = tools.generate_owner_key(tmp_path / "private", "synthetic-passphrase-42")
    public_path = tmp_path / "public.json"
    tools.export_public_key(
        Path(info["private_key_path"]), "synthetic-passphrase-42", public_path
    )
    now = datetime.now(UTC)
    registry_path = tmp_path / "candidate.json"
    tools.create_unapproved_registry_candidate(
        public_path,
        registry_path,
        issuer_id="industrialguard-owner",
        not_before=_utc(now - timedelta(minutes=1)),
        not_after=_utc(now + timedelta(days=365)),
        allowed_purposes=["dataset_evidence"],
    )
    loaded = json.loads(registry_path.read_text(encoding="utf-8"))
    reordered = dict(reversed(list(loaded.items())))

    digest = tools.fingerprint_registry_file(registry_path)
    assert digest == tools.fingerprint_registry_file(registry_path)
    assert digest == trust_registry_fingerprint(reordered)
    assert digest == tools.validate_registry_candidate(registry_path)["registry_sha256"]


def test_candidate_is_unapproved_inactive_and_schema_valid(
    tmp_path: Path, acl_mock: None
) -> None:
    info = tools.generate_owner_key(tmp_path / "private", "synthetic-passphrase-42")
    public_path = tmp_path / "public.json"
    tools.export_public_key(
        Path(info["private_key_path"]), "synthetic-passphrase-42", public_path
    )
    now = datetime.now(UTC)
    registry_path = tmp_path / "registry.json"
    created = tools.create_unapproved_registry_candidate(
        public_path,
        registry_path,
        issuer_id="industrialguard-owner",
        not_before=_utc(now - timedelta(minutes=1)),
        not_after=_utc(now + timedelta(days=365)),
        allowed_purposes=["dataset_evidence"],
    )
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    result = tools.validate_registry_candidate(registry_path)

    validate_trust_root_registry(registry)
    assert registry["roots"][0]["state"] == "inactive"
    assert created["candidate_status"] == "UNAPPROVED_CANDIDATE"
    assert result["candidate_status"] == "UNAPPROVED_CANDIDATE"
    assert result["trusted"] is False
    assert result["registry_sha256"] == trust_registry_fingerprint(registry)
    assert (
        "created_at" not in registry
    )  # Runtime schema is unchanged; time is in sidecar.


def test_invalid_registry_fields_and_duplicate_key_ids_are_rejected() -> None:
    private = Ed25519PrivateKey.generate()
    raw = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    instant = datetime.now(UTC)
    root = {
        "key_id": "owner-key-001",
        "key_version": "1",
        "algorithm": "Ed25519",
        "public_key": base64.b64encode(raw).decode("ascii"),
        "issuer_id": "owner",
        "not_before": _utc(instant - timedelta(days=1)),
        "not_after": _utc(instant + timedelta(days=1)),
        "state": "inactive",
        "revoked_at": None,
        "allowed_purposes": ["dataset_evidence"],
    }
    registry = {
        "schema_name": "industrialguard.trust_root_registry",
        "schema_version": "1.0",
        "policy_version": "test-policy",
        "roots": [root, dict(root)],
    }
    with pytest.raises(SignatureVerificationError, match="Duplicate trust-root"):
        validate_trust_root_registry(registry)
    registry["roots"] = [{**root, "algorithm": "RSA"}]
    with pytest.raises(SignatureVerificationError, match="Unsupported algorithm"):
        validate_trust_root_registry(registry)
    registry["roots"] = [{**root, "public_key": "%%%"}]
    with pytest.raises(SignatureVerificationError, match="Malformed public key"):
        validate_trust_root_registry(registry)


def test_external_pin_is_explicit_and_never_self_approves_candidate(
    tmp_path: Path, acl_mock: None
) -> None:
    info = tools.generate_owner_key(tmp_path / "private", "synthetic-passphrase-42")
    public_path = tmp_path / "public.json"
    tools.export_public_key(
        Path(info["private_key_path"]), "synthetic-passphrase-42", public_path
    )
    now = datetime.now(UTC)
    registry_path = tmp_path / "registry.json"
    tools.create_unapproved_registry_candidate(
        public_path,
        registry_path,
        issuer_id="industrialguard-owner",
        not_before=_utc(now - timedelta(minutes=1)),
        not_after=_utc(now + timedelta(days=365)),
        allowed_purposes=["dataset_evidence"],
    )
    digest = tools.fingerprint_registry_file(registry_path)

    with pytest.raises(tools.TrustRootToolError, match="explicit lowercase"):
        tools.check_external_pin(registry_path, None)
    with pytest.raises(SignatureVerificationError, match="fingerprint differs"):
        tools.check_external_pin(registry_path, "0" * 64)
    result = tools.check_external_pin(registry_path, digest)
    assert result["pin_matches"] is True
    assert result["trusted"] is False


def test_acl_policy_rejects_inherited_and_broad_access() -> None:
    allowed_sids = {"S-1-5-18", "S-1-5-32-544", "S-1-5-21-100-200-300-1001"}
    rules = [
        {
            "sid": sid,
            "type": "Allow",
            "rights": 2032127,
            "inherited": False,
            "inheritance": "None",
        }
        for sid in allowed_sids
    ]
    tools.validate_windows_acl_rules(
        rules, current_user_sid="S-1-5-21-100-200-300-1001", is_directory=False
    )
    broad = [*rules, {**rules[0], "sid": "S-1-1-0"}]
    with pytest.raises(tools.TrustRootToolError, match="not restricted"):
        tools.validate_windows_acl_rules(
            broad,
            current_user_sid="S-1-5-21-100-200-300-1001",
            is_directory=False,
        )
    inherited = [{**rule, "inherited": True} for rule in rules]
    with pytest.raises(tools.TrustRootToolError, match="unexpected permission"):
        tools.validate_windows_acl_rules(
            inherited,
            current_user_sid="S-1-5-21-100-200-300-1001",
            is_directory=False,
        )


@pytest.mark.skipif(os.name != "nt", reason="Windows ACL integration only")
def test_windows_acl_is_applied_and_verified_on_temporary_paths(tmp_path: Path) -> None:
    private_dir = tmp_path / "isolated-private"
    private_dir.mkdir()
    tools._secure_windows_acl(private_dir, is_directory=True)
    tools.inspect_windows_acl(private_dir, is_directory=True)
    key_file = private_dir / "synthetic-encrypted-key.pem"
    key_file.write_bytes(b"synthetic encrypted test fixture")
    tools._secure_windows_acl(key_file, is_directory=False)
    tools.inspect_windows_acl(key_file, is_directory=False)


def test_expired_candidate_and_revoked_candidate_are_rejected(
    tmp_path: Path, acl_mock: None
) -> None:
    info = tools.generate_owner_key(tmp_path / "private", "synthetic-passphrase-42")
    public_path = tmp_path / "public.json"
    tools.export_public_key(
        Path(info["private_key_path"]), "synthetic-passphrase-42", public_path
    )
    now = datetime.now(UTC)
    with pytest.raises(tools.TrustRootToolError, match="end in the future"):
        tools.create_unapproved_registry_candidate(
            public_path,
            tmp_path / "expired.json",
            issuer_id="owner",
            not_before=_utc(now - timedelta(days=3)),
            not_after=_utc(now - timedelta(days=1)),
            allowed_purposes=["dataset_evidence"],
        )

    registry_path = tmp_path / "revoked.json"
    tools.create_unapproved_registry_candidate(
        public_path,
        registry_path,
        issuer_id="owner",
        not_before=_utc(now - timedelta(minutes=1)),
        not_after=_utc(now + timedelta(days=1)),
        allowed_purposes=["dataset_evidence"],
    )
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry["roots"][0]["state"] = "revoked"
    registry["roots"][0]["revoked_at"] = _utc(now)
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    sidecar_path = registry_path.with_name(registry_path.name + ".review.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sidecar["registry_sha256"] = trust_registry_fingerprint(registry)
    sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
    with pytest.raises(tools.TrustRootToolError, match="only inactive"):
        tools.validate_registry_candidate(registry_path)


def test_cli_has_no_passphrase_argument_and_mismatch_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.manage_trust_root import _load_passphrase, build_parser

    parser = build_parser()
    options = [option for action in parser._actions for option in action.option_strings]
    assert not any("passphrase" in option.lower() for option in options)
    answers = iter(("first-synthetic-passphrase", "different-synthetic-passphrase"))
    monkeypatch.setattr("getpass.getpass", lambda _prompt: next(answers))
    with pytest.raises(tools.TrustRootToolError, match="did not match"):
        _load_passphrase()
