"""Owner-operated trust-root provisioning helpers.

These tools create encrypted owner keys and unapproved public candidates. They
never install a trust pin or change the runtime governance policy.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from industrialguard.data.governance_enforcement import POLICY_VERSION
from industrialguard.data.governance_signatures import (
    TRUST_ROOT_SCHEMA,
    TRUST_ROOT_SCHEMA_VERSION,
    canonical_json_bytes,
    load_trust_root_registry,
    parse_strict_json,
    trust_registry_fingerprint,
    validate_trust_root_registry,
)

_KEY_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{2,127}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_PUBLIC_KEY_SCHEMA = "industrialguard.public_key_export"
_PUBLIC_KEY_SCHEMA_VERSION = "1.0"
_ALLOWED_WINDOWS_SIDS = {"S-1-5-18", "S-1-5-32-544"}  # SYSTEM, Administrators
_PROJECT_ROOT = Path(__file__).resolve().parents[3]


class TrustRootToolError(ValueError):
    """A trust-root provisioning operation cannot be completed safely."""


def _read_json(path: Path) -> Any:
    try:
        return parse_strict_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise TrustRootToolError(
            "JSON file is unreadable, malformed, or non-canonical"
        ) from exc


def default_private_directory() -> Path:
    """Return the owner key directory outside the repository on Windows."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if os.name != "nt" or not local_app_data:
        raise TrustRootToolError(
            "Owner key provisioning requires Windows and LOCALAPPDATA so ACLs "
            "can be enforced; no fallback key location is used."
        )
    return Path(local_app_data) / "IndustrialGuardAI" / "governance" / "private"


def _powershell_json(script: str, *arguments: str) -> Any:
    """Run a fixed PowerShell query without interpolating caller values."""
    if os.name != "nt":
        raise TrustRootToolError("Windows ACL verification is unavailable")
    executable = os.environ.get("SystemRoot", r"C:\Windows")
    powershell = str(
        Path(executable) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    )
    parameter_names = [f"$Arg{index}" for index in range(len(arguments))]
    wrapped_script = "& { param(" + ", ".join(parameter_names) + ")\n"
    wrapped_script += script.replace("$args[0]", "$Arg0") + "\n}"
    try:
        completed = subprocess.run(
            [
                powershell,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                wrapped_script,
                *arguments,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise TrustRootToolError(
            "Could not inspect Windows security descriptors"
        ) from exc
    if completed.returncode != 0:
        raise TrustRootToolError("Windows security descriptor query failed")
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise TrustRootToolError(
            "Windows security descriptor output was invalid"
        ) from exc


def _current_user_sid() -> str:
    result = _powershell_json(
        "[System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value | ConvertTo-Json -Compress"
    )
    if not isinstance(result, str) or not result.startswith("S-"):
        raise TrustRootToolError("Could not determine the current Windows user SID")
    return result


def inspect_windows_acl(path: Path, *, is_directory: bool) -> None:
    """Fail closed unless ACLs contain only the user, SYSTEM, and Administrators."""
    script = r"""
$p = $args[0]
$acl = Get-Acl -LiteralPath $p -ErrorAction Stop
$rules = @($acl.Access | ForEach-Object {
  [pscustomobject]@{
    sid = $_.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value
    type = $_.AccessControlType.ToString()
    rights = [int]$_.FileSystemRights
    inherited = [bool]$_.IsInherited
    inheritance = $_.InheritanceFlags.ToString()
    propagation = $_.PropagationFlags.ToString()
  }
})
@{ rules = $rules } | ConvertTo-Json -Depth 4 -Compress
"""
    result = _powershell_json(script, str(path))
    rules = result.get("rules") if isinstance(result, Mapping) else None
    if isinstance(rules, Mapping):
        rules = [rules]
    if not isinstance(rules, list):
        raise TrustRootToolError("Could not verify private-key ACL entries")
    validate_windows_acl_rules(
        rules, current_user_sid=_current_user_sid(), is_directory=is_directory
    )


def validate_windows_acl_rules(
    rules: list[Mapping[str, Any]], *, current_user_sid: str, is_directory: bool
) -> None:
    """Validate parsed ACL entries against the intentionally narrow allow-list."""
    allowed = _ALLOWED_WINDOWS_SIDS | {current_user_sid}
    if len(rules) != len(allowed):
        raise TrustRootToolError(
            "Private-key ACL is not restricted to the owner, SYSTEM, and Administrators"
        )
    expected_inheritance = "ContainerInherit, ObjectInherit" if is_directory else "None"
    for rule in rules:
        if (
            not isinstance(rule, Mapping)
            or rule.get("sid") not in allowed
            or rule.get("type") != "Allow"
            or rule.get("rights") != 2032127  # FullControl
            or rule.get("inherited") is not False
            or rule.get("inheritance") != expected_inheritance
        ):
            raise TrustRootToolError(
                "Private-key ACL contains an unexpected permission"
            )


def _secure_windows_acl(path: Path, *, is_directory: bool) -> None:
    """Replace ACL entries with owner, SYSTEM, and Administrators only."""
    if os.name != "nt":
        raise TrustRootToolError("Cannot guarantee private-key ACLs outside Windows")
    user_sid = _current_user_sid()
    inheritance = "(OI)(CI)" if is_directory else ""
    commands = [
        ["icacls.exe", str(path), "/reset"],
        ["icacls.exe", str(path), "/inheritance:r"],
        [
            "icacls.exe",
            str(path),
            "/grant:r",
            f"*{user_sid}:{inheritance}F",
            f"*S-1-5-18:{inheritance}F",
            f"*S-1-5-32-544:{inheritance}F",
        ],
    ]
    for command in commands:
        try:
            completed = subprocess.run(
                command, check=False, capture_output=True, text=True, timeout=15
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TrustRootToolError("Could not set restrictive Windows ACLs") from exc
        if completed.returncode != 0:
            raise TrustRootToolError("Could not set restrictive Windows ACLs")
    inspect_windows_acl(path, is_directory=is_directory)


def ensure_private_directory(path: Path | None = None) -> Path:
    """Create a new private directory or require an existing one to be safe."""
    target = (path or default_private_directory()).resolve()
    try:
        target.relative_to(_PROJECT_ROOT)
    except ValueError:
        pass
    else:
        raise TrustRootToolError("Private-key directory must be outside the repository")
    if target.exists():
        if not target.is_dir():
            raise TrustRootToolError("Private-key directory path is not a directory")
        inspect_windows_acl(target, is_directory=True)
        return target
    target.mkdir(parents=True, exist_ok=False)
    _secure_windows_acl(target, is_directory=True)
    return target


def _write_new_file(path: Path, data: bytes, *, private: bool) -> None:
    """Create a file exclusively; private files are ACL-checked before return."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if private:
            _secure_windows_acl(path, is_directory=False)
    except Exception:
        # Only remove the exact file created by this call.
        path.unlink(missing_ok=True)
        raise


def _public_bytes(public_key: Ed25519PublicKey) -> bytes:
    value = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    if len(value) != 32:
        raise TrustRootToolError("Ed25519 public key must be exactly 32 bytes")
    return value


def public_key_fingerprint(public_bytes: bytes) -> str:
    """SHA-256 of exactly the canonical raw 32-byte Ed25519 public key."""
    if len(public_bytes) != 32:
        raise TrustRootToolError("Ed25519 public key must be exactly 32 bytes")
    return hashlib.sha256(public_bytes).hexdigest()


def generate_owner_key(directory: Path, passphrase: str) -> dict[str, str]:
    """Generate one encrypted PEM/PKCS8 key without printing key material."""
    if len(passphrase) < 12:
        raise TrustRootToolError("Passphrase must contain at least 12 characters")
    private_dir = ensure_private_directory(directory)
    key_id = f"industrialguard-owner-{secrets.token_hex(8)}"
    private_path = private_dir / f"{key_id}.private.pem"
    metadata_path = private_dir / f"{key_id}.metadata.json"
    if private_path.exists() or metadata_path.exists():
        raise TrustRootToolError("Generated key ID already exists; refusing overwrite")
    private_key = Ed25519PrivateKey.generate()
    public_raw = _public_bytes(private_key.public_key())
    encrypted_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.BestAvailableEncryption(
            passphrase.encode("utf-8")
        ),
    )
    metadata = {
        "schema_name": "industrialguard.owner_key_metadata",
        "schema_version": "1.0",
        "key_id": key_id,
        "algorithm": "Ed25519",
        "private_key_format": "encrypted PEM PKCS8 (cryptography BestAvailableEncryption)",
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "public_key_sha256": public_key_fingerprint(public_raw),
    }
    _write_new_file(private_path, encrypted_pem, private=True)
    try:
        _write_new_file(
            metadata_path,
            json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False).encode(
                "utf-8"
            )
            + b"\n",
            private=True,
        )
    except Exception:
        private_path.unlink(missing_ok=True)
        raise
    return {
        "key_id": key_id,
        "private_key_path": str(private_path),
        "metadata_path": str(metadata_path),
        "public_key_sha256": metadata["public_key_sha256"],
    }


def _metadata_path(private_path: Path) -> Path:
    suffix = ".private.pem"
    if not private_path.name.endswith(suffix):
        raise TrustRootToolError(
            "Private key filename does not follow the managed format"
        )
    return private_path.with_name(private_path.name[: -len(suffix)] + ".metadata.json")


def _load_key_metadata(private_path: Path) -> dict[str, Any]:
    try:
        metadata = _read_json(_metadata_path(private_path))
    except TrustRootToolError as exc:
        raise TrustRootToolError("Key metadata is missing or malformed") from exc
    if (
        not isinstance(metadata, dict)
        or metadata.get("schema_name") != "industrialguard.owner_key_metadata"
        or metadata.get("schema_version") != "1.0"
        or not isinstance(metadata.get("key_id"), str)
        or not _KEY_ID_PATTERN.fullmatch(metadata["key_id"])
    ):
        raise TrustRootToolError("Key metadata does not match the managed schema")
    return metadata


def list_owner_keys(directory: Path | None = None) -> list[dict[str, Any]]:
    """List public metadata only after confirming the private directory ACL."""
    key_dir = directory or default_private_directory()
    inspect_windows_acl(key_dir, is_directory=True)
    records: list[dict[str, Any]] = []
    for metadata_path in sorted(key_dir.glob("*.metadata.json")):
        try:
            value = _read_json(metadata_path)
        except TrustRootToolError as exc:
            raise TrustRootToolError("A key metadata file is malformed") from exc
        if (
            not isinstance(value, dict)
            or value.get("schema_name") != "industrialguard.owner_key_metadata"
            or value.get("schema_version") != "1.0"
        ):
            raise TrustRootToolError("A key metadata file has an unsupported schema")
        records.append(value)
    return records


def inspect_encrypted_key(private_path: Path, passphrase: str) -> dict[str, Any]:
    """Validate ACL, decryptability and public identity without returning secrets."""
    inspect_windows_acl(private_path, is_directory=False)
    metadata = _load_key_metadata(private_path)
    try:
        key = serialization.load_pem_private_key(
            private_path.read_bytes(), password=passphrase.encode("utf-8")
        )
    except (TypeError, ValueError, OSError) as exc:
        raise TrustRootToolError(
            "Private key unreadable: wrong passphrase or invalid file"
        ) from exc
    if not isinstance(key, Ed25519PrivateKey):
        raise TrustRootToolError("Stored key is not Ed25519")
    public_raw = _public_bytes(key.public_key())
    fingerprint = public_key_fingerprint(public_raw)
    if fingerprint != metadata.get("public_key_sha256"):
        raise TrustRootToolError("Private key does not match its public metadata")
    return {**metadata, "readable": True}


def export_public_key(
    private_path: Path, passphrase: str, output: Path
) -> dict[str, Any]:
    """Export raw public bytes as strict Base64 JSON; never export private data."""
    identity = inspect_encrypted_key(private_path, passphrase)
    key = serialization.load_pem_private_key(
        private_path.read_bytes(), password=passphrase.encode("utf-8")
    )
    assert isinstance(key, Ed25519PrivateKey)
    raw = _public_bytes(key.public_key())
    exported = {
        "schema_name": _PUBLIC_KEY_SCHEMA,
        "schema_version": _PUBLIC_KEY_SCHEMA_VERSION,
        "key_id": identity["key_id"],
        "algorithm": "Ed25519",
        "public_key_raw_base64": base64.b64encode(raw).decode("ascii"),
        "public_key_sha256": public_key_fingerprint(raw),
    }
    _write_new_file(
        output,
        json.dumps(exported, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
        + b"\n",
        private=False,
    )
    return exported


def create_unapproved_registry_candidate(
    public_key_file: Path,
    output: Path,
    *,
    issuer_id: str,
    not_before: str,
    not_after: str,
    allowed_purposes: list[str],
) -> dict[str, Any]:
    """Create an inactive runtime-schema registry plus an unapproved sidecar."""
    exported = _read_json(public_key_file)
    if (
        not isinstance(exported, dict)
        or exported.get("schema_name") != _PUBLIC_KEY_SCHEMA
        or exported.get("schema_version") != _PUBLIC_KEY_SCHEMA_VERSION
        or exported.get("algorithm") != "Ed25519"
    ):
        raise TrustRootToolError("Public-key export schema or algorithm is invalid")
    try:
        raw = base64.b64decode(exported["public_key_raw_base64"], validate=True)
    except (KeyError, ValueError) as exc:
        raise TrustRootToolError("Public-key Base64 is malformed") from exc
    if len(raw) != 32 or public_key_fingerprint(raw) != exported.get(
        "public_key_sha256"
    ):
        raise TrustRootToolError("Public-key length or SHA-256 does not match")
    try:
        Ed25519PublicKey.from_public_bytes(raw)
    except ValueError as exc:
        raise TrustRootToolError("Public key is invalid") from exc
    key_id = exported.get("key_id")
    if not isinstance(key_id, str) or not _KEY_ID_PATTERN.fullmatch(key_id):
        raise TrustRootToolError("Public-key export has an invalid key ID")
    if not issuer_id.strip():
        raise TrustRootToolError("Issuer ID is required")
    if not allowed_purposes or len(set(allowed_purposes)) != len(allowed_purposes):
        raise TrustRootToolError("At least one unique allowed purpose is required")
    try:
        start = datetime.fromisoformat(not_before)
        end = datetime.fromisoformat(not_after)
    except ValueError as exc:
        raise TrustRootToolError(
            "Validity values must be UTC RFC3339 timestamps"
        ) from exc
    now = datetime.now(UTC)
    if (
        not_before[-1:] != "Z"
        or not_after[-1:] != "Z"
        or start.tzinfo != UTC
        or end.tzinfo != UTC
        or start >= end
        or end <= now
    ):
        raise TrustRootToolError(
            "Validity interval must use UTC Z timestamps and end in the future"
        )
    root = {
        "key_id": key_id,
        "key_version": "1",
        "algorithm": "Ed25519",
        "public_key": base64.b64encode(raw).decode("ascii"),
        "issuer_id": issuer_id.strip(),
        "not_before": not_before,
        "not_after": not_after,
        "state": "inactive",
        "revoked_at": None,
        "allowed_purposes": sorted(allowed_purposes),
    }
    registry = {
        "schema_name": TRUST_ROOT_SCHEMA,
        "schema_version": TRUST_ROOT_SCHEMA_VERSION,
        "policy_version": POLICY_VERSION,
        "roots": [root],
    }
    validate_trust_root_registry(registry)
    sidecar = output.with_name(output.name + ".review.json")
    if (
        output.resolve() == public_key_file.resolve()
        or output.exists()
        or sidecar.exists()
    ):
        raise TrustRootToolError("Refusing to overwrite an existing registry candidate")
    registry_bytes = (
        json.dumps(
            registry, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
        + b"\n"
    )
    _write_new_file(output, registry_bytes, private=False)
    sidecar_data = {
        "candidate_status": "UNAPPROVED_CANDIDATE",
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "key_id": key_id,
        "public_key_sha256": exported["public_key_sha256"],
        "registry_sha256": trust_registry_fingerprint(registry),
        "note": "Inactive candidate only. This sidecar and registry do not establish trust or configure a pin.",
    }
    _write_new_file(
        sidecar,
        json.dumps(sidecar_data, indent=2, sort_keys=True, allow_nan=False).encode(
            "utf-8"
        )
        + b"\n",
        private=False,
    )
    return {**sidecar_data, "registry_path": str(output), "review_path": str(sidecar)}


def validate_registry_candidate(path: Path) -> dict[str, Any]:
    """Check candidate schema and report lifecycle without trusting the registry."""
    registry = _read_json(path)
    validate_trust_root_registry(registry)
    digest = trust_registry_fingerprint(registry)
    sidecar = path.with_name(path.name + ".review.json")
    try:
        review = _read_json(sidecar)
    except TrustRootToolError:
        review = None
    if (
        not isinstance(review, Mapping)
        or review.get("candidate_status") != "UNAPPROVED_CANDIDATE"
    ):
        raise TrustRootToolError(
            "Registry lacks an explicit unapproved-candidate review record"
        )
    if review.get("registry_sha256") != digest:
        raise TrustRootToolError("Candidate registry differs from its review record")
    root_ids = {root.get("key_id") for root in registry["roots"]}
    if review.get("key_id") not in root_ids:
        raise TrustRootToolError("Candidate review record refers to a different key")
    if any(root.get("state") != "inactive" for root in registry["roots"]):
        raise TrustRootToolError(
            "Unapproved candidates must contain only inactive keys"
        )
    now = datetime.now(UTC)
    for root in registry["roots"]:
        end = datetime.fromisoformat(root["not_after"])
        if root.get("revoked_at") is not None or end <= now:
            raise TrustRootToolError("Candidate contains a revoked or expired key")
    return {
        "schema_valid": True,
        "candidate_status": "UNAPPROVED_CANDIDATE",
        "trusted": False,
        "registry_sha256": digest,
        "roots": [
            {
                "key_id": root["key_id"],
                "key_version": root["key_version"],
                "algorithm": root["algorithm"],
                "issuer_id": root["issuer_id"],
                "not_before": root["not_before"],
                "not_after": root["not_after"],
                "state": root["state"],
                "allowed_purposes": root["allowed_purposes"],
            }
            for root in registry["roots"]
        ],
    }


def check_external_pin(path: Path, expected_sha256: str | None) -> dict[str, Any]:
    """Check a caller-supplied authenticated pin; never persist/configure it."""
    if not isinstance(expected_sha256, str) or not _SHA256_PATTERN.fullmatch(
        expected_sha256
    ):
        raise TrustRootToolError(
            "An explicit lowercase 64-character SHA-256 pin is required"
        )
    registry = load_trust_root_registry(path, expected_sha256=expected_sha256)
    return {
        "registry_sha256": trust_registry_fingerprint(registry),
        "pin_matches": True,
        "trusted": False,
        "note": "Digest match only; caller must authenticate the pin out of band and approve the registry separately.",
    }


def canonical_registry_bytes(registry: Mapping[str, Any]) -> bytes:
    """Expose the exact canonical bytes used by the runtime fingerprint helper."""
    validate_trust_root_registry(registry)
    return canonical_json_bytes(registry)


def fingerprint_registry_file(path: Path) -> str:
    """Fingerprint any structurally valid public registry, without approving it."""
    registry = _read_json(path)
    validate_trust_root_registry(registry)
    return trust_registry_fingerprint(registry)
