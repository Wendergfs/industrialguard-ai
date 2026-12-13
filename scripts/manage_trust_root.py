"""Owner-invoked tools for encrypted Ed25519 keys and unapproved public roots."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from industrialguard.data.trust_root_tools import (  # noqa: E402, RUF100
    TrustRootToolError,
    check_external_pin,
    create_unapproved_registry_candidate,
    default_private_directory,
    export_public_key,
    fingerprint_registry_file,
    generate_owner_key,
    inspect_encrypted_key,
    list_owner_keys,
    validate_registry_candidate,
)


def _key_path(key_id: str) -> Path:
    if not key_id or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:-"
        for char in key_id
    ):
        raise TrustRootToolError("Invalid key ID")
    return default_private_directory() / f"{key_id}.private.pem"


def _load_passphrase() -> str:
    first = getpass.getpass("Private-key passphrase (input hidden): ")
    second = getpass.getpass("Confirm passphrase (input hidden): ")
    if first != second:
        raise TrustRootToolError("Passphrases did not match")
    if len(first) < 12:
        raise TrustRootToolError("Passphrase must contain at least 12 characters")
    return first


def _dump(value: object) -> None:
    print(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "generate-key", help="Generate an encrypted owner key in LOCALAPPDATA"
    )
    sub.add_parser("list-keys", help="List public key metadata only")

    inspect = sub.add_parser(
        "inspect-key", help="Validate an encrypted key without displaying key material"
    )
    inspect.add_argument("key_id")

    export = sub.add_parser(
        "export-public", help="Export the raw public key as Base64 JSON"
    )
    export.add_argument("key_id")
    export.add_argument("--output", required=True, type=Path)

    candidate = sub.add_parser(
        "create-registry-candidate",
        help="Create an inactive, unapproved registry candidate",
    )
    candidate.add_argument("--public-key", required=True, type=Path)
    candidate.add_argument("--output", required=True, type=Path)
    candidate.add_argument("--issuer-id", required=True)
    candidate.add_argument(
        "--not-before", required=True, help="UTC RFC3339 timestamp ending in Z"
    )
    candidate.add_argument(
        "--not-after", required=True, help="UTC RFC3339 timestamp ending in Z"
    )
    candidate.add_argument(
        "--allowed-purpose",
        action="append",
        choices=("dataset_evidence",),
        required=True,
        help="Repeatable; currently only dataset_evidence is used by the runtime evidence verifier",
    )

    fingerprint = sub.add_parser(
        "fingerprint-registry",
        help="Print canonical registry SHA-256; does not configure trust",
    )
    fingerprint.add_argument("registry", type=Path)

    validate = sub.add_parser(
        "validate-registry-candidate",
        help="Validate candidate schema and review sidecar",
    )
    validate.add_argument("registry", type=Path)

    pin = sub.add_parser(
        "check-external-pin",
        help="Compare an independently supplied pin; does not persist it",
    )
    pin.add_argument("registry", type=Path)
    pin.add_argument("--expected-sha256", required=True)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "generate-key":
            passphrase = _load_passphrase()
            _dump(generate_owner_key(default_private_directory(), passphrase))
        elif args.command == "list-keys":
            _dump(list_owner_keys())
        elif args.command == "inspect-key":
            path = _key_path(args.key_id)
            passphrase = getpass.getpass("Private-key passphrase (input hidden): ")
            _dump(inspect_encrypted_key(path, passphrase))
        elif args.command == "export-public":
            path = _key_path(args.key_id)
            passphrase = getpass.getpass("Private-key passphrase (input hidden): ")
            _dump(export_public_key(path, passphrase, args.output))
        elif args.command == "create-registry-candidate":
            _dump(
                create_unapproved_registry_candidate(
                    args.public_key,
                    args.output,
                    issuer_id=args.issuer_id,
                    not_before=args.not_before,
                    not_after=args.not_after,
                    allowed_purposes=args.allowed_purpose,
                )
            )
        elif args.command == "fingerprint-registry":
            _dump(
                {
                    "registry_sha256": fingerprint_registry_file(args.registry),
                    "trusted": False,
                    "note": "Fingerprint calculation is not approval or pin configuration.",
                }
            )
        elif args.command == "validate-registry-candidate":
            _dump(validate_registry_candidate(args.registry))
        elif args.command == "check-external-pin":
            _dump(check_external_pin(args.registry, args.expected_sha256))
        return 0
    except (TrustRootToolError, OSError, ValueError) as exc:
        print(
            f"Trust-root operation failed: {type(exc).__name__}: {exc}", file=sys.stderr
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
