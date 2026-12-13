# Phase 9.8A — Trust Root and Evidence Signatures

## Objective and initial audit

Phase 9.7 verified local evidence file hashes but explicitly did not authenticate the publisher. Dataset registries had no signed evidence format or trusted public-key lifecycle. The project venv already contains `cryptography` 43.0.3, which provides Ed25519; the system Python does not. No private or production key was generated or stored.

## Design and implementation

`src/industrialguard/data/governance_signatures.py` implements Ed25519 verification and envelope creation through `cryptography`, with no handwritten cryptography. Canonical messages are UTF-8 JSON, sorted keys, compact separators, `ensure_ascii=False`, finite numbers only, explicit nulls, and strict duplicate-key parsing at file-load boundaries. The signature covers every envelope field except the signature bytes themselves; the envelope payload contains the full evidence record plus dataset/version/category/sample scope, issuer, policy, trust-root identity/version, and timestamps.

Trust registries are versioned public-only JSON. The validator rejects unexpected fields (including any private-key field), duplicate key identities, unsupported algorithms, malformed raw Ed25519 public keys, invalid validity windows, missing issuer/purpose, and inconsistent revocation metadata. Runtime loading requires an externally provisioned canonical registry SHA-256 pin. A registry file cannot authenticate itself. A changed trust registry invalidates an authorization context.

Evidence integrity (local SHA-256), source authentication (valid Ed25519 signature), substantive review, and dataset approval remain distinct. A valid signature authenticates the key's signed statement only; it does not make a license, ownership, exposure, or holdout claim true. Dataset entries can declare `evidence_signature_policy: required`; under that policy, missing signature or pinned roots fail closed. The checked-in MPDD/MVTec entries now require signed evidence and remain unapproved/NO-GO.

Active keys must be inside validity, non-revoked, and allowed for the requested purpose. New execution rejects inactive, expired, or revoked keys. `historical_audit=True` permits cryptographic verification of a signature issued before a subsequently recorded revocation and labels it `VERIFIED_HISTORICAL_ONLY`; this is never an execution authorization. Rotation retains versioned public records; a new key must arrive through a separately approved pinned-registry update. No registry update or production trust root was provisioned in this phase.

Authorization contexts remain in-process, immutable capabilities bound to dataset/version, manifest and split fingerprints, policy fingerprint/version, requested operation, and categories. They are not serialized and reconstructed as executable tokens; a detached signature is unnecessary for this process-local boundary. If a future workflow transports capabilities across a process boundary, it must introduce a separately versioned signed authorization artifact and expiry policy.

## Tests and exact commands

Ephemeral Ed25519 keys exist only in tests. Coverage includes canonical stability, round-trip, payload tampering, malformed signatures, unknown key, trust registry replacement/pin mismatch, revoked/current versus historical behavior, expiration, not-yet-valid roots, purpose and dataset/evidence binding, strict JSON, and required-signature enforcement through authorization plus synthetic DataModule setup.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_governance_signatures.py tests/test_governance_enforcement.py tests/test_torch_data_pipeline.py
.\.venv\Scripts\ruff.exe check src/industrialguard/data/governance_signatures.py src/industrialguard/data/governance_enforcement.py
.\.venv\Scripts\mypy.exe src scripts
```

At the Phase 9.8 final run: signature/governance focused tests are included in the overall results; Mypy is run across `src scripts`. No production key, dataset, or remote service was used.

## Files changed

Created `governance_signatures.py`, public schemas `trust_root_registry.schema.json` and `signed_governance_payload.schema.json`, and `tests/test_governance_signatures.py`. Modified `governance_enforcement.py`, CLI trust-root parameters, `pyproject.toml` (optional `governance` extra), governance policy entries, synthetic test fixtures, and the Colab notebook.

## Limitations and verdict

The project venv has `asyncssh 2.24.1` requiring `cryptography>=48.0.1` while it contains 43.0.3; this existing dependency conflict was not repaired or upgraded. `pip check` therefore fails in the project venv. Production trust-root pin provisioning, signer identity proof, key custody, rotation approval, revocation distribution, and substantive evidence adjudication remain organizational work.

**Verdict: CONDITIONAL PASS for synthetic signature verification; production trust is not provisioned.**
