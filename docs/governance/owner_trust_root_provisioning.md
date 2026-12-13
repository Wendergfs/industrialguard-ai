# Owner-controlled trust-root provisioning

## Purpose and security boundary

This procedure creates an encrypted owner key and an **inactive, unapproved** public trust-root candidate. It does not approve a key, configure a runtime trust pin, sign MPDD evidence, change the dataset registry, or authorize an experiment. Keep the Phase 9 gate closed until the owner has independently authenticated the public registry digest and the existing runtime gate returns GO for the exact operation and sample scope.

The utilities reuse `industrialguard.data.governance_signatures`. Registry schema remains `industrialguard.trust_root_registry` v1.0; signed envelopes remain `industrialguard.signed_governance_payload` v1.0. Candidate lifecycle status and generation time are kept in a separate `.review.json` sidecar because the strict runtime registry schema rejects extra fields.

## Windows prerequisites and private-key location

Run from the repository root in the project environment:

```powershell
.\.venv\Scripts\python.exe scripts\manage_trust_root.py --help
```

The `generate-key` command uses:

```text
%LOCALAPPDATA%\IndustrialGuardAI\governance\private\
```

The private key is encrypted PEM/PKCS8 using `cryptography`'s `BestAvailableEncryption` serializer. Its exact encryption algorithms are selected by the installed cryptography backend; the tool does not claim a fixed cipher suite. It prompts twice with hidden input, requires at least 12 characters, and never accepts a passphrase argument. The tool refuses an unsafe existing key directory and never overwrites key/metadata files. No key-generation command was run while this tool was implemented.

The directory and key files are ACL-protected with inheritance removed and allow entries restricted to the current user, SYSTEM, and Built-in Administrators. The tool reads back and checks the ACL (identity SID, allow type, Full Control, inheritance state) and fails closed if the result differs. If `icacls` or Windows PowerShell ACL inspection is unavailable, provisioning stops. It does not weaken or bypass PowerShell execution policy.

The owner may independently inspect the directory ACL:

```powershell
$keyDir = Join-Path $env:LOCALAPPDATA 'IndustrialGuardAI\governance\private'
icacls $keyDir
icacls $keyDir /verify
```

Do not paste private-key contents or passphrases into PowerShell commands. The CLI uses `getpass` masked prompts. PowerShell command history is not a secret store. Keep encrypted backups under separate access controls; do not copy the key to Git, Drive, Colab, reports, or the project tree.

## Owner commands

### 1. Generate one owner key

```powershell
.\.venv\Scripts\python.exe scripts\manage_trust_root.py generate-key
```

The tool generates a random key ID, encrypted PEM/PKCS8 private file, and public-only metadata sidecar. It prints only key ID, file paths, and SHA-256 of the raw public key. It refuses to overwrite a collision. The current owner key has not been generated.

### 2. List and inspect key metadata/readability

```powershell
.\.venv\Scripts\python.exe scripts\manage_trust_root.py list-keys
.\.venv\Scripts\python.exe scripts\manage_trust_root.py inspect-key <KEY_ID>
```

`list-keys` lists metadata only after ACL verification. `inspect-key` requests a hidden passphrase and verifies ACL, encrypted key readability, Ed25519 type, and correspondence to the public fingerprint. It never dumps private bytes or PEM.

### 3. Export public key

```powershell
.\.venv\Scripts\python.exe scripts\manage_trust_root.py export-public <KEY_ID> --output <PUBLIC_KEY_JSON_PATH>
```

The file contains only the raw 32-byte Ed25519 public key in strict standard Base64, key ID, algorithm, and SHA-256 of those 32 raw bytes. The public-key digest is not the trust-registry digest and neither digest proves identity.

### 4. Create an unapproved registry candidate

Choose issuer identity and UTC validity dates through the owner's review process; do not copy example identities or dates as evidence. The runtime currently verifies signed evidence with purpose `dataset_evidence`, so the CLI only permits that supported purpose:

```powershell
.\.venv\Scripts\python.exe scripts\manage_trust_root.py create-registry-candidate `
  --public-key <PUBLIC_KEY_JSON_PATH> `
  --output <CANDIDATE_TRUST_ROOTS_JSON> `
  --issuer-id <OWNER_APPROVED_ISSUER_ID> `
  --not-before <UTC_RFC3339_ENDING_Z> `
  --not-after <UTC_RFC3339_ENDING_Z> `
  --allowed-purpose dataset_evidence
```

The registry root is always created with `state: "inactive"`. The adjacent `<CANDIDATE_TRUST_ROOTS_JSON>.review.json` states `UNAPPROVED_CANDIDATE` and records creation time, public-key SHA-256, and canonical registry SHA-256. Registry `policy_version` comes from the current project enforcement constant. Candidate generation does not activate it or configure a pin.

### 5. Validate and fingerprint candidate/registry

```powershell
.\.venv\Scripts\python.exe scripts\manage_trust_root.py validate-registry-candidate <CANDIDATE_TRUST_ROOTS_JSON>
.\.venv\Scripts\python.exe scripts\manage_trust_root.py fingerprint-registry <TRUST_ROOTS_JSON>
```

The first checks runtime schema, candidate sidecar/fingerprint binding, inactive lifecycle, expiry, and public metadata, and reports `trusted: false`. The second validates the registry schema then prints the exact runtime canonical-registry SHA-256. Canonical bytes are UTF-8 strict JSON with sorted keys, compact separators, non-ASCII preserved, and non-finite values rejected. Pretty-print whitespace and property order in the file do not change the digest. No timestamp is inserted during fingerprint calculation.

To verify a digest received independently, without persisting or approving it:

```powershell
.\.venv\Scripts\python.exe scripts\manage_trust_root.py check-external-pin `
  <TRUST_ROOTS_JSON> --expected-sha256 <OWNER_AUTHENTICATED_64_HEX_DIGEST>
```

This only compares the explicit input to the runtime loader's canonical digest check. A match is not organizational approval; output continues to say `trusted: false`. Missing, malformed, or mismatched pins fail closed. There is no local persistent pin-setting command. The public registry pin is supplied explicitly to runtime CLI flags; Colab reads `INDUSTRIALGUARD_TRUST_ROOT_REGISTRY_SHA256` from Colab Secrets.

## Independent owner review / external pin boundary

Before a candidate can be considered for production:

1. The owner reviews key ID/version, issuer identity, algorithm, raw public-key digest, validity, allowed purpose, inactive lifecycle, custody, rotation/recovery, and the full candidate registry.
2. The owner authenticates the canonical registry SHA-256 through a channel independent of the candidate file/repository. Record how that independent authentication occurred without exposing secrets.
3. The owner and designated reviewer decide whether to approve the root and update the public trust registry. Activation is a deliberate reviewed registry change, not a tool default. This tool does not activate it.
4. The trusted expected registry digest is provisioned separately. Local Windows runtime uses explicit `--trust-root-registry` and `--trust-root-registry-sha256` options on supported governance/training/evaluation/benchmark CLIs. No value is configured by this implementation.
5. Run the existing gate for the exact category/operation and confirm GO. A matching pin alone cannot override manifest, evidence, license, protocol, sample exposure, or quarantine checks.

The code has no separate command to sign evidence or operation authorizations. `build_signed_envelope` accepts a caller-held key object, but no private-key loader or signing workflow is supplied. Do not write an ad-hoc command that loads the production private key until it receives a separate security review. Runtime operation authorization is an in-process capability issued by `authorize_execution`/`authorize_targets`, not a signed payload.

Structural manifest validation (not a trust decision):

```powershell
.\.venv\Scripts\python.exe scripts\validate_dataset_governance.py validate --manifest <MANIFEST_JSON>
```

Runtime gate syntax (only after the owner has provisioned reviewed inputs; this does not bypass current NO-GO policy):

```powershell
.\.venv\Scripts\python.exe scripts\validate_dataset_governance.py gate `
  --manifest <APPROVED_MANIFEST_JSON> `
  --registry <APPROVED_DATASET_GOVERNANCE_JSON> `
  --category bracket_black --usage training `
  --trust-root-registry <PUBLIC_TRUST_ROOTS_JSON> `
  --trust-root-registry-sha256 <OWNER_AUTHENTICATED_REGISTRY_SHA256>
```

The present MPDD registry has no authorized usages and remains `AUDIT_PENDING`; this example must currently fail closed. Training, validation, calibration, benchmark, and final evaluation are separate governance scopes. A benchmark's data roles do not release quarantined samples. Do not run model CLIs until the exact requested scope independently returns GO.

## Evidence and non-commercial academic purpose

The Phase 11 owner-purpose statement records the project owner's declared academic/non-commercial use. It is not dataset-owner permission, proof of identity, license approval, or permission to redistribute MPDD. The current evidence schema supports `license`, `ownership`, `commercial_authorization`, and other evidence classes but has no dedicated typed project-owner purpose-declaration type. Do not mislabel an owner statement as ownership or dataset-owner authorization. Rights/chain-of-title uncertainty requires authoritative licensor/dataset-owner evidence or an appropriate documented review. A valid signature only authenticates the signer and signed bytes; it does not establish the truth or legal sufficiency of the evidence.

## Recovery, rotation, revocation, and incidents

- **Lost key/passphrase:** there is no recovery mechanism in the project. Do not attempt to recover by weakening encryption. Have the owner provision a replacement key through the same reviewed process, publish a reviewed registry update and independently authenticate its new digest, then re-sign applicable evidence. Old signatures remain unverifiable for current authorization if their root is revoked/unknown.
- **Rotation:** generate a distinct key/version; review and distribute an updated public registry/pin out of band. Retain historical public root records as policy requires. Do not overwrite the previous key or mutate a registry without new digest review.
- **Revocation:** set the affected public root lifecycle to `revoked`, include UTC `revoked_at`, and publish/review a changed registry with a newly authenticated digest. Runtime active verification rejects revoked roots. The tool refuses revoked entries in a candidate and does not provide a revocation command.
- **Suspected compromise:** stop signing, notify the owner/reviewer through the agreed incident channel, revoke the key, rotate and re-pin the registry, reassess signatures/authorizations issued during the exposure window, and preserve evidence. Never send private-key bytes or passphrases in incident tickets/reports.
- **Backup:** keep encrypted private-key backups outside the repository under separate owner-controlled access. Verify restoration only in an isolated owner-controlled environment with masked passphrase entry; do not put backups in Drive/Colab or include them in source packages.

## Current state

No owner key was generated by this implementation. No candidate registry was created, no pin was configured, no production registry was modified or approved, no signature was produced, and no `ExecutionAuthorization` was issued. Phase 11 remains **REAL_DATA_NO_GO** pending owner approval, authenticated trust pin, substantive dataset/use evidence and a scope-specific gate GO.
