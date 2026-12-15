# Phase 11.2A — Trust-root implementation inspection

**Final status: `INSPECTION_COMPLETE — OWNER_KEY_NOT_GENERATED — TRUST_ROOT_NOT_APPROVED — REAL_DATA_NO_GO`.** This is a read-only implementation audit. No key, signature, trust pin, registry approval, execution capability, or real-data run was created.

## Executive findings

The repository implements Ed25519 verification and an in-memory signed-envelope builder. It does **not** provide a production key-generation CLI, private-key file loader/exporter, public-key fingerprint command, trust-registry creation command, evidence-signing CLI, authorization-signing CLI, or a persistent local trust-pin setting. Trust pin values are passed explicitly to APIs/CLI flags; the Colab notebook reads the pin from a named Colab Secret. This means the owner workflow is not fully executable using repository commands alone. A reviewed owner-controlled signing utility/process must be selected or implemented in a separately approved task; no undocumented command should be used as though it were a project CLI.

Phase 9.8 describes the intended design and records that production trust is absent. Phase 11 artifacts likewise report no owner key, no registry, no fingerprint/pin, unsigned owner-purpose declaration, pending evidence, and NO-GO decisions.

## Source and artifact inventory inspected

- `src/industrialguard/data/governance_signatures.py`: cryptographic primitives, canonical JSON, registry validation/loading, envelope builder/verifier.
- `src/industrialguard/data/governance_enforcement.py`: manifest/evidence checks, pinned-root loading, signature checks and operation authorization.
- `src/industrialguard/data/governance.py`: readiness, usage-to-role mapping and registry authorization checks.
- `schemas/trust_root_registry.schema.json`
- `schemas/signed_governance_payload.schema.json`
- `schemas/governance_evidence.schema.json`
- `scripts/validate_dataset_governance.py`, `scripts/train_model.py`, `scripts/evaluate_model.py`, `scripts/run_benchmark.py`, `scripts/inspect_data_batch.py`
- `notebooks/colab/03_phase8_padim_mpdd_bracket_black.ipynb`
- `pyproject.toml`
- `docs/research/phase9_8a_trust_root_and_evidence_signatures.md`, `phase9_8c_colab_governance_migration.md`, `phase9_8e_final_governance_assessment.md`
- Phase 11 `trust_root_status.json`, `trust_root_owner_workflow.md`, `project_owner_usage_attestation.json`, `mpdd_license_review.json`, `governance_decisions.json`, and the draft manifest.

## Exact cryptographic contract found in source

| Property | Verified implementation |
|---|---|
| Algorithm/library | Ed25519 from `cryptography`; optional dependency is `cryptography>=41.0` in `pyproject.toml` (`governance` extra). The module imports `Ed25519PublicKey`; it has no private-key generation or file-loading code. |
| Private-key format | **Not specified by the production implementation.** `build_signed_envelope` accepts a caller-supplied private-key object with `.sign(...)`; it neither serializes nor loads it. Tests create ephemeral in-memory `Ed25519PrivateKey` instances and export only raw public bytes. |
| Public-key format | `trust_root_registry.roots[].public_key` is standard Base64 whose decoded value is the raw Ed25519 public key, exactly 32 bytes. Decoder uses Base64 validation. |
| Signature format | Ed25519 signature over the canonical envelope body, Base64 encoded. Verification Base64-decodes strictly and verifies via `Ed25519PublicKey`. The Ed25519 signature is 64 bytes before Base64 encoding. |
| Canonical serialization | `canonical_json_bytes`: UTF-8, object keys sorted, compact separators `(',', ':')`, `ensure_ascii=False`, `allow_nan=False`; explicit JSON nulls are retained. The signature covers every envelope field except `signature`. |
| Registry fingerprint | SHA-256 over the above canonical JSON bytes for the entire trust registry (`trust_registry_fingerprint`). This is the fingerprint actually implemented and used for the registry pin. |
| Public-key fingerprint | **No separate public-key fingerprint algorithm/CLI exists in this code.** Do not label the registry digest as a key fingerprint. An owner tool would need to explicitly define its public-key fingerprint representation before reporting one. |
| Key ID | Regex `^[A-Za-z0-9][A-Za-z0-9._:-]{2,127}$`; unique `(key_id, key_version)` pair. `key_version` is a nonempty string. |
| Registry schema | `industrialguard.trust_root_registry`, schema version `1.0`, fields exactly `schema_name`, `schema_version`, `policy_version`, `roots`. Root fields are exact: `key_id`, `key_version`, `algorithm`, `public_key`, `issuer_id`, `not_before`, `not_after`, `state`, `revoked_at`, `allowed_purposes`. No private-key field is allowed. |
| Issuer/time/lifecycle | Nonempty `issuer_id`; UTC RFC3339 timestamps ending in `Z`; `not_before < not_after`; lifecycle `active`, `inactive`, or `revoked`; a revoked key needs `revoked_at`. Active execution also checks current validity and requested purpose. |
| Purposes | `allowed_purposes` is a nonempty unique list of nonempty strings. Signature verification checks exact-purpose membership. The current enforcement path verifies evidence with purpose `dataset_evidence`; operation authorization is a separate `usage` decision, not a separate signing command found in this repository. |
| Envelope schema | `industrialguard.signed_governance_payload`, version `1.0`, exact fields `schema_name`, `schema_version`, `payload`, `issuer_id`, `issued_at`, `expires_at`, `key_id`, `key_version`, `algorithm`, `purpose`, `signature`. `expires_at` may be null; otherwise it must be later than `issued_at`. |
| Trust pin | Required lowercase 64-character SHA-256 of the **canonical public trust registry**, supplied independently/out of band. Registry load fails if missing/invalid/mismatched. The registry cannot authenticate itself. |

Relevant locations: `governance_signatures.py:22-38` (dependency/constants), `:69-83` (canonical JSON), `:109-130` (registry fingerprint and pinned loader), `:134-214` (registry contract), `:217-226` (UTC timestamps), `:229-261` (envelope builder), `:264-405` (verification); schemas listed above.

## Trust pin configuration and existing CLI surface

- `scripts/validate_dataset_governance.py gate` accepts `--trust-root-registry` and `--trust-root-registry-sha256`; it passes both to `authorize_execution` (`scripts/validate_dataset_governance.py:34-35, 60-71`).
- Training, evaluation, benchmark and data-inspection CLIs likewise accept these flags and pass them to the authorization code. Examples: `scripts/train_model.py:123-143`, `scripts/evaluate_model.py:117-162`, `scripts/run_benchmark.py:598-599, 671-679`.
- The Colab notebook reads `INDUSTRIALGUARD_TRUST_ROOT_REGISTRY_SHA256` through Colab `userdata` and requires it before calling `authorize_targets`; the public registry file is a separate input (`notebooks/colab/03_phase8_padim_mpdd_bracket_black.ipynb`, governance cell around lines 414-429).
- No `.env` variable or local persistent pin configuration is defined for Windows CLI use. For local commands, the pin is an explicit CLI/API argument. Its value must come from an independently authenticated channel, not from calculating the digest of an unreviewed registry and immediately trusting it.

The repository includes no separate “validate trust-root registry” command. Registry loading/validation occurs in Python APIs and the gate when a registry path and expected digest are supplied.

## Commands: what exists and what does not

| Requested operation | Repository-supported exact command? | Finding |
|---|---|---|
| Generate owner key pair | **No** | No keygen script/CLI or key custody implementation found. |
| Export public key | **No** | No private-key loader/public-key export CLI. Public raw serialization appears only in tests. |
| Compute public-key fingerprint | **No** | No standalone public-key fingerprint function/command. |
| Create trust-root registry | **No** | Schema and validation exist; no registry-generation CLI. |
| Compute registry fingerprint | **No CLI** | Python function `trust_registry_fingerprint(registry)` exists in `governance_signatures.py`; it accepts an already loaded mapping. |
| Validate registry | **No standalone CLI** | `validate_trust_root_registry(registry)` and `load_trust_root_registry(path, expected_sha256=...)` are library APIs. Loading requires a pin. |
| Configure external trust pin | **No persistent Windows command/config** | Pass `--trust-root-registry-sha256` on the supported gate/training/evaluation/benchmark commands, or use the documented Colab Secret. Do not put a pin in a source file. |
| Sign MPDD evidence | **No CLI** | `build_signed_envelope(...)` is an API requiring a caller-held private-key object. There is no safe key loading/signing tool. |
| Sign operation-scoped authorization | **No signing CLI/API identified** | Runtime authorization is issued by `authorize_execution`/`authorize_targets` after readiness and evidence checks. It is an in-process capability, not a signed payload. |
| Run runtime authorization gate | **Yes** | Exact safe readiness command below; current policy should return NO-GO. A GO requires all legitimate inputs and is not achieved by passing a digest alone. |

Supported structural validation command (does not authorize execution):

```powershell
.\.venv\Scripts\python.exe scripts\validate_dataset_governance.py validate --manifest reports\experiments\phase11\manifests\mpdd_governance_manifest_draft.json
```

Supported readiness/runtime-gate command shape (use only after the owner provisions reviewed evidence, registry, and an independently supplied pin; current repository policy remains NO-GO):

```powershell
.\.venv\Scripts\python.exe scripts\validate_dataset_governance.py gate --manifest <APPROVED_MANIFEST> --registry <APPROVED_DATASET_REGISTRY> --category bracket_black --usage training --trust-root-registry <PUBLIC_TRUST_ROOT_REGISTRY> --trust-root-registry-sha256 <OUT_OF_BAND_CANONICAL_REGISTRY_SHA256>
```

The CLI supports `training`, `validation`, `calibration`, `benchmark`, `final_evaluation`, and `commercial`. This is a command template using documented options, not a claim that current artifacts satisfy them. **No commands are supplied for the unsupported keygen, registry creation, key export, signing, or key-fingerprint steps.**

## Evidence, purpose, and authorization scope

The evidence schema (`schemas/governance_evidence.schema.json`) supports evidence types `dataset_origin`, `license`, `ownership`, `collection_methodology`, `sample_identity`, `historical_exposure`, `quarantine_release`, `holdout_independence`, `annotation_review`, `split_membership`, `manifest_integrity`, and `commercial_authorization`. It does not define a dedicated project-owner academic/non-commercial purpose-attestation evidence type. The existing owner attestation JSON is not a signed evidence record. Do not coerce it into `ownership` or dataset-owner permission.

`authorized_usages` is separately checked by the policy registry. The code models operation scopes as `training`, `validation`, `calibration`, `benchmark`, `final_evaluation`, and `commercial`, with role mappings in `governance.py:62-76`. Training, validation and calibration are separate scopes. Benchmark and final evaluation have their own role semantics; final evaluation reads training/validation to establish normal-only thresholds and then a sealed holdout. A broad benchmark authorization should not be interpreted as permission to release quarantined samples or alter role policy. The current MPDD `authorized_usages` list is empty.

Academic/non-commercial purpose can be stated in owner-supplied evidence text and operation-level registry policy can represent specific allowed usages, but the schema has no explicit, typed owner-purpose declaration field and does not itself establish that the dataset's rights permit a particular use. A project-owner declaration is not a license grant. Any rights/chain-of-title uncertainty needs review based on authoritative dataset-owner/licensor evidence; a cryptographic signature only authenticates who signed a statement.

## Windows owner procedure (preparation; no steps performed)

1. **Approve the identity and custody plan.** The project owner chooses the key custodian/issuer ID, key ID/version, purpose scope, validity dates, rotation and recovery plan. Do not use a key generated by an assistant or an unreviewed one-off script as a trust root.
2. **Use a reviewed owner-controlled key utility.** The repository currently has none. Before generating anything, select/review a utility that uses `cryptography` Ed25519 and encrypted private-key serialization with a masked passphrase. Keep the private key under `%LOCALAPPDATA%\IndustrialGuardAI\governance\`, outside the repository, and restrict access to the owner. Windows ACL example after the owner has created the directory/file:

   ```powershell
   $keyDir = Join-Path $env:LOCALAPPDATA 'IndustrialGuardAI\governance'
   icacls $keyDir /inheritance:r /grant:r "$($env:USERDOMAIN)\$($env:USERNAME):(OI)(CI)F"
   ```

   Verify the ACL locally without printing key material. Avoid putting any passphrase in a command, environment variable, script argument, transcript, or PowerShell history; a reviewed utility should use a secure masked prompt. PowerShell history is not a secure secret store.
3. **Export and review only public data.** The reviewed utility must export the raw 32-byte public key as strict Base64 for the registry, validate it with `validate_trust_root_registry`, and define a separately documented public-key fingerprint convention if one is needed. No such convention is currently implemented.
4. **Prepare the public registry as a candidate.** Build the exact schema v1.0 registry with issuer, key ID/version, validity, lifecycle and purpose fields. Validate it locally. Keep the candidate inactive until owner review is complete. This repository has no registry builder command.
5. **Independently pin the registry.** Canonicalize and compute its registry digest using the existing function through a reviewed process. The owner reviews/distributes the exact registry plus its SHA-256 through an authenticated channel independent from the repository. Configure CLI runs with the returned pin only after this review; Colab uses Secret `INDUSTRIALGUARD_TRUST_ROOT_REGISTRY_SHA256`. Do not trust a digest copied from the same untrusted candidate file.
6. **Obtain substantive evidence and decisions.** Collect authoritative license/rights evidence as needed; document the intended academic purpose; resolve historical exposure, category/sample scope and quarantine. Have the appropriate human reviewer approve each decision. A signature is not a substitute for evidence quality or rights approval.
7. **Sign only after the signing flow is implemented/reviewed.** The existing `build_signed_envelope` can sign a caller-held key object, but the repository provides no file loader or command. Use a separately reviewed owner-controlled signer; review exact payload, purpose, dataset/version, evidence ID and expiry before signing. Never copy the private key to Colab/Drive or the repository.
8. **Run the read-only gate first for each scope.** Use the supported `gate` command above for the exact category and usage. If it returns NO-GO, stop. Do not launch training/evaluation commands until their normal runtime gate independently authorizes their requested operation and sample scope.

## Remaining blockers

- Owner approval of the signing identity, purpose, custody, rotation and recovery process.
- A reviewed key-generation/signing/export workflow; absent from the repository today.
- Independent human verification/distribution of the public registry and canonical registry pin.
- Any authoritative dataset-owner/licensor evidence needed to resolve intended-use/rights uncertainty; a project-owner statement cannot supply it.
- An explicit decision on whether the owner-purpose declaration should be modeled as a new signed evidence type instead of an untyped sidecar.
- Operation-specific registry approval, signed evidence, sample-level exposure review, protocol approval, and a gate result of GO. The current MPDD registry has no authorized usages and remains pending.
- Training, validation, calibration, benchmark, and final evaluation are distinct policy usages. Their individual decisions must be reviewed; training does not authorize final test access.

## Files and checks

Only this audit report was added. No source/config/schema/registry/notebook was modified. Initial inspection found a dirty worktree and an empty staging index; all pre-existing changes were preserved. No keys or signatures were generated, no gate capable of issuing a GO capability was executed, and no external service or dataset archive was accessed in this inspection.

**Final status: `INSPECTION_COMPLETE — OWNER_KEY_NOT_GENERATED — TRUST_ROOT_NOT_APPROVED — REAL_DATA_NO_GO`.**

---

## Phase 11.2B implementation update

The following owner-operated utilities have now been added around the audited Phase 9.8 contracts:

- Module: `src/industrialguard/data/trust_root_tools.py`
- CLI: `scripts/manage_trust_root.py`
- Operator guide: `docs/governance/owner_trust_root_provisioning.md`
- Synthetic tests: `tests/test_trust_root_tools.py`

Supported commands:

```powershell
.\.venv\Scripts\python.exe scripts\manage_trust_root.py generate-key
.\.venv\Scripts\python.exe scripts\manage_trust_root.py list-keys
.\.venv\Scripts\python.exe scripts\manage_trust_root.py inspect-key <KEY_ID>
.\.venv\Scripts\python.exe scripts\manage_trust_root.py export-public <KEY_ID> --output <PUBLIC_JSON>
.\.venv\Scripts\python.exe scripts\manage_trust_root.py create-registry-candidate --public-key <PUBLIC_JSON> --output <CANDIDATE_JSON> --issuer-id <OWNER_APPROVED_ISSUER> --not-before <UTC_Z> --not-after <UTC_Z> --allowed-purpose dataset_evidence
.\.venv\Scripts\python.exe scripts\manage_trust_root.py validate-registry-candidate <CANDIDATE_JSON>
.\.venv\Scripts\python.exe scripts\manage_trust_root.py fingerprint-registry <REGISTRY_JSON>
.\.venv\Scripts\python.exe scripts\manage_trust_root.py check-external-pin <REGISTRY_JSON> --expected-sha256 <OWNER_AUTHENTICATED_SHA256>
```

Private storage is encrypted PEM/PKCS8 using `BestAvailableEncryption`, under `%LOCALAPPDATA%\IndustrialGuardAI\governance\private\`. Passphrases are requested with hidden input, never accepted as CLI arguments, and are not persisted. Windows directory/file ACLs are set and inspected; temporary-path integration testing verified the current host's `icacls`/PowerShell implementation. Public-key fingerprint is SHA-256 of the raw 32-byte Ed25519 public key. Registry fingerprint uses the existing canonical runtime function. New registry candidates have an inactive key and an external `.review.json` sidecar labeled `UNAPPROVED_CANDIDATE`; the production schema and trust loader were not changed.

There is deliberately no pin-setting command: the tool accepts only an explicit expected digest for a non-persistent comparison. Runtime local CLIs take the trust registry path and SHA-256 via their existing `--trust-root-registry` and `--trust-root-registry-sha256` arguments; Colab uses its documented Secret. There is still no private-key file signing utility or CLI, no evidence-signing command, and no operation-authorization signing command. Runtime authorization is issued by the existing in-process gate. Signing requires a separately reviewed owner-held signer implementation/process.

Implementation checks used synthetic temporary keys only. No production key was generated; no candidate registry, signature, pin, trust approval, or execution authorization was created. Phase 11 remains `REAL_DATA_NO_GO`.

Verification after implementation:

- `pytest -q tests/test_trust_root_tools.py tests/test_governance_signatures.py tests/test_governance_enforcement.py`: **41 passed**, 13 third-party deprecation warnings.
- `pytest -q`: **439 passed, 7 skipped**, 14 third-party deprecation warnings.
- Focused Ruff check: passed for the new module, CLI and tests.
- Focused Ruff format check: passed for those three files.
- Focused Mypy: `src/industrialguard/data/trust_root_tools.py scripts/manage_trust_root.py`: passed, no issues in 2 source files.
- Windows ACL integration test: passed on a temporary directory and synthetic file, confirming `icacls` application and PowerShell ACL readback on this host.
- `git diff --check`: passed; the index remained empty.

The ACL integration test does not establish that every Windows policy/endpoint configuration behaves identically. If native ACL application or readback fails on an owner's machine, key generation stops instead of falling back to weaker permissions.
