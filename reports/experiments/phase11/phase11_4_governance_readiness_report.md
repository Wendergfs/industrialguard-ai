# IndustrialGuard AI — Phase 11.4 Governance Readiness and Evidence Preparation

**Audit date:** 2026-11-30
**Scope:** MPDD, future academic/non-commercial training only
**Final status:** `GOVERNANCE_PACKAGE_READY_FOR_OWNER_REVIEW`

> This status means the review package and owner checklist are prepared. It does **not** approve MPDD, activate the Trust Root, create an `ExecutionAuthorization`, or authorize training. The current runtime decision remains `NO_GO`.

## 1. Executive summary

The Phase 11.3 sample-scoped enforcement architecture is present and should remain unchanged for this phase. It separates `training` (`TRAIN`) from `validation`, `calibration`, `benchmark`, and `final_evaluation`, requires explicit sample IDs, and leaves quarantined records inventory-only. A read-only call to the existing pure readiness function for the proposed `bracket_black` training sample scope returned `NO_GO`; no capability-issuing function was called.

The public MPDD repository contains a `LICENSE` file with CC BY-NC-SA 4.0 terms, its README identifies MPDD and links to a dataset download, and it requests citation of the 2021 paper. This provides a reasonable public-license basis for owner review. The repository materials do not conclusively establish that every item in the separately downloaded archive is covered by that license or that the publisher had authority over every component. CC's own license text limits the grant to rights the licensor has authority to grant. External author/legal confirmation is therefore **conditional**, not automatically required for a private, non-commercial training use: seek it if the archive source cannot be tied to the official download, third-party material is identified, institutional policy requires it, or the project plans to redistribute raw data or potentially adapted material.

The public Trust Root candidate is structurally valid, but inactive and explicitly unapproved. Its public-key fingerprint and canonical registry fingerprint match the review sidecar. There is no production trust registry or authenticated out-of-band pin in the checked-in configuration. `trust_root_status.json` and `trust_root_owner_workflow.md` still contain older statements saying no owner key/candidate exists; later public artifacts and the Phase 11.3 report supersede those statements. The private key and its custody were not inspected; the owner's stated creation/custody is not independently verified here.

The MPDD manifest is a valid **draft inventory**, not evidence of approval. It contains 1,346 records: 800 `TRAIN`, 88 `VALIDATION`, and 458 `QUARANTINED`. For `bracket_black`, the proposed exact membership is 260 normal TRAIN IDs and 29 normal VALIDATION IDs. The sorted TRAIN-ID digest is `f338f4cbcc62fbdbce6a981c1d0bc57685b5f7aa529c8c368525c9651669e875`; the VALIDATION-ID digest is `3f631523eeb365a73b5d727f20b5d7ce1633850596fe3d1f4e4442b187d79cf3`. There are no `CALIBRATION` records. All 79 `bracket_black` official-test rows (32 normal, 47 anomalous) remain quarantined.

The exact outstanding runtime blockers are: the MPDD registry remains `AUDIT_PENDING`, license status `UNVERIFIED`, research status `AUDIT_PENDING`, `authorized_usages` empty, protocol `BLOCKED`; there are no registered or signed evidence records; every manifest row still has an unresolved provenance reference; the Trust Root is not approved/pinned; and the manifest is not locked to a train-only protocol. No source/config/security architecture changes were made.

## 2. Scope, method, and current governance state

This review used repository metadata, source code, schemas, and reports only. It did not open, decode, extract, hash, or cache MPDD images or masks, and did not access the archive itself. The archive and inventory facts below are carried forward from the existing Phase 11 audit artifacts and are not a fresh archive verification.

| Item | Current recorded state | Interpretation |
|---|---|---|
| MPDD registry | `AUDIT_PENDING`; `license_status=UNVERIFIED`; `research_status=AUDIT_PENDING`; `authorized_usages=[]`; `evidence_signature_policy=required` | No dataset use is currently approved. |
| Protocol | Manifest protocol `BLOCKED`; registry protocol `BLOCKED` | No executable protocol is locked. |
| Manifest | 1,346 rows; fingerprint `198cfaae1e3cce7990e7aaeb1c7773427cee57b558a34e26b05a4a31aaa80852`; structurally valid with no recorded errors/warnings | Valid structure does not mean approved evidence or permission. |
| Split | Split fingerprint `caf932b6287d3f59a3ccef17977416d93d27fe6cb4755a97eaa4d071bcdffcb3` | Exact role assignment as recorded; not proof of historical non-use. |
| Archive identity in prior report | SHA-256 `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`; 1,628 members; previous ZIP integrity result reported clean | Historical report only; not rechecked during Phase 11.4. |
| Evidence | `evidence_records=[]`, `signed_evidence=[]`; refs are report paths, not registered evidence IDs | Current enforcement cannot accept these historical refs as signed evidence. |
| Owner purpose statement | `UNSIGNED_OWNER_DECLARATION`; identity unverified; dataset-owner permission false | Records the user's stated intent, not a grant, legal opinion, or approval. |
| Readiness | Pure `evaluate_readiness(... usage="training", category="bracket_black", sample_ids=<260 TRAIN IDs>)` returned `NO_GO` | No `authorize_execution` call and no capability was issued. |

The existing governance policy has one role-to-usage map: `training → TRAIN`, `validation → VALIDATION`, `calibration → CALIBRATION`, `benchmark → DEVELOPMENT_TEST`, and `final_evaluation → SEALED_HOLDOUT` (`src/industrialguard/data/governance.py`). Phase 11.3 documents that the training CLI gets separate TRAIN and VALIDATION capabilities. The current `scripts/train_model.py` path always requests both scopes, even though PaDiM's lower-level `fit` accepts an optional validation loader. Therefore, for the current CLI, the normal `bracket_black` VALIDATION scope must be separately reviewed and authorized if the CLI is used. It may be used only for the explicitly described normal-only fit/validation role; this does not authorize threshold calibration or evaluation.

### Quarantine behavior

`IndustrialDataModule.prepare_splits()` retains `QUARANTINED` rows in `inventory_only_records` and does not place them into loaders (`src/industrialguard/data/data_module.py`, around lines 341–370). `setup()` materializes only selected train/validation/calibration rows (around lines 479–526); official test rows are materialized only by `_cache_test_split()` after explicit evaluation authorization (around lines 528–590). The training CLI does not request a test loader and records zero test samples materialized during fit (`scripts/train_model.py`, around lines 330–345). This is implementation behavior, not dataset approval. Keep all 458 quarantined samples excluded; do not use any test sample for the proposed training or normal-only validation.

## 3. MPDD license and academic-use review

### Verified public-source facts

- The [official MPDD repository](https://github.com/stepanje/MPDD) describes the Metal Parts Defect Detection Dataset, links to a download, and requests citation of the associated 2021 paper.
- The repository's [LICENSE file](https://github.com/stepanje/MPDD/blob/main/LICENSE) contains the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International public license.
- The official [CC BY-NC-SA 4.0 legal code](https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en) defines NonCommercial as use not primarily intended for or directed toward commercial advantage or monetary compensation. Its grant covers only rights the licensor has authority to license and warns that other rights may restrict use. When sharing licensed material, attribution, license/disclaimer notices, a practicable source link, and modification notices apply; sharing adapted material invokes ShareAlike conditions.
- The MPDD README requests the paper citation: Jezek et al. (2021), “Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions,” DOI `10.1109/ICUMT54235.2021.9631567`.

### Assessment and limits

The official repository's license notice is strong evidence of the terms intended for material licensed in that repository. The README's download link makes a connection to the dataset plausible. However, the README does not explicitly describe the license scope for every file in the externally hosted archive, and the local metadata reviewed records the repository URL but not a separate acquisition receipt tying the exact local archive to that download. The prior archive SHA-256 establishes identity of bytes in the earlier audit; it does not establish copyright ownership or license scope.

The user's stated PFE/academic, non-commercial purpose appears consistent with the license's NonCommercial definition **if** the work is not primarily directed toward commercial advantage or compensation. “Academic” is not a blanket exception: a commercial sponsor, paid commercial deliverable, product-development purpose, or planned commercial exploitation could change the assessment. The owner must confirm the actual project context and record that decision. This report is not legal advice.

No separate university/supervisor approval is stated as a condition in the CC BY-NC-SA 4.0 text reviewed. It may still be required by institutional policy or by the project's academic arrangements. External confirmation from the dataset authors is not automatically necessary solely because the intended work is academic; it is a prudent conditional action if the owner cannot substantiate that the archive came from the official link, discovers third-party content, or needs certainty about scope/redistribution. Do not redistribute the original archive or raw images as part of this training authorization. Review publication of model weights, sample images, masks, and derived visualizations separately; this report makes no legal conclusion about whether trained weights are adapted material.

The existing `mpdd_license_review.json` correctly records `legal_review=false`, `project_use_approval=false`, and `SOURCE_LICENSE_DOCUMENTED; PROJECT_USE_REVIEW_PENDING`. The registry's `UNVERIFIED` state must not be changed merely because this public-source review was performed.

## 4. Trust Root review

### Public candidate facts checked

The candidate validator was run read-only. It returned `schema_valid=true`, `candidate_status=UNAPPROVED_CANDIDATE`, and `trusted=false`.

| Field | Checked value |
|---|---|
| Key ID / version | `industrialguard-owner-169dfe10cd0ff615` / `1` |
| Algorithm | Ed25519 |
| Public-key fingerprint | SHA-256 of decoded raw 32-byte public key: `c638ac8cc9099cfafb702b4a47d3f6131c7f6a0c4b4f43b2656c094d37b33819`; matches public export and review sidecar |
| Canonical candidate-registry SHA-256 | `ca6b15ce8939e9a74896984a05b1edc23f685a414652357ba76ed9721c2667b9`; recomputation and CLI fingerprint match the sidecar |
| Issuer | `industrialguard-project-owner` |
| Validity | `2026-11-30T00:00:00Z` through `2027-11-30T23:59:59Z` |
| Allowed purpose | `dataset_evidence` only |
| Lifecycle | Root state `inactive`; sidecar `UNAPPROVED_CANDIDATE`; `trusted=false` |
| Production trust configuration | No approved production trust-root registry or external pin was found in the checked-in governance configuration. The candidate digest in a repository file is not an independent trust pin. |

The user's statement says the encrypted private key is held outside the repository. Public metadata supports the existence of a corresponding exported public key and candidate registry. This audit did not inspect the private-key file, passphrase, filesystem ACL, backup, or custody; those claims remain owner-attested, not independently verified.

### Stale status documents to reconcile

- `reports/experiments/phase11/governance/trust_root_status.json` says no key was generated and no candidate exists. That is stale relative to the current public export, candidate registry, and review sidecar.
- `reports/experiments/phase11/governance/trust_root_owner_workflow.md` still says onboarding was not executed and no key exists. Its initial Phase 11.1 section is historical; the document was not updated after the candidate was created.
- `trust_root_implementation_audit.md` contains both the original Phase 11.2A inspection and a later Phase 11.2B implementation update. The later section records the provisioning tools; read the report chronologically.
- `phase11_final_report.md` is explicitly a Phase 11.1 snapshot. Its earlier “no key” statement is historical rather than a current status source.
- The Phase 11.3 implementation report and the current candidate artifacts consistently say inactive/unapproved/no authorization.

Do not infer trust from a matching digest. The candidate's canonical SHA is useful for review, but the owner still needs to approve the registry and arrange an out-of-band authenticated pin. The candidate permits only signatures for dataset evidence; it does not sign or authorize a training operation.

### Owner review checklist

1. Confirm issuer identity, key ID/version, algorithm, public-key fingerprint, candidate registry digest, allowed purpose, and validity window against the owner's own records.
2. Verify private-key presence, encrypted-key readability, ACL, backup/recovery, and custody using the existing owner-managed workflow; keep the key and passphrase out of the repository and reports.
3. Decide explicitly whether this candidate is approved for signing dataset evidence. Do not activate it or publish a production pin until that review is complete.
4. If approved, independently transmit/compare the exact registry digest over a trusted channel before supplying it to the runtime. A digest calculated from the same unreviewed file is not an independent pin.
5. Update or supersede the two stale status documents with dated, public status only. Do not place private-key data or secrets in either document.

## 5. Evidence matrix — proposed records, not created

The following IDs are **draft labels only**. No evidence record or signature was created. Under `configs/governance/dataset_governance.json`, `evidence_signature_policy` is `required`; runtime requires each registered evidence record to have exactly one matching signed envelope with purpose `dataset_evidence`. `verify_evidence_record()` checks local file bytes against SHA-256; it does not authenticate an external URL or prove the truth/legal sufficiency of a claim. A remote reference remains unverified. Local evidence sources must be placed under the runtime evidence root (`configs/governance/evidence/` by the current CLI) and use safe relative `source_ref` paths.

| Draft evidence ID / type | Source and claim to support | Verification and scope | Responsible reviewer / signature | Remaining uncertainty |
|---|---|---|---|---|
| `draft:mpdd-license-use` / `license` | A local, dated license/use review that snapshots/references the official MPDD README and LICENSE, records the intended PFE purpose, non-commercial conditions, attribution/citation plan, and redistribution exclusion. It must state that the user's purpose declaration is not dataset-owner permission. | Owner reviews source links and the exact archive acquisition trail; save the reviewed document under the evidence root and record its local SHA-256. The evidence signature binds the exact record and its source hash. | Project owner/research lead; signature required by current registry policy. University/legal reviewer only if institutional policy or a concrete rights question requires it. | Scope of the public license over all contents of the external archive; actual sponsor/context; no legal opinion. External author clarification is conditional as described above. |
| `draft:mpdd-archive-origin-integrity` / `dataset_origin` | A compact source receipt and prior audit record bind the archive source, archive SHA-256 `6aaf…b36e7`, size/member count, and prior ZIP integrity result. | Owner reviews the historical Phase 11 archive audit and source/download provenance. A local evidence file hash proves the receipt has not changed; it does not reverify the archive. Before execution, the configured archive must match the recorded identity and the data loader must verify exact member hashes. | Owner/research lead; signature required. | This phase did not read the archive; prior verification is historical. The precise acquisition URL/chain is not captured in the summary JSON inspected. |
| `draft:mpdd-inventory-manifest` / `manifest_integrity` | A local evidence note binds inventory fingerprint `fdbe364f…eedd0b`, split fingerprint `caf932b6…ffcb3`, manifest fingerprint `198cfaae…80852`, dataset version, category, and counts. It identifies the exact manifest revision reviewed. | Validate the manifest structure/fingerprint; hash the exact local evidence source; owner/reviewer compares the note with the manifest and archive-audit summary. Evidence source is copied/snapshotted under the configured evidence root; do not use an out-of-root path. | Owner plus a second human reviewer if available; current code requires a valid owner evidence signature, not a second-person signature. | The runtime verifies bytes, signature, and manifest rules but does not decide whether a human's source claim is substantively true. Keep review notes and exact file hashes. |
| `draft:mpdd-bracket-black-train-scope` / `split_membership` | A scope document enumerates exactly the 260 `bracket_black` TRAIN sample IDs and image hashes from the reviewed manifest, all normal, and binds the manifest/split fingerprints. Sorted sample-ID digest: `f338f4cb…1669e875`. | Generate the list from the exact manifest by `category=bracket_black AND role=TRAIN`; have the reviewer compare count, IDs, image hashes, split, labels, and quarantine fields. Hash the scope file and sign its evidence record. | Project owner/research lead; signature required. | Existing draft rows use unresolved provenance references. The manifest must be revised in a separately reviewed version so row references resolve to evidence records. Do not silently mutate it during approval. |
| `draft:mpdd-bracket-black-validation-scope` / `split_membership` (if using current CLI) | A separate document enumerates exactly the 29 normal `bracket_black` VALIDATION IDs/hashes; sorted ID digest `3f631523…87d79cf3`. | Validate role/label separation from TRAIN and test. Scope is separate from training authorization. Current `train_model.py` requests a validation authorization and passes a validation loader. | Owner/research lead; signature required if registered and used. | The lower-level PaDiM API can omit validation, but the current training CLI requests it. It is not threshold calibration and must not include test samples. |
| Future CALIBRATION scope (not available in current manifest) | No current `bracket_black` rows have role `CALIBRATION`; count is zero. Do not relabel VALIDATION rows implicitly. | If later needed, create a new non-overlapping manifest revision with explicitly assigned normal-only CALIBRATION sample IDs and separate authorization/evidence. | Owner/research lead; signature required for each registered record. | Calibration is out of the train-only protocol and not authorized here. |

The evidence schema (`schemas/governance_evidence.schema.json`) has types including `license`, `dataset_origin`, `manifest_integrity`, and `split_membership`, but no dedicated `project_owner_purpose` type. The minimal compatible approach is a transparent, owner-authored license/use-review source document represented by the existing `license` type; do not mislabel it `ownership` or dataset-owner permission. The current user attestation can be referenced as declared intent, with its limitations preserved.

### Sample-reference binding requirement

`authorize_execution()` requires nonempty registered evidence records, matching signatures for **all** records, and a verified evidence ID for every manifest row's `provenance_ref` (`src/industrialguard/data/governance_enforcement.py`, around lines 724–856). Current rows contain `unresolved:mpdd-official-archive-and-owner-evidence`. Therefore, it is not enough to add one signed TRAIN scope record. The next reviewed manifest version must bind every row to a valid evidence ID, including quarantined rows; quarantined rows remain excluded from authorization. Evidence source files must be available under the configured evidence root. No change to this enforcement was made.

The signing primitive exists: `build_signed_envelope()` in `src/industrialguard/data/governance_signatures.py` signs strict canonical JSON using a caller-held Ed25519 private-key object. The owner tooling (`scripts/manage_trust_root.py`, `src/industrialguard/data/trust_root_tools.py`) supports key generation/inspection/export/candidate validation, but has no command that safely loads the encrypted owner key and signs an evidence envelope. There is no need for a new cryptographic system. If an owner cannot use a separately reviewed offline in-memory workflow, the smallest justified engineering addition is a narrowly scoped signer that prompts for a masked passphrase, loads only the managed encrypted key, previews the exact non-secret evidence payload, calls the existing builder, writes only the public signed envelope, and never logs or exports the private key. This is a future reviewed task, not implemented here.

The runtime does not need a signed operation-authorization payload: it creates an in-process `ExecutionAuthorization` only after the evidence, trust pin, readiness, and explicit sample scope checks pass. Do not add or sign a purported “training authorization” outside that established path.

## 6. Draft train-only protocol (pending owner review)

**Protocol status:** `DRAFT — NOT LOCKED — NOT EXECUTABLE`
**No authorization:** This draft authorizes no run and must not be used to launch training.

| Protocol field | Draft value |
|---|---|
| Dataset/category | MPDD `bracket_black` only; source version `archive-sha256:6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7` |
| Manifest/split | Draft manifest SHA fingerprint `198cfaae1e3cce7990e7aaeb1c7773427cee57b558a34e26b05a4a31aaa80852`; split fingerprint `caf932b6287d3f59a3ccef17977416d93d27fe6cb4755a97eaa4d071bcdffcb3`; owner must review and lock a version with resolved evidence references before any use |
| TRAIN scope | Exactly all 260 rows where `category=bracket_black` and `role=TRAIN`; label 0; sorted sample-ID digest `f338f4cbcc62fbdbce6a981c1d0bc57685b5f7aa529c8c368525c9651669e875`. The reviewed manifest, not this digest alone, remains the sample-ID source of truth. |
| VALIDATION scope | If using the current CLI, exactly the 29 normal `bracket_black` rows where `role=VALIDATION`, separately authorized; digest `3f631523eeb365a73b5d727f20b5d7ce1633850596fe3d1f4e4442b187d79cf3`. It may support fit-time validation only, not supervised selection or threshold tuning. |
| Model/config candidate | Existing `configs/models/padim.yaml`: PaDiM, ResNet18 pretrained, 256×256 input, batch size 16, seed 42, feature dimension 50, covariance epsilon `0.0001`, patch batch size 256, smoothing sigma 2.0. This is a draft recipe, not a model approval. Pretrained weights must be locally available; do not download them as part of this governance phase. |
| Device | Must be explicitly selected and recorded by the owner before protocol lock. The existing config says `auto`; that is not a sufficiently fixed device choice for a locked reproducibility record. No fallback may silently change the approved effective config. |
| Randomness/split | Seed 42; preserve existing 10% normal validation assignment in the current split fingerprint. Do not reshuffle roles without a new manifest and fingerprint. |
| Threshold/calibration | No threshold selection or calibration in this protocol. Threshold fields remain unknown. Do not use historical thresholds as training outputs or optimize any threshold. Any later normal-only calibration requires a new scope/authorization. |
| Test boundary | No access, decode, cache, loader construction, prediction, or metric calculation on any TEST record. Keep all 458 official test rows quarantined, including all 79 `bracket_black` test rows. No benchmark or final-evaluation authorization. |
| Outputs | A new, immutable, attempt-specific output directory only; checkpoint and checkpoint metadata; effective config and its fingerprint; manifest/split and signed decision-trace references; source revision/dirty state; environment and device metadata; train/optional validation logs. No overwrite of historical checkpoints/exports; no test predictions, test metrics, or raw-image artifacts. |
| Stop condition | Stop before model/data materialization if either exact-scope readiness decision is not `GO`, evidence/pin verification fails, a sample/hash/role differs, or the configured archive/inventory is inconsistent. A successful training run would not authorize calibration, benchmark, or evaluation. |

The current `configs/models/padim.yaml` contains `threshold_quantile=0.995`; that field is not part of this train-only protocol and must not be interpreted as a request to calibrate. Before a future run, the effective config must explicitly document threshold calibration as disabled and be fingerprinted. Do not modify the existing config in this phase.

### Normal-only validation versus calibration

The current manifest has 29 normal VALIDATION records for `bracket_black`, but zero CALIBRATION records. TRAIN and VALIDATION are distinct authorization scopes. Normal-only threshold calibration is a third scope and must use records explicitly assigned `CALIBRATION`, not the validation or test split by implication. This train-only draft performs neither calibration nor evaluation.

## 7. Owner actions required

1. Review the license/use analysis, confirm the project's real sponsor and compensation context, document attribution/citation and no-redistribution limits, and decide whether the official repository notice is sufficient for the exact archive source. Seek external clarification only if the source/scope/third-party-rights uncertainty cannot be resolved internally or institutional rules require it.
2. Reconcile the stale `trust_root_status.json` and `trust_root_owner_workflow.md` with dated public status; preserve historical snapshots as historical rather than silently rewriting them.
3. Review and, only by explicit decision, approve or reject the public Trust Root candidate; verify key custody and establish the canonical registry digest through an independent trusted channel. Do not use a same-file digest as the trust pin.
4. Review the archive audit receipt and dataset inventory metadata. Do not treat the old archive digest as a fresh verification; future runtime must confirm the configured archive and consumed sample bytes match the approved evidence and manifest.
5. Approve the exact normal sample roles. For the current CLI, this includes the separate TRAIN 260 and VALIDATION 29 scopes. Confirm that no historical train/validation use makes the proposed training inadmissible; the current report does not establish full historical sample-level usage beyond known quarantines.
6. Create only truthful evidence source documents in the expected evidence root, compute local SHA-256 values, review source semantics, then sign each record with the approved owner key after a safe signing workflow exists. Update manifest `provenance_ref` values only in a separately reviewed version; preserve the current draft.
7. Decide whether the train-only PaDiM configuration is the intended recipe, choose/fix the execution device, remove or explicitly disable threshold-calibration semantics in the effective run config, and lock a new protocol/config fingerprint.
8. Update the MPDD governance registry only after the above reviews, with narrowly scoped usage approvals (`training`, plus `validation` only if needed by the current CLI). Keep `calibration`, `benchmark`, `final_evaluation`, and `commercial` unauthorized.
9. Run the non-capability readiness review for the exact sample IDs first. Only a later explicit authorization step may call the runtime capability issuer; a successful pure readiness result alone is not permission.

## 8. Blocker matrix and ownership

| Priority | Blocker | Category | Responsible | Action / release condition | External confirmation? |
|---|---|---|---|---|---|
| P0 | Registry remains pending; no authorized usage; protocol blocked | Governance | Project owner/research lead | Approve a reviewed, locked train-only protocol and narrowly set `training` (and `validation` only if using current CLI) after evidence passes. | No, owner decision. |
| P0 | No `evidence_records` or `signed_evidence`; manifest refs unresolved | Provenance/runtime | Owner/evidence reviewer | Prepare source-backed local evidence records, sign under approved root, and issue a reviewed manifest revision whose every row resolves to verified evidence. | No, except where archive provenance cannot be established internally. |
| P0 | Candidate root is inactive/unapproved; no production registry or independent pin | Cryptographic trust | Owner/key custodian | Review candidate, verify custody, explicitly approve lifecycle, and distribute/pin canonical registry digest through an independent trusted channel. | Independent channel required; not necessarily external legal authority. |
| P0 | License status is `UNVERIFIED`; project-use review is pending | Legal/use | Owner/research lead | Record a reasoned non-commercial license/use assessment and confirm actual project context; update status only after the decision. | Conditional: authors/rights office only if origin/scope/third-party/institution issue remains unresolved. |
| P0 | Archive acquisition trail not captured in current summary; archive not reverified in this phase | Provenance | Owner/data custodian | Add a truthful acquisition receipt and before-run identity check; do not rely solely on historical report. | Possibly, if owner cannot trace to the official download. |
| P0 | Current train CLI requests distinct VALIDATION authorization as well as TRAIN | Technical/protocol | Owner/research lead | Include the 29 normal validation IDs in a separately reviewed scope, or use a reviewed supported invocation that omits validation; do not silently pass TRAIN capability for both. | No. |
| P1 | Only candidate evidence type for purpose is generic `license`; no typed owner-purpose record | Schema fit | Project owner | Use an accurately labeled local license/use assessment under existing `license` evidence type; preserve the attestation as owner-declared context, not ownership proof. | No; no schema change needed for this scoped review. |
| P1 | No reviewed evidence-signing command exists | Tooling/security | Owner/tool maintainer | Use a separately reviewed masked-prompt offline workflow around existing `build_signed_envelope`, or authorize a small signer addition for a future task. | No; not a new cryptographic system. |
| P1 | `trust_root_status.json` and owner workflow are stale | Documentation | Project owner | Publish dated corrected status while preserving historical snapshots. | No. |
| P1 | Historical sample-level use/exposure for all proposed normal IDs is not fully established | Provenance/history | Project owner/research lead | Review local and available experiment records, record known use, and quarantine any uncertain samples rather than infer identities. | External history only if relevant records are controlled elsewhere. |
| P2 | Device in candidate config is `auto`; effective device not frozen | Reproducibility | Experiment owner | Select and lock explicit device, log actual device and weights identity. | No. |

## 9. Exact current NO-GO conditions

The pure readiness result for the 260 proposed TRAIN sample IDs returned these blocking codes: `governance_not_approved`, `license_usage_not_authorized`, `protocol_blocked`, `protocol_not_locked`, `protocol_registry_blocked`, `protocol_registry_invalid`, and `record_not_approved`. No `ExecutionAuthorization` was issued.

In addition, runtime authorization cannot succeed with current artifacts because:

1. MPDD has no registered `evidence_records`; its `signed_evidence` list is absent/empty under a required signature policy.
2. The public candidate is not an approved, trusted root and the external trust pin is not configured.
3. Manifest rows still use the unresolved provenance reference, which does not resolve to verified evidence.
4. Dataset, record, and protocol statuses are pending/blocked; `authorized_usages` is empty.
5. The exact evidence/package binding and sample-scope decisions have not been approved by the owner.
6. The historical `bracket_black` official test identities remain unresolved and quarantined. This does not block a strictly normal TRAIN-only scope if all other checks pass, but it continues to block any use of the test split.

These are governance/provenance gates, not a request to weaken them. Passing synthetic software tests or structural manifest validation cannot release them.

## 10. Minimal ordered roadmap

1. Owner reconciles current public Trust Root status documents and confirms key custody privately.
2. Owner reviews the official license notice, actual archive source, PFE context, attribution plan, and redistribution boundary; obtain external clarification only if a specific unresolved rights/source issue requires it.
3. Owner reviews prior archive/inventory audit records and prepares a compact, truthful evidence packet under `configs/governance/evidence/`; no raw images/masks need to be included in that packet.
4. Review and approve the inactive candidate; establish its canonical digest out of band. Do not activate or pin before explicit owner approval.
5. Implement/review the narrow signing workflow if the existing caller-held-key API cannot be used safely by the owner. Sign each reviewed evidence record; never put private keys in project files.
6. Create a separately reviewed manifest revision with resolved evidence references for every row and exact `bracket_black` TRAIN/VALIDATION membership. Keep all TEST records quarantined.
7. Lock a train-only protocol with explicit device/config fingerprints, no threshold calibration, no benchmark, and no final evaluation. Update governance statuses and allow only the necessary operation scopes.
8. Run pure readiness checks and confirm exact TRAIN plus separate VALIDATION scope decisions. Stop on any non-GO result. Training still requires a later explicit user authorization after this report.

## 11. Commands and checks performed

Read-only/local commands and checks:

```powershell
git status --short
git diff --cached --stat
.\.venv\Scripts\python.exe scripts\manage_trust_root.py validate-registry-candidate reports\experiments\phase11\governance\owner_trust_root_registry_candidate.json
.\.venv\Scripts\python.exe scripts\manage_trust_root.py fingerprint-registry reports\experiments\phase11\governance\owner_trust_root_registry_candidate.json
.\.venv\Scripts\python.exe scripts\validate_dataset_governance.py validate --manifest reports\experiments\phase11\manifests\mpdd_governance_manifest_draft.json
```

An in-memory Python call to `evaluate_readiness()` used only the draft manifest, governance registry, quarantine registry, and explicit TRAIN IDs. It returned `NO_GO` with the codes listed above. It did not call `authorize_execution()` or create an authorization capability. Hashing was limited to public Trust Root/manifest metadata and sorted sample-ID strings; no dataset archive members were accessed.

No pytest, training, calibration, inference, benchmark, evaluation, DVC, Drive, DagsHub, remote MLflow, or external private storage was accessed. No source code, schema, governance registry, manifest, key, signature, or trust pin was changed. The only intended new file is this report.

## 12. Final status

`GOVERNANCE_PACKAGE_READY_FOR_OWNER_REVIEW`

The review package is ready for owner decisions and evidence preparation. MPDD remains `AUDIT_PENDING`, license status remains `UNVERIFIED`, no authorization exists, and **real-data training remains NO-GO**. The owner must complete the P0 items, then separately authorize any future run. This report itself is not evidence, approval, signature, trust pin, or execution authorization.
