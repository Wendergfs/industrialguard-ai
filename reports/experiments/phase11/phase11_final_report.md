# Phase 11.1 — MPDD Academic Authorization and Real-Data Gate Report

**Decision: NO-GO for real-data training, calibration, benchmarking, or evaluation.** The local archive and a sample-bound draft manifest were inspected, but the existing signed governance gate has no trusted owner key, pinned trust-root registry, signed MPDD evidence, or approved usage. No experiment was launched.

## 1. License verification

The official [MPDD repository](https://github.com/stepanje/MPDD) identifies the Metal Parts Defect Detection Dataset and requests citation of the associated paper. Its [LICENSE](https://github.com/stepanje/MPDD/blob/main/LICENSE) is Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).

The license requires appropriate attribution when sharing licensed material, including creator identification where supplied, copyright/license/disclaimer notices, a practicable URI, and an indication of modifications. Shared adaptations are subject to the ShareAlike terms. NonCommercial is defined by the license; this report records the project's declared academic/non-commercial purpose but is not a legal opinion. The repository notice alone does not establish chain of title for every included item or automatically authorize redistribution of the original archive/raw images. Project-use review and redistribution decisions remain pending.

Citation recorded:

> Jezek, S., Jonak, M., Burget, R., Dvorak, P., & Skotak, M. (2021). “Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions.” 2021 13th International Congress on Ultra Modern Telecommunications and Control Systems and Workshops (ICUMT), 66–71. DOI: 10.1109/ICUMT54235.2021.9631567.

## 2. Project-owner purpose attestation

`governance/project_owner_usage_attestation.json` records the user's declared purpose, project and dataset, license reference, creation time, and archive SHA-256. Its status is `UNSIGNED_OWNER_DECLARATION`; identity is unverified. It explicitly does not represent dataset-owner permission, university/supervisor approval, legal review, or redistribution rights. It does not alter the Phase 9 registry or authorize any operation.

## 3. Trust-root status and required owner action

Phase 9.8 uses Ed25519-signed governance payloads and requires the canonical trust-root-registry SHA-256 to match a separately supplied out-of-band pin. The source code documents that the verifier does not establish organizational trust by itself.

Current state is `BLOCKED_PENDING_TRUST_APPROVAL`: no existing owner-controlled key, trust registry, public-key fingerprint, or out-of-band registry pin was found. No key was generated, no public key was trusted, and no fingerprint is claimed. The concrete owner-controlled setup and approval sequence is in [trust_root_owner_workflow.md](governance/trust_root_owner_workflow.md). The owner must provision and protect the key, independently review and distribute the public registry and its digest, set the trusted pin through an authenticated channel, and sign reviewed evidence. A locally generated key must not be treated as trusted merely because it exists.

## 4. Archive verification

Archive inspected read-only: `D:\downloads\MPDD (1).zip`.

- SHA-256: `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`
- Size: 1,825,041,283 bytes
- ZIP entries: 1,628
- Images: 1,346; masks: 282; other payload files: 0
- `ZipFile.testzip()`: `None` (no corrupt member reported)
- Expected anomalous image-to-mask path associations: 282/282 found
- Streamed SHA-256 identities were recorded for each manifest image and mask; exact duplicate image hash groups: 0; exact duplicate mask hash groups: 0
- Discovery warnings: 0

No archive extraction or modification occurred. Archive structure and byte identities were inspected; images/masks were not decoded or visually inspected during this phase. No claim is made about perceptual near-duplicates beyond the project inventory's exact-hash check.

## 5. Manifest and split inventory

Created `manifests/mpdd_governance_manifest_draft.json`. It binds each of the 1,346 exact archive image members to its SHA-256, category, label, split/role, exposure/quarantine state, and expected mask path/hash when applicable. It also records the archive and inventory fingerprints. Structural and fingerprint validation passed with zero errors and zero warnings. `provenance_ref` remains explicitly unresolved; top-level governance is `AUDIT_PENDING`, protocol status is `BLOCKED`, and no operation is authorized. This is a draft inventory, not approval evidence.

The existing deterministic split implementation was used with seed 42 and 10% normal validation allocation. Only official normal training members were split. Official test members remain quarantined and were not assigned to training, validation, calibration, or evaluation.

| Category | Source train normals | TRAIN normals | VALIDATION normals | Quarantined test normals | Quarantined test anomalies |
|---|---:|---:|---:|---:|---:|
| bracket_black | 289 | 260 | 29 | 32 | 47 |
| bracket_brown | 185 | 167 | 18 | 26 | 51 |
| bracket_white | 110 | 99 | 11 | 30 | 30 |
| connector | 128 | 115 | 13 | 30 | 14 |
| metal_plate | 54 | 49 | 5 | 26 | 71 |
| tubes | 122 | 110 | 12 | 32 | 69 |
| **Total** | **888** | **800** | **88** | **176** | **282** |

Fingerprint values:

- Dataset inventory: `fdbe364fb571035a58c66c2e4730a85e6b3e872ffc62ca0163af0a0190eedd0b`
- Split: `caf932b6287d3f59a3ccef17977416d93d27fe6cb4755a97eaa4d071bcdffcb3`
- Manifest: `198cfaae1e3cce7990e7aaeb1c7773427cee57b558a34e26b05a4a31aaa80852`

The `TRAIN` and `VALIDATION` labels describe roles derived from the official train pool; they are not evidence that a sample was never used in any previous local or remote experiment. Historical sample-level use must still be resolved. All official test members remain quarantined: `bracket_black/test` is explicitly quarantined due to the prior benchmark with unresolved identities, and other test records remain `EXPOSURE_UNKNOWN`/quarantined until sample-level exposure is established.

## 6. Governance decisions by operation

Readiness was checked against the existing local Phase 9 registry and the draft manifest. No `ExecutionAuthorization` capability was issued. All six categories returned `NO_GO` for every checked usage:

| Operation | Result | Main blocking checks |
|---|---|---|
| Training | NO_GO | governance/record not approved; license usage not authorized; protocol blocked/not locked; trust/protocol registry invalid |
| Validation | NO_GO | governance/record not approved; license usage not authorized; protocol blocked/not locked; trust/protocol registry invalid |
| Calibration | NO_GO | same approval, license, protocol, and trust blockers |
| Benchmark | NO_GO | same approval, license, protocol, and trust blockers |
| Final evaluation | NO_GO | same approval, license, protocol, and trust blockers |

The current registry remains `AUDIT_PENDING`, MPDD license status remains `UNVERIFIED`, authorized usages remain empty, and the configured protocol remains `BLOCKED`. The owner declaration and public license review do not change these statuses.

## 7. Experiments and model results

No real-data training, calibration, inference, evaluation, or benchmark was executed. No experiment runs, checkpoints, predictions, metrics, visualizations, or performance measurements were created. There are no Phase 11 run IDs or real metrics to report.

| Model | Real training | Real calibration | Authorized real evaluation | Status |
|---|---|---|---|---|
| PaDiM | No | No | No | BLOCKED_PENDING_EVIDENCE / trust approval |
| PatchCore | No | No | No | BLOCKED_PENDING_EVIDENCE / trust approval |
| EfficientAD | No | No | No | BLOCKED_PENDING_EVIDENCE / trust approval |

EfficientAD's production-compatible Teacher checkpoint and provenance are not configured/verified. That is a model-specific blocker in addition to the common governance gate. It must not be fabricated or silently substituted.

## 8. Remaining technical and evidence blockers

1. Obtain and document an owner-controlled Ed25519 trust root and independent out-of-band pin approval. Signatures alone do not establish dataset-owner permission.
2. Complete project-use/license review and set permitted usages only through the reviewed governance process.
3. Populate and sign operation-scoped evidence; have the appropriate human reviewer approve it. Keep evaluation authorization separate from training/calibration authorization.
4. Resolve sample-level historical exposure where reliable records exist. Keep all `bracket_black/test` members quarantined unless exact prior exposure is resolved; do not promote other test members based on category totals or ordering.
5. Engineering integration issue found by source inspection: `IndustrialDataModule.prepare_splits` checks the complete archive inventory and its role mapping does not accept `QUARANTINED` records. Even an otherwise valid train-only manifest containing quarantined official test members would fail this preparation path. This should be fixed and regression-tested before a governed real-data run; do not work around it by removing records or weakening inventory equality.
6. The expected local audit inventory file `reports/dataset_audit/mpdd_inventory.csv` is absent; the DataModule's inventory loader expects it. Restore/regenerate it through an authorized local workflow before DataModule use. No DVC or external storage was accessed.
7. Confirm model-specific prerequisites (including EfficientAD Teacher provenance) only after governance permits that preparation.

No experiment command is currently safe to provide: the normal gate must first return GO for the exact operation, category, and sample scope. Do not use placeholder evidence or bypass runtime authorization.

## 9. Artifacts created for Phase 11.1

- `governance/project_owner_usage_attestation.json`
- `governance/mpdd_license_review.json`
- `governance/trust_root_status.json`
- `governance/archive_inventory_summary.json`
- `governance/governance_decisions.json`
- `governance/trust_root_owner_workflow.md`
- `manifests/mpdd_governance_manifest_draft.json`
- `phase11_final_report.md`

The manifest, audit summaries, and attestation contain provenance metadata and file hashes, not image contents or the dataset archive. Do not publish/redistribute the raw archive or images through this report.

## 10. Commands and validation record

Read-only validation used the project's manifest/governance validation code and archive inventory routines. The manifest result was `valid=true`, 1,346 records, zero errors/warnings. Archive CRC result was `None`. Governance readiness returned `NO_GO`; no runtime authorization was issued.

For future review of the draft's structure only (this is not an authorization command):

```powershell
.\.venv\Scripts\python.exe scripts\validate_dataset_governance.py validate --manifest reports\experiments\phase11\manifests\mpdd_governance_manifest_draft.json
```

The `gate` command must be run only after the trust registry, independent pin, evidence, and approved registry are legitimately provisioned. It must not be replaced with a synthetic authorization fixture.

## 11. Git and preservation

Branch: `master`. The worktree was already dirty with unrelated Phase 8–10 work before Phase 11.1. No source code, existing dataset, checkpoint, historical metric, threshold, or experiment artifact was changed by this gate review. Phase 11.1 outputs listed above are new audit artifacts; the earlier Phase 11 report was updated to correct it from the initial, now-stale summary. Nothing was staged, committed, or pushed. The staging index was empty at inspection. No reset, clean, stash, or destructive Git operation was used.

No DVC, Google Drive, DagsHub, remote MLflow, external private storage, training, inference, calibration, evaluation, or benchmark was accessed or run.

## Final decision

**NO-GO.** Archive integrity and draft sample binding are verified, but trust-root approval, signed/use-approved governance evidence, protocol approval, exposure review, and DataModule compatibility remain unresolved. Do not begin real-data experiments until the existing gate returns operation- and scope-specific `GO`.
