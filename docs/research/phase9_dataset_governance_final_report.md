# Phase 9 — Dataset Governance Final Report

## 1. Executive summary

Phase 9.1–9.6 is documented and a first synthetic-only governance implementation is in place. The overall Phase 9 software verdict is **CONDITIONAL PASS**: the metadata schema, deterministic fingerprints, quarantine registry, anti-leakage checks, readiness decision and early CLI gates pass synthetic regression tests, but this phase does not bind claimed manifest hashes to actual archive bytes/DataModule membership, authenticate evidence references, or gate direct Python library calls. Those items must be resolved before the software gate may authorize real data.

Dataset readiness is **not approved** for any real benchmark role. Current real-data benchmark readiness is **NO-GO**. No archive or raw image/mask was opened, no external service was contacted, and no training, inference, evaluation, calibration or benchmark was run.

## 2. Results by subsection

### 9.1 Dataset and license audit

Previously reported inventory values are MPDD 1,346 images (1,064 normal, 282 anomalous/masked, 6 categories) and MVTec AD 5,354 images (4,096 normal, 1,258 anomalous/masked, 15 categories). They are historical audit facts, not newly verified Phase 9 results. MPDD project-specific license evidence remains unresolved. Existing MVTec documentation reports CC BY-NC-SA 4.0 and a separate commercial permission requirement; intended research-use compatibility is still pending review. MVTec is commercial-restricted.

### 9.2 Historical test exposure

- MPDD `bracket_black`: historical benchmark used 79 test images (32 normal, 47 anomalous); exact test identities remain unresolved.
- MVTec `screw`: prior local PaDiM and PatchCore smoke evaluations each accessed four official test samples (one normal, three anomalous); IDs are absent, so the full category test split is quarantined.
- MVTec `metal_nut`: no local result was found in the scoped earlier audit, but remote history was not queried and remains unknown; its full test split stays quarantined.
- Other official test samples default to unknown exposure unless sample-level evidence is supplied.

The existing MVTec planning split reported 815 records, 1,027 image/mask file hashes and fingerprint `9783e4f5e1bf8a2431ee4e65558e71ba8b6c842dafdfdd1d1275f0e7981f2636`. It was not regenerated or treated as approval.

### 9.3 Independent holdout

Status: **`NO_HOLDOUT`**. No independently collected, labeled and verified holdout is established. A collection, group-split, annotation, sealing and controlled-release process is specified in the Phase 9.3 report. Quarantined official test samples are not repurposed.

### 9.4 Manifest and split governance

Added manifest schema `industrialguard.dataset_manifest` v1.0 and canonical deterministic content, split and manifest SHA-256 fingerprints. The schema requires opaque sample IDs, dataset/category, logical relative references, file hashes, split/role, label, acquisition group, provenance reference, exposure/quarantine/governance state, protocol identity and license reference. Training, validation and calibration records are normal-only. Exact duplicate hashes, duplicate IDs, role/split conflicts, group leakage, missing identity and unsafe references fail validation.

Phase 7 `validation_manifest.py` remains the physical image/mask, CSV, mask geometry/content and official archive-overlap validator; the new governance envelope does not replace it.

### 9.5 Anti-leakage validation

Added a deterministic `GO` / `CONDITIONAL_GO` / `NO_GO` gate with structured failures, warnings, evidence references, missing information, blocked datasets/sample counts and remediation codes. It rejects unknown exposure, active quarantine, unapproved license/use, invalid manifest/fingerprints, role misuse, group/hash overlap, non-normal calibration, unapproved records, and non-locked protocol. The authoritative evaluation protocol state and quarantine registry are required.

`run_benchmark.py`, `train_model.py` and `evaluate_model.py` require scoped Phase 9 manifest inputs and call the gate before benchmark data preflight/MLflow creation, training, model loading or evaluation. Conditional decisions are not accepted by these execution entry points. The standalone validator supports metadata validation and readiness inspection.

### 9.6 Evaluation protocol

Protocol `industrialguard-phase10-evaluation` v1.0 is **LOCKED as design, BLOCKED for execution**. It specifies role separation, normal-only calibration, separate image/pixel thresholds, metric semantics, model selection trade-offs, reproducibility metadata, reporting and state transitions. Numerical acceptance cutoffs were not invented. No historical test metric is eligible for model selection.

## 3. Dataset status matrix

Inventory and category lists below are previously reported. “Test exposure” is not a claim about train/calibration history. No category is currently benchmark-eligible.

| Dataset/category | Governance | License | Test exposure/quarantine | Benchmark eligibility | Commercial eligibility | Main evidence gap |
|---|---|---|---|---|---|---|
| MPDD / bracket_black | AUDIT_PENDING | Unverified | EXPOSURE_UNKNOWN; category test quarantined | No | Unresolved | Historical test identities; rights and independent holdout |
| MPDD / bracket_brown | AUDIT_PENDING | Unverified | EXPOSURE_UNKNOWN; test blocked by default | No | Unresolved | Sample-level history, rights, provenance |
| MPDD / bracket_white | AUDIT_PENDING | Unverified | EXPOSURE_UNKNOWN; test blocked by default | No | Unresolved | Sample-level history, rights, provenance |
| MPDD / connector | AUDIT_PENDING | Unverified | EXPOSURE_UNKNOWN; test blocked by default | No | Unresolved | Sample-level history, rights, provenance |
| MPDD / metal_plate | AUDIT_PENDING | Unverified | EXPOSURE_UNKNOWN; test blocked by default | No | Unresolved | Sample-level history, rights, provenance |
| MPDD / tubes | AUDIT_PENDING | Unverified | EXPOSURE_UNKNOWN; test blocked by default | No | Unresolved | Sample-level history, rights, provenance |
| MVTec / bottle | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / cable | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / capsule | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / carpet | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / grid | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / hazelnut | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / leather | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / metal_nut | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test split quarantined | No | Restricted | Remote history and intended-use review |
| MVTec / pill | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / screw | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSED_CONFIRMED; full test split quarantined | No | Restricted | Exact exposed IDs and intended-use review |
| MVTec / tile | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / toothbrush | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / transistor | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / wood | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |
| MVTec / zipper | AUDIT_PENDING | CC BY-NC-SA 4.0 reported | EXPOSURE_UNKNOWN; test blocked by default | No | Restricted | Intended-use review and sample history |

Official test records outside the three explicit quarantine entries still fail closed when their record exposure is unknown.

## 4. Holdout decision

No independent holdout is established or available for use. Readiness is `NO_HOLDOUT`; no external data was collected. Phase 10 cannot begin real-data evaluation.

## 5. Anti-leakage architecture

The machine-readable governance registry records dataset/license decisions. A separate quarantine registry records dataset/category/split exposure decisions. Canonical scoped manifests bind sample IDs, logical references, image/mask hashes, role, split, acquisition group, provenance and status. The evaluator computes content and split fingerprints, validates role/identity/group consistency, and returns structured readiness. CLI training/evaluation/benchmark commands require a manifest and fail before execution unless every selected category returns GO. The existing Phase 7 physical/provenance validator remains an additional control for image/mask and official archive comparisons.

The gate is not cryptographic attestation: local registry edits and evidence references are not signed or authenticated. At present it also does not compare manifest sample membership and claimed hashes against the exact archive members loaded by `IndustrialDataModule`, and a direct Python caller can invoke library APIs without the CLI gate. These are real-data blockers, not assumed passes.

## 6. Evaluation protocol

Protocol: `industrialguard-phase10-evaluation` v1.0. State: **LOCKED design / BLOCKED execution**. The authoritative registry also states `BLOCKED`, so a manifest cannot override dataset or quarantine restrictions. Protocol completion does not authorize training or testing.

## 7. Files changed

Created:

- `configs/governance/dataset_governance.json`
- `configs/governance/quarantine_registry.json`
- `schemas/dataset_manifest.schema.json`
- `src/industrialguard/data/governance.py`
- `scripts/validate_dataset_governance.py`
- `tests/test_dataset_governance.py`
- `docs/research/phase9_1_dataset_and_license_audit.md`
- `docs/research/phase9_2_historical_test_exposure.md`
- `docs/research/phase9_3_independent_holdout_strategy.md`
- `docs/research/phase9_4_manifest_and_split_governance.md`
- `docs/research/phase9_5_anti_leakage_validation.md`
- `docs/research/phase9_6_evaluation_protocol.md`
- `docs/research/phase9_dataset_governance_final_report.md`

Modified for early governance enforcement and regression expectations:

- `scripts/run_benchmark.py`
- `scripts/train_model.py`
- `scripts/evaluate_model.py`
- `tests/test_validation_manifest.py`

No files were deleted. No `.gitignore`, model, checkpoint, historical result, dataset or notebook was modified for Phase 9.

## 8. Tests and quality checks

- Focused governance + Phase 7 manifest tests: **76 passed, 4 skipped**.
- Full suite: **369 passed, 7 skipped, 0 failed, 0 xfailed, 0 errors**; 14 third-party deprecation warnings.
- Ruff: passed (`ruff check src/ scripts/ tests/`).
- Ruff format: passed (**73 files already formatted**).
- Mypy: passed on 3 affected source modules.
- `git diff --check`: passed; Git reported existing LF/CRLF working-copy conversion warnings.
- `pip check`: failed on an existing environment conflict: `asyncssh 2.24.1` requires `cryptography>=48.0.1`, but `cryptography 43.0.3` is installed. No dependency was installed or changed.
- Governance schema and registry JSON parse: passed.

All Phase 9 tests use synthetic metadata and hashes; the full suite includes existing project synthetic tests. No archive, raw image/mask, DVC, Drive, DagsHub or remote MLflow access occurred.

## 9. Remaining blockers

1. Obtain an authoritative MPDD license/rights record and MVTec intended-use review; MVTec commercial use requires separate permission under the reported notice.
2. Resolve remote MVTec run history only under separate read-only authorization; do not infer no use from unavailable history.
3. Preserve MVTec `screw/test`, MVTec `metal_nut/test`, MPDD `bracket_black/test` and all other unknown test identities in quarantine until evidence-backed decisions exist.
4. Collect and verify a truly independent external holdout with grouped acquisition splits, reviewed masks, source evidence, rights, exact hashes and controlled custody.
5. Implement/validate physical manifest-to-archive/DataModule membership and byte-hash binding before a GO can authorize real execution.
6. Either enforce the gate for direct library evaluation/data-module use or document a supported guarded API boundary; CLI gating alone is bypassable by programmatic callers.
7. Resolve the existing `asyncssh`/`cryptography` dependency mismatch in a separately scoped dependency task.

## 10. Phase 10 recommendation

- **Synthetic data/software tests:** allowed; current tests passed.
- **Approved development data:** none currently approved.
- **Real benchmark data:** **NO-GO**. Do not train, calibrate, evaluate or benchmark MPDD/MVTec until dataset rights, exposure, quarantine, holdout, manifest-to-loader binding, and protocol approvals are resolved.

## 11. Git status

The pre-existing dirty working tree was preserved. At final audit it contained 78 status entries; the staging index was empty. Nothing was staged, committed or pushed. No reset, clean, stash, external service access, archive access, or real-data experiment occurred.
