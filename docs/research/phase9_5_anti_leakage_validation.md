# Phase 9.5 — Anti-Leakage Validation

## Architecture

`src/industrialguard/data/governance.py` provides a deterministic manifest validator and structured `evaluate_readiness()` decision. It distinguishes malformed identity/schema/fingerprints, role/split conflict, duplicate sample/image/mask content, acquisition-group leakage, quarantine, exposure uncertainty, license/governance status, protocol lock, and normal-only calibration. It never accesses dataset payloads. Physical image/mask checks and official MPDD/MVTec archive-overlap checks remain in the Phase 7 `validation_manifest.py` capability path; the two layers are complementary.

The checked-in `configs/governance/dataset_governance.json` and `quarantine_registry.json` are fail-closed evidence records, not auto-approval switches. `scripts/run_benchmark.py`, `scripts/train_model.py`, and `scripts/evaluate_model.py` now require one or more `--governance-manifest` inputs and call the gate before training, model loading/evaluation, DataModule setup, or benchmark MLflow initialization. Each selected dataset/category must receive `GO`. A command manifest must describe exactly the identities intended for its scoped role. `scripts/validate_dataset_governance.py` offers standalone validation/gate inspection.

## Decision behavior

`GO` requires a valid manifest, approved dataset and records, supported requested roles, known/released exposure, no active quarantine, a locked/executable protocol, and evidence references. `CONDITIONAL_GO` is non-authorizing at command entry points. Any missing or invalid evidence yields `NO_GO`. No warning is converted into approval.

Quarantine selectors can target dataset/category/split and optionally sample ID. The known MVTec `screw/test` confirmed exposure and `metal_nut/test` unknown exposure remain category/split quarantines. MPDD `bracket_black/test` remains exposure-unknown. Other official test rows default to unknown exposure until sample-level evidence exists. Quarantine does not imply unrelated normal training records in the same category were exposed; dataset-level licensing/governance can still block them.

## Synthetic adversarial coverage

`tests/test_dataset_governance.py` uses only fabricated IDs, hashes and metadata. It covers valid synthetic GO, deterministic fingerprints, exact duplicates, cross-role overlap, acquisition-group leakage, quarantines, unknown exposure, restricted license, missing evidence/identity, invalid hashes, role/split conflict, calibration/test reuse, anomalous calibration data, unsealed holdout use, malformed strict JSON, protocol status and registry quarantine matching.

## Limitations and fail-closed boundary

The gate validates claimed hashes and logical references; it does not read files and cannot authenticate an evidence reference. A successful synthetic GO demonstrates software behavior only. Before real GO, a reviewed adapter must bind manifest membership to the exact inventory/archive members consumed by the DataModule and verify actual content hashes, and an authorized reviewer must validate evidence and rights. Existing Phase 7 official-archive provenance controls remain required for independent supervised calibration. Registry state changes require reviewed evidence, not editing status to bypass a blocker.

No real data or remote service was used. The actual checked-in MPDD/MVTec registry produces NO-GO. Phase 10 real-data benchmarking remains blocked.
