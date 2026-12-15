# Phase 11.3 — Sample-Scoped Governance and Safe DataModule Integration

## Verdict

- **IMPLEMENTATION_PASS:** the implemented contracts and synthetic regression suite pass.
- **GOVERNANCE_PENDING:** the owner Trust Root remains an inactive, unapproved candidate; MPDD evidence, usage approval, and the protocol gate remain pending/blocked.
- **REAL_TRAINING_NO_GO:** this implementation does not authorize MPDD use. No real data was opened and no real training was run.

## Initial architecture and defects

The prior readiness helper inferred a role-wide sample set when callers omitted IDs; runtime authorization had a second role map in which `training` included validation; authorization capabilities were not sample-scoped; the DataModule treated any non-test row as executable and rejected `QUARANTINED` as an unsupported split; model fit APIs reused one capability for train and validation; and `train_model.py` both fit the model and performed validation threshold selection.

The code now has one role-to-usage table in `governance.py`. The operation scopes are separate: `training → TRAIN`, `validation → VALIDATION`, `calibration → CALIBRATION`, `benchmark → DEVELOPMENT_TEST`, and `final_evaluation → SEALED_HOLDOUT`. Commercial use remains a broad explicit scope, subject to the existing commercial policy checks. A benchmark workflow therefore must acquire separate capabilities for each operation it performs.

## Files changed

Phase 11.3 changes in this working tree:

- `src/industrialguard/data/governance.py` — require a non-empty explicit sample scope in readiness checks; detect unknown/out-of-category IDs; make benchmark and final evaluation roles exclusive; provide the shared policy used by runtime enforcement.
- `src/industrialguard/data/governance_enforcement.py` — bind each immutable capability to explicit sample IDs; reject unknown, duplicate, wrong-category, wrong-role, quarantined, or exposure-unverified IDs; check row scope at record and payload/file verification; require exact target-to-ID scopes; add a helper for constructing explicit scopes.
- `ExecutionAuthorization.verify_batch()` — verify each consumed batch’s sample IDs, dataset, categories, role and explicit normal labels before model feature computation/training.
- `src/industrialguard/data/data_module.py` — verify full archive/inventory membership first; keep quarantined and otherwise unauthorized inventory records inventory-only; split train, validation, calibration, and authorized evaluation roles; materialize and verify only authorized non-test records during setup; defer test materialization until explicit test-loader request.
- `src/industrialguard/models/base.py` — require distinct TRAIN and VALIDATION capabilities bound to the same dataset/version/manifest/split/category scope.
- `BaseAnomalyModel` fit boundary — reject loader objects unless their exact `IndustrialAnomalyDataset` instance is bound to the corresponding capability; this closes the simple Python caller path that could forge only the loader marker attributes.
- `src/industrialguard/models/padim.py`, `patchcore.py`, `efficientad.py` — pass the separate validation capability through the shared fit gate.
- `src/industrialguard/evaluation/runner.py` — require a CALIBRATION loader/capability before normal-only threshold selection and an explicit benchmark/final-evaluation test capability before evaluation data collection. The synthetic-only adapter remains isolated for tests.
- `scripts/train_model.py` — acquire distinct TRAIN and VALIDATION scopes; pass them to the DataModule/model; remove threshold selection and validation inference from the training command; record thresholds as unknown there.
- `scripts/evaluate_model.py` — obtain distinct evaluation, train, validation, and calibration scopes before loading data/model; pass capabilities to the DataModule.
- `scripts/run_benchmark.py`, `scripts/inspect_data_batch.py`, `scripts/validate_dataset_governance.py` — supply explicit sample scopes to the updated authorization API; the gate CLI requires repeated `--sample-id` arguments.
- `tests/test_dataset_governance.py`, `tests/test_torch_data_pipeline.py` — update fixtures for explicit scope and add regression coverage.
- This report.

All pre-existing unrelated modifications and untracked files were preserved. The Git index was empty at start; no staging, commit, push, reset, clean, restore, or stash was performed.

## New authorization contract

`authorize_execution()` now requires `sample_ids`. It validates each requested ID against the validated manifest, selected categories, and the single role policy, and refuses an empty scope, duplicates, unknown IDs, quarantined records, and unresolved exposure. The issued capability stores a sorted immutable ID tuple as part of its decision trace. `authorized_record()`, `verify_file()`, and `verify_payload()` enforce that dataset, category, sample ID, and role remain in scope.

`authorize_targets()` requires an exact mapping for every `(dataset_id, category)` target; absent, extra, or partial target scopes are rejected. `sample_ids_for_targets()` constructs candidate IDs only from rows matching the requested operation’s role and eligible exposure/quarantine fields. Final readiness and cryptographic evidence verification still run before a capability is issued; the helper does not approve data.

`evaluate_readiness()` now fails closed if sample IDs are omitted or empty. A provided ID not found in the requested category is an error. Merely appearing in a manifest does not authorize a sample.

## DataModule behavior and quarantine guarantees

`prepare_splits()` continues to compare discovered archive membership to the complete audit inventory and manifest. It does not weaken those exact-membership checks. Rows with role `QUARANTINED`, `quarantined=true`, or lacking a matching role-specific capability remain in `inventory_only_records`; they are not assigned to a loader.

Only records with the correct capability and sample ID are placed in train, validation, calibration, or test splits. Setup materializes only active train/validation/calibration records and verifies cached bytes against manifest hashes. Test data is not included in setup materialization or dataset construction. Calling `test_dataloader()` is the explicit evaluation boundary; it first requires an eligible evaluation capability, then materializes only the authorized test records and checks their hashes. With no authorized test records, it fails before cache access.

The synthetic test instruments `CacheManager.materialize` and confirms quarantined test image references are absent from both the materialized member list and cache. This proves the behavior on synthetic archives only; it is not evidence of dataset approval.

## Training, validation, and calibration separation

The training CLI now authorizes TRAIN and VALIDATION independently. Model fit checks loader markers, exact archive-backed dataset identity, and distinct validator-issued capabilities; those capabilities must bind the same dataset version and manifest/split fingerprints. PaDiM and PatchCore check every training batch before feature extraction. EfficientAD preflights all normal batches and checks sample identity during optimization and validation map calibration. Training no longer runs a validation inference pass to select thresholds or writes threshold values into the checkpoint/metadata. Thresholds are unknown in the training output until a separately authorized evaluation/calibration operation computes them.

Normal-only calibration in the evaluation runner now requires a DataModule `calibration_dataloader()` or an explicitly supplied loader carrying a CALIBRATION capability and split marker. F1 remains on the existing independently validated supervised-calibration path. Evaluation test collection requires an explicit benchmark or final-evaluation capability and test split marker. No test loader is requested by `train_model.py`.

## Tests and checks

Synthetic targeted tests:

- `python -m pytest tests/test_dataset_governance.py tests/test_governance_enforcement.py tests/test_torch_data_pipeline.py tests/test_evaluation_calibration.py tests/test_cross_model_synthetic_integration.py -q` — **73 passed, 15 warnings**.
- After the final model-capability scope check: `python -m pytest tests/test_torch_data_pipeline.py tests/test_models.py tests/test_efficientad_normal_only.py tests/test_efficientad_checkpoint.py -q` — **72 passed, 13 warnings**.
- Full suite after the final authorization and readiness changes: `python -m pytest -q` — **444 passed, 7 skipped, 14 warnings**.
- Mypy: `python -m mypy src scripts` — **success, 59 source files**.
- Phase 11.3 Ruff check — **pass** on changed enforcement, DataModule, model, runner, and CLI/test files after excluding two files with inherited violations. The four inherited findings in those files are: `scripts/run_benchmark.py:1343` (BLE001); `governance.py:548` (PERF102), `:593` (SIM102), and `:1000` (TRY004). No unrelated lint fixes were made.
- Ruff format check — **pass** on 15 Phase 11.3 touched Python files.
- Full Ruff remains **blocked by existing findings**: blind `Exception` handling in `scripts/run_benchmark.py:1341`; three pre-existing findings in `governance.py` (PERF102, SIM102, TRY004). These were left unchanged as unrelated.
- Full repository Ruff check remains non-clean because of the inherited findings above plus existing findings in other pre-existing dirty files; the final full run reported **27 findings**. Full repository format check reports two pre-existing unformatted tests (`tests/test_efficientad_checkpoint.py`, `tests/test_padim_diagnostics.py`); these files were not changed.
- `git diff --check` — **pass** (only Git LF/CRLF informational warnings).

Warnings are from installed third-party dependencies (LangSmith deprecation; in the full suite, MLflow SQLAlchemy deprecation and model-library future deprecations).

## Remaining governance and licensing blockers

- Trust Root candidate is not active, approved, or externally pinned.
- MPDD registry has no approved use/evidence binding for execution; the governance protocol remains blocked.
- Dataset license/academic-use review and owner approval remain pending; an owner declaration cannot substitute for rights-holder evidence where required.
- All 458 MPDD official test records remain quarantined. No test image or mask was opened in this task.
- Any future sample authorization still requires valid signed evidence under the existing trust-root policy and a separate operation-scoped sample list.
- No real-data authorization was produced. Passing software tests does not change data approval.

## Git status and preservation

The starting state had a large pre-existing dirty tree spanning source, tests, notebooks, reports, schemas, and prior phase artifacts; no staged changes were present. The new report and Phase 11.3 edits are additional unstaged modifications among that existing work. No pre-existing file was deleted or intentionally overwritten. The index remains empty; no Git history operation was performed.

## Data and execution restrictions observed

Only source code and synthetic test fixtures/temporary archives were used. No MPDD/MVTec archive or raw test image/mask, DVC, Google Drive, DagsHub, remote MLflow, or external service was accessed. No real training, inference, calibration, benchmark, or evaluation was executed. The Trust Root candidate, production registry, trust pin, license status, quarantines, and historical results were not changed.
