# Phase 9.7B — Runtime Governance Enforcement

## Capability contract

`ExecutionAuthorization` is an immutable, validator-issued in-process capability containing dataset ID/version, category scope, requested use, manifest and split fingerprints, policy fingerprint/version, issuance time, deterministic decision ID, and a decision trace. Its constructor rejects caller-provided `approved=True` style claims. It is issued only by `authorize_execution()` after a `GO` result, complete local evidence integrity verification, and scoped category checks. `authorize_targets()` creates one category-scoped capability per target.

Protected calls must present the capability, not a readiness boolean or environment flag. No `skip_governance`, `disable_validation`, or environment override was added.

## Enforced project boundaries

- `IndustrialDataModule` construction requires the capability; archive-backed use rejects the private synthetic test capability.
- `IndustrialAnomalyDataset` requires a capability and an authorized row per record. It rechecks the row and consumed bytes.
- `ValidationManifestDataset` and `ValidatedCalibrationInput` require a calibration capability in addition to Phase 7 validation. Phase 7 sample IDs, labels, image/mask references, and hashes must agree with Phase 9 rows.
- PaDiM, PatchCore, and EfficientAD `fit()` require authorization before feature extraction or optimizer work. For production use, loaders must carry the same capability and declared train/validation split from the DataModule. The private synthetic fixture capability accepts only in-memory list/tuple batches without path fields; it cannot authorize a DataModule.
- `evaluation.runner.evaluate_model()` requires benchmark/final-evaluation authorization before obtaining validation or test loaders.
- `train_model.py`, `evaluate_model.py`, `run_benchmark.py`, `inspect_data_batch.py`, and the governance CLI construct/check capabilities before protected work. Benchmark child commands receive governance manifests and explicit benchmark scope.

The evaluation CLI defaults to `final_evaluation`; the benchmark runner explicitly passes `benchmark`. Final evaluation may read train/validation only for normal-only threshold selection and uses sealed holdout records for test scoring.

## Freshness

The authorization binds filesystem signatures for manifest, registry, quarantine registry, and local evidence files. Any observed disappearance or device/inode/size/mtime/ctime change rejects use. Archive signatures and membership are similarly checked around materialization, and dataset payloads are rehashed at consumption.

## Compatibility and limits

CLI entry points now reject the same missing/unverifiable governance conditions as direct DataModule, dataset, model-fit, and evaluation APIs. The old Colab notebook and ad hoc Python callers that instantiate `IndustrialDataModule` without a governance capability will now stop with a clear error; they require a future manifest-aware setup. Raw `model.predict(tensor)` remains a model primitive with no dataset provenance and is not an authorization boundary. Arbitrary in-process Python can introspect private names or manually read files outside project APIs; this mechanism is not an OS sandbox. The non-exported synthetic fixture helper is test support and is restricted by all production data adapters.

## Tests

Adversarial tests cover direct unauthed model fit, DataModule, and evaluation runner calls; project-level synthetic fit paths continue to pass with explicit test capabilities. No benchmark or model fit on project datasets was run.
