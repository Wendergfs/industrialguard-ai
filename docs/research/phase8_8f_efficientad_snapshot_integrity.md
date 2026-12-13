# Phase 8.8F — EfficientAD Evaluation Snapshot Integrity

## Verdict

**PASS for the snapshot integration contract under synthetic tests.** A collection-scoped evaluation snapshot is constructed from the diagnostics already captured during evaluation, so its contents do not depend on later visualization or runtime-profile predictions. The mutable model snapshot explicitly identifies itself as the most recent prediction call.

**Real-data experiment readiness: NOT AUTHORIZED.** This correction does not grant permission to use real datasets or run an experiment.

## Original failure sequence and root cause

The former execution order was:

1. `src/industrialguard/evaluation/runner.py::_collect` called `predict` while consuming validation/test batches and retained each EfficientAD per-image diagnostic.
2. `evaluate_model` selected thresholds from validation, collected test data, computed metrics, then called `measure_inference`. Its warm-up and timing loops called `predict` without sample IDs.
3. `scripts/evaluate_model.py` called `_save_outcome_diagnostics`, which called `predict` again for selected FP/FN/TP/TN images, also without IDs.
4. The script then called `EfficientAD.export_diagnostics`, whose snapshot read mutable `last_prediction` state.

Thus the native file's last-prediction fields reflected whichever profiling/rendering inference ran last, rather than the evaluation collection. The runner already had the correct collection diagnostics, including original sample IDs when supplied; the exporter simply did not receive those records.

## Design and semantics

Two distinct outputs are now explicit:

- **Model diagnostic snapshot** (`industrialguard.efficientad.diagnostics`, schema v1): mutable current model state, with `snapshot_scope.kind = "last_inference_call"`. It is not a collection-level evaluation summary. The `last_inference` entry is the most recent image record from that call; if no ID was supplied, its ID remains null.
- **Evaluation snapshot** (`industrialguard.efficientad.evaluation_snapshot`, schema v1): immutable JSON-compatible copy built from the evaluator's captured per-image diagnostic records. Its scope names `split`, `dataset`, `category`, record count, and `aggregation = "per_image_records"`. It includes summary counts and the original sample IDs, or null where IDs were unavailable.

`EfficientAD.build_evaluation_snapshot()` validates required diagnostic fields and copies/sanitizes the evaluator rows. It never reads the model's mutable `last_prediction` state. `export_evaluation_snapshot()` writes it with the same strict JSON serializer and create-only file behavior. Empty collections are represented as an empty `per_image` array and zero counts. No identifiers are fabricated.

The evaluation script emits a separate `{category}_efficientad_evaluation_snapshot.json` using the `category_result["per_image"]` rows captured before visualization. The diagnostics-output preflight protects this new artifact from overwrite. Existing diagnostic consumers retain the old diagnostics schema, now with an explicit last-call scope.

## Prediction and metric invariants

No model forward, prediction formula, map combination, score, threshold, metric, model architecture, checkpoint, or default changed. The collection snapshot is formed from already computed diagnostics and does not issue a second prediction. PaDiM and PatchCore still follow their existing evaluation and visualization paths; only the EfficientAD opt-in branch writes the additional snapshot.

The regression reproduces the failure sequence: collect identified synthetic evaluation diagnostics, build the evaluation snapshot, run an additional visualization-style prediction without an ID, and build/export the collection snapshot again. The two collection snapshots remain identical, while model `last_inference` accurately reflects the subsequent call with a null ID. Tests also cover multiple rows, missing IDs, empty collections, strict JSON, and prediction output equality.

## Files modified

- `src/industrialguard/models/efficientad.py`: last-call scope metadata, `last_inference` record, evaluation snapshot builder and create-only exporter.
- `scripts/evaluate_model.py`: create-only preflight and export of a collection snapshot from pre-visualization evaluator records.
- `tests/test_efficientad_synthetic_lifecycle.py`: exact collection-then-visualization regression and output-equivalence assertions.
- `tests/test_efficientad_observability.py`: missing-ID and empty-collection regression tests.
- `docs/research/phase8_8f_efficientad_snapshot_integrity.md`: this report.

Pre-existing dirty modifications and untracked files were preserved. No other models or their defaults were changed.

## Verification

Commands:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_efficientad_synthetic_lifecycle.py tests/test_efficientad_observability.py tests/test_efficientad_calibration.py tests/test_efficientad_checkpoint.py tests/test_efficientad_normal_only.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check src/industrialguard/models/efficientad.py src/industrialguard/evaluation/runner.py scripts/evaluate_model.py tests/test_efficientad_synthetic_lifecycle.py tests/test_efficientad_observability.py
.\.venv\Scripts\ruff.exe format --check src/industrialguard/models/efficientad.py src/industrialguard/evaluation/runner.py scripts/evaluate_model.py tests/test_efficientad_synthetic_lifecycle.py tests/test_efficientad_observability.py
.\.venv\Scripts\python.exe -m mypy src/industrialguard/models/efficientad.py src/industrialguard/evaluation/runner.py scripts/evaluate_model.py
git diff --check
```

Results:

- Focused EfficientAD tests: **69 passed**.
- Full test suite: **302 passed, 7 skipped**.
- Ruff check: **passed** on the relevant EfficientAD model, evaluation runner, evaluation script, and tests.
- Formatting check: **passed** on the five relevant Python files.
- Mypy: **passed**, 3 source files checked.
- No real dataset, remote service, DVC, Drive, DagsHub, or MLflow remote was accessed. Tests used synthetic tensors and temporary files only. No real training, evaluation, calibration, or benchmark ran.
- Nothing was staged or committed.
