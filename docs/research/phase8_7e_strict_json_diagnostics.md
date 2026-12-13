# Phase 8.7E — Strict JSON Serialization for PatchCore Diagnostics

## Decision

**PASS: strict JSON diagnostics verified.** Aggregate and per-image PatchCore
diagnostics now pass standard JSON serialization with `allow_nan=False`.
Synthetic prediction-equivalence tests remain passing. This does not authorize
real-data experiments.

## Root cause

PatchCore already filtered non-finite values while calculating distribution
statistics and reported inference numerical-failure counts. However, the
per-image `image_max_score` was converted directly to a Python float. NaN and
infinities therefore survived in `last_prediction_diagnostics`. Python's
default JSON encoder emits non-standard `NaN` and `Infinity` tokens unless
`allow_nan=False` is requested. In the all-non-finite distribution case, the
summary also lacked an explicit `non_finite_count` field.

Diagnostic records flow through `PatchCore.last_prediction_diagnostics` into
`src/industrialguard/evaluation/runner.py::_collect`, then into evaluation
per-image rows. Aggregate snapshots are written as training metadata. The
training and evaluation scripts previously used permissive JSON serialization
for these records.

## Files changed

- `src/industrialguard/models/patchcore.py`: added recursive diagnostic
  sanitization and strict JSON serialization; sanitize per-image records and
  snapshots; include `non_finite_count` when no finite observations exist.
- `scripts/train_model.py`: use strict serialization for PatchCore training
  metadata only when diagnostics are enabled.
- `scripts/evaluate_model.py`: use strict serialization for PatchCore
  per-image and category report JSON only when diagnostics are enabled.
- `tests/test_patchcore_synthetic_diagnostics.py`: added synthetic serializer,
  non-finite, NumPy/tensor, aggregate, per-image, counter, and disabled-mode
  regressions. This test file was already untracked before this task; it remains
  untracked.
- `docs/research/phase8_7e_strict_json_diagnostics.md`: this report.

No other existing modifications were intentionally changed. No files were
staged, committed, or pushed.

## Serialization policy

`sanitize_diagnostic_value` recursively preserves dictionary fields and list
structure. Finite Python numbers remain ordinary JSON numbers. NaN, positive
infinity, and negative infinity become Python `None` (JSON `null`). NumPy
scalar/array values are handled without importing NumPy in the PatchCore
module, so the model's base dependency set is unchanged. Scalar tensors become
ordinary scalars; non-scalar tensors become nested lists. Unsupported values
raise `TypeError` rather than being silently converted to strings.

`serialize_diagnostic_json` applies this conversion and calls
`json.dumps(..., allow_nan=False)`. Explicit numerical-failure counters remain
unchanged. Sanitization affects diagnostic/export representation only; it does
not change scores, anomaly maps, thresholds, metrics, or model state.

Serialization remains opt-in. When PatchCore diagnostics are disabled, the
training and evaluation scripts keep their existing serialization paths, and
`last_prediction_diagnostics` remains `None`.

Before:

```json
{"image_max_score": NaN, "numerical_failure_count": 4}
```

After:

```json
{"image_max_score": null, "numerical_failure_count": 4}
```

## Regression coverage

Synthetic tests verify:

- NaN, positive infinity, and negative infinity in per-image records.
- Nested lists and dictionaries, NumPy floating/integer scalars, and scalar
  tensor values.
- Finite values and diagnostic field structure are retained.
- Empty-finite distribution summaries report accurate non-finite counts.
- Aggregate snapshots and per-image export-shaped records serialize with
  `allow_nan=False`.
- Diagnostics-disabled state remains unchanged.
- Existing diagnostics-on/off prediction equivalence and full synthetic
  fit/checkpoint/prediction tests still pass.

## Verification

Commands and results:

| Command | Result |
|---|---|
| `& '.\.venv\Scripts\python.exe' -m pytest tests\test_patchcore_synthetic_diagnostics.py -q` | 49 passed |
| `& '.\.venv\Scripts\python.exe' -m pytest -q` | 233 passed, 7 skipped; 14 dependency deprecation warnings |
| `& '.\.venv\Scripts\ruff.exe' check src\industrialguard\models\patchcore.py scripts\evaluate_model.py tests\test_patchcore_synthetic_diagnostics.py` | Passed |
| `& '.\.venv\Scripts\ruff.exe' check src\industrialguard\models\patchcore.py scripts\train_model.py scripts\evaluate_model.py tests\test_patchcore_synthetic_diagnostics.py` | One pre-existing B009 in `scripts/train_model.py:267`, inside the unrelated PaDiM diagnostics branch |
| `& '.\.venv\Scripts\ruff.exe' format --check src\industrialguard\models\patchcore.py scripts\train_model.py scripts\evaluate_model.py tests\test_patchcore_synthetic_diagnostics.py` | Passed; four files formatted |
| `& '.\.venv\Scripts\python.exe' -m mypy src\industrialguard\models\patchcore.py scripts\train_model.py scripts\evaluate_model.py` | Passed; three files |
| `git diff --check` | Passed; only pre-existing LF/CRLF normalization warnings |

The B009 finding was present in the earlier Phase 8.7D review and was not
changed because it is unrelated. No dependency was installed or modified.

## Safety confirmation

Only synthetic tensors and temporary test fixtures were used. No real images,
datasets, historical metrics/checkpoints/thresholds, DVC, Google Drive,
DagsHub, or remote MLflow were accessed. No training, benchmark, real-image
inference, or evaluation was run. Existing dirty worktree changes were
preserved. Nothing was staged or committed.
