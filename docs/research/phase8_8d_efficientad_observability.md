# Phase 8.8D — EfficientAD Loss Observability and Native Diagnostics

## Decision

**PASS for synthetic implementation readiness.** The opt-in loss and diagnostic paths are covered by synthetic tests and preserve the existing loss sum, prediction map, image scores, checkpoint schema, calibration state, and normal-only boundary.

**Real experiment readiness: NOT AUTHORIZED / remains blocked.** This work did not inspect real data, verify real training prerequisites, or authorize any experiment. Existing dataset and provenance gates remain in force.

## Actual Anomalib loss contract

The installed implementation was Anomalib **2.7.0**. Its `EfficientAdModel.compute_losses` is in `anomalib/models/image/efficient_ad/torch_model.py:611-659`; its stock training aggregation is in `lightning_model.py:423-425`.

The model returns exactly three tensors:

1. **Student–Teacher (`loss_st`)**: compute squared teacher/student feature distance, reduce its elements (`torch_model.py:608, 636`), calculate the 0.999 quantile (`:637`), and average values at or above that quantile (`:638`). Add the ImageNet penalty `mean(student_output_penalty ** 2)` (`:640-641`). This penalty is included inside `loss_st`; it is not a fourth returned component.
2. **Autoencoder (`loss_ae`)**: `mean((teacher_output_aug - ae_output_aug) ** 2)` (`:654, :657`).
3. **Student–Autoencoder (`loss_stae`)**: `mean((ae_output_aug - student_output_ae_aug) ** 2)` (`:655, :658`).

The existing adapter keeps the total exactly `loss_st + loss_ae + loss_stae`, with unit weights, matching Anomalib's training step (`lightning_model.py:425`). Adam's configured weight decay remains an optimizer setting; it is not represented as a returned loss component. No loss formula, reduction, coefficient, architecture, or optimizer behavior was changed.

## Loss observability

When `diagnostics_enabled=True`, the adapter records each actual returned component before aggregation, then records the unchanged total. Each record contains `step` (1-based), `epoch` (0-based iterator pass), component values, unit weights, total, and `non_finite_components`. Scalars are detached and stacked for one CPU transfer per step; no graph or accelerator tensor is retained. NaN and infinities are represented as `null`, while their component names remain in the explicit non-finite list.

The independent loss-history document uses schema `industrialguard.efficientad.loss_history`, version 1. It contains step records and per-term count, finite/non-finite count, mean, min, max, and population standard deviation. Aggregate calculation is linear in the number of retained steps. The history stores O(number of steps) small CPU/Python records while diagnostics are enabled; diagnostics are disabled by default.

## Native diagnostics API

`EfficientAD.predict(..., sample_ids=None)` remains backward-compatible. With diagnostics enabled it reports per-image sample ID (or explicit `null`), image score, numerical validity/status, and statistics for Student–Teacher, Student–Autoencoder, combined, and smoothed maps. Map statistics include shape, value count, non-finite count, and finite min/max/mean/population standard deviation. The snapshot also includes smoothing and existing calibration metadata/fingerprint.

The latest component maps are available through `get_last_prediction_maps()` as defensive copies of detached CPU tensors: `student_teacher`, `student_autoencoder`, and `combined`. This keeps GPU memory and graphs out of retained diagnostics. Map values are intentionally not embedded in JSON; the JSON snapshot records availability and shapes. Only the most recent prediction batch's map tensors are retained. No raw input images are retained or serialized.

`diagnostics_snapshot()` and `loss_history_snapshot()` return structured payloads. `export_diagnostics(path)` and `export_loss_history(path)` create standalone, versioned JSON files and refuse to overwrite existing paths. They use a recursive sanitizer and `json.dumps(..., allow_nan=False)`. Python/NumPy non-finite numbers and non-finite tensor elements become JSON `null`; unsupported object types raise rather than being stringified. Diagnostics remain separate from evaluator metrics and MLflow run metadata, although scripts can include a diagnostic snapshot in training metadata when collection is explicitly enabled.

Training and evaluation scripts check create-only EfficientAD diagnostic destinations before proceeding. Evaluation uses a new output directory if a diagnostic export already exists, including when general `--overwrite` is requested. This avoids writing metrics and only then failing on a protected diagnostic file.

## Prediction and gradient invariance

The synthetic lifecycle test uses one optimizer step with generated normal tensors, generated penalty tensors, and a temporary randomly initialized Teacher state. It verifies:

- The three actual Anomalib loss tensors are observed before summing.
- Diagnostics-on and diagnostics-off checkpoint-restored predictions are bitwise equal for the fixture.
- The component maps and combined map match the production `get_maps` and map-combination path.
- The prediction still applies the existing smoothing and score aggregation.
- Loss recording produces identical gradients and optimizer updates in a deterministic scalar regression fixture.
- Teacher parameters remain frozen and unchanged; Student and Autoencoder receive the expected synthetic update.
- Per-image IDs flow through the existing evaluator collection path; absent IDs remain null.
- The API exports strict JSON with non-finite map values sanitized and counters retained.
- Diagnostic exports are create-only and preserve a pre-existing file.
- Checkpoint round-trip preserves prediction and calibration behavior; observability is not added to the checkpoint schema.

## Changed files for this phase

- `src/industrialguard/models/efficientad.py` — opt-in loss records, summaries, map/statistics API, strict JSON serialization, create-only exports and output-path guard.
- `scripts/train_model.py` — opt-in EfficientAD diagnostics propagation and preflight for diagnostic destinations.
- `scripts/evaluate_model.py` — opt-in strict serialization and diagnostic destination preflight.
- `tests/test_efficientad_synthetic_lifecycle.py` — extended synthetic fit/predict/checkpoint/map/export equivalence coverage.
- `tests/test_efficientad_observability.py` — loss graph/update invariance, sanitizer and create-only-path tests.
- `docs/research/phase8_8d_efficientad_observability.md` — this report.

Existing batch sample-ID propagation in `src/industrialguard/evaluation/runner.py` was reused; no new dataset or checkpoint integration was required there.

## Verification

Commands run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_efficientad_synthetic_lifecycle.py tests/test_efficientad_observability.py tests/test_efficientad_calibration.py tests/test_efficientad_checkpoint.py tests/test_efficientad_normal_only.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check src/industrialguard/models/efficientad.py src/industrialguard/evaluation/runner.py scripts/train_model.py scripts/evaluate_model.py tests/test_efficientad_synthetic_lifecycle.py tests/test_efficientad_observability.py
.\.venv\Scripts\ruff.exe format --check src/industrialguard/models/efficientad.py src/industrialguard/evaluation/runner.py scripts/train_model.py scripts/evaluate_model.py tests/test_efficientad_synthetic_lifecycle.py tests/test_efficientad_observability.py
.\.venv\Scripts\python.exe -m mypy src/industrialguard/models/efficientad.py src/industrialguard/evaluation/runner.py scripts/train_model.py scripts/evaluate_model.py
git diff --check
```

Results: focused EfficientAD tests **67 passed**; full suite **300 passed, 7 skipped**. Formatting check passed; Mypy reports no issues in the four checked implementation/script files; `git diff --check` passed. Ruff reports one pre-existing unrelated `B009` in `scripts/train_model.py` in the PaDiM diagnostics branch (`getattr(model, "diagnostics_snapshot")()`); no EfficientAD-specific Ruff findings remain. The environment's `pip check` reports the pre-existing `asyncssh 2.24.1` / `cryptography 43.0.3` constraint conflict; no package was installed or changed for this phase.

## Limits and safeguards

- Diagnostics are opt-in and add CPU synchronization/copy work and O(steps) scalar history. The most recent three component maps are copied to CPU only while enabled; their memory use scales with the latest batch and map dimensions.
- Strict JSON contains statistics, not map pixel arrays. Consumers needing pixel maps must use the in-memory accessor or a separately designed binary artifact format.
- The adapter observes Anomalib's three returned terms. The internal hard Student–Teacher loss and ImageNet penalty cannot be separated through this API without changing Anomalib's loss computation, so the report does not invent a fourth observed component.
- No real dataset, checkpoint, remote service, DVC, Drive, DagsHub, real training, evaluation, threshold calibration, or benchmark was accessed or run. The lifecycle test performs a single synthetic optimizer step and exercises the existing normal-only synthetic map-calibration path solely as a regression fixture.
- No files were staged or committed; existing dirty-tree content was preserved.
