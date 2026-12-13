# Phase 8.8E — EfficientAD Independent Integration Audit

## Executive verdict

**CONDITIONAL PASS for synthetic implementation readiness.** Normal-only enforcement, checkpoint validation, internal map calibration, loss observation, component-map diagnostics, and synthetic round-trip behavior are integrated and covered. The audit found one non-blocking evaluation-output scope ambiguity: the native standalone diagnostic snapshot is exported after representative visualization predictions, so its `last_prediction` describes the last visualization inference rather than the test collection's last batch. The ordinary evaluation per-image report still contains the complete evaluation rows, and metrics/thresholds are not changed.

**Real-data experiment readiness: NO-GO / not authorized by this audit.** No real data, checkpoint, training run, evaluation, calibration, benchmark, or remote service was accessed. Existing dataset and provenance gates remain unchanged.

No production-code changes were made in Phase 8.8E. One synthetic integration regression test was added, and this audit report was created.

## Audited files and call paths

- `src/industrialguard/models/efficientad.py`: label validation and loader preflight, teacher loading, checkpoint configuration/state validation, normal-only internal map calibration, `fit`, `predict`, diagnostics snapshots and strict exporters.
- `scripts/train_model.py`: config-to-model diagnostics propagation, synthetic-compatible normal validation collection, checkpoint/training metadata writes, and create-only diagnostic-path preflight.
- `scripts/evaluate_model.py`: config-to-model diagnostics propagation, checkpoint loading, evaluator invocation, outcome visualization, and diagnostic export.
- `src/industrialguard/evaluation/runner.py`: `_collect` forwards sample IDs to EfficientAD, accumulates score/map/label/mask/per-image rows, and freezes validation-selected evaluator thresholds before calling the test loader.
- `configs/models/efficientad.yaml`: `collect_diagnostics` is absent, so the model constructor default remains diagnostics-off. Teacher checkpoint and penalty directory are also null in the committed default configuration; real fitting needs those resources supplied explicitly.
- Tests: `test_efficientad_normal_only.py`, `test_efficientad_checkpoint.py`, `test_efficientad_calibration.py`, `test_efficientad_observability.py`, and `test_efficientad_synthetic_lifecycle.py`.

## A. Normal-only training contract

The accepted project batch contract is a mapping with `image: NCHW tensor` and integer `label: (batch_size,)`, where **0 means normal and 1 means anomalous**. Float/bool/non-binary labels, missing labels, competing label fields, tuple batches, mixed batches, and anomalous batches are rejected. ImageFolder's class-index labels are not treated as anomaly labels: tuple input is rejected for normal training, while the penalty-image path only extracts its image component.

`fit()` preflights the full train and validation loader before `_load_teacher()`, teacher-statistic calculation, or optimizer construction. For the project's `IndustrialAnomalyDataset`, it checks authoritative record roles before decoding samples. Generic loaders must be re-iterable and all yielded labels are inspected. Teacher parameters are frozen at construction and after load. Synthetic rejection tests monkeypatch `_load_teacher` to fail if reached and compare all model state before/after rejection. This covers anomalous, mixed, missing, malformed, and ImageFolder-like inputs.

**Result: PASS.** Invalid train/validation data fails closed before Teacher loading or optimizer updates. The label convention is explicit; no silent anomalous-sample filtering occurs.

## B. Checkpoint and configuration integrity

Checkpoint format version 1 records the architecture/implementation identifier, Anomalib version, model size, teacher output channels, smoothing value, input resolution, preprocessing contract, Teacher SHA-256 identity, and internal map-calibration metadata. Checkpoint state keys, shapes, dtypes, finite floating values, positive standard deviations, and ordered quantile tensors are validated before `load_state_dict`. Calibration metadata is checked against the saved quantile tensors. Loading is transactional and restores prior model state on an unexpected load failure.

When a Teacher source file is configured, its SHA-256 is checked against the checkpoint identity. If no source file is configured, the checkpoint's embedded Teacher weights are authoritative; the recorded identity remains lineage metadata and is not falsely recomputed. Versionless legacy payloads are accepted only if all required inference metadata is explicit and valid. Incomplete legacy payloads and unsupported versions are rejected with migration guidance.

Synthetic tests cover checkpoint round-trip and prediction equality, smoothing mismatch, Teacher identity mismatch, missing metadata, wrong architecture/version, malformed tensor state, non-finite config, incomplete/complete legacy inputs, and rejection without partial mutation.

**Result: PASS, with legacy compatibility limited to the explicit complete-metadata transitional format.** Loading does not invoke calibration; it restores and validates the saved calibration state.

## C. Calibration integration

EfficientAD's internal map normalization calibrates Student–Teacher and Student–Autoencoder maps independently. The path requires normal-only labeled validation batches, aligned finite `N×1×H×W` maps, at least the configured minimum sample count, and non-degenerate quantile ranges. Both branches are validated before either quantile pair is committed. The calibration fingerprint is deterministic for the same ordered map content and is tested to be independent of batch grouping.

This internal feature-map normalization is separate from evaluator image/pixel threshold selection. The evaluation runner collects validation predictions, selects evaluator thresholds from that validation data, then accesses test data after those thresholds are fixed. Checkpoint loading validates the calibration metadata/tensor relationship and never recalibrates.

Synthetic tests cover anomalous/mixed/unlabeled calibration input, malformed and non-finite maps, empty/insufficient inputs, degenerate ranges, atomic rejection, deterministic fingerprints, and save/load persistence.

**Result: PASS synthetically.** No threshold or quantile values were changed in this audit.

## D. Loss observability

The installed Anomalib version is 2.7.0. Its `EfficientAdModel.compute_losses` in `torch_model.py:611-659` returns exactly:

1. Student–Teacher: hard-feature-distance loss plus ImageNet penalty. The hard term uses the 0.999 quantile and averages distances at or above it (`:636-638`); the penalty is `mean(student_output_penalty ** 2)` and is included in `loss_st` (`:640-641`).
2. Autoencoder reconstruction: mean squared teacher/autoencoder feature difference (`:654, :657`).
3. Student–Autoencoder: mean squared autoencoder/student feature difference (`:655, :658`).

Anomalib's total is their unweighted sum (`lightning_model.py:423-425`). The adapter observes these actual three returned tensors before summing and records unit weights and the same total. The ImageNet penalty is not presented as a separate returned component. Weight decay remains an optimizer parameter, not an invented loss term.

Observability defaults off. When enabled, scalar tensors are detached, stacked, and copied to CPU without retaining graphs; per-step records carry step and epoch indices and explicit non-finite component names. Summaries report finite/non-finite counts, mean, min, max, and population standard deviation. Non-finite values become JSON null. Synthetic tests compare tracked/untracked gradient and SGD updates and also compare two full synthetic EfficientAD fits from identical initial state: parameters, total loss, calibration metadata, and predictions match.

**Result: PASS.** No change to the loss expression, weights, gradients, or optimizer update was observed in the synthetic fixtures.

## E. Native diagnostics and strict JSON

The production API exposes Student–Teacher, Student–Autoencoder, and combined maps through `get_last_prediction_maps()` only when opt-in diagnostics are enabled. It returns defensive copies of detached CPU tensors. The model retains only the latest prediction batch's maps; it does not retain input images or graphs. JSON exports contain map shapes/statistics, smoothing and calibration metadata, per-image scores/status, and optional sample IDs—not pixel arrays or raw images.

The recursive serializer handles Python, NumPy and tensor-derived values, maps NaN and positive/negative infinity to null, preserves non-finite counts, and calls `json.dumps(..., allow_nan=False)`. Unsupported objects fail explicitly. Both standalone exporters use exclusive file creation (`open("x")`); script-level path checks reject existing diagnostic destinations before proceeding. Tests verify map values against Anomalib outputs, combined-map equality, defensive-copy behavior, missing IDs as null, strict non-finite JSON, accurate counters, and refusal to overwrite an existing synthetic artifact.

Training metadata includes an optional diagnostics snapshot and validation per-image rows when `collect_diagnostics` is enabled; separate diagnostics and loss-history files are also exported. These are separate artifact representations of the same observability data, not additional model fitting or evaluator metric calculations.

**Result: PASS for API and serialization.** CPU storage avoids retained GPU allocations; its memory is proportional to three maps for the latest prediction batch. Per-step history is O(training steps) small CPU records.

## F. Training/evaluation integration

Diagnostics propagation is configuration-driven and defaults off. Training enables the EfficientAD diagnostics flag from `collect_diagnostics`; evaluation does the same before checkpoint loading. EfficientAD-only methods are called behind explicit `isinstance(EfficientAD)` guards. `_collect` forwards IDs and records one diagnostic row per image when diagnostics are enabled. Other model predictions retain their existing signatures and paths.

The evaluator's metrics/per-image rows are produced by its validation/test collection path. `scripts/evaluate_model.py` then invokes `_save_outcome_diagnostics`, which intentionally predicts selected test samples again to render visual artifacts. It subsequently calls `export_diagnostics`. Consequently, the standalone model snapshot's `last_prediction` and `per_image` fields reflect the last rendered diagnostic prediction (which is called without `sample_ids`), not the evaluator's final test batch or all test samples. The complete evaluator rows remain in the ordinary per-image JSON and the report metrics are already computed; this does not mutate thresholds or metrics. The snapshot labels itself `last_prediction`, but the output filename does not make the narrower scope obvious.

**Non-blocking integration gap:** clarify the evaluation snapshot scope or export the model snapshot before representative visualization predictions, and include an explicit scope/source field. No production change was made because this is an audit-only phase and it does not change model predictions or metrics.

## G. End-to-end synthetic regression

The synthetic lifecycle uses a temporary Teacher state dict and generated tensors only. It validates the normal-only boundary, performs one adapter optimizer step, observes the three actual Anomalib loss tensors, collects Teacher statistics, exercises the existing synthetic normal map-calibration path, predicts and compares component/combined maps, exports diagnostics and loss JSON, saves/loads a versioned checkpoint, and verifies predictions/calibration after restore. The paired tracked/untracked test compares full model state and predictions. Separate tests reject incompatible checkpoints without state mutation and anomalous input before Teacher loading.

No real image or dataset was used. This is synthetic implementation evidence only; it does not establish real-data model quality or experimental eligibility.

## Verification results

Commands:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_efficientad_synthetic_lifecycle.py tests/test_efficientad_observability.py tests/test_efficientad_calibration.py tests/test_efficientad_checkpoint.py tests/test_efficientad_normal_only.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check src/industrialguard/models/efficientad.py src/industrialguard/evaluation/runner.py scripts/train_model.py scripts/evaluate_model.py tests/test_efficientad_synthetic_lifecycle.py tests/test_efficientad_observability.py
.\.venv\Scripts\ruff.exe format --check src/industrialguard/models/efficientad.py src/industrialguard/evaluation/runner.py scripts/train_model.py scripts/evaluate_model.py tests/test_efficientad_synthetic_lifecycle.py tests/test_efficientad_observability.py
.\.venv\Scripts\python.exe -m mypy src/industrialguard/models/efficientad.py src/industrialguard/evaluation/runner.py scripts/train_model.py scripts/evaluate_model.py
git diff --check
```

- Focused EfficientAD tests: **68 passed**.
- Full suite: **301 passed, 7 skipped**.
- Ruff format check: passed.
- Mypy: passed, 4 files checked.
- Ruff check: one pre-existing unrelated `B009` in the PaDiM diagnostics branch of `scripts/train_model.py`; no EfficientAD-specific Ruff issue was reported. It was not changed.
- `git diff --check`: passed, with only existing LF/CRLF working-copy warnings.

## Files changed in Phase 8.8E

- `tests/test_efficientad_synthetic_lifecycle.py` — one synthetic tracked/untracked full-fit invariance regression test.
- `docs/research/phase8_8e_efficientad_integration_audit.md` — this report.

Production code was not modified. All pre-existing modifications and untracked files were preserved.

## Access and Git confirmation

No DVC, Google Drive, DagsHub, remote MLflow, MPDD, MVTec, dataset archive, or remote service was accessed. No real-data training, evaluation, calibration, or benchmark was run. The tests did use synthetic tensors, one-step synthetic fitting, and synthetic internal map calibration as expressly required by the regression lifecycle.

The working tree was already dirty and contains prior Phase 8 changes. No files were staged or committed; the staging index remained empty. No push occurred.
