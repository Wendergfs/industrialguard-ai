# Phase 8.7D — PatchCore Synthetic Integration Review

## Decision

**CONDITIONAL PASS** for a separately authorized synthetic integration sign-off.
The schema, sampling, script propagation, and normal finite-input prediction
paths are consistent with the Phase 8.7C policy and pass the synthetic suite.
One edge case remains: non-finite prediction values are counted but a `NaN`
can still enter per-image diagnostics, which is not valid strict JSON. Resolve
that before relying on diagnostics consumers that require standards-compliant
JSON. This review does not authorize real-data experiments.

## Scope and worktree preservation

Inspected the PatchCore model, training/evaluation/benchmark integration,
evaluation collector, model config, ignore rules, Phase 8.7C report, and
synthetic regression suite. The repository already had a dirty working tree;
all pre-existing modifications and untracked files were preserved. This task
added two synthetic tests to `tests/test_patchcore_synthetic_diagnostics.py`
and this report. Nothing was staged, committed, or pushed. No ignore rule was
changed.

## Integration findings

### Checkpoint format and compatibility

`src/industrialguard/models/patchcore.py:18` declares checkpoint schema 2.
Saving at lines 382–419 stores the canonical `backbone_name`, every
inference-affecting setting in `_PATCHCORE_CONFIG_KEYS`, fitted state, and
`feature_dim` for a fitted bank. Save-time checks reject empty/invalid fitted
banks and non-empty unfitted banks. Loading at lines 421–570 rejects unknown
versions, incomplete settings, model/config mismatches, non-float32 or
non-finite banks, bank size/dimension inconsistencies, missing fitted state,
and state-key/shape mismatches with explicit errors. The documented
`pretrained` exception is intentional: the fitted backbone weights are in the
checkpoint, and evaluation constructs with `pretrained=False` to avoid weight
downloads.

Legacy versionless checkpoints are interpreted as v1 only when their full
legacy configuration is present. The explicit old `backbone` alias is mapped
to `backbone_name`; incomplete legacy configs fail rather than being silently
filled from defaults. Synthetic tests cover accepted and rejected legacy
fixtures and malformed/unsupported checkpoints. No real checkpoint was read.

Training uses `save_checkpoint`; evaluation uses `load_state` with the
effective config and map location; benchmark orchestration separates each
attempt into its own output directory and invokes those scripts. No silent
configuration default was found in these paths. The checkpoint stores
`max_candidates` after the fit-time override, so the loader compares against
the effective sampling setting.

### Candidate sampling and coreset

`_reservoir_add` (`patchcore.py:171`) uses a local seeded `torch.Generator`,
float64 random keys, and top-k retention. It retains at most the configured
candidate limit; transient memory is bounded by the current batch plus the
retained reservoir. It does not truncate a prefix from the first batch. The
same ordered feature stream and seed reproduce selections in the same software
and device environment. Reordering the stream can change selected candidates;
the Phase 8.7C report correctly documents that limitation. Cross-version or
cross-device bitwise reproducibility is not guaranteed.

`fit` (`patchcore.py:220`) applies this collector to actual extracted feature
patches and checks supplied training labels are normal. Coreset selection
returns candidate indices, excludes already selected rows, and records the
stream indices and fingerprints when diagnostics are enabled. Tests verify
boundedness, seed/order behavior, coreset uniqueness, and coverage on synthetic
tensors.

### Diagnostics and prediction parity

Diagnostics are disabled by the constructor default (`patchcore.py:125–149`)
and by `configs/models/patchcore.yaml` (`collect_diagnostics: false`). The
benchmark CLI opt-in is resolved in `scripts/run_benchmark.py:383–430`; it is
forwarded to training at lines 987–989 and to evaluation through the written
effective config. `scripts/train_model.py:97–100, 167–170` enables the model
diagnostics only when requested, while `scripts/evaluate_model.py:167–170`
uses that same effective setting. `src/industrialguard/evaluation/runner.py`
checks that enabled diagnostics have exactly one row per predicted image and
joins the row to the evaluation sample ID. No global enabling or default
change was made.

The diagnostics contain counts, settings, scalar distributions, indices and
hashes; they do not serialize images, credentials, or environment variables.
Existing tests establish exact prediction equality with diagnostics enabled
and disabled for synthetic data. This task added a true synthetic
fit → checkpoint save → load → same-query prediction parity test, and a
benchmark config test covering the explicit flag and the false-by-default
case.

**Remaining edge case:** `_distribution` filters non-finite values and reports
their count (`patchcore.py:88–104`), and inference reports a numerical failure
count. However, the per-image `image_max_score` at lines 347–355 is converted
directly to `float`; a synthetic NaN input therefore leaves `NaN` in the
diagnostic snapshot. Python's permissive `json.dumps` accepts this extension,
but `json.dumps(..., allow_nan=False)` rejects it. Thus finite-value behavior
and repeated serialization are covered, while strict JSON safety for numerical
failures is not. Suggested correction: encode non-finite scalar diagnostics as
`null` (or a documented finite-only summary) while keeping numerical failure
counts and model predictions unchanged. Add an adversarial synthetic test.

### Configuration and Git distribution

The current `.gitignore` rule `/configs` ignores all configuration files,
including `configs/models/patchcore.yaml`. `git check-ignore -v` confirmed the
rule. Therefore `collect_diagnostics: false` and other config changes in that
file are local-only unless handled through the repository's established
configuration versioning process. No ignore rules were altered. A maintainable
option is a small, reviewed non-secret configuration overlay in a tracked
directory outside `/configs` (for example, `config-overrides/`), or an
explicitly approved tracked-config exception through the existing config
versioning policy. Keep credentials and machine-specific paths out of either
approach. Users can enable diagnostics reproducibly with
`--patchcore-diagnostics`; benchmark effective configuration records the
resulting boolean. The CLI flag is the reliable current distribution route.

## Synthetic regression results

Added tests:

- `test_synthetic_fit_checkpoint_load_preserves_predictions`: full synthetic
  fit/save/load/predict path, asserting identical score and anomaly map.
- `test_benchmark_config_propagates_patchcore_diagnostics_flag`: resolves the
  CLI opt-in and confirms diagnostics remain false without it, without
  starting a benchmark or run.

Existing coverage reused includes candidate reservoir determinism/bounds,
stream-order sensitivity, bank size and coreset coverage, nearest-neighbor
reference comparisons, anomaly-map behavior, checkpoint schema and legacy
policy, diagnostics parity, and JSON serialization for finite values.

Commands and outcomes:

| Command | Result |
|---|---|
| `& '.\.venv\Scripts\python.exe' -m pytest tests\test_patchcore_synthetic_diagnostics.py -q` | 43 passed |
| `& '.\.venv\Scripts\python.exe' -m pytest -q` | 227 passed, 7 skipped; 14 dependency deprecation warnings |
| `& '.\.venv\Scripts\ruff.exe' check src\industrialguard\models\patchcore.py tests\test_patchcore_synthetic_diagnostics.py` | Passed |
| `& '.\.venv\Scripts\ruff.exe' format --check src scripts tests` | Passed; 56 files formatted |
| `& '.\.venv\Scripts\ruff.exe' check src scripts tests` | 13 findings in existing non-PatchCore paths; details below |
| `& '.\.venv\Scripts\python.exe' -m mypy src\industrialguard\models\patchcore.py scripts\train_model.py scripts\evaluate_model.py scripts\run_benchmark.py` | Passed; 4 files |
| `git diff --check` | Passed; Git emitted pre-existing LF/CRLF normalization warnings |

Repository-wide Ruff findings: `scripts/package_colab.py` (FURB167),
`scripts/run_benchmark.py` (BLE001 in failure-report handling),
`scripts/train_model.py` (B009 in the pre-existing PaDiM diagnostics branch),
`src/industrialguard/mlops/artifact_export.py` (UP035, BLE001, TRY004),
`src/industrialguard/mlops/tracking.py` (UP035, TRY004, three BLE001), and
`tests/test_evaluation_calibration.py` (two B023). These findings are outside
PatchCore and were not modified.

## Remaining risks

- Strict JSON handling of non-finite per-image score diagnostics needs a
  targeted correction and regression test before diagnostics are consumed by
  strict downstream systems.
- Reservoir and coreset reproducibility is scoped to identical ordered inputs,
  seed, and compatible PyTorch/device RNG behavior; stream order and software
  environment must be recorded when comparing results.
- `configs/` is ignored, so local YAML modifications do not automatically
  travel with Git.
- Repository-wide Ruff findings remain as listed above.
- This was synthetic-only validation. It establishes no dataset readiness and
  does not authorize real-data training, inference, evaluation, or benchmarks.

## Safety boundary

Only synthetic tensors and temporary checkpoint/config fixtures were used.
No real datasets, images, masks, historical checkpoint/export/metrics,
DVC, Google Drive, DagsHub, remote MLflow, training script, evaluation script,
or benchmark execution were accessed. No historical artifact was modified.
