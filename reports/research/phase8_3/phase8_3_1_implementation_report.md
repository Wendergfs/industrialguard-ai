# Phase 8.3.1 — Regression Tests and Diagnostic Instrumentation

## Scope and preserved state

This engineering-hardening pass added synthetic regression coverage and optional PaDiM diagnostics. No real dataset was opened, no benchmark was run, no historical result or baseline archive was changed, and no MLflow or DVC operation was performed. The existing Phase 8.1/8.2 working-tree changes were preserved. The historical source ZIP and `reports/experiments/phase8/padim/mpdd/bracket_black/phase8-baseline-export.zip` were not rewritten.

## Files changed for this phase

- `src/industrialguard/data/discovery.py` — ambiguous duplicate semantic mask keys now fail closed, and missing/ambiguous anomalous image-to-mask pairs are reported.
- `src/industrialguard/data/torch_dataset.py` — preserves mask mode until the shared mask transform applies the established alpha/binarization semantics; rejects source image/mask dimension mismatch before paired resizing.
- `src/industrialguard/models/padim.py` — adds opt-in scalar diagnostics (disabled by default).
- `src/industrialguard/evaluation/runner.py` — attaches optional per-image diagnostic summaries to output rows without changing score or metric calculations.
- `scripts/train_model.py`, `scripts/evaluate_model.py` — expose opt-in diagnostics through `collect_diagnostics: true`; defaults remain unchanged.
- `tests/test_torch_data_pipeline.py` — synthetic mode conversion, mask semantics, geometry, pairing, duplicate-key, and missing-pair coverage.
- `tests/test_padim_diagnostics.py` — synthetic backbone, Gaussian, jitter, map, smoothing, score, diagnostic parity, and checkpoint regression tests.
- `tests/test_models.py` — known AUROC/AP and segmentation confusion/undefined metric fixtures.
- `tests/test_evaluation_calibration.py` — validation-only threshold ordering, test-label invariance, and diagnostic metric parity.
- `scripts/package_colab.py` — deterministic source-package builder for future Colab ZIPs; does not alter any existing ZIP.
- `tests/test_colab_package.py` — archive inclusion/exclusion, output clearing, absolute personal path rejection, and no-overwrite tests.
- `docs/research/phase8_colab_execution.md`, `README.md` — document safe future package generation and use non-personal path placeholders.
- This report.

Other pre-existing modified files in the repository were not part of this phase's edits and remain preserved.

## Existing coverage reused

The Phase 8.3 review found existing coverage for archive discovery, normal-only train/validation splitting and test laziness (`test_torch_data_pipeline.py`); explicit mask alpha, dimensions and binary values (`test_validation_manifest.py`); basic PaDiM fit/predict/checkpoint behavior, ranking and AUPRO metrics (`test_models.py`, `test_threshold_calibration.py`); and the supervised calibration gate plus validation-before-test ordering (`test_evaluation_calibration.py`). New tests extend these cases rather than restating their basic assertions.

## New regression coverage

- Image conversion from grayscale/RGBA to RGB; grayscale and RGBA masks; alpha semantics; nonzero binary conversion and nearest-neighbor resize.
- Source image/mask size mismatch rejection and paired geometric flip alignment.
- Mask matching by category, defect directory, and stem; ambiguous duplicate keys and missing pairs.
- ResNet18 layer names, channels and resolutions at two input sizes, without pretrained weights or downloads; feature concatenation order/alignment; seeded channel projection.
- Unbiased per-location covariance and means against deterministic tensor values; regularization positive definiteness; forced Cholesky failure and jitter retry; finite nonnegative distances.
- Anomaly map channel/spatial ordering, bilinear alignment, Gaussian smoothing, max image score and exact checkpoint round-trip.
- Known AUROC/AP, pixel confusion counts and segmentation metrics, empty-mask behavior and undefined one-class outputs.
- Calibration loader assertions that normal validation scores are used before test access; changing test labels cannot change the selected threshold; diagnostics do not change synthetic evaluation metrics.
- Portable ZIP checks that inventories are present, local audit summaries/caches are excluded, generated notebook outputs are cleared in the archive, personal absolute paths are rejected without echoing them, and existing output archives are not overwritten by default.

## Diagnostic fields

When enabled for PaDiM, the lightweight JSON-compatible diagnostics capture:

- Input and backbone feature-map shapes, selected feature-channel indices and selection seed.
- Training sample count, Gaussian location count, feature dimension, covariance epsilon, pre-regularization diagonal min/mean/max, regularization min/mean/max, jitter attempt count/total, and minimum Cholesky diagonal.
- Per-image feature-map shape, anomaly-map min/max/mean/population standard deviation, and image score.

The evaluation report contains per-image summaries. Training metadata contains fit and validation summaries. No feature tensors, covariance tensors, or full maps are serialized by this instrumentation. Diagnostics default to disabled and are excluded from prediction calculations.

## Portable Colab package procedure

From the repository root:

```powershell
python scripts/package_colab.py --output industrialguard_colab_phase8_portable.zip
```

The builder packages `src/`, `scripts/`, `configs/`, `docs/research/`, the Phase 8 notebook, project metadata, README and the two dataset inventory CSVs consumed by the runner. It excludes local dataset audit summaries (which can contain absolute archive paths), generated reports, datasets, model/cache/run artifacts, VCS state and Python caches. Notebook execution outputs and execution counts are removed from the packaged copy only. Text inputs are checked for personal Windows or Unix home paths. ZIP entries use sorted paths and fixed timestamps; the archive is CRC-validated before publication. Existing destination files are preserved unless `--overwrite` is explicitly supplied.

The builder was exercised against temporary synthetic project trees. It did not regenerate the historical Phase 8 ZIP or upload an archive. The actual project inputs were also checked read-only for path leakage (53 selected files passed).

## Scientific invariants

- PaDiM fit continues to reject anomalous training labels; normal-only threshold selection remains unchanged.
- Test loading remains deferred until after validation threshold calculation; synthetic regression tests assert the order and demonstrate test-label invariance.
- No F1 calibration path, threshold default, model hyperparameter, Phase 8 benchmark default, or historical result was changed.
- Added diagnostics are opt-in and parity-tested against diagnostic-disabled model outputs and evaluation metrics.
- All execution involving fitting, prediction, and metrics in this phase used small synthetic in-memory tensors/images only.

## Validation results

- Focused synthetic tests before final additions: 38 passed.
- Final complete suite: **140 passed, 8 skipped**.
- Ruff: **passed** (`D:\py\Scripts\ruff.exe check src/ scripts/ tests/`).
- Ruff format: **passed** (`D:\py\Scripts\ruff.exe format --check src/ scripts/ tests/`).
- Mypy: **passed**, 38 source files checked.
- `git diff --check`: **passed** (Git emitted only its existing LF-to-CRLF working-copy notices).

The skips are existing optional/dependency-dependent tests. Pytest reported 13 third-party `langsmith` deprecation warnings; no project test failed.

## Remaining limitations and next step

- The ResNet feature test deliberately uses random initialization (`pretrained=False`), so it verifies architecture and feature geometry, not pretrained checkpoint availability or GPU behavior.
- No dataset-specific image contents, real masks, or external holdout provenance were examined in this phase.
- Diagnostic covariance summaries do not persist raw covariance matrices, by design.
- A future generated ZIP still requires human inspection before upload; this task did not create or upload one.

Recommended Phase 8.3.2: run the documented non-training Colab preflight using a freshly generated, reviewed source package and the already approved data/inventory setup. Keep training and optimization as separate explicitly authorized work.
