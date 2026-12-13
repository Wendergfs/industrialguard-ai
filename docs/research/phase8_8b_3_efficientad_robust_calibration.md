# Phase 8.8B.3 — EfficientAD Robust Calibration and Quantile Validation

## Decision

**PASS: synthetic calibration behavior is robust and reproducible.** This validates the internal EfficientAD map normalizers with synthetic tensors only. It does not authorize real-data training, calibration, evaluation, or benchmarking.

## Root cause and calibration data flow

EfficientAD maintains two internal pixel-map normalizers in Anomalib: the Student-Teacher map and the Student-Autoencoder map. `_set_map_quantiles` previously flattened each validation map and immediately wrote its 0.90 and 0.995 quantiles into four buffers. It did not validate empty maps, dimensions, finiteness, degenerate ranges, minimum sample count, or the entire validation set's normal-only status before committing values.

The Phase 8.8B.1 label contract is reused: calibration records must be mapping batches with integer `label` tensors (`0=normal`, `1=anomalous`). A complete preflight pass rejects missing, malformed, mixed, or anomalous labels before map computation; each batch is checked again during the calibration pass. One-shot loaders fail closed. The number of records must match across passes.

These internal quantiles normalize the two anomaly-map components. They are **not** the external image/pixel decision thresholds chosen by the evaluation pipeline. This change does not read anomaly labels to optimize detection and does not alter external thresholds.

## Numerical validation policy

- Require at least **two normal validation images**. One image cannot establish variation across normal samples. Empty and one-image loaders fail.
- Each component map must be floating, finite, non-empty `N x 1 x H x W`, batch-aligned, spatially aligned to its input images, and spatially consistent across batches.
- Quantile parameters must be finite numeric values satisfying `0 <= lower < upper <= 1`. Minimum sample count must be an integer of at least two. Existing quantile defaults remain **0.90** and **0.995**, using PyTorch `linear` interpolation.
- Quantile results must be finite. Constant values, equal selected quantiles, and near-zero ranges are rejected; no fallback is substituted.
- For float32 map values, accept a component only when `upper - lower > float32_epsilon * max(1, abs(lower), abs(upper))`. This is one float32 representable step at the magnitude scale, with a floor scale of one. It prevents unstable normalization when the selected range is indistinguishable at float32 precision.
- Both components are fully validated before any quantile buffer or calibration metadata is changed. A failure in either branch leaves the previous calibration state intact.
- Exact global quantiles require retaining flattened maps. Values are accumulated on CPU to avoid retaining the whole validation set on GPU; host memory still scales with the number of validation pixels.

## Calibration fingerprint and checkpoint integration

Calibration metadata records the method, quantile probabilities, interpolation, minimum and observed image counts, SHA-256 fingerprint, tolerance rule, per-component tolerances, and both computed quantile pairs. The fingerprint hashes canonical little-endian float32 map bytes in sample order and component order. It remains stable when the same ordered samples are grouped into different batches; reordering samples changes it. It contains no images, labels, paths, or credentials.

The Phase 8.8B.2 checkpoint envelope and format version remain unchanged. The required `map_calibration` metadata is added to the checkpoint configuration. Save/load validate it against the four stored Anomalib quantile tensors. Loading restores the recorded calibration as-is and never recalibrates. The B.8.2 versionless-checkpoint policy remains fail-closed: all inference and calibration metadata must be explicit. Earlier version-1 or versionless checkpoints without complete calibration metadata are rejected because they cannot establish calibration sample count or fingerprint; no missing value is invented.

## Tests and verification

New synthetic coverage in `tests/test_efficientad_calibration.py` verifies both map components, exact quantile computation, deterministic fingerprints, invariance to batch grouping, empty/malformed/non-finite maps, all three infinity/NaN cases, constant and equal-quantile maps, near-zero ranges, invalid quantile parameters, insufficient samples, anomalous/mixed/missing labels, and atomic state on rejection.

`tests/test_efficientad_checkpoint.py` verifies calibration metadata/quantiles survive checkpoint save/load and prediction outputs remain equivalent. `tests/test_efficientad_normal_only.py` remains covered.

Commands and results:

- `python -m pytest tests/test_efficientad_calibration.py tests/test_efficientad_checkpoint.py tests/test_efficientad_normal_only.py -q`: **61 passed**.
- `python -m pytest -q`: **294 passed, 7 skipped**.
- Ruff check on affected files: **passed**.
- Ruff format check on affected files: **passed**.
- Mypy on `src/industrialguard/models/efficientad.py`: **passed**.
- `git diff --check`: **passed**; Git printed only working-copy LF/CRLF notices for pre-existing modified files.

No real data, remote services, DVC, Google Drive, DagsHub, model training, real-image evaluation, real-data calibration, or benchmark was used. Synthetic prediction-equivalence tests only used generated tensors.

## Files changed and working tree

Changed for this phase:

- `src/industrialguard/models/efficientad.py` (already modified by Phase 8.8B.1/B.2; extended while preserving those safeguards).
- `tests/test_efficientad_calibration.py` (new).
- `tests/test_efficientad_checkpoint.py` (extended for calibration-state persistence and rejection).
- `docs/research/phase8_8b_3_efficientad_robust_calibration.md` (new).

Other pre-existing modified and untracked files remain untouched. No files were staged, committed, or pushed.

## Limitations

- The fingerprint identifies the ordered model-output maps, not source sample IDs or archive identities; dataset provenance remains the manifest pipeline's responsibility.
- The two-pass validation requires an immutable, re-iterable loader. If its sample count changes, calibration fails; same-count content changes cannot be identified without sample IDs in the current batch API.
- Two images and a numerically valid range are minimum correctness checks, not proof that the normal validation population is representative.
- Checkpoints created before calibration metadata was added are rejected unless their calibration provenance can be independently established and explicitly migrated. No historical checkpoint or result was modified.
