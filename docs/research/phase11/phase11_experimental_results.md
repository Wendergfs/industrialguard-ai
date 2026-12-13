# Phase 11 exploratory results

## Status and identity

**EXPLORATORY — NOT INDEPENDENT VALIDATION — NO LEGAL CLEARANCE CLAIM**

- Run: `phase11-exploratory-20261213T170312Z`
- Effective configuration fingerprint:
  `8dc6541c27178e720532620ff1163f7ad58fe1a85a57a51c71ff0e6b4795aeb6`
- Source commit: `90bf34f77346ed0616abd8c9d67edf656f493b87`; source worktree
  dirty: `true`; package SHA-256: unknown/not applicable to this local run.
- Archive SHA-256: `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`
- Phase 10.8 split fingerprint: `de7e04ab27c4d66add3b98f6a9c32af957541404deb79f24e7b32f776fa43068`
- Effective configuration fingerprint: see `reports/phase11/phase11_comparison.json`.
- Six categories, 458 official TEST images total; the same test set was
  previously used by Phase 10.8 for model comparison/selection. A complete
  initial pass with a detected score-space bug was retained but excluded; this
  corrected pass reran the fixed profiles without tuning.
- Calibration: normal-only TRAIN/good samples, q=0.995; no TEST samples were
  accessed during calibration. `metal_plate` has only five calibration normals.
- Device: CPU. Six fixed profiles took 1,342.30 seconds total. No peak-memory
  sampling was recorded. The run JSON notes that provenance was enriched after
  inference; no exact dirty-tree content digest was captured at run start.

## Frozen profiles

No search was conducted. The six predeclared combinations were PaDiM,
PatchCore, and a 50/50 normalized-map ensemble, each at single scale `(1.0)`
and fixed scales `(0.85, 1.0, 1.15)`. Thresholds came from the corresponding
normal-only calibration artifacts. Multi-scale mode is input scale jitter
with maps aligned to 256x256, not multi-resolution model training.

## Results

Results are macro averages over the six category-level reports. All numbers
are descriptive of this reused TEST set only.

| Model/profile | Image AUROC | Image AP | Pixel AUROC | Pixel AP | AUPRO | Dice | IoU | Mean category median latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PaDiM single | 0.756225 | 0.780327 | 0.812488 | 0.089776 | 0.474919 | 0.072290 | 0.041354 | 100.550 |
| PatchCore single | 0.431420 | 0.578920 | 0.925246 | 0.147264 | 0.727529 | 0.100351 | 0.055112 | 54.878 |
| Ensemble single | 0.756542 | 0.780281 | 0.849192 | 0.094646 | 0.533404 | 0.073766 | 0.042262 | 177.767 |
| PaDiM multi-scale | 0.757717 | 0.784476 | 0.804636 | 0.088878 | 0.464063 | 0.074137 | 0.042327 | 343.356 |
| PatchCore multi-scale | 0.378675 | 0.553980 | 0.922073 | 0.144736 | 0.716526 | 0.093781 | 0.051270 | 100.527 |
| Ensemble multi-scale | 0.757642 | 0.784426 | 0.849774 | 0.094634 | 0.531325 | 0.075984 | 0.043463 | 458.560 |

The corrected PaDiM/PatchCore single-scale metrics, including pixel confusion
counts and overlap metrics, match their Phase 10.8 results to floating-point
tolerance. The API output map and region threshold are now both in the same
category-calibrated z-score space. Phase 10.8 files were not modified.

## Interpretation limits

- The dataset is not an independent holdout; do not claim improved
  generalization or use these figures as an unbiased final model selection.
- Equal fusion weights and scales were fixed before this evaluation. The small
  differences do not establish a statistically reliable improvement.
- Macro pixel metrics are strongly category-dependent; inspect the full
  category-level JSON before drawing conclusions.
- Dice/IoU and region decisions depend on fixed q=0.995 normal-only pixel
  thresholds; they were not tuned on TEST.
- Latencies are CPU provider timings with the first lazy-loading call reported
  separately per category; warm medians exclude that first call. They are not
  production service SLOs. No peak memory/VRAM measurement was captured.
- `UNCERTAIN`, region maximum scores, and normalized scores are not calibrated
  probabilities.
- MPDD provenance/license uncertainties remain; no redistribution or
  commercial-use rights are claimed.

## Artifacts

- Detailed machine-readable results and per-sample scores:
  `reports/phase11/phase11_comparison.json`
- Category/profile table:
  `reports/phase11/phase11_comparison.csv`
- Normal-only calibration files and index:
  `reports/phase11/calibration/v2/`
- First invalid raw-map-space attempt retained for audit:
  `reports/phase11/phase11_comparison_pre_fix_invalid_raw_map.json` and `.csv`.
  These files must not be used as Phase 11 results.
