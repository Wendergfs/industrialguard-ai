# Phase 10.8 ? MPDD model selection

**Designation:** EXPLORATORY ? NOT GOVERNANCE APPROVED ? NOT FOR COMMERCIAL OR REDISTRIBUTION USE.

This is a selection made from the official MPDD TEST benchmark as explicitly authorized for model comparison. It is not an independent post-selection evaluation, test estimate, legal clearance, or production approval.

## Fixed decision rule

The runner's predeclared ordering is macro image AUROC, then macro pixel AUROC, then macro AUPRO; if tied, lower latency and smaller checkpoint win. All metrics are from the single fixed seed-42 configuration, with normal-only TRAIN-derived calibration thresholds fixed before TEST inference. No hyperparameters or thresholds were changed after observing TEST metrics.

| Model | Completed categories | Macro image AUROC | Macro pixel AUROC | Macro AUPRO | Mean median latency (ms/image) | Mean checkpoint size (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| padim | 6/6 | 0.7562 | 0.8125 | 0.4749 | 109.42 | 82.56 MiB |
| patchcore | 6/6 | 0.4314 | 0.9252 | 0.7275 | 46.58 | 43.41 MiB |

## Decision

**PaDiM is selected under the declared rule** because its macro image AUROC (0.756225) exceeds PatchCore's (0.431420). This result should not be simplified to ?PaDiM is best overall?: PatchCore leads in macro pixel AUROC (0.925246) and macro AUPRO (0.727529) and has lower mean category median latency (46.58 ms/image vs 109.42). The benchmark exposes a task trade-off.

EfficientAD is unranked because the required local Teacher checkpoint and ImageNet penalty images were absent. No downloads were attempted.

## Reproducibility references

- Run: `reports/phase10/phase10_8/runs/phase10-8-20261213T150230Z-707415a8/`
- Root summary: `reports/phase10/benchmark_results.json`
- Per-category metrics and checkpoints: `<run>/<model>/<category>/`
- Exact memberships/hashes and split seed: `<run>/split_manifest.json`
- Effective settings/dependency versions: `<run>/effective_configuration.json`
- Archive SHA-256: `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`
- Content inventory fingerprint: `65c12efa2f66bd4f5c7d3fc1c323294fe86dadf67a8c0636d695bc19cdb0da38`
- Split fingerprint: `de7e04ab27c4d66add3b98f6a9c32af957541404deb79f24e7b32f776fa43068`


## Calibration and evaluation caveats

`metal_plate` has only five held-out normal calibration images under this split, making its image q=0.995 tail threshold statistically weak. Pixel thresholds pool many pixels, but neighboring pixels are correlated and do not provide an equivalent number of independent calibration samples. TEST precision/recall/F1, Dice and IoU are thresholded at the frozen normal-only threshold; no test-label threshold tuning occurred. For `connector`, image precision is undefined where no positive predictions are emitted and is represented as null.

The winner is therefore scoped to the stated decision rule and this one CPU configuration. It is not a universal or production winner; if localization is primary, the reported comparison favors PatchCore on pixel AUROC/AUPRO, but selecting a different model after inspecting these same TEST results would still be part of the same comparison and would require a new independent evaluation set for an unbiased final estimate.
