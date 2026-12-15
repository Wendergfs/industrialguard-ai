# Phase 8.6.5A.1 - Frozen MVTec protocol (blocked)

Status: BLOCKED; no experiment authorization.
Split fingerprint: 9783e4f5e1bf8a2431ee4e65558e71ba8b6c842dafdfdd1d1275f0e7981f2636
Archive SHA-256: cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d
Inventory SHA-256: 7358dfde8d80c1be5d9e224710549c366d0e89ba956a24649b9a236e30617e73
Seed 42; normal calibration fraction 0.10; test algorithm sha256-stratified-half-v1.
Exact membership and content hashes are in the companion CSV.

## Roles and leakage controls

Official train/good normal records are divided by the existing deterministic
split manager into fit_normal and normal_calibration. Official test rows are
stratified by category, label and defect class; SHA-256 ranking assigns ceil
half of each stratum to proposed development, with the remainder proposed as
sealed evaluation. No test row enters training or calibration. All test rows
remain quarantined: prior local MVTec screw smoke evaluations scored four test
images each without recording IDs, and remote history is unavailable.
Proposed roles are not authorization.

The manifest binds sample IDs, archive paths, labels, classes, roles, image and
mask SHA-256 values, dimensions, split seed/algorithm, archive fingerprint and
inventory fingerprint. Unknown provenance and reviewer facts remain pending.

## Calibration and selection

Fit candidates on fit_normal only. Compute image and pixel thresholds using
normal_quantile=0.995 on normal_calibration scores only. Development labels
may select model settings, never thresholds. Primary metric: pooled pixel AP.
Tie-break by AUPRO, image AUROC, then lower inference latency. Use paired
image-level bootstrap with 1,000 resamples and seed 42. Replace a stage
baseline only if the 95% interval for pixel-AP improvement is wholly positive
and neither AUPRO nor image AUROC point estimate decreases. Execute one pass of
the matrix; stop without adaptive expansion.

## One-factor matrix

1. Resolution: 256 baseline; 384; 512.
2. Feature dimension: 50 baseline; 25; 100.
3. Gaussian sigma: 2 baseline; 0; 1.
4. Image interpolation: bilinear baseline; bicubic candidate. Masks remain
   nearest-neighbor with paired geometry. Report mask area before/after
   preprocessing; an anomalous mask becoming empty blocks localization at that
   resolution.

## Sealed access

A custodian keeps sealed images, masks and labels unavailable until the matrix,
selection, configuration and thresholds are locked and reviewed. Permit one
final evaluation against immutable fingerprints and return metrics once. Any
early access or fingerprint mismatch invalidates that result. No experiment is
authorized while history and provenance blockers remain.

MVTec is separate and cannot change the historical MPDD bracket_black
checkpoint, thresholds, metrics or artifacts. No training, inference,
evaluation or benchmark was run to prepare this protocol.
