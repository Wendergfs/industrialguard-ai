# Phase 11 model and inference architecture

## Scope

Phase 11 wraps the completed Phase 10.8 PaDiM and PatchCore checkpoints. It does
not retrain either model and does not replace their checkpoint formats. The
ensemble is a separate inference provider that combines calibrated pixel maps.
EfficientAD is not included in this phase because the Phase 10.8 run contains
no EfficientAD checkpoint/calibration pair.

## Scoring and calibration

`industrialguard.anomaly.calibration.ScoreCalibration` stores robust location
and scale (median/MAD with IQR and constant-data fallbacks), category identity,
normal-only sample count and identity digest, archive/inventory/split
fingerprints, inference scales, and image/pixel quantile thresholds. The
normal-only q=0.995 profiles are under `reports/phase11/calibration/v2/`.
There are six category calibrations each for PaDiM, PatchCore, and ensemble,
for both `single` and `multiscale_0p85_1_1p15`. They are strict JSON and refuse
overwrite. `metal_plate` has five normal calibration samples and is flagged as
high sampling uncertainty. Normalized outputs are robust z-scores, not
probabilities.

Calibration profile identity includes the exact scales and the ensemble
configuration SHA-256. An ensemble calibration cannot be used with different
fusion weights. The default ensemble is an equal-weight mean of the two
category-normalized maps; category-specific weights can be configured without
editing model checkpoints.

## Multi-scale and localization

`predict_multiscale` resizes the input to each configured relative scale and
resizes that view back to the checkpoint input dimensions before prediction.
It averages aligned maps. This changes apparent object scale while keeping the
trained feature-map dimensions fixed; it is not multi-resolution training.
Region extraction uses 8-connected components, the calibrated pixel
threshold, and a configurable minimum area (default 1 pixel). Coordinates use
top-left origin in the 256x256 square model-input space. Region maximum scores
are calibrated anomaly scores, not confidence probabilities.

Uncertainty is based on distance from the image threshold and, for the
ensemble, disagreement between the separately calibrated model image scores.
`UNCERTAIN` is a decision label, not a probability. The legacy `is_anomaly`
boolean remains threshold-based for API compatibility.

## Provider and API

`Phase11InferenceProvider` supports `padim`, `patchcore`, and `ensemble`, loads
weights lazily, verifies each checkpoint SHA-256 against the immutable Phase
10.8 `results.json`, and retains only a bounded number of category models.
Inference is CPU-capable. `INFERENCE_PROVIDER=mock` remains the default; real
providers require an explicit setting. Each request must supply one of the six
MPDD categories. Upload processing uses the project bilinear RGB resize to
256x256, then ImageNet normalization, matching the model's Phase 10
preprocessing. Ground-truth masks are not part of inference.

The existing anomaly-map response contains the true normalized model map plus
decision, thresholds, uncertainty and region metadata. The React dashboard
uses that returned map and does not synthesize one. Region boxes are in the
documented square model-input coordinate space. API map serialization is
bounded by the existing map-size limit.

## Runtime configuration

See `configs/inference/phase11.env.example`. It contains only non-secret local
paths. Keep the existing mock default for development and tests. For deployment
using a real provider, mount the Phase 10.8 checkpoint tree and Phase 11
calibration tree read-only at the configured paths; this implementation does
not package or distribute the MPDD archive. Production database and deployment
hardening requirements remain those in the API deployment documentation.

## Limitations

- No independent anomaly-labelled holdout is available; official MPDD TEST was
  already used by Phase 10.8 to compare/select models.
- The Phase 11 TEST comparison is exploratory and cannot establish independent
  generalization or justify a model-selection claim.
- Calibration quality is limited by category sample counts, especially five
  `metal_plate` normal samples.
- Runtime results here are CPU-only. No GPU latency/VRAM result is asserted.
- No peak-memory sampling was instrumented for the Phase 11 comparison.
- Dataset provenance/licence status remains unresolved; the experiment does
  not assert legal clearance or commercial use.
