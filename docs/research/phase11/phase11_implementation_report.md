# Phase 11 implementation report

## Outcome

Phase 11 implements calibrated PaDiM/PatchCore inference and a separate
weighted ensemble; normal-only category calibration; fixed-checkpoint
multi-scale inference; connected-component localization; threshold-distance
and ensemble-disagreement uncertainty; actual anomaly-map API responses; and
frontend rendering of those responses. Phase 10.8 checkpoints and reports
remain read-only.

## Implementation

- `src/industrialguard/anomaly/calibration.py`: strict versioned JSON score
  calibration, category/global robust normalization, q-quantile thresholding,
  provenance fingerprints and no-overwrite persistence.
- `src/industrialguard/anomaly/postprocessing.py`: aligned multi-scale maps,
  weighted fusion, small-component-preserving region extraction and explicit
  non-probabilistic decisions.
- `src/industrialguard/api/inference/torch_provider.py`: lazy checkpoint
  validation/loading, bounded model cache, category selection and real model
  maps. Base-model maps are converted to the same calibrated score space as
  their pixel thresholds.
- `scripts/calibrate_phase11_models.py`: normal-only CALIBRATION inference for
  TRAIN/good archive members, fixed Phase 10 checkpoint verification, and
  single/multi-scale PaDiM, PatchCore and ensemble calibration.
- `scripts/run_phase11_exploratory_comparison.py`: explicit-owner-opt-in,
  frozen six-profile comparison on official TEST, with immutable baseline
  references and strict data/config provenance checks.
- `src/industrialguard/api/`: explicit provider selection and category-aware
  inference while preserving mock as default.
- `frontend/`: category selector, anomaly decision/uncertainty, returned map
  overlay, regions and latency.

The first validation run exposed a pixel score-space defect: base-provider
maps were still in native model units while thresholds were robust z-scores.
The provider now normalizes the maps before region thresholding and response
serialization. A synthetic regression test verifies this relationship. The
first exploratory result files are retained with `pre_fix_invalid_raw_map`
names for traceability and are explicitly not valid results.

## Calibration and execution

Calibration command:

```powershell
& '.\.venv\Scripts\python.exe' scripts\calibrate_phase11_models.py --device cpu
```

This uses only the frozen normal CALIBRATION records under physical MPDD
TRAIN/good. The current v2 calibration index records 29, 18, 11, 13, 5, and
12 normal samples for bracket_black, bracket_brown, bracket_white, connector,
metal_plate, and tubes. It records `test_accessed=false`; TEST labels and
payloads are not calibration inputs.

Run the one fixed exploratory comparison only with the explicit owner flag:

```powershell
& '.\.venv\Scripts\python.exe' scripts\run_phase11_exploratory_comparison.py --accept-owner-exploratory-use
```

Outputs are `reports/phase11/phase11_comparison.json` and `.csv`. The report
identifies official TEST reuse from Phase 10.8, carries archive/inventory/split
and effective configuration fingerprints, and stores per-sample scores and
decisions. It does not overwrite Phase 10.8 artifacts. See
`phase11_experimental_results.md` for the measured comparison and limitations.

Real inference can be selected explicitly for local API development by copying
non-secret values from `configs/inference/phase11.env.example` into local
configuration. The default provider remains the synthetic mock. Do not present
mock output as model inference.

## API and frontend

Single and batch prediction accept an optional category form field. Real
providers require a supported category and return actual model anomaly maps.
The response remains API-schema compatible; diagnostic information is nested
in the anomaly-map metadata, so no database migration is required. The UI
renders returned map data and never invents a heatmap when unavailable.

The real FastAPI path was smoke-tested locally with a generated PNG and the
real ensemble provider: HTTP 200, `synthetic=false`, and a 256x256 calibrated
map. PaDiM, PatchCore, and ensemble providers were also exercised directly on
a synthetic tensor with real Phase 10.8 checkpoints. No synthetic input was
included in dataset metrics.

## Scientific status

No training occurred in Phase 11. Calibration used only normal training
samples explicitly assigned CALIBRATION. The first TEST comparison pass
revealed the raw-map/normalized-threshold defect; that complete pass is
preserved under `pre_fix_invalid_raw_map` names and excluded. The corrected
comparison repeated the same predeclared profiles with no parameter changes.
TEST labels were used only to compute the recorded metrics. They were not used
to fit thresholds, select weights, choose scales, or revise defaults. Results
are not an independent evaluation and do not change the Phase 10.8 selection or
its artifacts.

No legal clearance is asserted. Results remain exploratory and are not
commercial authorization.

## Verification

- Full Python suite: 556 passed, 8 skipped.
- Focused Phase 11, API, and Phase 10 regression set: 41 passed, 1 skipped.
- Frontend Vitest: 13 passed; TypeScript/Vite production build passed.
- Targeted Ruff and format checks: passed.
- Mypy on 38 affected source/script modules: passed.
- `git diff --check`: passed.
- Output audit: strict JSON passed; 36 result records and 36 CSV rows; all 36
  v2 calibration files load; all 12 Phase 10.8 checkpoint SHA-256 values match
  their immutable `results.json` metadata.
- Full repository Ruff still reports 22 existing findings outside the Phase 11
  additions; full format check reports two pre-existing unrelated files.
- `pip check` remains blocked by installed `asyncssh 2.24.1` requiring
  `cryptography>=48.0.1` while the environment has `cryptography 43.0.3`. No
  dependency was changed in this phase.

No DVC, Drive, DagsHub, remote MLflow, external service, training, or checkpoint
write was used. The only dataset-driven inference was the explicitly
owner-accepted exploratory calibration on normal CALIBRATION records and the
fixed TEST comparison described above.
