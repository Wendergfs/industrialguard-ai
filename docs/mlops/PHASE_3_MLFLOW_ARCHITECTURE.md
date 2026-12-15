# Phase 3 — Synthetic MLflow architecture

## Scope and status

Phase 3 is a synthetic-only tracking and registry path. The DVC stage
`phase3_synthetic_baselines` fits PaDiM and PatchCore using the exact same
Phase 2 generated train/calibration/test manifests. The stage's DagsHub logging
parameter is `phase3.tracking.enabled`, which defaults to `false`. No local
tracking fallback exists. MPDD and MVTec remain outside this pipeline and their
governance state is unchanged.

The run path is:

1. `SyntheticExperimentScope.from_manifests` binds generated sample IDs, roles
   and tensor hashes.
2. `SyntheticBenchmarkRunner.fit` fits only normal synthetic TRAIN records and
   validates normal CALIBRATION records.
3. `SyntheticBenchmarkRunner.run` freezes thresholds from normal calibration
   scores before it evaluates the synthetic TEST fixture.
4. The stage writes isolated checkpoints, metrics, effective model config and
   reproducibility metadata under `.cache/phase3_synthetic/<model>/`.
5. Only an explicit `phase3.tracking.enabled: true` invokes the existing
   DagsHub-only backend. It logs one run per model and registers versions under
   the isolated names `industrialguard-padim-synthetic-phase3` and
   `industrialguard-patchcore-synthetic-phase3`.

## Tracking and registry boundaries

`industrialguard.mlops.tracking.configure_mlflow_backend` remains the only
backend configuration. The Phase 3 wrapper selects the distinct experiment
`IndustrialGuard-Phase3-Synthetic-Baselines`; remote creation is disabled
unless `phase3.tracking.initialize_remote_experiment` is explicitly set true.
Authentication and the server-managed artifact URI are validated by that
existing implementation. Any error stops the operation; no SQLite or local
fallback is attempted.

Phase 12 historical registration helpers and `DagsHubModelRegistry` are not
used. The Phase 3 registry adapter accepts only the two Phase 3 names and tags
both model and version as `SYNTHETIC` / `experimental_synthetic`, with
`production_candidate=false`. A registry version references its exact MLflow
source run and the SHA-256 of its checkpoint.

## Traceability

Each run records the generated dataset fingerprint, prepared-data fingerprint,
effective model/configuration fingerprint, DVC lock digest observed when the
stage runs, and a pipeline fingerprint over parameters, `dvc.yaml`, and both
synthetic manifests. The lock digest is explicitly a pre-stage observation;
the current stage cannot embed its own final DVC lock hash without a circular
dependency. The exported result also retains the benchmark runner's seed,
threshold provenance, sample counts and environment fields.

PaDiM and PatchCore use random ResNet18 weights (`pretrained=false`) so neither
model downloads weights. Their fit is a statistics/memory-bank fit, not a
gradient optimizer schedule. Optimizer, learning rate and epoch count are
therefore logged as `not_applicable`, not invented values.

## Reproducibility and limits

All generated artifacts are under ignored `.cache/`; they are reproducible
pipeline outputs, not Git source. Do not push DVC data as part of Phase 3.
Repeated explicit remote execution creates new MLflow runs and model versions;
inspect the target synthetic namespace before deliberately rerunning it.
Synthetic scores are engineering fixtures and are not evidence of industrial
performance or a basis for production model selection.
