# Phase 12 — Model registry and paired inference versions

## Version unit

One version is a tuple of model, category, inference profile, checkpoint artifact(s), and the matching Phase 11 calibration JSON. The registry lives in `reports/phase12/model_registry/<model>/<version>.json`. Versions are immutable; a second write is accepted only when its canonical serialized content is byte-identical.

Each manifest records schema version, configuration and SHA-256 fingerprint, model configuration, relative checkpoint/calibration paths and hashes, 256-pixel input resolution, quantile, calibration count, inference scales, source runtime device (`cpu` as recorded in Phase 11), software versions, seed, creation time, source Phase 10 execution ID, source Phase 11 evaluation ID, and null source MLflow run ID where none exists. Ensemble versions reference and verify both component checkpoints, and the calibration's component-calibration hashes are checked during import.

The resolver rejects path traversal, missing files, SHA-256 mismatches, mismatched category/model/scales/count/quantile, invalid fingerprints, and unsupported lifecycle designation. API responses expose hashes and provenance IDs, never filesystem paths. Checkpoint/calibration are verified together before a version resolves.

## Existing imported inventory

The registration script reads six MPDD categories, three models (PaDiM, PatchCore, ensemble), and two existing profiles (single and 0.85/1.0/1.15 multiscale), producing 36 versions. Base checkpoints are references to the exact Phase 10.8 files. Ensemble versions reference both base checkpoints. Calibration is the matching Phase 11 normal-only calibration file. No weights are copied or altered.

These artifacts remain exploratory. Phase 11 reused the official TEST partition after the Phase 10.8 comparison; model versions do not claim independent validation, governance clearance, or commercial approval.
