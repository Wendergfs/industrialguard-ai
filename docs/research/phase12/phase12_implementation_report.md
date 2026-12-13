# Phase 12 — MLOps integration and lifecycle

## Implementation

Phase 12 adds an integrity-checked immutable filesystem registry (`model_lifecycle.py`), explicit isolated local MLflow tracking (`model_tracking.py`), a registration/validation/comparison command set, and FastAPI lifecycle/health routes. The existing Phase 11 inference provider selection and mock default are preserved. Phase 12 does not invoke model fitting or prediction.

Registration is an import of existing artifacts: 12 PaDiM, 12 PatchCore, and 12 ensemble model/category/profile versions. Each version binds the relevant checkpoint hash(es) to a category- and scale-matched calibration digest. MLflow run IDs represent registration metadata runs only. The original Phase 10 execution identity is preserved; the unavailable source MLflow run ID remains null.

## Data and scientific provenance

Metrics are copied from the existing Phase 11 comparison records; no metric is computed in this phase. They describe exploratory use of the official TEST set already used for Phase 10.8 model selection and are not independent post-selection validation. The import is not a governance, licensing, commercial-use, or production approval.

## Files

- `src/industrialguard/mlops/model_lifecycle.py`
- `src/industrialguard/mlops/model_tracking.py`
- `src/industrialguard/api/config.py`, `main.py`, `routes/models.py`, `routes/health.py`, `schemas/model.py`
- `scripts/register_phase12_models.py`
- `scripts/validate_phase12_registry.py`
- `scripts/compare_mlflow_runs.py`
- `configs/mlops/phase12.yaml`, `phase12.env.example`
- Phase 12 tests under `tests/test_model_*.py` and `tests/test_api_model_lifecycle.py`

See the validation report for exact executed checks. No files were staged, committed, or pushed.
