# Phase 12 — MLflow tracking architecture

## Tracking boundary

Phase 12 uses MLflow 3.18.0 from the project `.venv` and explicitly selects the existing local backend helper with `backend="local"`. Its SQLite store is isolated under `reports/phase12/mlflow_store/runs/mlflow/mlflow.db`; the older Phase 4/8 store is not selected or migrated. No remote tracking URI, credentials, DagsHub client, or remote service is used. MLflow errors are surfaced; the implementation has no implicit backend fallback.

The experiment is `IndustrialGuard-Phase12-Model-Lifecycle`. Each MLflow run represents importing and verifying one already existing inference version, not a new training run. It logs model/version/category/profile, image size, calibration quantile/count, seed, checkpoint/calibration hashes, configuration fingerprint, the source execution identity, and only numeric metrics already present in the Phase 11 comparison. A JSON manifest and a copy of the already recorded metrics are logged as small artifacts. Large checkpoints are referenced by verified SHA-256 and are not duplicated into MLflow artifacts.

Phase 10.8 had no recoverable MLflow run ID. Accordingly, `source_mlflow_run_id` is null/unknown; Phase 10 and Phase 11 execution IDs are recorded separately. Existing Phase 11 official-TEST metrics are marked exploratory and explicitly not independent validation.

## Reproducible commands

```powershell
& '.\.venv\Scripts\python.exe' scripts\register_phase12_models.py
& '.\.venv\Scripts\python.exe' scripts\validate_phase12_registry.py
& '.\.venv\Scripts\python.exe' scripts\compare_mlflow_runs.py
```

Use `--no-mlflow` for the filesystem manifest registry only. It does not conceal tracking failures in the normal command.

## Configuration and limitations

`configs/mlops/phase12.yaml` is the checked-in policy example. Local tracking is the only Phase 12 API backend implemented; remote DagsHub tracking is intentionally not enabled here. The filesystem registry is the authoritative artifact resolver. MLflow serves tracking and metadata, not a duplicate of the multi-gigabyte checkpoint set. Registration is immutable and never retrains models.
