# Phase 12 — Validation report

Phase 12 uses MLflow 3.18.0 from the project `.venv`. Registration imported existing checkpoint/calibration pairs; it did not train, infer, calibrate, or reevaluate. API checks used the existing synthetic mock provider, and unit/API integration tests used temporary synthetic files. The 36 Phase 11 metric records copied to tracking remain marked exploratory and official-TEST-reused.

## Results

### Tracking and registry

- Registration command: `scripts/register_phase12_models.py` completed successfully; 36 versions imported, 36 MLflow metadata runs created in the isolated local experiment `IndustrialGuard-Phase12-Model-Lifecycle` (experiment ID `1`). No source training MLflow run was present, so the source MLflow run ID remains unknown/null.
- Tracking URI: `sqlite:///reports/phase12/mlflow_store/runs/mlflow/mlflow.db` (relative display; the runtime resolved it under the project root). No remote service was contacted.
- Integrity command: `scripts/validate_phase12_registry.py` passed: 36 versions and 36 checkpoint/calibration pairs verified. Checkpoint/calibration SHA-256 values are in each manifest and `reports/phase12/model_versions.json`.
- Comparison command: `scripts/compare_mlflow_runs.py` exported 36 local registration runs and included the immutable Phase 11 comparison as a historical reference. It performed no evaluation.
- MLflow artifact verification: all 36 runs contain the version manifest and historical metric JSON; parameters include model identity, version, category, profile, resolution, source device, threshold quantile/count, seed, checkpoint/calibration digests, configuration fingerprint, source execution identity, and available feature/backbone settings.

### API

Using a temporary SQLite API test app and the mock provider, actual-registry GET checks returned HTTP 200 for:

- `/api/v1/models/padim/versions` (12 versions)
- `/api/v1/models/padim/versions/1`
- `/api/v1/mlops/health` (`ok`)
- `/api/v1/models` (existing mock provider)

Focused synthetic integration tests additionally verified real-provider guard behavior: no matching registered version or modified checkpoint prevents the delegated prediction call.

### Quality checks

- Full pytest: **565 passed, 8 skipped**. Focused Phase 12 tests after the final lifecycle-guard changes: **9 passed**.
- Full mypy: **112 source files, no issues**.
- Targeted Ruff check and format check for Phase 12 files: **passed**.
- Repository-wide Ruff still reports three pre-existing findings outside this change: `scripts/manage_trust_root.py` E402, `src/industrialguard/benchmarking/performance.py` E731, and `src/industrialguard/benchmarking/phase10_dataset.py` E731.
- Repository-wide format check still reports two pre-existing files outside this change: `tests/test_efficientad_checkpoint.py` and `tests/test_padim_diagnostics.py`. No unrelated formatting was applied.
- `git diff --check`: passed (Git emitted only existing LF/CRLF notices).
- `pip check`: existing unrelated conflict: `asyncssh 2.24.1` requires `cryptography>=48.0.1`, installed version is `43.0.3`. Dependencies were not changed.
- Docker CLI and Compose are available, but Docker Engine is not reachable: permission denied on `npipe:////./pipe/docker_engine`. Container builds and Compose runtime checks were not run.

No external service, DVC, dataset archive, or checkpoint contents were accessed for training/inference. Checkpoint files were read only as byte streams for SHA-256 integrity verification. Nothing was staged, committed, or pushed.
