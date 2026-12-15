# Phase 15.2 — Implementation and validation report

**Verdict: CONDITIONAL PASS — code-level routing and synthetic validation pass; remote authentication, write access, artifact transfer, registry migration, Docker build/runtime, and UI visibility are BLOCKED pending owner credentials and remote execution.**

## Architecture before and after

Before this phase, benchmark tracking defaulted to per-machine SQLite (`runs/mlflow/mlflow.db`); Phase 12 model imports explicitly selected local MLflow; the API rejected DagsHub configuration and used `FilesystemModelRegistry` as its active model-version authority; Compose set `INDUSTRIALGUARD_MLFLOW_BACKEND=local` and mounted an MLflow data volume.

Now `configure_mlflow_backend` requires the exact HTTPS DagsHub endpoint and a username/token pair, uses the official DagsHub initializer once per process, and validates the selected experiment's `mlflow-artifacts:/` URI before run creation. Local MLflow configuration raises an error. The benchmark CLI accepts only DagsHub. The API uses DagsHub model-version metadata as its runtime authority; deployment checkpoint/calibration files remain a read-only local payload cache whose SHA-256 values are checked against the remote manifest. The filesystem registry is only a test fixture or historical source/verifier, not a runtime fallback. SQLite files and prior reports were not deleted or modified by a migration.

## Files changed for Phase 15.2

- Tracking and registry: `src/industrialguard/mlops/tracking.py`, `model_tracking.py`, new `dagshub_registry.py`.
- API: `src/industrialguard/api/config.py`, `main.py`, `inference/lifecycle_guard.py`, `routes/models.py`, `routes/health.py`.
- Migration/validation/smoke commands: `scripts/run_benchmark.py`, `register_phase12_models.py`, `validate_phase12_registry.py`, new `smoke_test_dagshub_mlflow.py`.
- Dependencies and containers: `pyproject.toml`, `requirements-api-docker.txt`, `Dockerfile.backend`, `docker-compose.yml`, `docker-compose.models.yml`, `.env.example`.
- Tests: `tests/test_mlflow_backend.py`, `test_mlops_foundation.py`, `test_model_tracking.py`, `test_api_backend.py`, `test_api_model_lifecycle.py`, `test_governance_colab_notebook.py`, new `test_dagshub_registry.py`, `test_dagshub_smoke.py`.
- Docs/notebook source: `README.md`, Phase 8 Colab/tracking guides, Phase 15 deployment/storage/architecture guides, both Colab tracking code cells. Existing notebook outputs and execution counts were retained; they still show historical local runs and are not evidence of remote execution.
- New guides/reports: `PHASE15_2_DAGSHUB_MLFLOW.md` and this report.

The Phase 8 notebook's source ZIP name was corrected to the already present `industrialguard_colab_phase852.zip`; its outputs and execution counts were not cleared or regenerated. The older `phase98` filename did not exist in the project root.

The worktree already contained unrelated dirty and untracked Phase 9–12 notebooks, reports, and tests before Phase 15.2. They remain unstaged and preserved. No Git staging, commit, push, reset, clean, or history rewrite was performed.

## Dependency and configuration

The MLOps extra declares `dagshub>=0.7.3,<0.8`; the API container declares `dagshub==0.7.3` and `mlflow==3.18.0`. Dependencies were not installed or resolved in this task. The active environment has MLflow 3.18.0 but no installed `dagshub` package. The documented install is `python -m pip install -e ".[mlops]"`; Docker pins require a subsequent image build to verify the actual dependency resolution.

The only accepted tracking URI is `https://dagshub.com/Wendergfs/industrialguard-ai.mlflow`. Compose passes its username/password variables only to the backend container. They were not configured in this execution environment. The frontend receives no tracking credentials. The Compose MLflow volume reference was removed, but no Docker volume or local database was deleted.

## Migration of 36 historical model versions

A prior local inventory audit found 36 manifests (12 each for PaDiM, PatchCore, ensemble), 48 referenced checkpoint files and 36 calibration files present, with no recorded hash mismatches. This phase did not re-open checkpoints or re-run that inventory. The migration command was not executed because credentials were absent and the DagsHub client was not installed.

The revised migration is idempotent by registry key and artifact hashes, performs a remote version-slot preflight for all three model names before creating runs, uploads only manifest-referenced checkpoints/calibrations and metadata, downloads each uploaded object to temporary storage for SHA-256 verification, registers version numbers without training claims, and reads each remote version back before writing a new report. It does not rewrite local Phase 12 manifests or existing summary reports. The migration output defaults to a new non-overwriting Phase 15.2 report path. Remote state and whether all 36 versions can retain their exact version numbers are unknown until authenticated read-only inventory and migration.

The dedicated optional smoke command is `python scripts/smoke_test_dagshub_mlflow.py`. It targets one clearly named synthetic experiment/run, refuses a duplicate named run, logs a tiny synthetic text artifact, retrieves the run and artifact, and checks SHA-256. It has **not** been run against DagsHub. The DagsHub UI cannot be verified by this execution process.

## Verification performed

- Targeted tests: **53 passed** across MLflow backend, model tracking, DagsHub registry, smoke helper, API settings and API registry routes.
- Full suite: **586 passed, 8 skipped**.
- Ruff check: **passed** for `src/`, `scripts/`, and `tests/`.
- Ruff format check: **passed**, 172 files already formatted after the last formatting adjustment.
- Mypy: **passed**, 121 source files.
- `git diff --check`: **passed**; Git emitted line-ending normalization notices only.
- `pip check`: **failed on the existing environment conflict**: `asyncssh 2.24.1` requires `cryptography>=48.0.1`, but `cryptography 43.0.3` is installed. No versions were changed. This environment does not contain the newly declared DagsHub dependency, so local dependency compatibility for it is not established.
- No training, evaluation, benchmark, DVC operation, dataset/checkpoint access, DagsHub connection, experiment, or run creation occurred.
- No Docker build or Compose runtime test occurred.

The full test run includes one isolated SQLite MLflow fixture test only; that is local test scaffolding and not a configured project fallback.

## Remaining required actions

1. Install the documented MLOps dependency in the project's virtual environment and resolve the existing `pip check` cryptography conflict separately with a reviewed dependency plan.
2. Configure an owner's DagsHub token outside Git and run the synthetic remote smoke script; verify the run/artifact in the DagsHub UI.
3. Inspect remote registry state read-only before any write. If clear, run the historical migration once and verify all 36 versions, run identities, artifact URIs and hashes. Do not claim migration complete before this read-back.
4. Build and start Compose with the backend-only secrets configured; verify DagsHub health, the remote registry API, and a permitted real-model inference backed by read-only artifact mounts.
5. Review current Git changes, including previously dirty work, before any separately authorized commit or push.

Until those actions pass, the Phase 15.2 remote integration is **not fully validated** and no historical model version is claimed to have been migrated.
