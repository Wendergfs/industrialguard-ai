# Phase 15.2 — DagsHub MLflow tracking and Model Registry

## Status

The application code selects DagsHub as the only active MLflow tracking and registry backend. This repository state has **not** been authenticated to DagsHub from the automated execution environment: the four required environment values were absent and the `dagshub` client was not installed there. Consequently remote permissions, artifact transfer, registry operations, historical migration, and UI visibility remain unverified. Do not interpret local mock tests as remote validation.

Local training and inference computation remain local. Experiments, parameters, metrics, tags, MLflow artifacts, and registry version metadata are sent to `https://dagshub.com/Wendergfs/industrialguard-ai.mlflow`. If the remote service is unavailable or authorization fails, calls fail closed; the project does not select SQLite, `mlruns`, or the filesystem model registry as a fallback. Existing SQLite databases and the filesystem Phase 12 model manifests are preserved as historical archives/source inputs, not active authorities.

## Per-user credentials

Each owner/collaborator must use their own DagsHub account and a token with permission to write to the repository. Create a personal access token in that user's DagsHub account settings and grant repository access through the existing team membership. Do not share one person's token with other team members.

Set these values in the environment of the process that runs IndustrialGuard. Never put a token in source code, notebooks, a frontend/Vite variable, a command argument, screenshots, or logs:

```text
INDUSTRIALGUARD_MLFLOW_BACKEND=dagshub
MLFLOW_TRACKING_URI=https://dagshub.com/Wendergfs/industrialguard-ai.mlflow
MLFLOW_TRACKING_USERNAME=<that user's DagsHub username>
MLFLOW_TRACKING_PASSWORD=<that user's personal access token>
```

On Windows, prefer a managed secret store or an ignored local `.env` file with restrictive ACLs. For Docker Compose, set the two credential variables in the local Compose environment; the Compose service definition passes them only to `backend`. The frontend, migration service, and PostgreSQL container do not receive them. `.env.example` contains blank placeholders only. Do not use `docker compose config` in a shared terminal or paste its output because Compose may render interpolated secret values.

In Colab, add `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN` under **Secrets**, grant notebook access, and let the notebook read them with `google.colab.userdata`. Each collaborator configures their own Secrets. The notebook must not print the returned values.

## Install and check

In a project environment, install the tracking extra (or the API extra for the backend) without installing globally:

```powershell
python -m pip install -e ".[tracking]"
python -m pip check
```

For the API runtime, use `python -m pip install -e ".[api]"`; that extra now includes the same constrained MLflow/DagsHub client requirements.

For the API image, dependency pins live in `requirements-api-docker.txt`. Resolve and validate lock updates in CI before changing the pinned runtime set. This phase did not install dependencies or build Docker images in the local environment.

The runner explicitly configures the shared benchmark experiment before run creation:

```powershell
python scripts/run_benchmark.py --dataset mpdd --model padim --category bracket_black --seed 42 --device cuda
```

Run only after the separate dataset/governance authorization is valid. A failed remote preflight aborts the command before it silently changes backend. DVC remains an independent data-versioning service; this change does not configure or contact the DVC remote.

## Explicit smoke test

After credentials are configured, one operator may run:

```powershell
python scripts/smoke_test_dagshub_mlflow.py
```

The script uses the dedicated `industrialguard-ai-remote-smoke-test` experiment, creates it only if absent, refuses to create a second run with the same smoke name, logs one synthetic parameter, one metric, one tag and one tiny synthetic text artifact, retrieves the run/artifact, and compares SHA-256. It does not use datasets, checkpoints, or benchmark runs. The operator must separately confirm the run is visible in the DagsHub UI; the script cannot prove browser visibility.

## Historical Phase 12 model migration

The local registry contains historical metadata for 36 imported versions (12 each for PaDiM, PatchCore and ensemble). A prior local audit found 48 referenced checkpoint files and 36 calibration files, all present with hashes matching their manifests. This is local evidence only; it does not establish remote state.

After the remote smoke test passes, perform a read-only DagsHub inventory first. Then run the migration only with an owner-approved write token:

```powershell
python scripts/register_phase12_models.py --project-root . --initialize-remote-experiment
```

Omit `--initialize-remote-experiment` if the `IndustrialGuard-Phase12-Model-Lifecycle` experiment already exists. The script verifies local source hashes, checks remote version slots and identities before creating runs, uploads only referenced checkpoint/calibration files and manifest/metrics metadata, marks imported runs with `training_executed=false`, and registers versions without claiming that training occurred. It refuses conflicting version numbering and never edits existing Phase 12 manifests/reports. Its new report path is `reports/experiments/phase15_2/registry_migration_report.json`; it refuses to overwrite that path. This migration has not run in this phase.

The API treats remote DagsHub model-version metadata as authoritative. For current Phase 11 inference, the checkpoint/calibration payloads remain a deployment-local read-only cache mounted using `docker-compose.models.yml`; every request resolves the remote manifest and verifies the exact local payload hashes before prediction. A missing remote registry entry, unavailable DagsHub service, missing mount, or hash mismatch fails closed. The API does not load model versions from the filesystem registry. Version numbers are used; aliases are not required by the current API.

## Validation boundary and remaining work

Unit tests use fake MLflow clients and synthetic files. A successful local SQLite test fixture validates only MLflow mechanics, not the project backend. Before declaring this integration complete, an authorized operator must:

1. Configure their own write token without sharing or logging it.
2. Run `python scripts/smoke_test_dagshub_mlflow.py` and confirm the synthetic run and artifact in the UI.
3. Inspect remote model-version state read-only and review any version conflicts.
4. Run the migration once, then verify all 36 remote versions, artifact paths and SHA-256 values with a new non-overwriting audit report.
5. Validate API startup and a permitted real-model inference using the DagsHub registry and read-only artifact mounts.

Until those checks are performed, the integration is **CONDITIONAL**: code-level routing and synthetic local tests can pass, but remote authentication, uploads, registry migration, API integration and UI visibility are not verified.
