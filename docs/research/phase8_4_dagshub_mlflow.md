# Phase 8.4 — Local and shared MLflow tracking

## Backend behavior

The project keeps local tracking as the default. With no override, `scripts/run_benchmark.py` uses the project-local SQLite store at `runs/mlflow/mlflow.db` and its local `runs/mlflow/artifacts` directory. This database and artifacts are ignored by Git.

The shared backend is opt-in through either `--tracking-backend dagshub` or `INDUSTRIALGUARD_MLFLOW_BACKEND=dagshub`. It uses the fixed repository endpoint:

```text
https://dagshub.com/Wendergfs/industrialguard-ai.mlflow
```

Remote mode requires `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, and `MLFLOW_TRACKING_PASSWORD`. The URI must match the configured HTTPS endpoint exactly. Authentication values are read from the process environment and are never written into project configuration or run parameters. Do not set `MLFLOW_TRACKING_INSECURE_TLS`.

The shared experiment is `IndustrialGuard-Phase8-Multi-Category-Benchmark`. Initialization is a separate, explicit operation. After DagsHub access has been confirmed for the intended account, set its per-user credentials in the current PowerShell session and run:

```powershell
$env:INDUSTRIALGUARD_MLFLOW_BACKEND = 'dagshub'
$env:MLFLOW_TRACKING_URI = 'https://dagshub.com/Wendergfs/industrialguard-ai.mlflow'
$env:MLFLOW_TRACKING_USERNAME = '<your-DagsHub-username>'
$env:MLFLOW_TRACKING_PASSWORD = '<your-personal-token-from-a-secure-store>'
python scripts/init_mlflow_experiment.py
```

This script creates the remote experiment only if absent, verifies that its artifact location uses the DagsHub MLflow proxy URI (`mlflow-artifacts:/...`), and creates no run. It never supplies a local `file://` artifact root. The benchmark runner only selects an already existing remote experiment; it does not create one.

## Team access

Each of the three members must use their own DagsHub account and personal token. DagsHub documents that logging requires repository-contributor permissions. Confirm owner and collaborator write access in the DagsHub UI; GitHub access alone is not treated as proof of DagsHub access. Set a non-secret per-person label for run tags when desired:

```powershell
$env:INDUSTRIALGUARD_TEAM_MEMBER = 'owner'
```

Use stable labels such as `owner`, `collaborator-1`, or `collaborator-2`. Do not place a token or email address in this variable.

## Windows benchmark selection

For ordinary local/offline work, explicitly select local mode if the shell has stale DagsHub settings:

```powershell
$env:INDUSTRIALGUARD_MLFLOW_BACKEND = 'local'
Remove-Item Env:MLFLOW_TRACKING_URI -ErrorAction SilentlyContinue
Remove-Item Env:MLFLOW_TRACKING_USERNAME -ErrorAction SilentlyContinue
Remove-Item Env:MLFLOW_TRACKING_PASSWORD -ErrorAction SilentlyContinue
python scripts/run_benchmark.py --dataset mpdd --model padim --category bracket_black --tracking-backend local
```

After the shared remote experiment has been initialized, a remote invocation must opt in:

```powershell
$env:INDUSTRIALGUARD_MLFLOW_BACKEND = 'dagshub'
python scripts/run_benchmark.py --dataset mpdd --model padim --category bracket_black --tracking-backend dagshub
```

The command examples describe backend selection only; a benchmark still requires the normal dataset, GPU, model-weight, and scientific preflight conditions. No automatic remote-to-local fallback exists. If remote tracking or artifact storage is unavailable, the invocation fails rather than splitting a run across stores.

## Google Colab

The Phase 8 notebook retains local tracking by default. Its optional remote section is disabled until `USE_DAGSHUB_MLFLOW = True` is explicitly selected. Add `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN` to that user's Colab Secrets and enable notebook access. The notebook maps them into the current kernel with Python `os.environ`; it does not print them or use shell `!export` commands.

```python
from google.colab import userdata
import os

os.environ["INDUSTRIALGUARD_MLFLOW_BACKEND"] = "dagshub"
os.environ["MLFLOW_TRACKING_URI"] = (
    "https://dagshub.com/Wendergfs/industrialguard-ai.mlflow"
)
os.environ["MLFLOW_TRACKING_USERNAME"] = userdata.get("DAGSHUB_USERNAME")
os.environ["MLFLOW_TRACKING_PASSWORD"] = userdata.get("DAGSHUB_TOKEN")
```

The notebook preflight reads the existing experiment and validates its artifact URI. It creates no MLflow run and uploads no artifacts. If initialization is needed, use the separate script once from an authenticated environment; never initialize as a side effect of a benchmark invocation.

## Artifacts and reproducibility

MLflow artifacts are uploaded/downloaded through the DagsHub-managed artifact proxy. The client must receive an experiment artifact URI beginning with `mlflow-artifacts:/`; a `file://` URI is rejected in remote mode. The run logger continues to record checkpoints, metrics, configuration, logs, and optional diagnostic images. Dataset archives and caches remain in their existing Google Drive/DVC workflow and are not logged as MLflow artifacts.

The benchmark preserves nested dataset-parent and model/category child runs. It keeps deterministic experiment identities and existing Git commit/dirty-state, dataset/inventory, configuration, implementation, weight, metric, and threshold metadata. Set `INDUSTRIALGUARD_TEAM_MEMBER` to add a stable member label. Cross-machine identity deduplication/resumption is not implemented: local attempt directories are not shared, so simultaneous or repeated runs may create distinct MLflow runs with the same experiment identity.

The project currently logs `.pt` checkpoints as ordinary artifacts, not as MLflow Model-flavor packages. Registry registration and aliases therefore require separate model packaging and service compatibility tests before use. No alias mutation should be part of routine benchmark logging.

## Diagnosing remote failures

- Confirm only the variable **names** are set; do not print values or paste tokens into logs.
- Verify the endpoint spelling, DagsHub account contributor permissions, token validity, network access, and normal TLS certificate validation.
- A missing experiment is not created by the benchmark. Run `scripts/init_mlflow_experiment.py` only as an explicit setup operation.
- A remote experiment with a local or otherwise unsupported artifact URI is rejected before run creation.
- Remote errors are summarized without including configured username/password values. Do not enable HTTP debug logging that may expose request headers.
- For offline work, explicitly select `local`; local runs are not automatically synchronized to DagsHub.

## Limitations and verification status

The DagsHub endpoint, team permissions, artifact quota, three-account concurrency, remote artifact upload/download, Registry aliases, and remote failure recovery have not been verified by this implementation. This phase performs no DagsHub API calls, does not migrate historical local SQLite data, and creates no remote experiment or run. Test those properties with synthetic runs in a later, explicitly authorized validation phase.

References: [DagsHub MLflow integration and authentication](https://dagshub.com/docs/integration_guide/mlflow_tracking/), [DagsHub experiment tracking and Colab Secrets](https://dagshub.com/docs/feature_guide/experiment_tracking/), [MLflow artifact proxy modes](https://mlflow.org/docs/latest/tracking/server/), and [Google Colab notebook sharing](https://research.google.com/colaboratory/faq.html).
# Superseded for current execution by [Phase 15.2](phase15/PHASE15_2_DAGSHUB_MLFLOW.md).

This document preserves the earlier optional DagsHub/local SQLite design as a historical record. Current source defaults to DagsHub and rejects local MLflow selection; follow the Phase 15.2 instructions for new executions.
