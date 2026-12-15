# Prefect execution guide

## Install the optional orchestration extra

Activate the project virtual environment and install only the orchestration
extra if it is not already present:

```powershell
& '.\.venv\Scripts\python.exe' -m pip install -e '.[orchestration]'
```

The extra declares `prefect>=3,<4`. For all workflow modes, the environment
also needs the existing project DVC/model/evaluation dependencies.

## Run locally without a persistent Prefect server

From the project root:

```powershell
$env:PREFECT_HOME = (Join-Path (Get-Location) '.cache\phase4_prefect_home')
& '.\.venv\Scripts\python.exe' -m industrialguard.orchestration.cli --mode phase2
& '.\.venv\Scripts\python.exe' -m industrialguard.orchestration.cli --mode phase3
& '.\.venv\Scripts\python.exe' -m industrialguard.orchestration.cli --mode full
```

Setting `PREFECT_HOME` keeps local Prefect state inside the ignored project
cache instead of the user's profile directory.

Use `--project-root` and `--params-file` to select another project checkout or
parameter file. Prefect direct invocation can start a temporary local API/server
for the run; no persistent server or cloud account is required. The mode target
table is fixed in code and accepts only the synthetic DVC stages. The flow calls local `dvc repro`, then local `dvc status`;
it never performs DVC pull, push, fetch, or cache collection.

Tracking remains disabled unless `phase3.tracking.enabled` is explicitly set
true in `params.yaml`. If enabled, the Phase 3 DVC stage requires the existing
DagsHub environment setup and does not fall back locally. Do not enable it in
ordinary tests. No credentials belong in YAML, command arguments, or reports.

Successful and failed executions both write a unique report beneath
`reports/experiments/phase4/`. A failed DVC command, authorization/scope check,
checksum, or tracking operation leaves the flow failed and includes its failure
in the report; the CLI exits nonzero. DVC task retries are disabled by design.

## Future deployment

`prefect.yaml` is a deployment template for a Docker work pool named
`industrialguard-docker` and image tag `industrialguard-ai-orchestration:phase4`.
The pool and image are not created by this phase. For future worker deployment,
build that image with the orchestration extra, create the Docker work pool and
worker, then deploy the YAML. A later Docker worker image must install the same
optional extra and keep DVC/model requirements aligned. This repository change
does not launch a Prefect server/worker or alter Docker Compose.
