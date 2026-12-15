# Docker execution guide

Run these commands from the repository root in PowerShell. The pipeline has
its own Compose file and does not start the API, frontend, database or MLflow
services.

## Validate and build

    $env:DOCKER_CONFIG = (Join-Path (Get-Location) '.cache\docker-config')
    docker compose -f docker-compose.pipeline.yml config --quiet
    docker compose -f docker-compose.pipeline.yml build pipeline

The first build needs registry access for the Python base image and package
installation. The image installs the existing mlops, orchestration, and
evaluation extras plus the already-declared torchvision constraint. It does
not install the development extra.

## Run the synthetic flow

    $env:PREFECT_LOGGING_LEVEL = 'INFO'
    $env:INDUSTRIALGUARD_MODE = 'full'
    docker compose -f docker-compose.pipeline.yml up --build --abort-on-container-exit --exit-code-from pipeline

Choose one mode explicitly when needed:

    $env:INDUSTRIALGUARD_MODE = 'phase2'
    docker compose -f docker-compose.pipeline.yml up --build --abort-on-container-exit --exit-code-from pipeline

    $env:INDUSTRIALGUARD_MODE = 'phase3'
    docker compose -f docker-compose.pipeline.yml up --build --abort-on-container-exit --exit-code-from pipeline

The default mode is full. The project params.yaml keeps Phase 3 MLflow
tracking disabled. Tracking status is configured in that file, not inferred
from credentials. Do not enable it in an ordinary run. If a future authorized
run explicitly enables tracking, credentials must be injected through an
approved secret mechanism; this Compose file does not pass them and no local
MLflow fallback exists.

The process log is streamed to the terminal and appended to the persistent
pipeline_logs volume. Prefect JSON reports, DVC cache and synthetic outputs
have separate volumes. The DVC lockfile is persisted to the host checkout.
Do not concurrently run this Compose pipeline and local DVC operations against
the same checkout.

Inspect output while the one-shot service container still exists:

    docker compose -f docker-compose.pipeline.yml logs --no-color pipeline
    docker compose -f docker-compose.pipeline.yml ps -a

Stop and remove the service container without removing persistent volumes:

    docker compose -f docker-compose.pipeline.yml down

Do not add -v / --volumes unless deleting the local synthetic caches,
Prefect state, reports and log volume is intended.

## Expected behavior

A successful flow reports its Prefect run ID and report path, verifies
synthetic manifests and checksums, and exits zero. DVC may report all stages
up-to-date and skip them; that means outputs were reused, not that training
ran again. A failed DVC stage, invalid scope, missing artifact or checksum
mismatch produces a nonzero exit and a failed report. DVC remote operations
are not part of these commands.
