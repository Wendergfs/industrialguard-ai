# Phase 5 — Docker architecture for the synthetic MLOps pipeline

## Scope

This Docker target runs the existing Phase 4 Prefect CLI and Phase 2/3 DVC
stages. It is separate from the API stack in docker-compose.yml; it adds no
database, broker, MLflow service, or remote Prefect worker. The image is
Python 3.11 based, installs runtime extras declared by pyproject.toml, and
runs as the unprivileged industrialguard user.

The image initializes a DVC repository with --no-scm and configures a local
cache only. The DVC configuration generated inside the image contains no
remote. The container invokes the existing industrialguard.orchestration.cli
through a small output tee so stdout/stderr and the process exit code remain
visible while a persistent log is appended.

## Service and data flow

docker-compose.pipeline.yml defines one one-shot pipeline service. Its default
mode is full; INDUSTRIALGUARD_MODE selects phase2, phase3, or full. The CLI and
Prefect flow retain their synthetic-only checks and fixed DVC target allow-list.
The mounted params.yaml is read-only and remains the source of truth for the
Phase 3 tracking flag, which is currently disabled. No tracking credentials
are passed by Compose.

No stage is started repeatedly by a restart policy. The caller receives the
flow's exit code, and failed execution is not reported as success.

## Persistent volumes

| Volume or mount | Container path | Purpose |
| --- | --- | --- |
| dvc_cache | /var/lib/industrialguard/dvc-cache | Local DVC object cache; not a remote |
| dvc_site_cache | /var/lib/industrialguard/dvc-site-cache | DVC site cache |
| phase2_synthetic | /app/.cache/phase2_synthetic | Generated Phase 2 synthetic data and outputs |
| phase3_synthetic | /app/.cache/phase3_synthetic | Phase 3 synthetic model and report artifacts |
| prefect_home | /var/lib/industrialguard/prefect | Local Prefect state |
| phase4_reports | /app/reports/experiments/phase4 | Append-only flow reports |
| pipeline_logs | /var/lib/industrialguard/logs | Combined process output |
| host dvc.lock | /app/dvc.lock | DVC stage fingerprints survive container removal |
| host params.yaml | /app/params.yaml | Read-only effective pipeline configuration |

The project .dockerignore excludes .git, .dvc, virtual environments,
credentials, datasets, caches, reports, checkpoints, archives and notebooks
from the build context. The image creates its own local-only .dvc metadata;
no host .dvc/config.local is copied.

Named volumes persist after docker compose down. Do not use down --volumes or
down -v unless deleting synthetic caches and reports is intentional.

## Prefect deployment boundary

The service runs Prefect directly and needs no persistent Prefect server. It
may start Prefect's temporary local API for a run. prefect.yaml remains a
future deployment template; this phase does not create a Docker work pool,
worker, server or remote deployment.

No Docker build or container execution is claimed unless the Docker Engine is
available and those operations actually complete.
