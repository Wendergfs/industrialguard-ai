# Phase 6 — CI/CD architecture

## Purpose and boundaries

Phase 6 adds repeatable GitHub Actions checks for source quality, synthetic governance tests, the existing API deployment smoke test, and the separate Phase 5 Prefect/DVC synthetic pipeline. It does not authorize MPDD/MVTec access, remote DVC operations, remote MLflow, model publication, or deployment to an external environment.

The project targets Python `>=3.11`; `Dockerfile.pipeline` uses Python 3.11.18. CI therefore tests Python 3.11. Actions are pinned to full commit SHAs. Workflow permissions default to `contents: read`; only the GHCR publishing job receives `packages: write`.

## Workflows

| Workflow | Events | Responsibilities |
| --- | --- | --- |
| `ci.yml` | Push/PR to `master`, `main`, `develop`; manual; reusable | CPU test suite, JUnit artifact, Ruff, Mypy, dependency consistency, synthetic governance fail-closed tests, frontend tests/build, existing API Compose smoke test, informational notebook Ruff. |
| `docker-ci.yml` | Push/PR; manual; reusable | Build `Dockerfile.pipeline`; inspect the image and verify imports, non-root runtime, synthetic scope, MLflow disabled and no credential injection. Full Phase 5 run is a separate explicit opt-in. |
| `publish-image.yml` | Push to `master` or `main`, then default-branch guard | Reuses the complete CI workflow and the full synthetic Docker validation, then publishes the pipeline image to GHCR. It never deploys a service. |

The existing API Compose stack and the Phase 5 pipeline image remain separate. The API smoke test uses `.env.example` placeholders and the mock provider. The pipeline uses the existing `docker-compose.pipeline.yml`, named volumes and synthetic-only `params.yaml`.

## Validation order

GHCR publication waits for all CI jobs and the full synthetic pipeline validation. The Docker workflow first builds and smoke-checks the image, and only its explicit `workflow_dispatch` / reusable-workflow input can start the complete synthetic run. The normal pull-request path does not execute the full Phase 5 DVC/Prefect pipeline.

The full run validates its generated report, local DVC status, checksum manifests, model artifact metadata and disabled MLflow state. It exports only reports, checksum manifests, reproducibility metadata and logs as a short-retention CI artifact. Synthetic checkpoint binaries and datasets are not uploaded as workflow artifacts. Named volumes are scoped by a per-run Compose project name and the cleanup uses `docker compose down` without `-v`.

## Trust boundaries

- Tests receive no DagsHub, DVC, MLflow, cloud or project credentials.
- CI jobs use read-only repository permissions and disable checkout credential persistence.
- The publish job receives only the automatically supplied `GITHUB_TOKEN` for GHCR login; it does not pass credentials as Docker build arguments or environment variables to tests.
- Do not add private dataset archives, checkpoints, DVC local configuration, `.env` files or external service credentials to CI artifacts.
- Repository branch protection and approval policy are GitHub settings and must be configured by an administrator; workflow YAML alone cannot enforce review requirements.

## Evidence status

Local static workflow checks can validate YAML, action pinning, job dependencies and policy assertions. They do not prove that GitHub-hosted runners, Docker builds, registry permissions, or a published image work. Those claims require successful GitHub workflow runs; this local implementation has not been published or executed remotely.
