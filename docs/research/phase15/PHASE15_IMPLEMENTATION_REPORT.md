# Phase 15 - Implementation Report

**Date:** 2026-12-13
**Repository state observed:** `master`, `90bf34f77346ed0616abd8c9d67edf656f493b87`; the worktree was already extensively modified.
**Result:** container and Compose configuration prepared and statically validated. Runtime build/start validation is blocked because the Docker Engine named pipe denies access.

## Implemented

- Retained the existing Python 3.11 API dependency lock and added the missing `industrialguard.mlops.model_lifecycle` source needed by API route imports in the backend image.
- Backend image uses the maintained Python `3.11.18-slim-bookworm` base, runs as a non-root `app` user, has writable mount points for inspection artifacts and local MLflow data, and probes the real `/api/v1/ready` endpoint.
- Database, frontend builder, and web server use explicit PostgreSQL `16.15-alpine3.24`, Node `24.24.0-alpine3.23`, and maintained `nginx/nginx-unprivileged:1.30.9-alpine3.24` image tags. Tags are version-pinned; image digests still need locking in a deployment release process.
- Compose has `db`, one-shot `migrate`, `backend`, and `frontend` services. PostgreSQL is not host-published. The backend is only on an internal network; Nginx is the browser-facing service and forwards `/api/` to the backend.
- Named volumes persist PostgreSQL, inspection files, and local MLflow store. Model/checkpoint/calibration/config assets can be mounted using `docker-compose.models.yml`; mounts are read-only and preserve the project-relative paths required by the registry verifier.
- Compose passes an explicit API environment allowlist instead of forwarding all `.env` values. This prevents unrelated OAuth, DagsHub, or MLflow credentials in a developer environment file from entering containers.
- Root Docker build context excludes secrets, local state, datasets, reports, checkpoints, and the frontend tree. Frontend uses its existing multi-stage production build and unprivileged Nginx image.
- Added the deployment, architecture, storage/backup, test, and implementation reports in this directory.

## Verified

- Docker CLI: `29.5.3`; Compose: `v5.1.4`.
- Compose configuration validation passed for the base file and model-mount overlay with `docker compose ... config --quiet`.
- Docker Engine connectivity did not pass: access to `npipe:////./pipe/docker_engine` was denied. The Docker client also could not read the user's Docker configuration. No image build or container operation was attempted after this check.
- The API mock-provider production rejection is covered by existing `tests/test_api_backend.py::test_settings_require_postgresql_in_production_and_reject_mock`.
- Frontend build, frontend tests, backend tests, and a local synthetic HTTP smoke are recorded in [PHASE15_TEST_REPORT.md](PHASE15_TEST_REPORT.md). The HTTP smoke was outside Docker and used only the mock provider and temporary synthetic input.

## Important boundary

The API image lock is intentionally lightweight and does not contain Torch or Torchvision. It can serve the API with the mock provider in development; production settings reject that provider. The optional read-only artifact overlay makes existing model files addressable at the registry's expected paths but does **not** install model runtime dependencies or establish real inference readiness. A separate, version-pinned and verified CPU/GPU inference image remains necessary before selecting a real provider.

The local authentication boundary requires trusted upstream middleware to populate the principal. No identity provider, TLS termination, secret manager, backup scheduler, monitoring, or resource limits are supplied here. This is not a production-readiness claim.

## Git safety

No Git operation changed the index. Nothing was staged, committed, or pushed. Existing dirty files and historical results were preserved. The exact final status is reported in the session completion summary; this report does not claim a clean worktree.
