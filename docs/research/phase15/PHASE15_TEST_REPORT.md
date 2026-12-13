# Phase 15 - Test Report

**Date:** 2026-12-13

## Environment and outcomes

| Check | Command/action | Result |
|---|---|---|
| Docker CLI | `docker --version` | Available: Docker 29.5.3. |
| Docker Compose | `docker compose version` | Available: v5.1.4. |
| Docker Engine | `docker info --format '{{.ServerVersion}}'` | **BLOCKED**: access denied to `npipe:////./pipe/docker_engine`; Docker config read also denied. No image build/container startup was attempted. |
| Compose base static validation | `docker compose --env-file .env.example -f docker-compose.yml config --quiet` using an empty temporary `DOCKER_CONFIG` | PASS (exit 0). In-memory JSON assertions also verified the four services, internal network, no published DB/API ports, persistent volumes and explicit API environment allowlist. |
| Compose model-mount overlay validation | `docker compose --env-file .env.example -f docker-compose.yml -f docker-compose.models.yml config --quiet` using an empty temporary `DOCKER_CONFIG` | PASS (exit 0). In-memory assertions verified four read-only bind mounts with `create_host_path: false`. |
| Frontend TypeScript/production build | `cd frontend; npm.cmd run build` | PASS. |
| Frontend tests | `cd frontend; npm.cmd test -- --reporter=dot` | PASS: 19 tests across 2 files. |
| Backend API regressions | Inspection routes, backend, and model lifecycle test modules | PASS: 25 passed in 3.16s. API dependencies were imported from Python 3.12; Pytest 9.2 was imported from the existing Python 3.14 site-packages with plugin autoload disabled. No package was installed. |
| Local synthetic HTTP smoke | Temporary Python 3.12 FastAPI/uvicorn process, mock provider, isolated temporary storage, Node client and generated 16x16 PNG | PASS: health/readiness 200, synthetic inspection 201 (`synthetic=true`), detail/report/image/map 200, history 1 item, metrics 200. Temporary server/storage were stopped/removed. This was not a Docker or browser-driven test. |
| Frontend lint | `npm.cmd run` and package inspection | Not configured; no lint script/configuration. |
| `git diff --check` | `git diff --check` | PASS: no whitespace errors. Existing worktree LF-to-CRLF warnings remain. |

## Test-runner environment caveat

Python 3.12 has the API dependencies but not Pytest; Python 3.14 has Pytest but lacks FastAPI/Alembic. Native direct test commands under each interpreter therefore could not collect the suite. To avoid installing packages or changing either environment, the passing API tests used a bootstrap that preloaded API dependencies under Python 3.12, then loaded the existing Pytest 9.2 module from Python 3.14 with plugin autoload disabled. Re-run in the project virtual environment when one is available.

## Not verified due to Docker Engine access

- Backend or frontend image build.
- PostgreSQL health and container startup.
- Alembic migrations inside the `migrate` service.
- Nginx-to-backend routing inside the Compose network.
- Container persistence across restart/recreation.
- Docker volume backup/restore.
- Runtime read-only model artifact bind mounts.

## Result

Static Compose configuration and non-Docker application checks pass. Container runtime validation is blocked by Engine permission, so deployment is not declared complete or production-ready. The base backend image is mock-development only: its API lock omits Torch/Torchvision. Production rejects the mock provider; a separately pinned and verified model-runtime image is still required for real inference.
