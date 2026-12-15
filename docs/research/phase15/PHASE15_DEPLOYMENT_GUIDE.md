# Phase 15 - Local Deployment Guide

These instructions describe the Compose development stack. The Docker Engine was not accessible during Phase 15, so start/build commands below are **not runtime-validated here**.

## Initial setup

From the repository root in PowerShell:

```powershell
Copy-Item .env.example .env
notepad .env
```

Replace `POSTGRES_PASSWORD` with a locally managed URL-safe password (letters, digits, `_`, `-`). Do not use a production secret in this development file. `.env` is Git-ignored. `APP_ENV=development` and `INFERENCE_PROVIDER=mock` are explicit local settings; mock results are synthetic and visibly tagged in the UI. This is not production inference.

Compose also requires `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD` for the backend's DagsHub connection. Configure them from your own DagsHub account using a local secret manager or ignored `.env`; Compose forwards them only to `backend`. See [Phase 15.2](PHASE15_2_DAGSHUB_MLFLOW.md). There is no local MLflow server or SQLite tracking fallback.

Validate and build:

```powershell
docker compose config --quiet
docker compose build
```

Start the stack. Compose waits for PostgreSQL health, completes Alembic upgrade, then starts FastAPI and Nginx:

```powershell
docker compose up -d
docker compose ps
Invoke-RestMethod http://localhost:8080/api/v1/health
Invoke-RestMethod http://localhost:8080/api/v1/ready
```

Open `http://localhost:8080`. Nginx proxies same-origin `/api/` traffic to `backend:8000`; there is no need to set a browser-facing container hostname.

## Model artifact mounts

The base stack does not require local checkpoints. If you need to expose the existing Phase 11/12 artifact trees read-only for inspection, configure the four `*_HOST_PATH` values in `.env`, then validate/use the overlay:

```powershell
docker compose -f docker-compose.yml -f docker-compose.models.yml config --quiet
docker compose -f docker-compose.yml -f docker-compose.models.yml up -d --build
```

The overlay does not add Torch/Torchvision and does not make real inference available. Keep the provider explicit; never switch to mock automatically. A separate model-runtime image must be built and validated before selecting a real provider.

## Normal operations

```powershell
docker compose ps
docker compose logs --tail 100
docker compose logs --tail 100 backend
docker compose restart backend
docker compose build backend frontend
docker compose up -d --force-recreate backend frontend
```

`migrate` is a one-shot service. On normal `up`, Compose reruns it when the service/image needs recreation; it only applies Alembic migrations. To explicitly apply pending migrations:

```powershell
docker compose run --rm migrate
```

Never use schema-drop, database reset, or volume deletion as a migration procedure.

## Stop and cleanup

```powershell
docker compose stop
docker compose down
```

Both stop/remove containers and the Compose network while retaining named volumes. `docker compose down -v` removes persistent database, artifact and MLflow volumes and destroys their contents; it is **not** a normal shutdown command.

## Backups

See [PHASE15_STORAGE_AND_BACKUP.md](PHASE15_STORAGE_AND_BACKUP.md) for database and artifact backup/restore procedures. Keep backups outside Git and verify them before relying on them.

## Health interpretation

- `/api/v1/health` and `/ready` check database and provider availability.
- A healthy mock provider proves only that the synthetic development path is available.
- `/api/v1/mlops/health` separately reports registry/tracking availability. It does not attest to production readiness or model quality.
- Frontend Nginx health confirms its root page responds, not that real inference is configured.

## Production work still required

Use a trusted identity provider/middleware, HTTPS ingress, managed secrets, a supported production database and restore-tested backups, validated real-model runtime/dependencies, resource limits, monitoring/alerting, and a deployment-specific network policy. These are not delivered by this local Compose setup.
