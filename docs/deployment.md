# Deployment and container operations

## Architecture

Compose runs four services across a private application network and a frontend edge network:

- `postgres`: PostgreSQL 16 with the named `postgres_data` volume. No host port is published.
- `migrate`: a one-shot container that runs `alembic upgrade head` after PostgreSQL is healthy.
- `backend`: FastAPI/Uvicorn on the private network, running as a non-root user. It starts only after the migration container exits successfully.
- `frontend`: an unprivileged Nginx image serving the Vite build and proxying same-origin `/api/` requests to the backend. It is the only service attached to the host-facing edge network and the only service that publishes a host port.

The backend, migration job, and database share the internal-only network. Nginx is attached to both networks so browsers reach the frontend while Nginx reaches the backend internally. PostgreSQL and FastAPI have no published host ports.

Inspection uploads are processed in memory by the current API. Compose does not mount persistent upload or image storage. PostgreSQL holds prediction metadata and API-returned maps only.

## Prerequisites and local start

Install Docker Engine/Desktop with the Compose v2 plugin. From the repository root, prepare a local environment file:

```powershell
Copy-Item .env.example .env
```

Change `POSTGRES_PASSWORD` in `.env` to a local-only value using a password manager and keep `.env` out of source control. Use a hexadecimal-safe value so it can be embedded in the PostgreSQL URL without URL-escaping ambiguity. The example uses `APP_ENV=development` and `INFERENCE_PROVIDER=mock` for synthetic smoke testing. Start the stack with:

```powershell
docker compose up --build
```

The frontend is served at `http://localhost:8080` by default. Set `FRONTEND_PORT` in `.env` to change the host port. The browser requests relative `/api/v1/...` paths; it never needs a Docker service hostname or backend port. Nginx forwards those requests internally and permits request bodies up to 81 MB, matching the default eight-image batch and ten-megabyte per-image limits plus multipart overhead.

`frontend/` remains independently runnable with the Vite development proxy. The production Nginx proxy is same-origin and does not require browser CORS configuration.

## Environment

`.env.example` lists the values read by Compose and the API:

| Variable | Local Compose value/use | Production requirement |
| --- | --- | --- |
| `APP_ENV` | `development` for the local synthetic setup | Set to `production`; this disables development schema creation and enforces database/provider checks |
| `DATABASE_URL` | Compose constructs a PostgreSQL URL from the `POSTGRES_*` values | Supply a PostgreSQL URL through the deployment secret/configuration system |
| `POSTGRES_DB` | Database name inside the container | Choose and manage a production database name |
| `POSTGRES_USER` | Local database user | Use a least-privilege database role |
| `POSTGRES_PASSWORD` | Replace the example placeholder | Supply a unique secret from a secret manager; do not commit it |
| `INFERENCE_PROVIDER` | `mock` for synthetic development only | Must not be `mock` |
| `API_HOST`, `API_PORT` | Compose binds Uvicorn to `0.0.0.0:8000` inside the container | Keep the backend on a private network behind the ingress |
| `MAX_IMAGE_SIZE_MB`, `MAX_BATCH_SIZE` | API limits; defaults are 10 MB and 8 files | If changed, adjust Nginx `client_max_body_size` as well |
| `MAX_IMAGE_DIMENSION`, `IMAGE_SIZE` | Source bound and normalized inference size | Set according to the validated model adapter |
| `STORAGE_PATH`, `UPLOAD_RETENTION_HOURS` | Upload retention remains zero; PostgreSQL is used | Keep originals unretained unless the data policy is explicitly changed |
| `LOG_LEVEL`, `API_VERSION` | Existing API logging/version settings | Set operational values without placing secrets in logs |
| `FRONTEND_PORT` | Host port, default 8080 | Publish only through the intended ingress/firewall |

Compose derives `DATABASE_URL` from the PostgreSQL variables so the password does not need a second copy in `.env`. Do not pass a production secret on a command line. The `.env.example` password is a placeholder, not a usable production credential.

## Migrations and startup behavior

The dedicated `migrate` service applies Alembic migrations once per Compose project startup. The backend is ordered after successful migration and does not run Alembic in each Uvicorn process. This avoids concurrent migration execution when the backend service is scaled within the same Compose project. Do not start multiple independent migration jobs against the same database concurrently; use one controlled migration job in a multi-host deployment.

Development/test API mode retains the existing SQLite fallback and schema creation for non-container use. Compose explicitly points the application at PostgreSQL. Production mode requires PostgreSQL and does not call `create_all`; Alembic is the schema authority. Migration failures stop startup and remain visible in the `migrate` service logs. Existing database data is not deleted or recreated.

Manual migration operation, when required, should use the same image, `.env`, and network after PostgreSQL is healthy:

```powershell
docker compose run --rm migrate
```

## Health, readiness, and logs

- Container liveness probes the API health route at `/api/v1/health`.
- The API readiness route `/api/v1/ready` checks the database and configured provider and returns 503 when either is unavailable.
- PostgreSQL has a `pg_isready` healthcheck. Compose waits for it before migrations.
- Check services and logs with:

```powershell
docker compose ps
docker compose logs -f postgres migrate backend frontend
curl.exe http://localhost:8080/api/v1/health
curl.exe http://localhost:8080/api/v1/ready
```

The health endpoint is a liveness indicator; use readiness to determine whether the API can serve. In this repository the PyTorch and ONNX providers are reserved and report unavailable. Selecting either does not load a checkpoint. Therefore the current mock-backed local stack can pass readiness, but a real production deployment cannot be considered ready until a validated non-mock provider is implemented and configured.

## CI and synthetic deployment test

GitHub Actions keeps the existing Python quality checks, adds `npm ci`, frontend tests and a production build, then validates Compose, builds and starts the full local stack with the mock provider. `scripts/deployment_smoke_test.py` sends one generated in-memory PNG through Nginx, checks health/readiness, verifies the API says `synthetic: true`, then retrieves the prediction detail and history. The integration test uses no dataset or checkpoint and does not claim real model performance.

Run the smoke test against a started local stack with:

```powershell
python -m pip install --requirement requirements-api-docker.txt
python scripts/deployment_smoke_test.py --base-url http://127.0.0.1:8080
```

## Shutdown and persistent data

Stop services while preserving the PostgreSQL volume:

```powershell
docker compose down
```

Do not use `docker compose down --volumes` unless deleting the database is explicitly intended. Database backups and restore procedures must be established before production use.

## Troubleshooting

- **Missing `.env`:** copy `.env.example` to `.env`, replace its local password placeholder, and retry.
- **Compose interpolation error:** confirm `APP_ENV`, `INFERENCE_PROVIDER`, `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD` are present.
- **Migration failed:** inspect `docker compose logs migrate`; backend startup is gated on successful migration.
- **Readiness returns 503:** inspect the `checks` field. A reserved `pytorch` or `onnx` provider currently remains unavailable; the mock is only accepted outside production.
- **Upload gets 413:** ensure Nginx `client_max_body_size` covers the API per-image and batch limits.
- **Frontend loads but API fails:** verify backend readiness and the Nginx `/api/` proxy in `frontend/nginx.conf`; do not configure a browser URL pointing at a container hostname.
- **Port 8080 is occupied:** choose another `FRONTEND_PORT` in `.env`.

## Production blockers

This infrastructure does not add user authentication, authorization, TLS termination, rate limiting, model inference, checkpoint management, secret-manager integration, or production backup operations. Put Nginx behind authenticated TLS ingress, set restrictive network and request limits, provision secrets outside the repository, and deploy only after a validated real inference provider is available. The current synthetic provider must never be presented as production defect detection.

Container tags use explicit version tags and the npm/API direct dependencies are pinned. For regulated or long-lived production releases, additionally pin base images by digest and generate a complete transitive dependency lock with hashes as part of the release process.
