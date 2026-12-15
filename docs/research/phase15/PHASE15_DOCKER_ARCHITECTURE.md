# Phase 15 - Docker Architecture

## Services and traffic

```text
Browser : FRONTEND_PORT (default 8080)
 -> frontend (unprivileged Nginx, SPA fallback, /api proxy)
 -> backend:8000 on app_internal
 -> db:5432 on app_internal
```

The frontend also joins the edge network to publish its web port. `app_internal` is marked internal; PostgreSQL and FastAPI have no host-published ports. The browser uses the same-origin `/api/v1` path through Nginx. In local Vite development, `VITE_API_PROXY_TARGET` controls the development proxy target. `localhost` is never used as a container-to-container hostname.

## Files

- `Dockerfile.backend`: Python `3.11.18-slim-bookworm` API image, pinned API runtime requirements, non-root execution, readiness healthcheck.
- `frontend/Dockerfile`: Node `24.24.0-alpine3.23` build stage and `nginx/nginx-unprivileged:1.30.9-alpine3.24` runtime.
- `frontend/nginx.conf`: SPA route fallback, bounded upload body, API reverse proxy and request timeouts.
- `docker-compose.yml`: PostgreSQL `16.15-alpine3.24`, one-shot Alembic migration, API, frontend, internal and edge networks, and persistent volumes.
- `docker-compose.models.yml`: optional read-only binds for local Phase 11/12 model and calibration files.
- `.dockerignore`, `frontend/.dockerignore`: exclude local state, secrets, data and generated build outputs from their respective build contexts.

## Volumes and paths

Compose named volumes (with the default project name `industrialguard`) are:

| Volume | Container target | Contents | Writable by |
|---|---|---|---|
| `industrialguard_postgres_data` | PostgreSQL data directory | Database rows and Alembic state | PostgreSQL container |
| `industrialguard_inspection_artifacts` | `/var/lib/industrialguard/inspection-artifacts` | Uploaded originals and generated anomaly maps | Backend `app` user |
| MLflow tracking and registry | DagsHub HTTPS endpoint | No local MLflow database volume; credentials only reach backend |

These are Docker Engine-managed volumes, not folders in the repository. Their host storage location depends on the Engine installation (for Docker Desktop, the Linux VM). It could not be resolved here because Engine access was denied.

The optional model overlay binds host checkpoint/calibration paths from `.env` read-only into the exact in-container project-relative paths used by the Phase 11 provider. DagsHub is authoritative for registry metadata; local files are only a deployment payload cache and their hashes are checked against the remote manifest. The overlay uses `create_host_path: false`, so missing artifacts fail. Do not bind datasets or `.dvc/config.local`.

## Migration and checks

`migrate` waits for `db` health and runs `alembic upgrade head` once as a separate one-shot service. The backend waits for both a healthy database and successful migration completion. There is no schema drop/reset command and no migration race between API workers.

- PostgreSQL healthcheck: `pg_isready` against the configured database.
- Backend healthcheck: actual `/api/v1/ready`, which checks database and configured inference-provider availability. It does not prove model accuracy or checkpoint validity beyond the provider's own checks.
- Frontend healthcheck: local Nginx HTTP response. It does not validate every proxied API route.

The base API image tags are version-pinned but not digest-pinned; rebuilds should be reviewed against upstream image digests. The API image has a lightweight API dependency lock and no Torch/Torchvision. The model overlay is a read-only file-access mechanism, not a real-inference image. Real inference requires a separately pinned and tested model-runtime image and validated registered artifacts.

## Limits

There is no TLS listener or certificate. Terminate HTTPS at an approved ingress/reverse proxy. Compose currently defaults to local development and mock inference. Production mode rejects mock inference, while the repository's optional authentication boundary still requires trusted upstream identity middleware.

## Upstream image tag references

Version tags were checked on 2026-12-13; the Docker Engine was unavailable, so image pulls were not tested. These tags are pinned by version but not by digest.

- Python official image tags: https://hub.docker.com/_/python/tags?name=3.11
- PostgreSQL official image tags: https://hub.docker.com/_/postgres/tags?name=16
- Node official image tags: https://hub.docker.com/_/node/tags?name=24
- NGINX unprivileged image tags: https://hub.docker.com/r/nginx/nginx-unprivileged/tags
- NGINX stable release list: https://nginx.org/en/download.html
