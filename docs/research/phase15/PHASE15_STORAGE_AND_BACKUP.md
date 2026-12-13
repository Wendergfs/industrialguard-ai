# Phase 15 - Storage and Backup

## Persistence map

| Data | Container path | Persistence | Notes |
|---|---|---|---|
| PostgreSQL records | `/var/lib/postgresql/data` | Named `postgres_data` volume | No host port is published. Alembic migrations are applied by the one-shot `migrate` service. |
| Original inspection images and anomaly-map JSON | `/var/lib/industrialguard/inspection-artifacts` | Named `inspection_artifacts` volume | API stores root-confined relative paths in PostgreSQL. The uploaded source file is retained as an inspection artifact; `UPLOAD_RETENTION_HOURS` must remain zero under the current API contract. |
| Local MLflow metadata | `/var/lib/industrialguard/mlflow` | Named `mlflow_data` volume | API tracking backend remains explicitly local. Credentials for remote tracking are not forwarded by Compose. |
| Model checkpoints/calibration/config | `/app/reports/...`, `/app/configs/...` | Optional host bind mounts, read-only | Existing registry fingerprints remain authoritative. No artifacts are copied into the image or modified by the container. |

Backend recreation and `docker compose down` preserve named volumes. Removing volumes destroys persistent data. The actual Docker-managed host directory is Engine-specific and was not available to inspect because the Engine pipe denied access.

## Database backup

Choose a protected backup directory outside the repository. The following stores the custom-format dump in the temporary database container, then copies it to the host:

```powershell
New-Item -ItemType Directory -Force D:\secure-backups | Out-Null
docker compose exec -T db sh -c 'pg_dump -Fc -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f /tmp/industrialguard.dump'
docker compose cp db:/tmp/industrialguard.dump D:\secure-backups\industrialguard.dump
```

Verify the resulting file's existence, size, and backup process exit codes. Protect it as sensitive operational data. Do not paste database URLs/passwords into logs or reports.

## Inspection artifact backup

Copy from the running backend's mounted volume to a protected host directory:

```powershell
docker compose cp backend:/var/lib/industrialguard/inspection-artifacts D:\secure-backups\inspection-artifacts
```

Back up database and artifacts from the same maintenance window so the database references and files remain consistent. Verify the copy independently before deleting or rotating any backup.

## Restore policy

Restore only into a **separate fresh Compose project with fresh named volumes**, validate the restored database and artifacts there, and switch traffic only after verification. Never copy a backup over a live artifact volume or run `pg_restore --clean` against the active database.

Suggested isolated restore sequence (commands require a separately reviewed restore `.env` with a unique project/database name and a protected dump):

1. Start a separate project name and its `db`, migration, backend services with `docker compose -p industrialguard-restore ...`; this creates separate volumes.
2. Copy the dump into the restore database container with `docker compose -p industrialguard-restore cp`.
3. Restore into the newly initialized empty database without `--clean`, then validate schema/version and sample record counts.
4. Copy the artifact backup into the restore backend's empty artifact volume.
5. Compare representative database artifact references with files, test health and synthetic inspection, then obtain operational approval before switching clients.
6. Retain the original volumes until the restored environment is accepted.

The restore workflow has not been executed in this environment. Do not use `docker compose down -v` to -clean up- a restore until the correct project name and volume ownership have been independently confirmed.
