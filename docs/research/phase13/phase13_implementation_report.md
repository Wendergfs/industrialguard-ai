# Phase 13 implementation report

## Summary

Phase 13 extends the existing FastAPI application with persistent industrial inspections while retaining the Phase 11 `/predict` contracts and Phase 12 lifecycle endpoints. The default provider remains the deterministic mock. New inspection responses always expose `synthetic`; the API does not call synthetic output a real model prediction.

## Implemented

- Single multipart inspection and bounded sequential batch inspection.
- Configured category/model/version/profile validation against the active provider.
- In-memory image verification, size/dimension limits, RGB conversion and square bilinear resizing.
- Separate SQLAlchemy inspection/batch records, additive Alembic migration, and file-backed image/map artifacts.
- Paginated and filtered history, detail, image, anomaly-map and structured report routes.
- Structured errors with request correlation IDs; internal errors are logged by type without tracebacks in responses.
- Authentication-ready principal dependency: disabled by default for local use; fails closed if enabled without a trusted upstream principal.
- Inspection counts, provider, registered model count, and storage status added to existing metrics.
- Bounded provider calls using `MAX_INFERENCE_CONCURRENCY`; default is one.
- Phase 12 registered-provider guard remains responsible for real inference artifact verification.

## Endpoints

See [phase13_api_reference.md](phase13_api_reference.md). New routes are `/api/v1/inspections`, `/api/v1/inspections/batch`, history/detail/artifacts/report under `/api/v1/inspections`. Existing endpoints remain.

## Persistence

Alembic revision `0002_create_inspections` adds tables without changing legacy prediction tables or Phase 12 model manifests. Structured records use relative artifact references. Files are held under `STORAGE_PATH/inspections/{id}` and checked for root containment at retrieval. Full anomaly-map values are stored as JSON files; only dimensions/metadata are duplicated in SQL.

## Model resolution

Only the provider configured at application startup is usable. Requests may confirm its model name/version/profile; mismatches are rejected. Real PaDiM/PatchCore/ensemble providers continue through the Phase 12 filesystem registry guard and use its verified model/calibration identity. Arbitrary registry paths and implicit fallback are not accepted.

## Local use

Install the API dependencies according to the repository's existing API environment, set `APP_ENV=development`, and run `uvicorn industrialguard.api.main:app --host 127.0.0.1 --port 8000`. The default `INFERENCE_PROVIDER=mock` is synthetic. To select a real provider, configure its Phase 11 artifact/calibration paths and Phase 12 registry explicitly; the registry pair must verify. Production requires PostgreSQL and rejects mock inference. No deployment URL is specified.

## Security and operational limitations

The service currently has no authentication; all endpoints are unauthenticated. It must not be exposed publicly without an authenticated gateway. Retention/deletion, object storage, request-rate limits, and production load testing are not included. Docker Engine was not needed for these local tests. The project’s dataset governance statuses and historical Phase 10–12 records were not altered.

## Test status

Focused API tests passed (see validation report and command results in the final response). Full-suite, static quality and Git cleanliness checks were attempted/reported in the final response. No files were staged, committed or pushed.
