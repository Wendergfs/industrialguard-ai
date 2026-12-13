# Phase 13 API reference

OpenAPI is served by the local FastAPI app at `/openapi.json`; Swagger UI is at `/docs`. No deployed URL is implied.

## Inspection

`POST /api/v1/inspections` — multipart fields: required `file`, required `category`; optional `model_name`, `model_version`, `inference_profile`, and JSON-object `metadata`. Categories are the Phase 11 MPDD categories: `bracket_black`, `bracket_brown`, `bracket_white`, `connector`, `metal_plate`, `tubes`. The selected model/version/profile must match the active provider. Example:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/inspections \
  -F 'file=@part.png;type=image/png' \
  -F 'category=bracket_black' \
  -F 'metadata={"product_id":"sample-001"}'
```

The response contains `inspection_id`, timestamp, category, model/version/profile, decision (`normal`, `anomalous`, or `uncertain`), anomaly score and threshold, uncertainty, latency, artifact links, model/calibration fingerprints when published, and `synthetic`. Scores are not probabilities. A mock response must be treated as synthetic only.

## Batch

`POST /api/v1/inspections/batch` accepts repeated `files`, one `category`, optional common model/profile fields, and optional `item_metadata` as a JSON list matching the file count. Responses include per-item results/errors and a batch state (`completed`, `partially_completed`, `failed`). Processing is sequential per request.

## History and artifacts

- `GET /api/v1/inspections?offset=0&limit=50` supports category, decision, model_name, batch_id, status, start_date, end_date and safe sort fields (`created_at`, `anomaly_score`, `latency_ms`).
- `GET /api/v1/inspections/{inspection_id}` returns one record.
- `GET /api/v1/inspections/{inspection_id}/image` returns the original uploaded image.
- `GET /api/v1/inspections/{inspection_id}/anomaly-map` returns JSON dimensions, values and provider metadata when supplied.
- `GET /api/v1/inspections/{inspection_id}/report` returns the structured result and artifact availability.

Missing records/files return 404. Invalid image, category, profile, metadata, and file size requests return structured error JSON with a request ID. Internal exception text and filesystem paths are not returned.

## Existing routes retained

Legacy Phase 11 prediction routes remain available: `/api/v1/predict`, `/api/v1/predict/batch`, `/api/v1/results`, `/api/v1/results/{prediction_id}`. Model and operational routes include `/api/v1/models`, `/api/v1/models/{model_id}`, `/api/v1/models/{model_name}/versions`, `/api/v1/models/{model_name}/versions/{version}`, `/api/v1/health`, `/api/v1/ready`, `/api/v1/mlops/health`, `/api/v1/metrics`; `/health` and `/ready` root aliases are also provided.

## Configuration

Relevant environment variables: `APP_ENV`, `DATABASE_URL`, `INFERENCE_PROVIDER` (defaults to `mock`), `MAX_IMAGE_SIZE_MB`, `MAX_BATCH_SIZE`, `MAX_IMAGE_DIMENSION`, `MAX_INFERENCE_CONCURRENCY` (defaults to 1), `IMAGE_SIZE`, `STORAGE_PATH`, Phase 11 artifact/calibration settings, and `PHASE12_MODEL_REGISTRY`. Production rejects SQLite and the mock provider. Real inference requires the configured Phase 12 registered model/calibration pair; failures remain failures, never synthetic fallback.

`AUTHENTICATION_ENABLED` defaults to `false`. If enabled, trusted upstream middleware must set a validated `Principal` on the request; no credentials or authenticator are supplied by this project. Without that middleware, `/api/v1` endpoints return 401.

There is currently no API authentication. Keep the service on a trusted local network until an authentication gateway is deployed.
