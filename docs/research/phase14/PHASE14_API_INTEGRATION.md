# Phase 14 — FastAPI Integration

The client is based on the inspected Phase 13 routers and Pydantic schemas under `src/industrialguard/api/routes/` and `src/industrialguard/api/schemas/`. The central implementation is `frontend/src/services/api.ts`; no request is duplicated in page components.

## Routes used

| Method and route | UI use | Request/response contract |
|---|---|---|
| `GET /api/v1/health` | Layout, dashboard, settings | `HealthResponse`: status, version, database status, inference provider, timestamp |
| `GET /api/v1/ready` | Layout, dashboard, settings | `ReadyResponse`: status, checks, timestamp |
| `GET /api/v1/mlops/health` | Settings | tracking backend/status and registry availability/count |
| `GET /api/v1/metrics` | Dashboard, analytics | Legacy prediction counters are retained as legacy; inspection-specific totals and latency are shown separately |
| `POST /api/v1/inspections` | Single inspection | multipart: required `file`, required `category`; optional `model_name`, `model_version`, `inference_profile`, `metadata` |
| `POST /api/v1/inspections/batch` | Batch inspection | multipart repeated `files`, required `category`; optional model/version/profile and `item_metadata`; response has batch status and per-file `inspection` or `error` |
| `GET /api/v1/inspections` | Dashboard, history, analytics | offset/limit, category, decision, model_name, batch_id, status, start/end date, created_at/anomaly_score/latency_ms sort |
| `GET /api/v1/inspections/{inspection_id}` | Inspection details | `InspectionResponse` |
| `GET /api/v1/inspections/{inspection_id}/report` | Inspection details | `InspectionReport`: inspection, image/map availability and notes |
| `GET /api/v1/inspections/{inspection_id}/image` | Inspection details | Binary artifact loaded through the API-provided image URL |
| `GET /api/v1/inspections/{inspection_id}/anomaly-map` | Single inspection and details | JSON width, height, values and metadata; bounded shape/value checks before canvas rendering |
| `GET /api/v1/models` | Inspection selection and model listing | Available provider models, synthetic flag and metadata |
| `GET /api/v1/models/{model_id}` | Model detail | `ModelResponse` |
| `GET /api/v1/models/{model_name}/versions` | Model details and inspection choices | Lifecycle version list |
| `GET /api/v1/models/{model_name}/versions/{version}` | Explicit integrity-verified version detail | Lifecycle version detail; availability is not equated with production approval |

## Typed response mapping

`types/api.ts` follows the Pydantic fields, including `inspection_id`, `timestamp`, `decision`, `latency_ms`, `inference_profile`, `synthetic`, nullable `image_url` / `anomaly_map_url`, and per-item batch errors. It does not reinterpret old `/predict` fields as inspection fields. Inspection outcome decisions are `normal | anomalous | uncertain | null`; operational status is displayed separately.

The API reports `score_semantics` as “anomaly score; not a probability”. The UI preserves this note. Anomaly maps are fetched separately because the inspection summary carries only a map summary and URL. Missing maps are rendered as missing rather than generated. The synthetic-provider map is labeled synthetic and not real localization.

For single-inspection selection, the form submits the selected provider `model_id` as `model_name`, which the Phase 13 inspection service explicitly accepts, and the active version string returned by `/models` when selected. It does not offer a historical registry version as an inference version because the inspection service validates the requested version against the active provider model. Lifecycle history and its integrity-verified version detail remain available on the model detail page. The profile selector submits only the active `registry_profile` exposed in model metadata; otherwise the backend default is used.

## Errors, cancellation and transport

- Axios normalizes API errors to `ApiClientError` with HTTP status, code, request ID and inspection ID when the API provides those values.
- TanStack Query's `AbortSignal` is forwarded to GET requests, allowing stale/unmounted queries to cancel.
- Upload progress is reported from Axios upload events. Backend request timeouts and validation remain authoritative.
- Multipart requests use browser `FormData`; the browser sets the boundary.
- The local-storage backend origin overrides `VITE_API_BASE_URL`. Blank origin uses relative `/api/v1` paths and Vite proxy in development.

## Configuration

Copy `frontend/.env.example` to `frontend/.env.local` for local overrides. Example values are non-secret:

```dotenv
VITE_API_BASE_URL=
VITE_API_PROXY_TARGET=http://127.0.0.1:8000
VITE_MAX_UPLOAD_MB=10
VITE_MAX_BATCH_FILES=8
VITE_MAX_IMAGE_DIMENSION=4096
```

`VITE_API_BASE_URL` is a public build-time value, never a place for credentials. Backend authentication is not implemented in this frontend. Keep client upload values aligned with the backend environment's `MAX_IMAGE_SIZE_MB`, `MAX_BATCH_SIZE`, and `MAX_IMAGE_DIMENSION`; client validation is only convenience, not a security control.

## Limitations

The backend provides no text search or aggregate category/outcome charts, so search and breakdowns are explicitly limited to the current fetched page. Model category options are derived from live model metadata only. If no category is exposed, the user enters a value and the API validates it. The report route is integrated, but PDF generation is not claimed because no export contract exists.
