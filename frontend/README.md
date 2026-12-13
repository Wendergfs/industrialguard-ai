# IndustrialGuard AI Frontend

Responsive React and TypeScript inspection dashboard for the Phase 13 FastAPI API. The browser application does not implement model inference.

## Local development

1. Start the backend using `docs/api/README.md`. The default API origin is `http://127.0.0.1:8000`.
2. From `frontend/`, run:

```powershell
npm.cmd ci
npm.cmd run dev
```

Vite proxies `/api/*` to `http://127.0.0.1:8000`. Override it with `VITE_API_PROXY_TARGET`. For direct deployments, set `VITE_API_BASE_URL` to the backend origin; the client adds `/api/v1`. That value is compiled into the client bundle, so do not put credentials in `VITE_*` variables.

Client convenience limits default to the API defaults (`VITE_MAX_UPLOAD_MB=10`, `VITE_MAX_BATCH_FILES=8`, `VITE_MAX_IMAGE_DIMENSION=4096`). Keep them aligned with backend `MAX_IMAGE_SIZE_MB`, `MAX_BATCH_SIZE`, and `MAX_IMAGE_DIMENSION`; backend validation is authoritative. Set these Vite values in the frontend build environment.

To build or test:

```powershell
npm.cmd run build
npm.cmd test
```

There is no lint script configured in the existing frontend package. The production build runs strict TypeScript project checks before Vite builds the application.

## Pages and live API contracts

- Dashboard: `/health`, `/ready`, `/metrics`, and paginated `/inspections` records. Inspection totals/latency use inspection counters; normal/anomalous/uncertain and category charts explicitly describe the latest loaded page.
- New inspection: multipart `POST /api/v1/inspections` with `file`, required `category`, and optional model/version/profile fields. Categories are read from available model metadata where present; otherwise the category field remains explicit and the API validates it. Model versions/profiles come from lifecycle metadata.
- Batch: multipart `POST /api/v1/inspections/batch`. The API is synchronous and returns per-item success/error records; the UI does not poll for jobs.
- History: `GET /api/v1/inspections` with server-side decision, status, model, date, sort and pagination parameters. The text search is limited to the current page because the API has no text-search field.
- Details and report: `GET /api/v1/inspections/{id}`, `/report`, `/image`, and `/anomaly-map`.
- Models and lifecycle versions: `/models`, `/models/{model_name}/versions`, `/models/{model_name}/versions/{version}`.
- Settings: `/health`, `/ready`, and `/mlops/health`.

`synthetic: true` is shown prominently on result surfaces. Uncertain and failed outcomes remain distinct. Heatmaps are displayed only when the API returns map data; a synthetic provider heatmap is labeled as synthetic and not a real defect localization. Structured reports are shown in the details view. PDF export is not implemented because the backend has no report-export endpoint.

The frontend has no authentication flow. Production deployments should use an authenticated same-origin reverse proxy or deliberately configure backend CORS and security controls. The API remains authoritative for upload decoding, limits and inference behavior. This dashboard does not claim production readiness or real-world performance.
