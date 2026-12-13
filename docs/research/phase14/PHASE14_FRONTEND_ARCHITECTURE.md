# Phase 14 — Frontend Architecture

**Status:** implemented locally; no real inference or live-service smoke test was run.

## Runtime stack

- React 19 and TypeScript 5.8, bundled by Vite 6.
- React Router provides the persistent application shell and page navigation.
- TanStack Query owns API query caching, loading/error states, invalidation, and cancellation signals.
- Axios is centralized in `frontend/src/services/api.ts` for `/api/v1`, multipart fields, typed response handling, error normalization and artifact URL construction.
- Recharts renders activity and category summaries only from current API responses.
- Tailwind CSS and the existing `styles.css` token/component classes provide the responsive dark industrial UI.
- Vitest, jsdom, Testing Library and user-event provide synthetic UI tests.

## Structure and responsibilities

- `src/pages/`: dashboard, single/batch inspection, history/detail, models/detail, analytics and settings.
- `src/components/`: reusable page primitives, tables, upload validation, category field, result and anomaly-map visualization, notifications and error boundary.
- `src/layouts/AppLayout.tsx`: responsive navigation and live API connection status.
- `src/services/api.ts`: typed API operations and normalized `ApiClientError`.
- `src/hooks/useApi.ts`: query keys, cancellable queries, mutations and cache lifecycle.
- `src/types/api.ts`: TypeScript shapes matching FastAPI Pydantic response contracts.
- `src/utils/`: formatting and filtering of public model metadata.

## Data flow

```mermaid
flowchart LR
  Pages --> QueryHooks[TanStack Query hooks]
  QueryHooks --> Client[Central Axios client]
  Client --> API[FastAPI /api/v1]
  API --> Pydantic[Actual Phase 13 response schemas]
  Pages --> UI[Reusable components]
```

Mutation success invalidates inspection and metric queries. Details query the structured report and request the anomaly-map payload only when the report says it is available. Images are loaded only from the API-provided image URL. No map is synthesized by the frontend.

## Safety and display rules

- API-reported `synthetic: true` is shown on individual outputs; mock provider health also surfaces a synthetic warning.
- `normal`, `anomalous`, `uncertain`, failed and unclassified remain separate states.
- A score is described as an anomaly score, never a probability.
- Model availability is not described as production approval.
- Model/provider metadata keys or values that look like credentials, filesystem paths or artifact locations are omitted from display.
- The frontend contains no API secrets and no authentication implementation. Backend auth or an authenticated reverse proxy remains responsible for access control.
- No metrics or inspection rows are seeded. Aggregate inspection counters come from `/metrics`; outcome, activity and category chart counts explicitly cover only the loaded page because no aggregate breakdown endpoint exists.

## Known boundaries

- Category options come from available model `metadata.category` values. If the provider does not expose any, the user may enter a category and the backend validates it; the UI does not invent a category list.
- UI upload limits are build-time convenience values and must match backend `MAX_IMAGE_SIZE_MB`, `MAX_BATCH_SIZE`, and `MAX_IMAGE_DIMENSION`.
- Free-text search is page-local because the backend history route does not support a search parameter; decision, status, model, date, sort and pagination filters are server-side.
- PDF export is not implemented because no report export endpoint exists.
- Real API connectivity and browser-to-backend behavior were not smoke-tested in this phase.
