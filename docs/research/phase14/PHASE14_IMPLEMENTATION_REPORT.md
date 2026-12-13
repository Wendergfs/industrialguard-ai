# Phase 14 — Implementation Report

**Date:** 2026-12-13
**Repository base observed:** branch `master`, HEAD `90bf34f77346ed0616abd8c9d67edf656f493b87`
**Status:** frontend implementation integrated against Phase 13 contracts; no commit or push.

## Implemented

- Reused the existing React 19, TypeScript, Vite, Router, TanStack Query, Axios, Tailwind, Recharts, Lucide and Vitest application.
- Replaced stale `/predict` and `/results` frontend service calls with actual Phase 13 inspection routes and Pydantic response shapes.
- Centralized request methods, multipart forms, base URL resolution, query cancellation, artifact URL resolution, and API error normalization.
- Updated the dashboard to show API inspection totals and latency plus clearly scoped latest-page normal/anomalous/uncertain, category, activity and recent anomaly views.
- Added server-filtered inspection history with pagination; page-local filename/ID search is labeled as such.
- Integrated category values from provider model metadata, model/version/profile selection where lifecycle metadata is exposed, single and bounded batch inspection, inspection details/report, original image and anomaly-map retrieval, models and integrity-verified lifecycle version details, health/readiness/MLOps status, and browser backend URL settings.
- Preserved synthetic badges and uncertain outcomes; no synthetic metrics, results, or heatmaps are seeded. The frontend renders maps only from API-returned values.
- Filtered model metadata display to avoid exposing path-, credential-, URI- or location-like values. No credentials are added to frontend code.
- Added `frontend/.env.example`, refreshed frontend startup/API documentation, and removed the duplicate stylesheet import.

## Intentionally not implemented

- PDF report export: no backend export endpoint exists.
- Frontend authentication: the backend has an optional authentication boundary, but the existing frontend has no authentication protocol. A secured deployment needs an authenticated same-origin proxy or a separately designed auth flow.
- Aggregate anomaly rate, outcome totals, or category totals for all history: `/metrics` does not expose those inspection aggregates. Dashboard charts therefore disclose that their outcome/category counts use only the latest page.
- Real inference or production-readiness claims.

## Files changed by Phase 14 work

- `frontend/src/types/api.ts`
- `frontend/src/services/api.ts`
- `frontend/src/hooks/useApi.ts`
- `frontend/src/components/CategoryField.tsx` (new)
- `frontend/src/components/InspectionTable.tsx`
- `frontend/src/components/ResultCard.tsx`
- `frontend/src/components/AnomalyMapVisual.tsx`
- `frontend/src/components/UploadDropzone.tsx`
- `frontend/src/pages/DashboardPage.tsx`
- `frontend/src/pages/InspectionPage.tsx`
- `frontend/src/pages/BatchInspectionPage.tsx`
- `frontend/src/pages/ResultsPage.tsx`
- `frontend/src/pages/ResultDetailPage.tsx`
- `frontend/src/pages/AnalyticsPage.tsx`
- `frontend/src/pages/ModelDetailPage.tsx`
- `frontend/src/pages/ModelsPage.tsx`
- `frontend/src/pages/SettingsPage.tsx`
- `frontend/src/utils/publicMetadata.ts` (new)
- `frontend/src/utils/config.ts` (new)
- `frontend/src/main.tsx`
- `frontend/src/test/app.test.tsx`
- `frontend/src/test/api.test.ts` (new)
- `frontend/src/test/setup.ts`
- `frontend/README.md`
- `frontend/.env.example` (new)
- `docs/research/phase14/PHASE14_IMPLEMENTATION_REPORT.md`
- `docs/research/phase14/PHASE14_FRONTEND_ARCHITECTURE.md`
- `docs/research/phase14/PHASE14_API_INTEGRATION.md`
- `docs/research/phase14/PHASE14_TEST_REPORT.md`

## Local startup

Use the existing backend setup documented at `docs/api/README.md`; from `frontend/`, run `npm.cmd ci`, then `npm.cmd run dev`. The local Vite proxy defaults to `http://127.0.0.1:8000`. Frontend environment values are documented in `frontend/.env.example` and must not contain secrets.

## Evidence boundary

The frontend tests and the backend regression tests use synthetic/mock providers and fixtures. A separate local HTTP smoke used a generated synthetic image and the mock provider against a temporary FastAPI process and isolated storage; health, readiness, inspection creation, history, report, original image, anomaly-map, and metrics routes responded successfully. This did not run the frontend in a browser. No dataset, checkpoint, DVC, remote MLflow, DagsHub or real inference was accessed. No claim of browser-driven end-to-end validation is made.
