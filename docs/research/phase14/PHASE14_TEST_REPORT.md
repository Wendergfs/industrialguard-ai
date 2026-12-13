# Phase 14 — Test and Verification Report

**Verification date:** 2026-12-13
**Scope:** frontend build/tests and relevant synthetic Phase 13 API regression tests.

## Results

| Check | Command | Result |
|---|---|---|
| TypeScript and production bundle | `cd frontend; npm.cmd run build` | PASS — `tsc -b` completed; Vite 6.4.6 production bundle completed. |
| Frontend tests | `cd frontend; npm.cmd test -- --reporter=dot` | PASS — 2 test files, 19 tests passed. |
| Backend inspection, API, lifecycle regressions | `.\.venv\Scripts\python.exe -m pytest tests/test_api_inspections.py tests/test_api_backend.py tests/test_api_model_lifecycle.py -q` (fallback to `pytest` if the local venv is absent) | PASS — 25 passed; 13 existing `langsmith` deprecation warnings. Command resolved to global Python 3.14 because `.venv` was absent. Tests use synthetic fixtures/mock provider. |
| Frontend lint | `npm.cmd run` | NOT CONFIGURED — package scripts contain no lint command and no ESLint dependency/configuration was found in the inspected frontend package. |
| `git diff --check` | `git diff --check` | PASS for tracked diffs — no whitespace errors; Git emitted only existing LF-to-CRLF working-copy warnings. Untracked files are not examined by ordinary `git diff --check`. |
| Local synthetic HTTP API smoke | Temporary FastAPI/uvicorn process under Python 3.12 with `APP_ENV=test`, `INFERENCE_PROVIDER=mock`, isolated temporary storage, plus a Node `fetch` client posting a generated 16×16 PNG | PASS — health 200; readiness 200; synthetic inspection 201 with `synthetic=true`; detail/report/image/anomaly-map 200; history returned 1 item; metrics 200. Server and temporary state were stopped/removed. This was an HTTP API smoke, not a browser-driven frontend E2E test. |
| Browser-driven frontend E2E | Not run | NOT VERIFIED — the live smoke used an HTTP client directly; it did not launch a browser or exercise the UI against the backend. |

## Frontend test coverage

The 19 synthetic tests cover the typed Phase 13 request routes and multipart fields, API base URL and error normalization including unreachable-backend behavior, artifact URL creation, public metadata filtering, safe upload-limit configuration, dashboard metrics and loading/errors, page navigation, server-side history decision filtering and page-local search, image validation, single upload success/failure with synthetic marking, batch partial failure, inspection report and map handling, uncertain and missing-map states, model detail/version UI, responsive navigation and settings URL validation.

All test images and API responses are synthetic fixtures. These results establish UI/client contract behavior, not inference performance.

## Initial verification failures and fixes

The first strict TypeScript run identified outdated tests importing the former prediction hooks/types. Those fixtures were replaced with the current `InspectionResponse` / Phase 13 hooks. Subsequent checks passed. Additional test runs caught an unset category default, missing mocked hook exports, a test-only canvas stub, and ambiguous text assertions; these were fixed before the final passing result.

## Remaining limitations

- No configured lint tool/script exists in this frontend package.
- The local API HTTP smoke exercised persistence and artifact retrieval with the mock provider, but browser-driven frontend-to-backend interaction remains unverified.
- Backend regression tests emitted 13 third-party deprecation warnings from `langsmith`; they did not fail.
- No real dataset, model checkpoint, training, inference, DVC, remote MLflow or DagsHub was accessed.
