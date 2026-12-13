# IndustrialGuard AI — Release scope for Phases 10–15

## Scope

This release groups the benchmark, model lifecycle, inspection API, dashboard,
and deployment work that accumulated after the Phase 8 baseline. Shared Phase
8.9 and Phase 9 contracts are prerequisites for the later benchmark and
governance paths and are recorded as prerequisite commits where included.

This document describes repository implementation status. It does not certify
dataset authorization, real model availability, production inference, or a
completed Docker runtime validation.

## Phase summary

| Phase | Scope | Verification status |
|---|---|---|
| 10 | Benchmark contracts, dataset inventory/scope, metrics, model selection, reproducible runner and documentation. | Synthetic tests pass in the local project environment. No new historical benchmark was run for this release. |
| 11 | Anomaly calibration/postprocessing, model comparison and model lifecycle inputs. | Synthetic/unit coverage passes; real-data execution is outside this release validation. |
| 12 | Model registry/lifecycle metadata and artifact identity checks. | Synthetic/unit coverage passes. Checkpoints and generated experiment artifacts remain external/local. |
| 13 | FastAPI inspection and prediction API, persistence, artifact service, migrations and mock provider. | API tests pass; real inference is not certified. |
| 14 | React/TypeScript inspection dashboard connected to API routes. | 19 frontend tests and production build pass. |
| 15 | Dockerfiles, Compose services, Nginx routing, persistence and deployment guides. | Compose static configuration passes. Local Docker Engine access was denied. GitHub Compose smoke validation for follow-up `cfa8f5e` was in progress when Actions API access became unavailable; image/runtime/persistence/backup status remains unverified here. |

## Runtime and data boundaries

- The API mock provider is for synthetic development and remains rejected by
  production configuration.
- Real model inference requires the separately managed model artifacts and
  compatible inference dependencies; this release did not validate it.
- Dataset archives, extracted data, checkpoints, caches, local MLflow stores,
  and generated experiment outputs are not source-release contents.
- The source Colab notebook currently contains saved outputs and execution
  counts. It is intentionally excluded from source commits until a sanitized
  package copy is prepared; the historical notebook is left untouched.
- DVC-managed configuration remains referenced by the existing pointer and is
  not copied into Git. No DVC remote operation was run during this release.

## Commit organization

The actual commit sequence and hashes are recorded in
[`GIT_COMMIT_HISTORY.md`](GIT_COMMIT_HISTORY.md). No release version or Git tag
is implied by this document.
