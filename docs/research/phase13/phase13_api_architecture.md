# Phase 13 API architecture

## Request path

`POST /api/v1/inspections` and `/inspections/batch` use the existing FastAPI app factory and dependency container. The image service validates and decodes each upload in memory, converts it to RGB, and resizes it using the Phase 11 input convention. The inspection service resolves the configured provider's advertised model/category/version, checks the requested profile against configured scales, invokes that provider through a bounded semaphore, validates the result, writes source image and map artifacts under the configured storage root, and commits structured metadata to SQLAlchemy.

The mock remains the default and its results carry `synthetic=true`. A real provider must be selected explicitly. When the application constructs a Phase 11 PaDiM, PatchCore, or ensemble provider, the existing Phase 12 `RegisteredInferenceProvider` verifies the filesystem registry checkpoint and calibration pair before inference. No error path changes a real provider into a mock provider.

## Persistence and artifacts

The existing `predictions` table and `/predict` routes are retained. Phase 13 adds `inspection_batches` and `inspections` in Alembic revision `0002_create_inspections`. An inspection row contains category/model/version/profile, decision, anomaly score and threshold (scores are not probabilities), uncertainty, latency, metadata, synthetic flag, and fingerprints where the provider publishes them. Multiple ensemble checkpoint hashes are retained as a list. It stores artifact paths relative to the configured storage root; it does not expose machine paths.

Files use `STORAGE_PATH/inspections/{inspection_id}/original.{ext}` and optionally `anomaly-map.json`. The database retains map dimensions and metadata, while the full map remains a file artifact. Artifact reads resolve paths under the storage root and return 404 if missing or outside it.

Batch items execute sequentially, preserve successful and failed rows, and receive a batch state of `completed`, `partially_completed`, or `failed`. Requests and concurrent model calls are bounded by upload/batch limits and `MAX_INFERENCE_CONCURRENCY` (default 1). There is no queue service.

## Trust and security boundaries

- No authenticator is bundled. `AUTHENTICATION_ENABLED=false` keeps local development simple and unauthenticated. When enabled, all `/api/v1` routes require a `Principal` established by trusted upstream middleware; absent that identity they fail closed with 401. Root liveness routes remain public. Do not expose this local API publicly without a real authenticated gateway and deployment hardening.
- User metadata accepts only `product_id`, `operator_id`, `production_line`, and `work_order_id`; secret/path-style metadata keys are not accepted.
- Uploads are size-limited, decoded with Pillow verification, dimension-limited, RGB-converted, and never retained as temporary input files.
- Model and profile requests must match the active advertised provider configuration. The API does not permit selecting arbitrary local paths or silently switching providers.
- Synthetic output is labeled in all inspection responses and must not be presented as an actual model result.

## Limitations

The configured provider selects one active model/profile per process; requests cannot select among arbitrary registry versions. Registry validation remains the Phase 12 authority. Authentication, rate limiting, retention/deletion policy, object storage, deployment observability, and operational load testing are not implemented. Docker execution was not required for this phase.
