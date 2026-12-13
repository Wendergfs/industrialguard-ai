# IndustrialGuard AI API (Phase 13)

## Status and scope

This FastAPI application provides a versioned HTTP boundary, bounded image
preprocessing, interchangeable inference providers, and persistent prediction
metadata. The only implemented provider is **mock**. It computes synthetic
intensity-based outputs and marks every result with a synthetic flag; it is
not an IndustrialGuard model or evidence of defect-detection performance.

The PyTorch and ONNX provider names are reserved adapters. They report
unavailable until a separately validated model integration is implemented.
The application never searches for or loads checkpoints automatically.

Original uploaded image bytes are processed in memory and are not saved.
STORAGE_PATH contains the development SQLite database only. The configured
upload retention policy must remain UPLOAD_RETENTION_HOURS=0.

## Install

From the repository root, in the project environment:

~~~powershell
python -m pip install -e ".[api,api-test]"
~~~

.env.example documents configuration names but is not loaded automatically.
Set variables in the shell or your deployment platform. Do not place passwords
or database credentials in the example file or source control.

## Development startup

The development defaults explicitly select the synthetic mock provider and
create a SQLite database at
.cache/industrialguard/api/predictions.sqlite3.

~~~powershell
$env:APP_ENV = "development"
$env:INFERENCE_PROVIDER = "mock"
$env:API_HOST = "127.0.0.1"
$env:API_PORT = "8000"
python -m uvicorn industrialguard.api.main:app --host 127.0.0.1 --port 8000
~~~

Open Swagger at http://127.0.0.1:8000/docs. OpenAPI JSON is available at
/openapi.json.

Example synthetic development request:

~~~powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/predict -F "file=@sample.png;type=image/png"
~~~

Batch:

~~~powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/predict/batch -F "files=@sample-a.png;type=image/png" -F "files=@sample-b.png;type=image/png"
~~~

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| APP_ENV | development | development, test, or production |
| API_HOST | 127.0.0.1 | Uvicorn bind address |
| API_PORT | 8000 | Uvicorn port |
| DATABASE_URL | unset | SQLAlchemy URL; dev/test use explicit SQLite fallback |
| INFERENCE_PROVIDER | mock | mock, pytorch, or onnx |
| MAX_IMAGE_SIZE_MB | 10 | Per-file upload limit |
| MAX_BATCH_SIZE | 8 | Maximum images per batch |
| MAX_IMAGE_DIMENSION | 4096 | Maximum source width or height |
| IMAGE_SIZE | 256 | Square RGB model input size |
| STORAGE_PATH | .cache/industrialguard/api | Development database location |
| UPLOAD_RETENTION_HOURS | 0 | Must remain zero; originals are not retained |
| LOG_LEVEL | INFO | Application log level |
| API_VERSION | 0.1.0 | API/OpenAPI version |

Production requires an explicit PostgreSQL DATABASE_URL and a non-mock
provider selection. SQLite is rejected in production. Tables are not created
automatically in production; apply Alembic migrations first:

~~~powershell
$env:APP_ENV = "production"
$env:DATABASE_URL = "postgresql+psycopg://<user>:<password>@<host>:5432/<database>"
$env:INFERENCE_PROVIDER = "pytorch"
python -m alembic -c alembic.ini upgrade head
~~~

The URL above is a placeholder only. Supply credentials through the deployment
secret manager, not through shell history or committed files. The pytorch
provider remains unavailable until a validated adapter and model configuration
are delivered; selecting it does not load a checkpoint.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| GET /api/v1/health | Liveness, database status, provider name and timestamp |
| GET /api/v1/ready | Readiness check; returns 503 if database or provider is unavailable |
| POST /api/v1/predict | Validate and predict one multipart image |
| POST /api/v1/predict/batch | Process a bounded list of multipart images |
| GET /api/v1/results/{prediction_id} | Retrieve one persisted attempt |
| GET /api/v1/results | Paginated, filtered and sortable prediction history |
| GET /api/v1/models | List available models only |
| GET /api/v1/models/{model_id} | Retrieve an available model |
| GET /api/v1/metrics | Persistent prediction counts and inference statistics |

Supported image extensions are JPEG, PNG, BMP, TIFF and WebP. The service
checks extension, MIME type and decoded file format; rejects empty, corrupt,
oversized and excessive-dimension images; converts to RGB; and resizes to a
square using bilinear interpolation. Inputs are represented as HWC float32
values in [0, 1]. Uploads are bounded at the ASGI request layer and again per
file.

API errors use a stable JSON shape with an error code, safe message, request ID
and (when available) prediction ID. Internal exception text and uploaded bytes
are not returned or logged.

## Persistence

SQLAlchemy stores prediction attempts in the predictions table, including
status, filename basename, score, threshold, classification, provider/model
identity, latency, creation time, synthetic marker, safe error code and bounded
anomaly map. Original images are not stored. Alembic revision
0001_create_predictions creates the schema. Development/test modes may create
tables automatically; production must use migrations.

The anomaly-map contract stores a small numeric heatmap, its dimensions and
processing metadata. The mock heatmap is explicitly tagged as synthetic.

## Security and deployment limitations

This phase does not add authentication, authorization, rate limiting, TLS
termination or multi-tenant isolation. Keep the service on a trusted local
network during development. Before public or factory-network deployment, put
it behind authenticated TLS ingress and operational rate limits. Do not expose
the mock provider as an operational inspection system.

The current metrics error counter includes persisted failed attempts and
process-local errors that could not be persisted. The latter resets when the
process restarts.
