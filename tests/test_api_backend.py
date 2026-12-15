"""Synthetic-only tests for the Phase 13 API and mock inference boundary."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, event, inspect
from sqlalchemy.exc import OperationalError

from industrialguard.api.config import APISettings
from industrialguard.api.database.session import create_database_engine
from industrialguard.api.inference.mock_provider import MockInferenceProvider
from industrialguard.api.inference.registry import UnavailableInferenceProvider
from industrialguard.api.main import create_app
from industrialguard.api.services.request_size_limit import RequestBodyLimitMiddleware


def png_bytes(*, color: tuple[int, int, int] = (50, 80, 100)) -> bytes:
    image = Image.new("RGB", (40, 24), color)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def test_settings_require_postgresql_in_production_and_reject_mock():
    with pytest.raises(ValueError, match="DATABASE_URL is required"):
        APISettings(app_env="production").validate()
    with pytest.raises(ValueError, match="must use PostgreSQL"):
        APISettings(app_env="production", database_url="sqlite:///prod.db").validate()
    with pytest.raises(ValueError, match="mock provider is disabled"):
        APISettings(
            app_env="production",
            database_url="postgresql+psycopg://user:pass@localhost/db",
        ).validate()
    with pytest.raises(ValueError, match="requires Phase 12 registered-model"):
        APISettings(
            inference_provider="padim",
            require_registered_model_for_real_inference=False,
        ).validate()
    postgres = APISettings(
        app_env="development", database_url="postgresql://user:pass@localhost/db"
    )
    assert postgres.effective_database_url.startswith("postgresql+psycopg://")
    production = APISettings(
        app_env="production",
        database_url="postgresql+psycopg://user:pass@localhost/db",
        inference_provider="pytorch",
        mlflow_credentials_configured=True,
    )
    with pytest.raises(ValueError, match="not permitted in production"):
        create_app(settings=production, inference_provider=MockInferenceProvider())


def test_api_settings_reject_local_mlflow_and_tracking_disable():
    with pytest.raises(ValueError, match="only supported MLflow backend"):
        APISettings(mlflow_backend="local").validate()
    with pytest.raises(ValueError, match="cannot be disabled"):
        APISettings(mlflow_tracking_enabled=False).validate()


@pytest.fixture
def api_client(tmp_path):
    settings = APISettings(
        app_env="test",
        database_url="sqlite://",
        storage_path=tmp_path,
        max_image_size_mb=1,
        max_batch_size=2,
        max_image_dimension=256,
        image_size=32,
    )
    app = create_app(settings=settings, inference_provider=MockInferenceProvider())
    with TestClient(app) as client:
        yield client


def test_health_ready_openapi_and_model_listing(api_client):
    health = api_client.get("/api/v1/health")
    root_health = api_client.get("/health")
    ready = api_client.get("/api/v1/ready")
    docs = api_client.get("/openapi.json")
    swagger = api_client.get("/docs")
    models = api_client.get("/api/v1/models")

    assert health.status_code == 200
    assert root_health.status_code == 200
    assert health.json()["database_status"] == "ok"
    assert health.json()["inference_provider"] == "mock"
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert docs.status_code == 200
    assert swagger.status_code == 200
    assert "/api/v1/predict" in docs.json()["paths"]
    assert "/api/v1/inspections" in docs.json()["paths"]
    assert "/api/v1/inspections/batch" in docs.json()["paths"]
    assert models.status_code == 200
    assert models.json()["total"] == 1
    assert models.json()["items"][0]["synthetic"] is True
    assert (
        api_client.get(
            f"/api/v1/models/{models.json()['items'][0]['model_id']}"
        ).status_code
        == 200
    )
    assert api_client.get("/api/v1/models/not-available").status_code == 404


def test_synthetic_prediction_is_marked_and_persisted(api_client):
    response = api_client.post(
        "/api/v1/predict",
        files={"file": ("part.png", png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["synthetic"] is True
    assert result["inference_provider"] == "mock"
    assert result["model_name"] == "Synthetic Mock Detector"
    assert result["filename"] == "part.png"
    assert result["status"] == "success"
    assert result["anomaly_map"]["width"] <= 16
    assert result["anomaly_map"]["metadata"]["kind"] == "synthetic_mean_intensity"
    assert list(api_client.app.state.settings.storage_path.iterdir()) == []

    fetched = api_client.get(f"/api/v1/results/{result['prediction_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["prediction_id"] == result["prediction_id"]
    listed = api_client.get(
        "/api/v1/results", params={"limit": 1, "sort_by": "created_at"}
    )
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["prediction_id"] == result["prediction_id"]


@pytest.mark.parametrize(
    ("filename", "mime", "payload", "expected_error", "status"),
    [
        ("part.gif", "image/gif", b"GIF89a", "unsupported_extension", 422),
        ("part.png", "image/jpeg", png_bytes(), "mime_mismatch", 422),
        ("part.png", "image/png", b"not a png", "corrupt_image", 422),
        ("part.png", "image/png", b"x" * (1024 * 1024 + 1), "image_too_large", 413),
    ],
)
def test_upload_validation_errors_are_normalized_and_recorded(
    api_client, filename, mime, payload, expected_error, status
):
    response = api_client.post(
        "/api/v1/predict", files={"file": (filename, payload, mime)}
    )
    assert response.status_code == status
    body = response.json()
    assert body["error"] == expected_error
    assert body["prediction_id"]
    assert (
        api_client.get(f"/api/v1/results/{body['prediction_id']}").json()["status"]
        == "error"
    )
    assert (
        api_client.get("/api/v1/results", params={"status": "error"}).json()["total"]
        >= 1
    )


def test_corrupt_empty_and_traversal_filename_handling(api_client):
    empty = api_client.post(
        "/api/v1/predict", files={"file": ("empty.png", b"", "image/png")}
    )
    assert empty.status_code == 422
    good = api_client.post(
        "/api/v1/predict",
        files={"file": ("../../part.png", png_bytes(), "image/png")},
    )
    assert good.status_code == 200
    assert good.json()["filename"] == "part.png"


def test_magic_format_and_dimension_validation(api_client):
    jpeg_stream = io.BytesIO()
    Image.new("RGB", (20, 20), (0, 0, 0)).save(jpeg_stream, format="JPEG")
    wrong_magic = api_client.post(
        "/api/v1/predict",
        files={"file": ("part.png", jpeg_stream.getvalue(), "image/png")},
    )
    assert wrong_magic.status_code == 422
    assert wrong_magic.json()["error"] == "format_mismatch"

    large_dimensions = io.BytesIO()
    Image.new("RGB", (257, 20), (0, 0, 0)).save(large_dimensions, format="PNG")
    dimensions = api_client.post(
        "/api/v1/predict",
        files={"file": ("wide.png", large_dimensions.getvalue(), "image/png")},
    )
    assert dimensions.status_code == 422
    assert dimensions.json()["error"] == "invalid_dimensions"


def test_streaming_request_limit_rejects_oversized_body():
    async def exercise():
        messages = [{"type": "http.request", "body": b"123456", "more_body": False}]

        async def receive():
            return messages.pop(0)

        sent = []

        async def send(message):
            sent.append(message)

        async def downstream(scope, _receive, _send):
            await _receive()
            raise AssertionError("Oversized body reached the application")

        middleware = RequestBodyLimitMiddleware(downstream, max_bytes=5)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/predict",
            "headers": [],
        }
        await middleware(scope, receive, send)
        return sent

    sent = asyncio.run(exercise())
    assert sent[0]["status"] == 413
    assert json.loads(sent[1]["body"])["error"] == "request_too_large"


def test_batch_prediction_limit_items_and_metrics(api_client):
    one = ("files", ("one.png", png_bytes(), "image/png"))
    two = ("files", ("two.png", png_bytes(color=(220, 220, 220)), "image/png"))
    response = api_client.post("/api/v1/predict/batch", files=[one, two])
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert body["successful"] == 2
    assert body["failed"] == 0

    too_many_settings = APISettings(
        app_env="test", database_url="sqlite://", max_batch_size=1, image_size=32
    )
    app = create_app(
        settings=too_many_settings, inference_provider=MockInferenceProvider()
    )
    with TestClient(app) as client:
        rejected = client.post("/api/v1/predict/batch", files=[one, two])
        assert rejected.status_code == 413
        assert rejected.json()["error"] == "batch_too_large"

    metrics = api_client.get("/api/v1/metrics")
    assert metrics.status_code == 200
    assert metrics.json()["total_predictions"] == 2
    assert metrics.json()["successful_predictions"] == 2
    assert metrics.json()["anomalies_detected"] == 1
    assert metrics.json()["average_inference_time_ms"] >= 0
    filtered = api_client.get(
        "/api/v1/results", params={"is_anomaly": True, "limit": 1}
    )
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["is_anomaly"] is True


def test_batch_keeps_item_level_validation_errors(api_client):
    response = api_client.post(
        "/api/v1/predict/batch",
        files=[
            ("files", ("good.png", png_bytes(), "image/png")),
            ("files", ("bad.png", b"corrupt", "image/png")),
        ],
    )
    assert response.status_code == 200
    body = response.json()
    assert body["successful"] == 1
    assert body["failed"] == 1
    assert body["results"][1]["error"]["code"] == "corrupt_image"
    assert body["results"][1]["error"]["prediction_id"]


def test_unavailable_real_provider_is_not_advertised_and_blocks_readiness(api_client):
    settings = APISettings(
        app_env="test", database_url="sqlite://", inference_provider="pytorch"
    )
    app = create_app(
        settings=settings,
        inference_provider=UnavailableInferenceProvider("pytorch"),
    )
    with TestClient(app) as client:
        assert client.get("/api/v1/models").json()["total"] == 0
        assert client.get("/api/v1/ready").status_code == 503
        response = client.post(
            "/api/v1/predict",
            files={"file": ("part.png", png_bytes(), "image/png")},
        )
        assert response.status_code == 503
        assert response.json()["error"] == "inference_provider_unavailable"
        batch = client.post(
            "/api/v1/predict/batch",
            files=[("files", ("part.png", png_bytes(), "image/png"))],
        )
        assert batch.status_code == 200
        assert batch.json()["failed"] == 1
        assert client.get("/api/v1/metrics").json()["errors"] == 2


def test_database_failure_is_reported_by_health_readiness_and_api():
    settings = APISettings(app_env="test", database_url="sqlite://")
    engine = create_database_engine(settings)

    @event.listens_for(engine, "before_cursor_execute")
    def fail_database(*_args, **_kwargs):
        raise OperationalError(
            "synthetic database failure", {}, RuntimeError("offline")
        )

    app = create_app(
        settings=settings, inference_provider=MockInferenceProvider(), engine=engine
    )
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        ready = client.get("/api/v1/ready")
        failed = client.get("/api/v1/metrics")
        assert health.status_code == 200
        assert health.json()["database_status"] == "unavailable"
        assert ready.status_code == 503
        assert failed.status_code == 503
        assert failed.json()["error"] == "database_unavailable"


def test_alembic_migration_builds_prediction_schema_in_temporary_sqlite(
    tmp_path, monkeypatch
):
    database_path = tmp_path / "migrated.sqlite3"
    database_url = f"sqlite:///{database_path.as_posix()}"
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("DATABASE_URL", database_url)
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))

    command.upgrade(config, "head")

    engine = create_engine(database_url)
    try:
        inspector = inspect(engine)
        assert "predictions" in inspector.get_table_names()
        columns = {column["name"] for column in inspector.get_columns("predictions")}
        assert {
            "id",
            "filename",
            "anomaly_score",
            "inference_provider",
            "status",
            "anomaly_map",
        }.issubset(columns)
        index_names = {index["name"] for index in inspector.get_indexes("predictions")}
        assert {
            "ix_predictions_created_at",
            "ix_predictions_status",
            "ix_predictions_model_name",
            "ix_predictions_is_anomaly",
        }.issubset(index_names)
        assert {"inspections", "inspection_batches"}.issubset(
            inspector.get_table_names()
        )
    finally:
        engine.dispose()
