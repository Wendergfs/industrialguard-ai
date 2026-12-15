"""Synthetic integration tests for the persistent inspection API."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image

from industrialguard.api.config import APISettings
from industrialguard.api.inference.base import (
    InferenceInput,
    InferenceResult,
    ModelInfo,
)
from industrialguard.api.inference.lifecycle_guard import RegisteredInferenceProvider
from industrialguard.api.inference.mock_provider import MockInferenceProvider
from industrialguard.api.main import create_app
from industrialguard.api.services.artifact_store import LocalArtifactStore
from industrialguard.mlops.model_lifecycle import (
    FilesystemModelRegistry,
    configuration_fingerprint,
    sha256_file,
)


def _png(color: tuple[int, int, int] = (30, 80, 120)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (48, 32), color).save(output, format="PNG")
    return output.getvalue()


def _client(tmp_path) -> TestClient:
    settings = APISettings(
        app_env="test",
        database_url="sqlite://",
        storage_path=tmp_path / "artifacts",
        max_batch_size=3,
        max_image_size_mb=1,
        max_image_dimension=256,
        image_size=32,
    )
    return TestClient(
        create_app(settings=settings, inference_provider=MockInferenceProvider())
    )


def test_local_artifact_store_confines_paths_and_round_trips(tmp_path):
    store = LocalArtifactStore(tmp_path / "store")
    inspection_id = "12345678-1234-5678-1234-567812345678"
    relative = store.save(inspection_id, "original.png", b"synthetic")
    assert store.resolve(relative).read_bytes() == b"synthetic"
    assert store.resolve("../outside.txt") is None
    store.delete(relative)
    assert store.resolve(relative) is None


def test_single_inspection_persists_image_map_report_and_history(tmp_path):
    with _client(tmp_path) as client:
        response = client.post(
            "/api/v1/inspections",
            data={
                "category": "bracket_black",
                "metadata": json.dumps({"product_id": "part-7"}),
            },
            files={"file": ("part.png", _png(), "image/png")},
        )
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["decision"] == "normal"
        assert body["synthetic"] is True
        assert body["score_semantics"].endswith("not a probability")
        assert "D:\\" not in response.text
        assert client.get(body["image_url"]).content == _png()
        anomaly_map = client.get(body["anomaly_map_url"])
        assert anomaly_map.status_code == 200
        assert anomaly_map.json()["width"] == body["anomaly_map"]["width"]
        report = client.get(f"/api/v1/inspections/{body['inspection_id']}/report")
        assert report.status_code == 200
        assert report.json()["image_available"] is True
        history = client.get(
            "/api/v1/inspections", params={"category": "bracket_black"}
        )
        assert history.status_code == 200
        assert history.json()["total"] == 1
        assert (
            client.get(f"/api/v1/inspections/{body['inspection_id']}").status_code
            == 200
        )
        assert client.get("/api/v1/inspections/missing").status_code == 404
        metrics = client.get("/api/v1/metrics").json()
        assert metrics["inspections_completed"] == 1
        assert metrics["total_requests"] >= 1
        assert metrics["active_provider"] == "mock"


def test_inspection_validation_and_model_selection_are_explicit(tmp_path):
    with _client(tmp_path) as client:
        unsupported = client.post(
            "/api/v1/inspections",
            data={"category": "made_up"},
            files={"file": ("part.png", _png(), "image/png")},
        )
        assert unsupported.status_code == 422
        assert unsupported.json()["error"] == "unsupported_category"
        mismatch = client.post(
            "/api/v1/inspections",
            data={"category": "bracket_black", "model_name": "PaDiM"},
            files={"file": ("part.png", _png(), "image/png")},
        )
        assert mismatch.status_code == 404
        assert mismatch.json()["error"] == "unknown_model"
        bad_metadata = client.post(
            "/api/v1/inspections",
            data={"category": "bracket_black", "metadata": '{"secret_token":"x"}'},
            files={"file": ("part.png", _png(), "image/png")},
        )
        assert bad_metadata.status_code == 422
        corrupt = client.post(
            "/api/v1/inspections",
            data={"category": "bracket_black"},
            files={"file": ("bad.png", b"broken", "image/png")},
        )
        assert corrupt.status_code == 422
        assert corrupt.json()["error"] == "corrupt_image"
        assert corrupt.json()["inspection_id"]
        failed = client.get("/api/v1/inspections", params={"status": "failed"})
        assert failed.json()["total"] == 1


def test_jpeg_inspection_and_invalid_dimensions(tmp_path):
    jpeg = io.BytesIO()
    Image.new("RGB", (48, 32), (200, 120, 20)).save(jpeg, format="JPEG")
    with _client(tmp_path) as client:
        response = client.post(
            "/api/v1/inspections",
            data={"category": "bracket_black"},
            files={"file": ("part.jpg", jpeg.getvalue(), "image/jpeg")},
        )
        assert response.status_code == 201, response.text
        assert client.get(response.json()["image_url"]).content == jpeg.getvalue()
        wide = io.BytesIO()
        Image.new("RGB", (257, 10)).save(wide, format="PNG")
        invalid = client.post(
            "/api/v1/inspections",
            data={"category": "bracket_black"},
            files={"file": ("wide.png", wide.getvalue(), "image/png")},
        )
        assert invalid.status_code == 422
        assert invalid.json()["error"] == "invalid_dimensions"


def test_batch_inspection_keeps_item_failures_and_records_status(tmp_path):
    with _client(tmp_path) as client:
        response = client.post(
            "/api/v1/inspections/batch",
            data={
                "category": "bracket_black",
                "item_metadata": json.dumps(
                    [{"product_id": "ok"}, {"product_id": "bad"}]
                ),
            },
            files=[
                ("files", ("good.png", _png(), "image/png")),
                ("files", ("bad.png", b"broken", "image/png")),
            ],
        )
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["status"] == "partially_completed"
        assert (body["succeeded"], body["failed"]) == (1, 1)
        assert body["items"][0]["inspection"]["synthetic"] is True
        assert body["items"][1]["error"]["code"] == "corrupt_image"
        assert body["items"][1]["error"]["inspection_id"]
        filtered = client.get(
            "/api/v1/inspections", params={"batch_id": body["batch_id"]}
        )
        assert filtered.json()["total"] == 2


def test_batch_limit_and_empty_batch_validation(tmp_path):
    with _client(tmp_path) as client:
        empty = client.post(
            "/api/v1/inspections/batch", data={"category": "bracket_black"}
        )
        assert empty.status_code == 422
        too_many = client.post(
            "/api/v1/inspections/batch",
            data={"category": "bracket_black"},
            files=[("files", (f"{i}.png", _png(), "image/png")) for i in range(4)],
        )
        assert too_many.status_code == 413


def test_authentication_boundary_is_local_off_and_fails_closed_when_enabled(tmp_path):
    with _client(tmp_path) as client:
        assert client.get("/api/v1/models").status_code == 200
    settings = APISettings(
        app_env="test",
        database_url="sqlite://",
        storage_path=tmp_path / "auth-artifacts",
        authentication_enabled=True,
    )
    with TestClient(
        create_app(settings=settings, inference_provider=MockInferenceProvider())
    ) as client:
        response = client.get("/api/v1/models")
        assert response.status_code == 401
        assert response.json()["error"] == "http_401"


def test_registered_non_synthetic_provider_inspection_uses_verified_registry_pair(
    tmp_path,
):
    category = "bracket_black"
    checkpoint = tmp_path / "artifacts" / "padim" / category / "model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic-checkpoint-fixture")
    calibration = tmp_path / "calibrations" / "single" / "padim" / f"{category}.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text(
        json.dumps(
            {
                "model_name": "padim",
                "category": category,
                "inference_scales": [1.0],
                "sample_count": 4,
                "quantile": 0.995,
            }
        )
    )
    config = {"input_size": 32}
    manifest = {
        "schema_version": 1,
        "model_name": "padim",
        "model_version": "1",
        "registry_key": "padim:bracket_black:single",
        "category": category,
        "profile": "single",
        "checkpoint_artifacts": [
            {
                "kind": "checkpoint",
                "component_model": "padim",
                "path": checkpoint.relative_to(tmp_path).as_posix(),
                "sha256": sha256_file(checkpoint),
            }
        ],
        "calibration_artifact": {
            "kind": "calibration",
            "path": calibration.relative_to(tmp_path).as_posix(),
            "sha256": sha256_file(calibration),
        },
        "image_size": 256,
        "calibration_quantile": 0.995,
        "calibration_sample_count": 4,
        "inference_scales": [1.0],
        "configuration": config,
        "device": "cpu",
        "configuration_fingerprint": configuration_fingerprint(config),
        "software": {},
        "random_seed": 42,
        "source_execution_run_id": "synthetic-fixture",
        "source_evaluation_run_id": "synthetic-fixture",
        "source_mlflow_run_id": None,
        "created_at": "2026-01-01T00:00:00Z",
        "lifecycle_status": "imported_existing_checkpoint",
        "evaluation_designation": "EXPLORATORY_TEST_REUSED_NOT_INDEPENDENT_VALIDATION",
        "metric_provenance": "synthetic",
    }
    FilesystemModelRegistry(tmp_path, tmp_path / "registry").register(manifest)

    class FixtureProvider:
        provider_name = "padim"
        model_kind = "padim"
        _scales = (1.0,)
        settings = SimpleNamespace(phase11_artifact_root=tmp_path / "artifacts")

        def _calibration_path(self, model, sample_category):
            return (
                tmp_path / "calibrations" / "single" / model / f"{sample_category}.json"
            )

        def is_available(self):
            return True

        def list_models(self):
            return [
                ModelInfo(
                    "padim:bracket_black",
                    "PaDiM",
                    "fixture",
                    "padim",
                    True,
                    False,
                    {"category": category},
                )
            ]

        def predict(self, image: InferenceInput):
            assert image.metadata["category"] == category
            return InferenceResult(
                "normal", 0.2, 1.0, False, "PaDiM", "1", 1.0, synthetic=False
            )

    provider = RegisteredInferenceProvider(
        FixtureProvider(),
        tmp_path,
        registry=FilesystemModelRegistry(tmp_path, tmp_path / "registry"),
    )
    app = create_app(
        settings=APISettings(
            app_env="test",
            database_url="sqlite://",
            inference_provider="padim",
            storage_path=tmp_path / "api",
            max_image_dimension=256,
            image_size=32,
            phase12_registry_dir=Path("registry"),
        ),
        inference_provider=provider,
    )
    app.state.project_root = tmp_path
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/inspections",
            data={"category": category, "model_version": "phase12:1"},
            files={"file": ("fixture.png", _png(), "image/png")},
        )
    assert response.status_code == 201, response.text
    assert response.json()["synthetic"] is False
    assert response.json()["model_version"] == "1"
    assert response.json()["checkpoint_sha256"] == [sha256_file(checkpoint)]
    assert response.json()["calibration_sha256"] == sha256_file(calibration)
