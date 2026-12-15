from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from industrialguard.api.config import APISettings
from industrialguard.api.inference.base import (
    InferenceInput,
    InferenceResult,
    ModelInfo,
)
from industrialguard.api.inference.lifecycle_guard import RegisteredInferenceProvider
from industrialguard.api.inference.mock_provider import MockInferenceProvider
from industrialguard.api.main import create_app
from industrialguard.mlops.model_lifecycle import (
    FilesystemModelRegistry,
    configuration_fingerprint,
    sha256_file,
)


def test_lifecycle_api_does_not_expose_local_artifact_paths(tmp_path, monkeypatch):
    root = tmp_path
    checkpoint = root / "checkpoint.pt"
    checkpoint.write_bytes(b"synthetic")
    calibration = root / "calibration.json"
    calibration.write_text(
        json.dumps(
            {
                "model_name": "padim",
                "category": "bracket_black",
                "inference_scales": [1.0],
                "sample_count": 2,
                "quantile": 0.995,
            }
        )
    )
    config = {"image_size": 256}
    manifest = {
        "schema_version": 1,
        "model_name": "padim",
        "model_version": "1",
        "registry_key": "padim:bracket_black:single",
        "category": "bracket_black",
        "profile": "single",
        "checkpoint_artifacts": [
            {
                "kind": "checkpoint",
                "path": "checkpoint.pt",
                "sha256": sha256_file(checkpoint),
            }
        ],
        "calibration_artifact": {
            "kind": "calibration",
            "path": "calibration.json",
            "sha256": sha256_file(calibration),
        },
        "image_size": 256,
        "calibration_quantile": 0.995,
        "calibration_sample_count": 2,
        "inference_scales": [1.0],
        "configuration": config,
        "device": "cpu",
        "configuration_fingerprint": configuration_fingerprint(config),
        "software": {},
        "random_seed": 42,
        "source_execution_run_id": "source",
        "source_evaluation_run_id": "evaluation",
        "source_mlflow_run_id": None,
        "created_at": "2026-01-01T00:00:00Z",
        "lifecycle_status": "imported_existing_checkpoint",
        "evaluation_designation": "EXPLORATORY_TEST_REUSED_NOT_INDEPENDENT_VALIDATION",
        "metric_provenance": "test",
    }
    FilesystemModelRegistry(root, root / "model_registry").register(manifest)
    monkeypatch.chdir(root)
    app = create_app(
        settings=APISettings(
            app_env="test",
            database_url="sqlite://",
            storage_path=tmp_path / "db",
            phase12_registry_dir=Path("model_registry"),
        ),
        inference_provider=MockInferenceProvider(),
    )
    with TestClient(app) as client:
        versions = client.get("/api/v1/models/padim/versions")
        detail = client.get("/api/v1/models/padim/versions/1")
        health = client.get("/api/v1/mlops/health")
        models = client.get("/api/v1/models")
    assert (
        versions.status_code
        == detail.status_code
        == health.status_code
        == models.status_code
        == 200
    )
    assert versions.json()["total"] == 1
    assert detail.json()["calibration_sha256"] == sha256_file(calibration)
    assert health.json()["registry_version_count"] == 1
    assert "checkpoint.pt" not in detail.text
    assert models.json()["items"][0]["synthetic"] is True


def test_real_inference_guard_requires_exact_registered_pair(tmp_path):
    category = "bracket_black"
    checkpoint = tmp_path / "artifacts" / "padim" / category / "model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic-checkpoint")
    calibration = tmp_path / "calibrations" / "single" / "padim" / f"{category}.json"
    calibration.parent.mkdir(parents=True)
    calibration.write_text(
        json.dumps(
            {
                "model_name": "padim",
                "category": category,
                "inference_scales": [1.0],
                "sample_count": 2,
                "quantile": 0.995,
            }
        )
    )
    config = {"image_size": 256}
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
        "calibration_sample_count": 2,
        "inference_scales": [1.0],
        "configuration": config,
        "device": "cpu",
        "configuration_fingerprint": configuration_fingerprint(config),
        "software": {},
        "random_seed": 42,
        "source_execution_run_id": "source",
        "source_evaluation_run_id": "evaluation",
        "source_mlflow_run_id": None,
        "created_at": "2026-01-01T00:00:00Z",
        "lifecycle_status": "imported_existing_checkpoint",
        "evaluation_designation": "EXPLORATORY_TEST_REUSED_NOT_INDEPENDENT_VALIDATION",
        "metric_provenance": "test",
    }
    FilesystemModelRegistry(tmp_path, tmp_path / "model_registry").register(manifest)

    class Provider:
        provider_name = "padim"
        model_kind = "padim"
        _scales = (1.0,)
        settings = SimpleNamespace(phase11_artifact_root=tmp_path / "artifacts")
        calls = 0

        def _calibration_path(self, model, sample_category):
            return (
                tmp_path / "calibrations" / "single" / model / f"{sample_category}.json"
            )

        def predict(self, image):
            self.calls += 1
            return InferenceResult(
                "normal", 0.1, 1.0, False, "PaDiM", "phase11", 1.0, synthetic=False
            )

        def list_models(self):
            return [
                ModelInfo(
                    "padim:bracket_black", "PaDiM", "phase11", "padim", True, False, {}
                )
            ]

        def is_available(self):
            return True

    provider = Provider()
    guarded = RegisteredInferenceProvider(
        provider,
        tmp_path,
        registry=FilesystemModelRegistry(tmp_path, tmp_path / "model_registry"),
    )
    listed = guarded.list_models()[0]
    assert listed.version == "phase12:1"
    assert listed.metadata["calibration_sha256"] == sha256_file(calibration)
    image = InferenceInput(
        np.zeros((8, 8, 3), dtype="float32"), 8, 8, {"category": category}
    )
    assert guarded.predict(image).model_version == "1"
    assert provider.calls == 1
    checkpoint.write_bytes(b"tampered")
    from industrialguard.mlops.model_lifecycle import RegistryError

    with pytest.raises(RegistryError, match="hash mismatch"):
        guarded.predict(image)
    assert provider.calls == 1
