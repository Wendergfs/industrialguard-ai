from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from industrialguard.mlops.model_lifecycle import (
    FilesystemModelRegistry,
    RegistryError,
    configuration_fingerprint,
    sha256_file,
)


def create_pair(
    tmp_path: Path, *, model="padim", category="bracket_black", scales=None
):
    scales = scales or [1.0]
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"synthetic-checkpoint")
    calibration = tmp_path / "calibration.json"
    calibration.write_text(
        json.dumps(
            {
                "model_name": model,
                "category": category,
                "inference_scales": scales,
                "sample_count": 3,
                "quantile": 0.995,
            }
        ),
        encoding="utf-8",
    )
    config = {"image_size": 256, "scales": scales}
    manifest = {
        "schema_version": 1,
        "model_name": model,
        "model_version": "1",
        "registry_key": f"{model}:{category}:single",
        "category": category,
        "profile": "single",
        "checkpoint_artifacts": [
            {
                "kind": "checkpoint",
                "path": "model.pt",
                "sha256": sha256_file(checkpoint),
                "size_bytes": checkpoint.stat().st_size,
            }
        ],
        "calibration_artifact": {
            "kind": "calibration",
            "path": "calibration.json",
            "sha256": sha256_file(calibration),
        },
        "image_size": 256,
        "calibration_quantile": 0.995,
        "calibration_sample_count": 3,
        "inference_scales": scales,
        "configuration": config,
        "configuration_fingerprint": configuration_fingerprint(config),
        "software": {"python": "3.14"},
        "device": "cpu",
        "random_seed": 42,
        "source_execution_run_id": "synthetic-source",
        "source_evaluation_run_id": "synthetic-eval",
        "source_mlflow_run_id": None,
        "created_at": "2026-01-01T00:00:00+00:00",
        "lifecycle_status": "imported_existing_checkpoint",
        "evaluation_designation": "EXPLORATORY_TEST_REUSED_NOT_INDEPENDENT_VALIDATION",
        "metric_provenance": "synthetic fixture",
    }
    return manifest, checkpoint, calibration


def test_configuration_fingerprint_is_stable_and_strict():
    assert configuration_fingerprint({"b": 2, "a": 1}) == configuration_fingerprint(
        {"a": 1, "b": 2}
    )
    with pytest.raises(ValueError):
        configuration_fingerprint({"nan": float("nan")})


def test_registry_resolves_verified_pair_and_is_immutable(tmp_path):
    manifest, _, _ = create_pair(tmp_path)
    registry = FilesystemModelRegistry(tmp_path, tmp_path / "registry")
    registry.register(manifest)
    result = registry.resolve("padim", "1")
    assert (
        result.manifest["checkpoint_artifacts"][0]["sha256"]
        == manifest["checkpoint_artifacts"][0]["sha256"]
    )
    assert len(registry.list_versions("padim")) == 1
    with pytest.raises(RegistryError, match="Refusing to overwrite"):
        registry.register({**manifest, "metric_provenance": "changed"})


@pytest.mark.parametrize("which", ["checkpoint", "calibration"])
def test_registry_rejects_artifact_tampering(tmp_path, which):
    manifest, checkpoint, calibration = create_pair(tmp_path)
    registry = FilesystemModelRegistry(tmp_path, tmp_path / "registry")
    registry.register(manifest)
    (checkpoint if which == "checkpoint" else calibration).write_bytes(b"changed")
    with pytest.raises(RegistryError, match="hash mismatch"):
        registry.resolve("padim", "1")


def test_registry_rejects_calibration_profile_or_category_mismatch(tmp_path):
    manifest, _, calibration_path = create_pair(tmp_path)
    registry = FilesystemModelRegistry(tmp_path, tmp_path / "registry")
    calibration = json.loads(calibration_path.read_text())
    calibration["category"] = "connector"
    calibration_path.write_text(json.dumps(calibration))
    manifest["calibration_artifact"]["sha256"] = sha256_file(calibration_path)
    with pytest.raises(RegistryError, match="category"):
        registry.register(manifest)


def test_registry_rejects_path_traversal_and_bad_fingerprint(tmp_path):
    manifest, _, _ = create_pair(tmp_path)
    manifest["checkpoint_artifacts"][0]["path"] = "../outside.pt"
    registry = FilesystemModelRegistry(tmp_path, tmp_path / "registry")
    with pytest.raises(RegistryError, match="escapes"):
        registry.register(manifest)
    manifest, _, _ = create_pair(tmp_path)
    manifest["configuration_fingerprint"] = hashlib.sha256(b"wrong").hexdigest()
    with pytest.raises(RegistryError, match="fingerprint"):
        registry.register(manifest)
