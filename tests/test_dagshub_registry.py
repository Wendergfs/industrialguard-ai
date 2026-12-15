from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from industrialguard.mlops.dagshub_registry import (
    MANIFEST_PATH_TAG,
    DagsHubModelRegistry,
)
from industrialguard.mlops.model_lifecycle import configuration_fingerprint, sha256_file


def _fixtures(root: Path) -> dict:
    checkpoint = root / "artifacts" / "model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic checkpoint")
    calibration = root / "calibration.json"
    calibration.write_text(
        json.dumps(
            {
                "category": "bracket_black",
                "model_name": "padim",
                "inference_scales": [1.0],
                "sample_count": 2,
                "quantile": 0.995,
            }
        ),
        encoding="utf-8",
    )
    config = {"input_resolution": 256}
    return {
        "schema_version": 1,
        "model_name": "padim",
        "model_version": "1",
        "registry_key": "padim:bracket_black:single",
        "category": "bracket_black",
        "profile": "single",
        "checkpoint_artifacts": [
            {
                "kind": "checkpoint",
                "component_model": "padim",
                "path": "artifacts/model.pt",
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
        "configuration_fingerprint": configuration_fingerprint(config),
        "software": {},
        "device": "cpu",
        "random_seed": 42,
        "source_execution_run_id": "historical-source",
        "source_evaluation_run_id": "historical-eval",
        "source_mlflow_run_id": None,
        "created_at": "2026-01-01T00:00:00Z",
        "lifecycle_status": "imported_existing_checkpoint",
        "evaluation_designation": "EXPLORATORY_TEST_REUSED_NOT_INDEPENDENT_VALIDATION",
        "metric_provenance": "synthetic test fixture",
    }


class FakeRemoteClient:
    def __init__(self, root: Path, manifest: dict):
        self.root = root
        self.manifest = manifest
        self.version = SimpleNamespace(
            name="padim",
            version="1",
            run_id="remote-run",
            tags={MANIFEST_PATH_TAG: "model_version/manifest.json"},
        )

    def download_artifacts(self, run_id, path, dst_path):
        assert run_id == "remote-run"
        target = Path(dst_path) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if path == "model_version/manifest.json":
            target.write_text(json.dumps(self.manifest), encoding="utf-8")
        else:
            target.write_bytes(b"synthetic checkpoint")
        return str(target)

    def search_model_versions(self, filter_string):
        assert filter_string == "name='padim'"
        return [self.version]

    def get_model_version(self, model_name, version):
        assert (model_name, version) == ("padim", "1")
        return self.version


def test_remote_manifest_is_authoritative_and_local_artifacts_are_hash_verified(
    tmp_path,
):
    manifest = _fixtures(tmp_path)
    registry = DagsHubModelRegistry(
        tmp_path, client=FakeRemoteClient(tmp_path, manifest)
    )
    entries = registry.list_versions("padim", verify=True)
    assert len(entries) == 1
    assert entries[0].manifest["registry_key"] == "padim:bracket_black:single"
    downloaded = registry.download_model_artifact(
        "padim", "1", "artifacts/model.pt", tmp_path / "download"
    )
    assert downloaded.read_bytes() == b"synthetic checkpoint"


def test_remote_manifest_identity_mismatch_is_rejected(tmp_path):
    manifest = _fixtures(tmp_path)
    manifest["model_version"] = "7"
    registry = DagsHubModelRegistry(
        tmp_path, client=FakeRemoteClient(tmp_path, manifest)
    )
    with pytest.raises(ValueError, match="identity differs"):
        registry.resolve("padim", "1", verify=False)


def test_remote_manifest_artifact_path_traversal_is_rejected(tmp_path):
    manifest = _fixtures(tmp_path)
    client = FakeRemoteClient(tmp_path, manifest)
    client.version.tags[MANIFEST_PATH_TAG] = "../private.json"
    registry = DagsHubModelRegistry(tmp_path, client=client)
    with pytest.raises(ValueError, match="unsafe"):
        registry.resolve("padim", "1", verify=False)


def test_remote_download_hash_mismatch_is_rejected(tmp_path):
    manifest = _fixtures(tmp_path)
    client = FakeRemoteClient(tmp_path, manifest)
    original_download = client.download_artifacts

    def altered_download(run_id, path, dst_path):
        if path == "model_version/manifest.json":
            return original_download(run_id, path, dst_path)
        return _write_bad_file(dst_path, path)

    client.download_artifacts = altered_download
    registry = DagsHubModelRegistry(tmp_path, client=client)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        registry.download_model_artifact(
            "padim", "1", "artifacts/model.pt", tmp_path / "download"
        )


def _write_bad_file(dst_path: str, path: str) -> str:
    target = Path(dst_path) / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"tampered")
    return str(target)
