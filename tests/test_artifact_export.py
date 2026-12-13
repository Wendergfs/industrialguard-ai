from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from industrialguard.mlops.artifact_export import (
    EXPORT_MANIFEST_NAME,
    ExportSource,
    ExportValidationError,
    export_versioned_artifacts,
    fetch_exact_mlflow_runs,
    list_mlflow_artifacts,
    sha256_file,
    validate_export_directory,
)


def source_item(
    source: Path, destination: str, *, required: bool = True, kind: str = "test"
) -> ExportSource:
    return ExportSource(
        source=source,
        destination=destination,
        source_relative_path=f"attempt/{source.name}",
        required=required,
        artifact_type=kind,
    )


def run_export(tmp_path: Path, sources: list[ExportSource]) -> Path:
    return export_versioned_artifacts(
        sources=sources,
        export_root=tmp_path / "drive",
        execution_id="exec-001",
        benchmark_run_id="benchmark-001",
        mlflow_run_ids=["mlflow-001"],
        diagnostic_policy="representative",
        metadata={"git_commit_sha": "synthetic-sha"},
    )


def test_empty_inventory_cannot_be_published_as_complete(tmp_path: Path):
    with pytest.raises(ValueError, match="at least one mandatory source"):
        run_export(tmp_path, [])


def test_successful_export_covers_nested_checksum_named_files(tmp_path: Path):
    config = tmp_path / "config.json"
    nested = tmp_path / "checksums.json"
    config.write_text('{"seed":42}', encoding="utf-8")
    nested.write_text('{"nested":"is data"}', encoding="utf-8")

    destination = export_versioned_artifacts(
        sources=[
            source_item(config, "attempt/config.json", kind="effective_config"),
            source_item(nested, "mlflow_artifacts/run/checksums.json", kind="mlflow"),
        ],
        export_root=tmp_path / "drive",
        execution_id="exec-001",
        benchmark_run_id="benchmark-001",
        mlflow_run_ids=["mlflow-001"],
        diagnostic_policy="all",
        metadata={"validation_fraction": 0.1},
    )
    manifest = json.loads((destination / EXPORT_MANIFEST_NAME).read_text())
    assert manifest["status"] == "complete"
    assert manifest["schema_version"] == 1
    assert manifest["diagnostic_policy"] == "all"
    assert manifest["manifest_excludes_itself"] is True
    paths = {entry["path"] for entry in manifest["files"]}
    assert paths == {"attempt/config.json", "mlflow_artifacts/run/checksums.json"}
    assert EXPORT_MANIFEST_NAME not in paths
    for entry in manifest["files"]:
        exported = destination / entry["path"]
        assert exported.stat().st_size == entry["size_bytes"]
        assert sha256_file(exported) == entry["sha256"]
    assert validate_export_directory(destination)["status"] == "complete"
    assert not list((tmp_path / "drive").glob(".exec-001.staging-*"))


def test_export_manifest_preserves_explicit_source_and_package_provenance(
    tmp_path: Path,
):
    payload = tmp_path / "environment.json"
    payload.write_text('{"source_commit_sha":null}', encoding="utf-8")
    provenance = {
        "source_commit_sha": "a" * 40,
        "source_worktree_dirty": True,
        "source_git_available_at_packaging": True,
        "runtime_git_available": False,
        "source_provenance_source": "package_metadata",
        "source_provenance_status": "valid",
        "package_sha256": "b" * 64,
        "git_commit_sha": "a" * 40,
        "git_worktree_dirty": True,
        "dataset_fingerprint_sha256": "c" * 64,
    }
    destination = export_versioned_artifacts(
        sources=[source_item(payload, "environment.json", kind="environment")],
        export_root=tmp_path / "drive",
        execution_id="provenance-export",
        benchmark_run_id="benchmark-001",
        mlflow_run_ids=["mlflow-001"],
        diagnostic_policy="representative",
        metadata=provenance,
    )

    manifest = json.loads((destination / EXPORT_MANIFEST_NAME).read_text())

    assert manifest["metadata"] == provenance


def test_missing_mandatory_source_writes_failure_report_without_marker(
    tmp_path: Path,
):
    missing = tmp_path / "missing.pt"
    with pytest.raises(ExportValidationError) as caught:
        run_export(tmp_path, [source_item(missing, "checkpoint/model.pt")])

    report = json.loads(caught.value.report_path.read_text())
    assert report["status"] == "failed"
    assert any("Missing mandatory" in error for error in report["errors"])
    assert not list((tmp_path / "drive").glob("exec-001-export-*/export_manifest.json"))


def test_symlink_source_is_rejected_without_copying_target(tmp_path: Path):
    target = tmp_path / "outside-private-artifact.json"
    target.write_text('{"private":true}', encoding="utf-8")
    source_link = tmp_path / "source-link.json"
    try:
        source_link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"File symlinks are unavailable: {exc}")

    with pytest.raises(ExportValidationError, match="did not validate") as caught:
        run_export(tmp_path, [source_item(source_link, "artifact.json")])

    assert "Refusing symlink source path" in caught.value.report_path.read_text()
    assert not list((tmp_path / "drive").glob("exec-001-export-*/artifact.json"))


def test_corrupted_destination_copy_is_rejected(tmp_path: Path):
    source = tmp_path / "metric.json"
    source.write_text('{"metric":0.9}', encoding="utf-8")

    def corrupt_copy(src: Path, dst: Path):
        shutil.copy2(src, dst)
        dst.write_text("corrupt", encoding="utf-8")

    with pytest.raises(ExportValidationError, match="did not validate"):
        export_versioned_artifacts(
            sources=[source_item(source, "metrics/metric.json")],
            export_root=tmp_path / "drive",
            execution_id="exec-002",
            benchmark_run_id="benchmark-002",
            mlflow_run_ids=["mlflow-002"],
            diagnostic_policy="representative",
            metadata={},
            copy_file=corrupt_copy,
        )
    assert not list((tmp_path / "drive").glob("exec-002-export-*/export_manifest.json"))


def test_source_change_during_copy_fails_source_destination_identity(tmp_path: Path):
    source = tmp_path / "metrics.json"
    source.write_text("before", encoding="utf-8")

    def mutate_source_after_copy(src: Path, dst: Path):
        shutil.copy2(src, dst)
        src.write_text("after", encoding="utf-8")

    with pytest.raises(ExportValidationError) as caught:
        export_versioned_artifacts(
            sources=[source_item(source, "metrics/metrics.json")],
            export_root=tmp_path / "drive",
            execution_id="exec-003",
            benchmark_run_id="benchmark-003",
            mlflow_run_ids=["mlflow-003"],
            diagnostic_policy="representative",
            metadata={},
            copy_file=mutate_source_after_copy,
        )
    assert (
        "source changed while it was being copied"
        in caught.value.report_path.read_text()
    )


def test_versioned_export_does_not_inherit_stale_files(tmp_path: Path):
    root = tmp_path / "drive"
    old = root / "exec-004-export-old"
    old.mkdir(parents=True)
    (old / "stale.bin").write_bytes(b"old")
    current_source = tmp_path / "current.bin"
    current_source.write_bytes(b"current")

    current = export_versioned_artifacts(
        sources=[source_item(current_source, "payload/current.bin")],
        export_root=root,
        execution_id="exec-004",
        benchmark_run_id="benchmark-004",
        mlflow_run_ids=["mlflow-004"],
        diagnostic_policy="representative",
        metadata={},
    )
    assert current != old
    assert not (current / "stale.bin").exists()
    assert (old / "stale.bin").read_bytes() == b"old"


def test_optional_missing_diagnostics_are_reported_without_blocking_export(
    tmp_path: Path,
):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    missing_diagnostics = tmp_path / "images" / "map.npy"
    destination = export_versioned_artifacts(
        sources=[
            source_item(config, "config.json"),
            source_item(
                missing_diagnostics,
                "diagnostics/map.npy",
                required=False,
                kind="diagnostic",
            ),
        ],
        export_root=tmp_path / "drive",
        execution_id="exec-optional",
        benchmark_run_id="benchmark-optional",
        mlflow_run_ids=["mlflow-optional"],
        diagnostic_policy="representative",
        metadata={},
    )
    manifest = validate_export_directory(destination)
    assert manifest["status"] == "complete"
    assert manifest["missing_or_failed_artifacts"][0]["status"] == "missing_optional"


def test_published_export_validation_detects_later_corruption(tmp_path: Path):
    source = tmp_path / "config.json"
    source.write_text("original", encoding="utf-8")
    destination = run_export(tmp_path, [source_item(source, "config.json")])
    (destination / "config.json").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="failed verification"):
        validate_export_directory(destination)


@pytest.mark.parametrize("link_kind", ["file", "directory"])
def test_published_export_validation_rejects_symlink_entries(
    tmp_path: Path, link_kind: str
):
    source = tmp_path / "config.json"
    source.write_text("{}", encoding="utf-8")
    destination = run_export(tmp_path, [source_item(source, "config.json")])
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "payload.txt").write_text("outside", encoding="utf-8")
    link = destination / "unexpected-link"
    try:
        if link_kind == "file":
            link.symlink_to(outside / "payload.txt")
        else:
            link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"File/directory symlinks are unavailable: {exc}")

    with pytest.raises(ValueError, match="symlink"):
        validate_export_directory(destination)


def test_exact_mlflow_run_selection_and_recursive_artifact_listing():
    selected = SimpleNamespace(info=SimpleNamespace(run_id="run-1"))

    class FakeClient:
        def get_run(self, run_id: str):
            assert run_id == "run-1"
            return selected

        def list_artifacts(self, run_id: str, path: str | None):
            assert run_id == "run-1"
            if path is None:
                return [
                    SimpleNamespace(path="metrics", is_dir=True),
                    SimpleNamespace(path="config.json", is_dir=False),
                ]
            assert path == "metrics"
            return [SimpleNamespace(path="metrics/scores.json", is_dir=False)]

    client = FakeClient()
    assert fetch_exact_mlflow_runs(client, ["run-1", "run-1"]) == [selected]
    assert list_mlflow_artifacts(client, "run-1") == [
        "config.json",
        "metrics/scores.json",
    ]


def test_missing_required_mlflow_run_metadata_is_rejected():
    class FakeClient:
        def get_run(self, run_id: str):
            raise KeyError(run_id)

    with pytest.raises(KeyError, match="missing-run"):
        fetch_exact_mlflow_runs(FakeClient(), ["missing-run"])


def test_missing_mlflow_run_id_cannot_be_treated_as_complete():
    with pytest.raises(ValueError, match="exact MLflow run ID"):
        fetch_exact_mlflow_runs(SimpleNamespace(), [])
