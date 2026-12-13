"""Verified, versioned export of benchmark artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

EXPORT_SCHEMA_VERSION = 1
EXPORT_MANIFEST_NAME = "export_manifest.json"


@dataclass(frozen=True)
class ExportSource:
    """One expected artifact and its safe export-relative destination."""

    source: Path
    destination: str
    source_relative_path: str
    required: bool = True
    artifact_type: str = "artifact"


class ExportValidationError(RuntimeError):
    """An export failed validation; its staging data and failure report remain."""

    def __init__(self, message: str, report_path: Path):
        super().__init__(f"{message}; failure report: {report_path}")
        self.report_path = report_path


def sha256_file(path: Path) -> str:
    """Hash a file incrementally."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts or "\\" in value:
        raise ValueError(f"Unsafe export-relative path: {value!r}")
    return path.as_posix()


def _has_symlink_component(path: Path) -> bool:
    """Return whether a path or any existing parent component is a symlink."""
    absolute = path.absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:]:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _regular_file_inventory(root: Path) -> set[str]:
    """Inventory files below a directory while rejecting symlink entries."""
    if _has_symlink_component(root):
        raise ValueError(f"Export directory contains a symlink component: {root}")
    files: set[str] = set()
    for current, directories, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        for name in directories:
            if (current_path / name).is_symlink():
                raise ValueError(f"Export contains a symlink directory: {name}")
        for name in filenames:
            path = current_path / name
            if path.is_symlink():
                raise ValueError(f"Export contains a symlink file: {name}")
            if not path.is_file():
                raise ValueError(f"Export contains a non-regular file: {name}")
            files.add(path.relative_to(root).as_posix())
    return files


def fetch_exact_mlflow_runs(client: Any, run_ids: list[str]) -> list[Any]:
    """Retrieve exactly the requested MLflow runs, without broad search limits."""
    unique_ids = list(dict.fromkeys(run_ids))
    if not unique_ids:
        raise ValueError("At least one exact MLflow run ID is required")
    runs = []
    for run_id in unique_ids:
        run = client.get_run(run_id)
        if run.info.run_id != run_id:
            raise ValueError(f"MLflow returned the wrong run for {run_id!r}")
        runs.append(run)
    return runs


def list_mlflow_artifacts(client: Any, run_id: str) -> list[str]:
    """List every artifact file for one run, recursively and without pagination caps."""
    pending = [""]
    files: list[str] = []
    visited: set[str] = set()
    while pending:
        directory = pending.pop()
        if directory in visited:
            continue
        visited.add(directory)
        for artifact in client.list_artifacts(run_id, directory or None):
            if artifact.is_dir:
                pending.append(artifact.path)
            else:
                files.append(artifact.path)
    return sorted(set(files))


def export_versioned_artifacts(
    *,
    sources: list[ExportSource],
    export_root: Path,
    execution_id: str,
    benchmark_run_id: str | list[str],
    mlflow_run_ids: list[str],
    diagnostic_policy: str,
    metadata: dict[str, Any],
    copy_file: Callable[[Path, Path], Any] | None = None,
) -> Path:
    """Verify source-to-stage and stage-to-versioned-export copies.

    The final versioned directory may be visible while being populated on a
    Drive-mounted filesystem. ``export_manifest.json`` is the completion marker
    and is written only after every required payload file passes verification.
    The manifest covers every exported file except itself.
    """
    if diagnostic_policy not in {"representative", "all"}:
        raise ValueError(f"Unknown diagnostic policy: {diagnostic_policy!r}")
    if not sources or not any(source.required for source in sources):
        raise ValueError("An export requires at least one mandatory source artifact")
    safe_execution_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", execution_id).strip("._")
    if not safe_execution_id:
        raise ValueError("execution_id must contain a safe filename character")
    if _has_symlink_component(export_root):
        raise ValueError("Export root must not be reached through a symlink")
    export_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    unique_id = uuid.uuid4().hex[:10]
    stage = export_root / f".{safe_execution_id}.staging-{timestamp}-{unique_id}"
    final = export_root / f"{safe_execution_id}-export-{timestamp}-{unique_id}"
    stage.mkdir(parents=False, exist_ok=False)
    failure_dir = export_root / "export_failures"
    actual_copy = copy_file or shutil.copy2
    benchmark_run_ids = (
        [benchmark_run_id]
        if isinstance(benchmark_run_id, str)
        else list(benchmark_run_id)
    )
    entries: list[dict[str, Any]] = []
    errors: list[str] = []
    destinations: set[str] = set()

    def write_failure_report(message: str) -> ExportValidationError:
        failure_dir.mkdir(parents=True, exist_ok=True)
        report_path = failure_dir / f"{safe_execution_id}-{timestamp}-{unique_id}.json"
        report = {
            "schema_version": EXPORT_SCHEMA_VERSION,
            "status": "failed",
            "execution_id": execution_id,
            "benchmark_run_id": (
                benchmark_run_ids[0] if len(benchmark_run_ids) == 1 else None
            ),
            "benchmark_run_ids": benchmark_run_ids,
            "mlflow_run_ids": mlflow_run_ids,
            "stage_relative_path": stage.name,
            "final_relative_path": final.name,
            "errors": errors + [message],
            "artifacts": entries,
        }
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
        )
        return ExportValidationError(message, report_path)

    for item in sources:
        try:
            destination_rel = _safe_relative_path(item.destination)
            if destination_rel == EXPORT_MANIFEST_NAME:
                raise ValueError("The root export manifest is reserved")
            if destination_rel in destinations:
                raise ValueError(f"Duplicate export destination: {destination_rel}")
            destinations.add(destination_rel)
            source_rel = _safe_relative_path(item.source_relative_path)
        except ValueError as exc:
            errors.append(str(exc))
            entries.append(
                {
                    "path": item.destination,
                    "source_relative_path": item.source_relative_path,
                    "required": item.required,
                    "artifact_type": item.artifact_type,
                    "status": "failed",
                    "error": str(exc),
                }
            )
            continue

        entry: dict[str, Any] = {
            "path": destination_rel,
            "source_relative_path": source_rel,
            "required": item.required,
            "artifact_type": item.artifact_type,
        }
        if _has_symlink_component(item.source):
            entry["status"] = "failed"
            entry["error"] = "source path contains a symlink component"
            entries.append(entry)
            errors.append(f"Refusing symlink source path: {source_rel}")
            continue
        if not item.source.is_file():
            entry["status"] = "missing_optional" if not item.required else "missing"
            entries.append(entry)
            if item.required:
                errors.append(f"Missing mandatory source artifact: {source_rel}")
            continue

        destination = stage.joinpath(*PurePosixPath(destination_rel).parts)
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            source_size = item.source.stat().st_size
            source_hash = sha256_file(item.source)
            actual_copy(item.source, destination)
            if not destination.is_file():
                raise OSError("destination file was not created")
            if destination.stat().st_size != source_size:
                raise OSError("source/destination sizes differ")
            source_hash_after_copy = sha256_file(item.source)
            destination_hash = sha256_file(destination)
            if source_hash_after_copy != source_hash:
                raise OSError("source changed while it was being copied")
            if destination_hash != source_hash:
                raise OSError("source/destination SHA-256 hashes differ")
            entry.update(
                status="verified",
                size_bytes=source_size,
                sha256=source_hash,
            )
        except Exception as exc:  # noqa: BLE001 — persist all ordinary export failures
            entry.update(status="failed", error=str(exc))
            errors.append(f"Failed to copy/verify {source_rel}: {exc}")
        entries.append(entry)

    if errors:
        raise write_failure_report("Export source inventory did not validate")

    staged_files = _regular_file_inventory(stage)
    expected_files = {
        entry["path"] for entry in entries if entry["status"] == "verified"
    }
    if staged_files != expected_files:
        errors.append(
            "Staging inventory mismatch: "
            f"missing={sorted(expected_files - staged_files)}, "
            f"unexpected={sorted(staged_files - expected_files)}"
        )
        raise write_failure_report("Staged export inventory did not validate")

    try:
        if final.exists():
            raise FileExistsError("Versioned export destination already exists")
        final.mkdir(parents=False, exist_ok=False)
        for entry in entries:
            if entry["status"] != "verified":
                continue
            relative = entry["path"]
            source = stage.joinpath(*PurePosixPath(relative).parts)
            destination = final.joinpath(*PurePosixPath(relative).parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            actual_copy(source, destination)
            if (
                not destination.is_file()
                or destination.stat().st_size != entry["size_bytes"]
                or sha256_file(destination) != entry["sha256"]
            ):
                raise OSError(f"Published copy failed verification: {relative}")

        final_files = _regular_file_inventory(final)
        if final_files != expected_files:
            raise OSError(
                "Published inventory mismatch: "
                f"missing={sorted(expected_files - final_files)}, "
                f"unexpected={sorted(final_files - expected_files)}"
            )
        shutil.rmtree(stage)
        manifest = {
            "schema_version": EXPORT_SCHEMA_VERSION,
            "status": "complete",
            "execution_id": execution_id,
            "benchmark_run_id": (
                benchmark_run_ids[0] if len(benchmark_run_ids) == 1 else None
            ),
            "benchmark_run_ids": benchmark_run_ids,
            "mlflow_run_ids": mlflow_run_ids,
            "exported_at": datetime.now(UTC).isoformat(),
            "diagnostic_policy": diagnostic_policy,
            "manifest_excludes_itself": True,
            "files": [
                {
                    key: entry[key]
                    for key in (
                        "path",
                        "source_relative_path",
                        "size_bytes",
                        "sha256",
                        "required",
                        "artifact_type",
                    )
                    if key in entry
                }
                for entry in entries
                if entry["status"] == "verified"
            ],
            "missing_or_failed_artifacts": [
                entry for entry in entries if entry["status"] != "verified"
            ],
            "metadata": metadata,
        }
        manifest_tmp = final / f".{EXPORT_MANIFEST_NAME}.tmp"
        with manifest_tmp.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(manifest_tmp, final / EXPORT_MANIFEST_NAME)
        validate_export_directory(final)
    except Exception as exc:
        marker = final / EXPORT_MANIFEST_NAME
        if marker.is_file():
            marker.unlink()
        errors.append(f"Publish validation failed: {type(exc).__name__}: {exc}")
        raise write_failure_report("Versioned export was not completed") from exc
    return final


def validate_export_directory(export_dir: Path) -> dict[str, Any]:
    """Validate a published export and its marker against every payload file."""
    manifest_path = export_dir / EXPORT_MANIFEST_NAME
    if _has_symlink_component(export_dir) or manifest_path.is_symlink():
        raise ValueError("Export directory or completion marker is a symlink")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != EXPORT_SCHEMA_VERSION:
        raise ValueError("Unsupported export manifest schema")
    if manifest.get("status") != "complete":
        raise ValueError("Export completion marker is not complete")
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise TypeError("Export manifest has no file inventory")
    incomplete = manifest.get("missing_or_failed_artifacts", [])
    if any(
        item.get("required") or item.get("status") == "failed" for item in incomplete
    ):
        raise ValueError(
            "Export manifest reports missing or failed mandatory artifacts"
        )
    try:
        expected = {_safe_relative_path(entry["path"]) for entry in entries}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Export manifest contains an invalid file path") from exc
    if any(entry["path"] == EXPORT_MANIFEST_NAME for entry in entries):
        raise ValueError("Root export manifest must not list itself")
    if len(expected) != len(entries):
        raise ValueError("Export manifest contains duplicate paths")
    actual = _regular_file_inventory(export_dir) - {EXPORT_MANIFEST_NAME}
    if actual != expected:
        raise ValueError(
            "Export directory inventory differs from manifest: "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}"
        )
    for entry in entries:
        path = export_dir.joinpath(*PurePosixPath(entry["path"]).parts)
        if (
            not path.is_file()
            or path.stat().st_size != entry["size_bytes"]
            or sha256_file(path) != entry["sha256"]
        ):
            raise ValueError(f"Export artifact failed verification: {entry['path']}")
    return manifest
