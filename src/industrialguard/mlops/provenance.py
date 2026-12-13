"""Portable source and runtime provenance for reproducible experiments."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

PROVENANCE_SCHEMA_VERSION = 1
PROVENANCE_RELATIVE_PATH = Path(".industrialguard") / "source_provenance.json"
PACKAGE_SHA256_ENV = "INDUSTRIALGUARD_PACKAGE_SHA256"
LEGACY_PACKAGE_SHA256_ENV = "INDUSTRIALGUARD_SOURCE_ARCHIVE_SHA256"
_GIT_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$", re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)


def _run_git(root: Path, *arguments: str) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None


def _git_snapshot(root: Path) -> tuple[bool, str | None, bool | None]:
    """Return usable-repository availability, HEAD, and dirty state."""
    top = _run_git(root, "rev-parse", "--show-toplevel")
    if top is None or top.returncode != 0:
        return False, None, None
    try:
        repository_root = Path(top.stdout.strip()).resolve()
    except (OSError, RuntimeError):
        return False, None, None
    if os.path.normcase(str(repository_root)) != os.path.normcase(str(root.resolve())):
        return False, None, None

    revision = _run_git(root, "rev-parse", "HEAD")
    commit_sha = None
    if revision is not None and revision.returncode == 0:
        candidate = revision.stdout.strip()
        if _GIT_SHA_RE.fullmatch(candidate):
            commit_sha = candidate.lower()

    status = _run_git(root, "status", "--porcelain", "--untracked-files=all")
    dirty = (
        bool(status.stdout.strip())
        if status is not None and status.returncode == 0
        else None
    )
    return True, commit_sha, dirty


def package_source_provenance(project_root: Path) -> dict[str, Any]:
    """Capture source Git state for inclusion in a portable source package."""
    root = project_root.resolve()
    git_available, commit_sha, dirty = _git_snapshot(root)
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "source_commit_sha": commit_sha,
        "source_worktree_dirty": dirty,
        "source_git_available": git_available,
    }


def _read_package_provenance(project_root: Path) -> tuple[dict[str, Any] | None, str]:
    path = project_root / PROVENANCE_RELATIVE_PATH
    if not path.is_file():
        return None, "missing"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, "malformed"
    schema_version = value.get("schema_version") if isinstance(value, dict) else None
    if (
        not isinstance(value, dict)
        or isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != PROVENANCE_SCHEMA_VERSION
    ):
        return None, "malformed"
    commit_sha = value.get("source_commit_sha")
    if commit_sha is not None and (
        not isinstance(commit_sha, str) or not _GIT_SHA_RE.fullmatch(commit_sha)
    ):
        return None, "malformed"
    dirty = value.get("source_worktree_dirty")
    git_available = value.get("source_git_available")
    if dirty is not None and not isinstance(dirty, bool):
        return None, "malformed"
    if git_available is not None and not isinstance(git_available, bool):
        return None, "malformed"
    return {
        "source_commit_sha": commit_sha.lower() if commit_sha else None,
        "source_worktree_dirty": dirty,
        "source_git_available_at_packaging": git_available,
    }, "valid"


def _package_sha256(value: str | None) -> str | None:
    if not value or not _SHA256_RE.fullmatch(value.strip()):
        return None
    return value.strip().lower()


def collect_source_provenance(
    project_root: Path,
    *,
    package_sha256: str | None = None,
) -> dict[str, Any]:
    """Resolve source provenance from live Git, then packaged metadata.

    A package hash identifies the exact archive and is deliberately distinct
    from its source commit. Missing or malformed inputs remain unknown.
    """
    root = project_root.resolve()
    runtime_git, runtime_commit, runtime_dirty = _git_snapshot(root)
    env_package_sha = package_sha256
    if env_package_sha is None:
        env_package_sha = os.environ.get(PACKAGE_SHA256_ENV)
    if env_package_sha is None:
        env_package_sha = os.environ.get(LEGACY_PACKAGE_SHA256_ENV)
    normalized_package_sha = _package_sha256(env_package_sha)

    package_data, package_status = _read_package_provenance(root)
    if runtime_git:
        source = {
            "source_commit_sha": runtime_commit,
            "source_worktree_dirty": runtime_dirty,
            "source_git_available_at_packaging": None,
        }
        provenance_source = "runtime_git"
        provenance_status = (
            "valid"
            if runtime_commit is not None and runtime_dirty is not None
            else "partial"
        )
    elif package_data is not None:
        source = package_data
        provenance_source = "package_metadata"
        provenance_status = "valid"
    else:
        source = {
            "source_commit_sha": None,
            "source_worktree_dirty": None,
            "source_git_available_at_packaging": None,
        }
        provenance_source = "unknown"
        provenance_status = package_status

    return {
        "source_provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        **source,
        "runtime_git_available": runtime_git,
        "source_provenance_source": provenance_source,
        "source_provenance_status": provenance_status,
        "package_sha256": normalized_package_sha,
        # Backward-compatible aliases used by existing reports and exports.
        "git_commit_sha": source["source_commit_sha"],
        "git_worktree_dirty": source["source_worktree_dirty"],
        "source_archive_sha256": normalized_package_sha,
    }


def provenance_mlflow_tags(provenance: dict[str, Any]) -> dict[str, str]:
    """Serialize provenance into stable, non-secret MLflow tag values."""

    def bool_tag(value: Any) -> str:
        return str(value).lower() if isinstance(value, bool) else "unknown"

    commit = provenance.get("source_commit_sha") or "unknown"
    dirty = bool_tag(provenance.get("source_worktree_dirty"))
    return {
        "source_commit_sha": commit,
        "source_worktree_dirty": dirty,
        "source_git_available_at_packaging": bool_tag(
            provenance.get("source_git_available_at_packaging")
        ),
        "runtime_git_available": bool_tag(provenance.get("runtime_git_available")),
        "source_provenance_source": str(
            provenance.get("source_provenance_source") or "unknown"
        ),
        "source_provenance_status": str(
            provenance.get("source_provenance_status") or "unknown"
        ),
        "package_sha256": provenance.get("package_sha256") or "unknown",
        # Retain tag names used by earlier Phase 8 dashboards.
        "git_commit_sha": commit,
        "git_worktree_dirty": dirty,
    }
