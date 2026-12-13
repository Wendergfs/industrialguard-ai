from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest

from industrialguard.mlops.provenance import (
    PROVENANCE_RELATIVE_PATH,
    collect_source_provenance,
    provenance_mlflow_tags,
)


def initialize_git_repository(root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "--quiet"], cwd=root, check=True)
    subprocess.run(
        ["git", "config", "user.name", "Synthetic Test"], cwd=root, check=True
    )
    subprocess.run(
        ["git", "config", "user.email", "synthetic@example.invalid"],
        cwd=root,
        check=True,
    )
    (root / ".gitignore").write_text(".industrialguard/\n", encoding="utf-8")
    (root / "tracked.txt").write_text("committed fixture\n", encoding="utf-8")
    subprocess.run(["git", "add", ".gitignore", "tracked.txt"], cwd=root, check=True)
    subprocess.run(
        ["git", "commit", "--quiet", "-m", "synthetic provenance fixture"],
        cwd=root,
        check=True,
    )
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_local_clean_git_repository_provenance(tmp_path: Path):
    root = tmp_path / "clean-repository"
    expected_commit = initialize_git_repository(root)

    result = collect_source_provenance(root, package_sha256="a" * 64)

    assert result["source_commit_sha"] == expected_commit
    assert result["source_worktree_dirty"] is False
    assert result["source_git_available_at_packaging"] is None
    assert result["runtime_git_available"] is True
    assert result["source_provenance_source"] == "runtime_git"
    assert result["package_sha256"] == "a" * 64
    assert result["git_commit_sha"] == expected_commit
    assert result["git_worktree_dirty"] is False


def test_local_modified_git_repository_is_marked_dirty(tmp_path: Path):
    root = tmp_path / "dirty-repository"
    initialize_git_repository(root)
    (root / "tracked.txt").write_text("modified fixture\n", encoding="utf-8")

    result = collect_source_provenance(root)

    assert result["source_commit_sha"] is not None
    assert result["source_worktree_dirty"] is True
    assert result["runtime_git_available"] is True
    assert result["package_sha256"] is None


def test_package_metadata_is_used_when_runtime_has_no_git(tmp_path: Path):
    root = tmp_path / "extracted-package"
    metadata_path = root / PROVENANCE_RELATIVE_PATH
    metadata_path.parent.mkdir(parents=True)
    expected_commit = "1" * 40
    metadata_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_commit_sha": expected_commit,
                "source_worktree_dirty": True,
                "source_git_available": True,
            }
        ),
        encoding="utf-8",
    )

    result = collect_source_provenance(root, package_sha256="b" * 64)

    assert result["runtime_git_available"] is False
    assert result["source_commit_sha"] == expected_commit
    assert result["source_worktree_dirty"] is True
    assert result["source_git_available_at_packaging"] is True
    assert result["source_provenance_source"] == "package_metadata"
    assert result["package_sha256"] == "b" * 64


@pytest.mark.parametrize(
    ("contents", "expected_status"),
    [
        (None, "missing"),
        ("not-json", "malformed"),
        ('{"schema_version":9}', "malformed"),
        ('{"schema_version":true}', "malformed"),
    ],
)
def test_missing_or_malformed_package_provenance_stays_unknown(
    tmp_path: Path, contents: str | None, expected_status: str
):
    root = tmp_path / "no-git-runtime"
    if contents is not None:
        metadata_path = root / PROVENANCE_RELATIVE_PATH
        metadata_path.parent.mkdir(parents=True)
        metadata_path.write_text(contents, encoding="utf-8")

    result = collect_source_provenance(root)

    assert result["runtime_git_available"] is False
    assert result["source_commit_sha"] is None
    assert result["source_worktree_dirty"] is None
    assert result["source_git_available_at_packaging"] is None
    assert result["source_provenance_source"] == "unknown"
    assert result["source_provenance_status"] == expected_status


def test_mlflow_tags_use_stable_names_and_explicit_unknown_values():
    tags = provenance_mlflow_tags(
        {
            "source_commit_sha": None,
            "source_worktree_dirty": None,
            "source_git_available_at_packaging": None,
            "runtime_git_available": False,
            "source_provenance_source": "unknown",
            "source_provenance_status": "missing",
            "package_sha256": "c" * 64,
        }
    )

    assert tags["source_commit_sha"] == "unknown"
    assert tags["source_worktree_dirty"] == "unknown"
    assert tags["runtime_git_available"] == "false"
    assert tags["package_sha256"] == "c" * 64
    assert tags["git_commit_sha"] == "unknown"
    assert tags["git_worktree_dirty"] == "unknown"


def test_benchmark_propagates_provenance_tags_to_parent_and_child_runs():
    runner_path = Path(__file__).parents[1] / "scripts" / "run_benchmark.py"
    tree = ast.parse(runner_path.read_text(encoding="utf-8"))
    provenance_tag_dicts = []
    direct_tag_calls = []
    child_tag_dict_assigned = False
    for node in ast.walk(tree):
        tag_dict = None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "set_tags" and node.args:
                tag_dict = node.args[0]
                direct_tag_calls.append(node)
        elif (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Dict)
            and any(
                isinstance(target, ast.Name) and target.id == "run_tags"
                for target in node.targets
            )
        ):
            tag_dict = node.value
        if not isinstance(tag_dict, ast.Dict):
            continue
        includes_provenance = any(
            key is None
            and isinstance(value, ast.Name)
            and value.id == "source_provenance_tags"
            for key, value in zip(tag_dict.keys, tag_dict.values, strict=True)
        )
        if includes_provenance:
            provenance_tag_dicts.append(tag_dict)
            if isinstance(node, ast.Assign):
                child_tag_dict_assigned = True

    assert len(provenance_tag_dicts) == 2
    assert child_tag_dict_assigned
    assert len(direct_tag_calls) >= 1
