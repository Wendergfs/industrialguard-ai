import json
import subprocess
import zipfile

import pytest

from scripts.package_colab import build_package


def _make_project(root):
    required = [
        "README.md",
        "pyproject.toml",
        "notebooks/colab/03_phase8_padim_mpdd_bracket_black.ipynb",
        "reports/dataset_audit/mpdd_inventory.csv",
        "reports/dataset_audit/mvtec_inventory.csv",
        "reports/dataset_audit/mpdd_summary.json",
        "src/industrialguard/__init__.py",
        "scripts/run_benchmark.py",
        "configs/benchmark.yaml",
        "docs/research/protocol.md",
        ".venv/secret.txt",
    ]
    for relative in required:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic fixture", encoding="utf-8")
    (root / "notebooks/colab/03_phase8_padim_mpdd_bracket_black.ipynb").write_text(
        '{"cells": [{"cell_type": "code", "execution_count": 5, '
        '"metadata": {}, "outputs": [{"output_type": "stream", '
        '"text": ["synthetic output"]}], "source": ["print(1)"]}], '
        '"metadata": {}, "nbformat": 4, "nbformat_minor": 5}',
        encoding="utf-8",
    )
    (root / "reports/dataset_audit/mpdd_summary.json").write_text(
        '{"archive": "C:\\Users\\synthetic\\MPDD.zip"}', encoding="utf-8"
    )


def test_package_includes_runtime_inventory_and_excludes_local_summary(tmp_path):
    _make_project(tmp_path)
    destination = tmp_path / "package.zip"
    count, _ = build_package(tmp_path, destination)
    with zipfile.ZipFile(destination) as archive:
        names = set(archive.namelist())
        assert archive.testzip() is None
        notebook = archive.read(
            "notebooks/colab/03_phase8_padim_mpdd_bracket_black.ipynb"
        ).decode("utf-8")
        provenance = json.loads(
            archive.read(".industrialguard/source_provenance.json").decode("utf-8")
        )
    assert "src/industrialguard/__init__.py" in names
    assert "reports/dataset_audit/mpdd_inventory.csv" in names
    assert "reports/dataset_audit/mvtec_inventory.csv" in names
    assert "reports/dataset_audit/mpdd_summary.json" not in names
    assert ".venv/secret.txt" not in names
    assert provenance["schema_version"] == 1
    assert provenance["source_commit_sha"] is None
    assert provenance["source_worktree_dirty"] is None
    assert provenance["source_git_available"] is False
    assert '"outputs": []' in notebook
    assert '"execution_count": null' in notebook
    assert count == len(names)


def test_packaged_git_provenance_survives_extraction_without_git(tmp_path):
    from industrialguard.mlops.provenance import collect_source_provenance

    project = tmp_path / "source"
    _make_project(project)
    (project / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)
    subprocess.run(
        ["git", "config", "user.name", "Synthetic Test"],
        cwd=project,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "synthetic@example.invalid"],
        cwd=project,
        check=True,
    )
    subprocess.run(["git", "add", "."], cwd=project, check=True)
    subprocess.run(
        ["git", "commit", "--quiet", "-m", "synthetic package fixture"],
        cwd=project,
        check=True,
    )
    expected_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    destination = project / "source.zip"
    build_package(project, destination)
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    with zipfile.ZipFile(destination) as archive:
        archive.extractall(extracted)

    result = collect_source_provenance(extracted, package_sha256="d" * 64)

    assert not (extracted / ".git").exists()
    assert result["runtime_git_available"] is False
    assert result["source_commit_sha"] == expected_commit
    assert result["source_worktree_dirty"] is False
    assert result["source_git_available_at_packaging"] is True
    assert result["source_provenance_source"] == "package_metadata"
    assert result["package_sha256"] == "d" * 64


def test_package_records_dirty_source_at_build_time(tmp_path):
    project = tmp_path / "dirty-source"
    _make_project(project)
    (project / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet"], cwd=project, check=True)
    subprocess.run(
        ["git", "config", "user.name", "Synthetic Test"], cwd=project, check=True
    )
    subprocess.run(
        ["git", "config", "user.email", "synthetic@example.invalid"],
        cwd=project,
        check=True,
    )
    subprocess.run(["git", "add", "."], cwd=project, check=True)
    subprocess.run(
        ["git", "commit", "--quiet", "-m", "synthetic package fixture"],
        cwd=project,
        check=True,
    )
    (project / "README.md").write_text("modified after commit", encoding="utf-8")

    destination = project / "dirty.zip"
    build_package(project, destination)
    with zipfile.ZipFile(destination) as archive:
        provenance = json.loads(
            archive.read(".industrialguard/source_provenance.json").decode("utf-8")
        )

    assert provenance["source_commit_sha"] is not None
    assert provenance["source_worktree_dirty"] is True
    assert provenance["source_git_available"] is True


def test_package_rejects_personal_absolute_paths_without_disclosing_them(tmp_path):
    _make_project(tmp_path)
    suspect = tmp_path / "docs/research/protocol.md"
    suspect.write_text(
        r"Local archive: C:\Users\synthetic_user\private.zip", encoding="utf-8"
    )
    destination = tmp_path / "package.zip"
    with pytest.raises(ValueError, match="Personal local path found") as error:
        build_package(tmp_path, destination)
    assert "synthetic_user" not in str(error.value)
    assert not destination.exists()


def test_package_does_not_overwrite_existing_archive_by_default(tmp_path):
    _make_project(tmp_path)
    destination = tmp_path / "package.zip"
    destination.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        build_package(tmp_path, destination)
    assert destination.read_bytes() == b"preserve"
