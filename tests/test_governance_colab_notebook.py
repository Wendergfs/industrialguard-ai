"""Structural tests for the Colab governance gate; notebook cells are not run."""

from __future__ import annotations

import ast
import json
from pathlib import Path

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "colab"
    / "03_phase8_padim_mpdd_bracket_black.ipynb"
)


def test_colab_notebook_validates_and_compiles_code_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert isinstance(notebook["cells"], list)
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell.get("source", [])), filename=f"cell-{index}")


def test_colab_authorization_is_before_dataset_materialization_and_gpu_setup():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(cell.get("source", [])) for cell in notebook["cells"]]
    auth_index = next(
        i
        for i, source in enumerate(sources)
        if "GOVERNANCE_AUTHORIZATIONS = authorize_targets" in source
    )
    data_index = next(
        i
        for i, source in enumerate(sources)
        if "module = IndustrialDataModule" in source
    )
    gpu_index = next(
        i
        for i, source in enumerate(sources)
        if "compat_model = torchvision.models.resnet18" in source
    )
    assert auth_index < data_index < gpu_index
    assert "trust_root_registry_path=TRUST_ROOT_REGISTRY" in sources[auth_index]
    assert (
        "expected_trust_root_registry_sha256=TRUST_ROOT_REGISTRY_SHA256"
        in sources[auth_index]
    )
    assert "authorization=GOVERNANCE_AUTHORIZATION" in sources[data_index]


def test_colab_has_no_test_only_authorization_or_enabled_execution_defaults():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    sources = ["".join(cell.get("source", [])) for cell in notebook["cells"]]
    all_source = "\n".join(sources)
    assert "tests.governance_fixtures" not in all_source
    assert "issue_synthetic_test_authorization" not in all_source
    assert "RUN_BENCHMARK = False" in all_source
    assert "EXPORT_TO_DRIVE = False" in all_source
    assert "ALLOW_WEIGHT_DOWNLOAD = False" in all_source
    assert "USE_DAGSHUB_MLFLOW" not in all_source
    assert 'userdata.get("DAGSHUB_USERNAME")' in all_source
    assert 'userdata.get("DAGSHUB_TOKEN")' in all_source
    assert 'backend="dagshub"' in all_source
    assert "sqlite:///" not in all_source
    assert "industrialguard_colab_phase852.zip" in all_source
    assert "industrialguard_colab_phase98.zip" not in all_source
    assert "--governance-manifest" in all_source
    assert "--trust-root-registry-sha256" in all_source
