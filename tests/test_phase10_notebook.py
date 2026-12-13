"""Static safeguards for the Phase 10 Colab preparation notebook."""

from __future__ import annotations

import json
from pathlib import Path

NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "phase10_benchmark_model_selection.ipynb"
)


def test_phase10_notebook_is_valid_unexecuted_json() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells
    assert all(cell["execution_count"] is None for cell in code_cells)
    assert all(cell["outputs"] == [] for cell in code_cells)


def test_phase10_notebook_declares_every_section() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    markdown = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )
    expected = (
        "1. Introduction and objectives",
        "2. Environment and hardware configuration",
        "3. Dataset and split verification",
        "4. Benchmark configuration",
        "5. Common preprocessing",
        "6. PaDiM benchmark",
        "7. PatchCore benchmark",
        "8. EfficientAD benchmark",
        "9. Common evaluation metrics",
        "10. Inference performance measurement",
        "11. Comparative analysis",
        "12. Model selection",
        "13. Export and reproducibility",
        "14. Conclusions and next gate",
    )
    assert all(section in markdown for section in expected)


def test_phase10_notebook_keeps_dangerous_controls_disabled() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    for control in (
        "RUN_PADIM = False",
        "RUN_PATCHCORE = False",
        "RUN_EFFICIENTAD = False",
        "ALLOW_PRETRAINED_DOWNLOAD = False",
        "EXPORT_RESULTS = False",
        "MOUNT_GOOGLE_DRIVE = False",
    ):
        assert control in code
    for forbidden in (
        "run_phase12_experiment(",
        "subprocess.run(",
        "torch.load(",
        "model.fit(",
        "model.predict(",
    ):
        assert forbidden not in code


def test_model_execution_cells_fail_closed_if_enabled() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "if RUN_PADIM:" in code
    assert "if RUN_PATCHCORE:" in code
    assert "if RUN_EFFICIENTAD:" in code
    assert code.count("TEST-isolated Phase 10 data runner") >= 2
