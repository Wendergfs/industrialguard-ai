"""Non-overwriting JSON and Markdown artifacts for synthetic benchmark results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import BenchmarkResult


def write_benchmark_report(
    result: BenchmarkResult, output_dir: str | Path
) -> dict[str, str]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    result_data = result.to_dict()
    json_text = (
        json.dumps(
            result_data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n"
    )
    markdown = _markdown(result_data)
    paths = {
        "benchmark_result.json": target / "benchmark_result.json",
        "benchmark_report.md": target / "benchmark_report.md",
    }
    existing = [path.name for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite benchmark artifacts: " + ", ".join(existing)
        )
    for name, text in (
        ("benchmark_result.json", json_text),
        ("benchmark_report.md", markdown),
    ):
        paths[name].write_text(text, encoding="utf-8", newline="\n")
    return {name: str(path) for name, path in paths.items()}


def write_selection_report(
    selection: dict[str, Any], output_dir: str | Path
) -> dict[str, str]:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_text = (
        json.dumps(
            selection, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        )
        + "\n"
    )
    front = ", ".join(selection.get("pareto_front", [])) or "none"
    markdown = (
        "# Synthetic model selection\n\n"
        "**SYNTHETIC ONLY — no real-world winner or production approval.**\n\n"
        f"Decision: `{selection.get('decision')}`  \n"
        f"Synthetic status: `{selection.get('synthetic_status')}`  \n"
        f"Pareto set: {front}\n\n"
        "## Eligibility\n\n"
        + "".join(
            f"- `{name}`: {', '.join(reasons) if reasons else 'synthetically eligible'}\n"
            for name, reasons in selection.get("ineligibility_reasons", {}).items()
        )
        + "\n## Limitations\n\n"
        + "".join(f"- {item}\n" for item in selection.get("limitations", []))
    )
    paths = {
        "model_selection.json": target / "model_selection.json",
        "model_selection.md": target / "model_selection.md",
    }
    existing = [path.name for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite selection artifacts: " + ", ".join(existing)
        )
    paths["model_selection.json"].write_text(json_text, encoding="utf-8", newline="\n")
    paths["model_selection.md"].write_text(markdown, encoding="utf-8", newline="\n")
    return {name: str(path) for name, path in paths.items()}


def _markdown(result: dict[str, Any]) -> str:
    image = result["image_metrics"]
    pixel = result["pixel_metrics"]
    return (
        "# Synthetic benchmark report\n\n"
        "**SYNTHETIC ONLY — not evidence of industrial performance.**\n\n"
        f"Run ID: `{result['run_id']}`  \nModel: `{result['model_name']}`  \n"
        f"Samples: {result['sample_count']}  \nDataset fingerprint: `{result['dataset_fingerprint']}`\n\n"
        "## Metrics\n\n"
        "| Metric | Value |\n|---|---:|\n"
        f"| Image AUROC | {image.get('auroc')} |\n"
        f"| Image AP | {image.get('average_precision')} |\n"
        f"| Pixel AUROC | {pixel.get('auroc')} |\n"
        f"| Pixel AP | {pixel.get('average_precision')} |\n"
        f"| Pixel AUPRO | {pixel.get('aupro')} |\n\n"
        "Thresholds are derived from the separated synthetic normal calibration collection. "
        "This report cannot authorize real-data execution.\n"
    )
