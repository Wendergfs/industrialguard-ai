"""Error summaries derived only from evaluator-owned result rows."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .contracts import canonical_json


def summarize_errors(result: dict[str, Any]) -> dict[str, Any]:
    rows = result.get("diagnostics", {}).get("per_image", [])
    if not isinstance(rows, list):
        raise TypeError("result diagnostics.per_image must be a list")
    outcomes = Counter(row.get("image_outcome") for row in rows)
    pixel_totals: Counter[str] = Counter()
    for row in rows:
        confusion = row.get("pixel_confusion")
        if isinstance(confusion, dict):
            pixel_totals.update(
                {key: int(confusion.get(key, 0)) for key in ("tp", "fp", "tn", "fn")}
            )
    return {
        "schema_version": 1,
        "run_id": result.get("run_id"),
        "designation": result.get("data_designation"),
        "sample_count": len(rows),
        "image_confusion": {
            name: int(outcomes.get(name, 0)) for name in ("tp", "fp", "tn", "fn")
        },
        "pixel_confusion": {
            name: int(pixel_totals.get(name, 0)) for name in ("tp", "fp", "tn", "fn")
        },
        "per_image": rows,
        "limitations": [
            "Quantitative errors only; no causal defect interpretation is inferred."
        ],
    }


def write_error_report(
    result: dict[str, Any], output_dir: str | Path
) -> dict[str, str]:
    """Write a new synthetic report bundle; refuse to overwrite any file."""
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    rows = result.get("diagnostics", {}).get("per_image", [])
    summary = summarize_errors(result)
    payloads = {
        "error_summary.json": json.dumps(
            summary, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        ),
        "per_image_errors.csv": _csv_text(rows),
        "error_analysis.md": _markdown(summary),
    }
    paths = {name: target / name for name in payloads}
    existing = [path.name for path in paths.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing synthetic reports: " + ", ".join(existing)
        )
    for name, text in payloads.items():
        paths[name].write_text(text, encoding="utf-8", newline="\n")
    return {name: str(path) for name, path in paths.items()}


def _csv_text(rows: list[dict[str, Any]]) -> str:
    columns = [
        "sample_id",
        "label",
        "image_score",
        "image_prediction",
        "image_outcome",
        "non_finite_value_count",
        "ground_truth_available",
        "predicted_defect_pixels",
        "ground_truth_defect_pixels",
        "predicted_to_ground_truth_area_ratio",
    ]
    from io import StringIO

    output = StringIO(newline="")
    writer = csv.DictWriter(
        output, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _markdown(summary: dict[str, Any]) -> str:
    counts = summary["image_confusion"]
    return (
        "# Synthetic error analysis\n\n"
        "**SYNTHETIC ONLY — not evidence of industrial performance.**\n\n"
        f"Run: `{summary['run_id']}`  \nSamples: {summary['sample_count']}\n\n"
        "| Outcome | Count |\n|---|---:|\n"
        + "".join(
            f"| {label.upper()} | {counts[label]} |\n"
            for label in ("tp", "fp", "tn", "fn")
        )
        + "\nNo defect causes are inferred from synthetic patterns.\n"
    )


def strict_json(value: Any) -> str:
    """Convenience serialization for generated analysis payloads."""
    return canonical_json(value)
