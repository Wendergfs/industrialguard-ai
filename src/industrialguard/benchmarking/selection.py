"""Deterministic, governance-qualified Pareto and model selection policy."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelSelectionPolicy:
    objectives: dict[str, str] = field(
        default_factory=lambda: {
            "image_metrics.auroc": "max",
            "pixel_metrics.dice": "max",
            "performance.latency_ms_per_image.mean": "min",
        }
    )
    hard_minimums: dict[str, float] = field(default_factory=dict)
    weights: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if any(
            direction not in {"min", "max"} for direction in self.objectives.values()
        ):
            raise ValueError("objective directions must be 'min' or 'max'")
        if any(value < 0 for value in self.weights.values()):
            raise ValueError("selection weights cannot be negative")
        if any(
            not math.isfinite(value)
            for value in (*self.weights.values(), *self.hard_minimums.values())
        ):
            raise ValueError("selection weights and hard limits must be finite")


def select_models(
    results: list[dict[str, Any]], policy: ModelSelectionPolicy | None = None
) -> dict[str, Any]:
    selected_policy = policy or ModelSelectionPolicy()
    ids = [str(row.get("model_name", "")) for row in results]
    if not results or any(not model for model in ids) or len(set(ids)) != len(ids):
        raise ValueError("selection requires non-empty results with unique model names")
    records = {str(row["model_name"]): row for row in results}
    from .contracts import validate_benchmark_result

    for row in results:
        validate_benchmark_result(row)
    comparable_fields = (
        "dataset_id",
        "dataset_split",
        "dataset_fingerprint",
        "data_designation",
    )
    reference = records[ids[0]]
    for model_name, record in records.items():
        differences = [
            field
            for field in comparable_fields
            if record.get(field) != reference.get(field)
        ]
        for level in ("image", "pixel"):
            expected_threshold = reference.get("threshold_provenance", {}).get(
                level, {}
            )
            observed_threshold = record.get("threshold_provenance", {}).get(level, {})
            for key_name in (
                "type",
                "quantile",
                "source",
                "split",
                "sample_count",
                "sample_fingerprint",
            ):
                if observed_threshold.get(key_name) != expected_threshold.get(key_name):
                    differences.append(f"threshold_provenance.{level}.{key_name}")
        if differences:
            raise ValueError(
                f"Benchmark results are not comparable for {model_name}: "
                + ", ".join(differences)
            )
    values = {
        name: {key: _metric(record, key) for key in selected_policy.objectives}
        for name, record in records.items()
    }
    eligible: list[str] = []
    reasons: dict[str, list[str]] = {}
    for name, result in records.items():
        blockers = []
        if result.get("data_designation") != "synthetic":
            blockers.append(
                "real-data governance authorization is not established by this selector"
            )
        for key in selected_policy.objectives:
            if values[name][key] is None:
                blockers.append(f"missing objective metric: {key}")
        for key, minimum in selected_policy.hard_minimums.items():
            observed = _metric(result, key)
            if observed is None or observed < minimum:
                blockers.append(f"hard minimum not met: {key} >= {minimum}")
        reasons[name] = blockers
        if not blockers:
            eligible.append(name)
    front = [
        name
        for name in eligible
        if not any(
            _dominates(values[other], values[name], selected_policy.objectives)
            for other in eligible
            if other != name
        )
    ]
    score_by_model: dict[str, float | None] = {}
    weighted = selected_policy.weights
    if weighted:
        if set(weighted) - set(selected_policy.objectives):
            raise ValueError("weighted metrics must be declared objectives")
        normalizers = {}
        for key in weighted:
            column = [values[name][key] for name in eligible]
            present = [float(value) for value in column if value is not None]
            normalizers[key] = (min(present), max(present)) if present else None
        for name in eligible:
            if set(weighted) - {
                key for key, value in values[name].items() if value is not None
            }:
                score_by_model[name] = None
                continue
            score = 0.0
            for key, weight in weighted.items():
                bounds = normalizers[key]
                assert bounds is not None
                low, high = bounds
                raw_value = values[name][key]
                assert raw_value is not None
                value = float(raw_value)
                oriented_value = (
                    value if selected_policy.objectives[key] == "max" else -value
                )
                oriented_low = (
                    low if selected_policy.objectives[key] == "max" else -high
                )
                oriented_high = (
                    high if selected_policy.objectives[key] == "max" else -low
                )
                normalized = (
                    1.0
                    if oriented_high == oriented_low
                    else (oriented_value - oriented_low)
                    / (oriented_high - oriented_low)
                )
                score += weight * normalized
            score_by_model[name] = score
    eligibility = {
        name: {"eligible": not blockers, "reasons": blockers}
        for name, blockers in reasons.items()
    }
    return {
        "schema_version": 1,
        "decision": "NO_REAL_DATA_SELECTION",
        "synthetic_status": "BEST_ON_SYNTHETIC_VALIDATION"
        if front
        else "NO_SYNTHETIC_CANDIDATE",
        "models": ids,
        "eligible_models": eligible,
        "technical_eligibility": eligibility,
        "pareto_front": sorted(front),
        "best_on_synthetic_validation": sorted(front) or None,
        "best_on_authorized_real_validation": None,
        "production_candidate": None,
        "production_approved": None,
        "selection_scores": score_by_model,
        "ineligibility_reasons": reasons,
        "policy": {
            "objectives": selected_policy.objectives,
            "hard_minimums": selected_policy.hard_minimums,
            "weights": selected_policy.weights,
        },
        "limitations": [
            "Synthetic comparisons cannot establish industrial performance or production approval.",
            "A synthetic Pareto result is not a real-data winner.",
        ],
    }


def _metric(result: dict[str, Any], key: str) -> float | None:
    current: Any = result
    for part in key.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    if isinstance(current, bool) or not isinstance(current, (int, float)):
        return None
    import math

    return float(current) if math.isfinite(float(current)) else None


def _dominates(
    left: dict[str, float | None],
    right: dict[str, float | None],
    objectives: dict[str, str],
) -> bool:
    strict = False
    for key, direction in objectives.items():
        a, b = left[key], right[key]
        if a is None or b is None:
            return False
        if direction == "max":
            if a < b:
                return False
            strict |= a > b
        else:
            if a > b:
                return False
            strict |= a < b
    return strict
