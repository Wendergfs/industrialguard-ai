"""Governance-aware, synthetic-first benchmark utilities."""

from .adapters import EfficientADAdapter, PaDiMAdapter, PatchCoreAdapter, adapter_for
from .contracts import (
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkResult,
    canonical_json,
    fingerprint_json,
)
from .engine import SyntheticBenchmarkRunner
from .selection import ModelSelectionPolicy, select_models

__all__ = [
    "BENCHMARK_SCHEMA_VERSION",
    "BenchmarkResult",
    "EfficientADAdapter",
    "ModelSelectionPolicy",
    "PaDiMAdapter",
    "PatchCoreAdapter",
    "SyntheticBenchmarkRunner",
    "adapter_for",
    "canonical_json",
    "fingerprint_json",
    "select_models",
]
