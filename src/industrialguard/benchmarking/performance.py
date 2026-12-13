"""Reproducible, explicitly synthetic inference/resource measurements."""

from __future__ import annotations

import platform
import statistics
import time
import tracemalloc
from collections.abc import Callable
from typing import Any

import torch


def measure_stage(operation: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
    """Measure one initialization/load/fit stage without retaining its result."""
    tracemalloc.start()
    start = time.perf_counter_ns()
    try:
        value = operation()
        elapsed = (time.perf_counter_ns() - start) / 1_000_000_000
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return value, {
        "elapsed_seconds": elapsed,
        "python_tracemalloc_peak_bytes": peak,
        "measurement": "single synthetic stage; Python allocations only, not total process RSS",
    }


def measure_predict(
    predict: Callable[[], Any],
    *,
    batch_size: int,
    device: str | torch.device,
    warmup_iterations: int = 3,
    measured_iterations: int = 20,
    model: torch.nn.Module | None = None,
    checkpoint_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Time a callable with CUDA synchronization; Python memory is labeled honestly."""
    if batch_size < 1 or warmup_iterations < 0 or measured_iterations < 1:
        raise ValueError(
            "batch_size/measured_iterations must be positive; warmup non-negative"
        )
    resolved = torch.device(device)
    is_cuda = resolved.type == "cuda"
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA performance requested but CUDA is unavailable")

    def sync() -> None:
        if is_cuda:
            torch.cuda.synchronize(resolved)

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(resolved)
    for _ in range(warmup_iterations):
        predict()
    sync()
    durations: list[float] = []
    tracemalloc.start()
    try:
        for _ in range(measured_iterations):
            sync()
            start = time.perf_counter_ns()
            predict()
            sync()
            durations.append((time.perf_counter_ns() - start) / 1_000_000_000)
        _, python_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    per_image_ms = [duration * 1000 / batch_size for duration in durations]
    total_images = batch_size * measured_iterations
    elapsed = sum(durations)
    return {
        "designation": "synthetic_measurement",
        "warmup_iterations": warmup_iterations,
        "measured_iterations": measured_iterations,
        "batch_size": batch_size,
        "device": str(resolved),
        "precision": "model_default",
        "timing_method": "perf_counter_ns; CUDA synchronized before/after each call",
        "latency_ms_per_image": {
            "mean": statistics.fmean(per_image_ms),
            "median": statistics.median(per_image_ms),
            "stdev": statistics.stdev(per_image_ms) if len(per_image_ms) > 1 else 0.0,
            "p90": _percentile(per_image_ms, 90),
            "p95": _percentile(per_image_ms, 95),
            "min": min(per_image_ms),
            "max": max(per_image_ms),
        },
        "throughput_images_per_second": total_images / elapsed if elapsed else None,
        "python_tracemalloc_peak_bytes": python_peak,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(resolved))
        if is_cuda
        else None,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters())
        if model is not None
        else None,
        "checkpoint_size_bytes": checkpoint_size_bytes,
        "small_sample_warning": measured_iterations < 30,
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "platform": platform.system(),
            "cpu_count": __import__("os").cpu_count(),
            "gpu_name": torch.cuda.get_device_name(resolved) if is_cuda else None,
        },
    }


def _percentile(values: list[float], quantile: int) -> float:
    return float(
        torch.quantile(torch.tensor(values, dtype=torch.float64), quantile / 100).item()
    )
