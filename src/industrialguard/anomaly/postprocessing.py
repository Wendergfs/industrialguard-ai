"""Multi-scale map aggregation, defect regions, and non-probabilistic decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from industrialguard.models.base import AnomalyOutput


@dataclass(frozen=True, slots=True)
class DefectRegion:
    x: int
    y: int
    width: int
    height: int
    area: int
    region_score: float


def predict_multiscale(
    model: Any,
    images: torch.Tensor,
    *,
    scales: tuple[float, ...] = (1.0,),
    weights: tuple[float, ...] | None = None,
) -> AnomalyOutput:
    """Run fixed-checkpoint scale jitter and aggregate maps in input coordinates.

    Each scaled view is resized back to the model's trained input dimensions
    before prediction. Thus its feature-map dimensions remain checkpoint
    compatible while object scale changes. This is separate from training at
    additional input resolutions.
    """
    if not scales or any(not np.isfinite(scale) or scale <= 0 for scale in scales):
        raise ValueError("scales must be a non-empty sequence of positive values")
    if weights is None:
        weights = tuple(1.0 for _ in scales)
    if len(weights) != len(scales) or any(
        not np.isfinite(weight) or weight < 0 for weight in weights
    ):
        raise ValueError("weights must be finite, non-negative, and match scales")
    weight_total = float(sum(weights))
    if weight_total <= 0:
        raise ValueError("at least one scale weight must be positive")
    target_size = images.shape[-2:]
    maps: list[torch.Tensor] = []
    for scale in scales:
        if scale == 1.0:
            view = images
        else:
            scaled_size = tuple(max(1, round(size * scale)) for size in target_size)
            view = F.interpolate(
                images, size=scaled_size, mode="bilinear", align_corners=False
            )
            view = F.interpolate(
                view, size=target_size, mode="bilinear", align_corners=False
            )
        output = model.predict(view)
        anomaly_map = output.anomaly_map
        if anomaly_map.ndim != 4 or anomaly_map.shape[1] != 1:
            raise ValueError("Model must return Bx1xHxW anomaly maps")
        if anomaly_map.shape[-2:] != target_size:
            anomaly_map = F.interpolate(
                anomaly_map, size=target_size, mode="bilinear", align_corners=False
            )
        if not torch.isfinite(anomaly_map).all():
            raise ValueError("Model returned non-finite anomaly maps")
        maps.append(anomaly_map * (float(weights[len(maps)]) / weight_total))
    fused_map = torch.stack(maps).sum(dim=0)
    return AnomalyOutput(
        image_score=fused_map.flatten(1).amax(dim=1), anomaly_map=fused_map
    )


def fuse_maps(maps: tuple[np.ndarray, ...], weights: tuple[float, ...]) -> np.ndarray:
    """Weighted mean of finite same-shaped maps; weights are normalized."""
    if not maps or len(maps) != len(weights):
        raise ValueError("maps and weights must be non-empty and have equal length")
    arrays = [np.asarray(value, dtype=np.float32) for value in maps]
    shape = arrays[0].shape
    if any(array.shape != shape or not np.isfinite(array).all() for array in arrays):
        raise ValueError("All maps must be finite and have identical shapes")
    coefficients = np.asarray(weights, dtype=np.float64)
    if (
        not np.isfinite(coefficients).all()
        or np.any(coefficients < 0)
        or coefficients.sum() <= 0
    ):
        raise ValueError("Fusion weights must be finite, non-negative, and non-zero")
    coefficients /= coefficients.sum()
    result = sum(
        array * np.float32(weight)
        for array, weight in zip(arrays, coefficients, strict=True)
    )
    return np.asarray(result, dtype=np.float32)


def extract_regions(
    anomaly_map: np.ndarray,
    *,
    pixel_threshold: float,
    minimum_area: int = 1,
) -> tuple[DefectRegion, ...]:
    """Extract 8-connected regions while preserving components down to minimum_area."""
    values = np.asarray(anomaly_map, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("anomaly_map must be a finite two-dimensional array")
    if not np.isfinite(pixel_threshold) or minimum_area < 1:
        raise ValueError("pixel_threshold must be finite and minimum_area positive")
    labels, count = ndimage.label(
        values >= pixel_threshold, structure=np.ones((3, 3), dtype=np.uint8)
    )
    objects = ndimage.find_objects(labels)
    regions: list[DefectRegion] = []
    for component in range(1, count + 1):
        bounds = objects[component - 1]
        if bounds is None:
            continue
        component_mask = labels[bounds] == component
        area = int(component_mask.sum())
        if area < minimum_area:
            continue
        region_values = values[bounds][component_mask]
        y_slice, x_slice = bounds
        regions.append(
            DefectRegion(
                x=int(x_slice.start),
                y=int(y_slice.start),
                width=int(x_slice.stop - x_slice.start),
                height=int(y_slice.stop - y_slice.start),
                area=area,
                region_score=float(region_values.max()),
            )
        )
    return tuple(regions)


def classify_with_uncertainty(
    score: float,
    threshold: float,
    *,
    margin: float = 0.5,
) -> tuple[str, bool, dict[str, float | str]]:
    """Return a threshold decision and distance-based uncertainty, not probability."""
    if not np.isfinite((score, threshold, margin)).all() or margin < 0:
        raise ValueError("score, threshold, and non-negative margin must be finite")
    distance = float(score - threshold)
    if abs(distance) <= margin:
        decision, level = "UNCERTAIN", "near_threshold"
    elif distance > 0:
        decision, level = "DEFECTIVE", "clear_threshold_margin"
    else:
        decision, level = "NORMAL", "clear_threshold_margin"
    # The boolean preserves the existing API's threshold semantics.
    return (
        decision,
        bool(score >= threshold),
        {
            "level": level,
            "threshold_margin": abs(distance),
            "uncertainty_method": "absolute distance to calibrated threshold; not a probability",
        },
    )


def regions_as_json(regions: tuple[DefectRegion, ...]) -> list[dict[str, int | float]]:
    return [asdict(region) for region in regions]
