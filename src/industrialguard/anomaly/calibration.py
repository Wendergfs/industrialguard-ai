"""Portable, normal-only robust score calibration for anomaly detectors."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

CALIBRATION_SCHEMA_VERSION = 1
_SCALE_EPSILON = 1e-12


def _finite_array(values: Any, *, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite, non-empty values")
    return array.reshape(-1)


def _robust_location_scale(values: np.ndarray) -> tuple[float, float, str]:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = 1.4826 * mad
    method = "median_mad"
    if scale <= _SCALE_EPSILON:
        q25, q75 = np.quantile(values, (0.25, 0.75))
        scale = float((q75 - q25) / 1.3489795003921634)
        method = "median_iqr_fallback"
    if scale <= _SCALE_EPSILON:
        scale = 1.0
        method = "constant_unit_scale_fallback"
    if not math.isfinite(median) or not math.isfinite(scale):
        raise ValueError("Calibration statistics are non-finite")
    return median, scale, method


@dataclass(frozen=True, slots=True)
class ScoreCalibration:
    """Calibration envelope fitted only on normal calibration predictions."""

    model_name: str
    category: str
    calibration_version: str
    quantile: float
    sample_count: int
    pixel_count: int
    image_center: float
    image_scale: float
    image_threshold_raw: float
    pixel_center: float
    pixel_scale: float
    pixel_threshold_raw: float
    image_scale_method: str
    pixel_scale_method: str
    sample_ids_sha256: str
    dataset_fingerprint: str
    archive_sha256: str
    inference_scales: tuple[float, ...]
    source_calibration_sha256: tuple[str, ...] = ()
    fusion_config_sha256: str | None = None
    schema_version: int = CALIBRATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != CALIBRATION_SCHEMA_VERSION:
            raise ValueError("Unsupported calibration schema version")
        if not self.model_name.strip() or not self.category.strip():
            raise ValueError("Calibration model and category are required")
        if not self.calibration_version.strip():
            raise ValueError("Calibration version is required")
        if not 0 < self.quantile < 1:
            raise ValueError("Calibration quantile must be between zero and one")
        if self.sample_count < 5 or self.pixel_count < 1:
            raise ValueError("At least five normal calibration samples are required")
        numeric = (
            self.image_center,
            self.image_scale,
            self.image_threshold_raw,
            self.pixel_center,
            self.pixel_scale,
            self.pixel_threshold_raw,
        )
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("Calibration parameters must be finite")
        if self.image_scale <= 0 or self.pixel_scale <= 0:
            raise ValueError("Calibration scales must be positive")
        if not self.inference_scales or any(
            not math.isfinite(value) or value <= 0 for value in self.inference_scales
        ):
            raise ValueError("Inference scales must be finite positive values")
        for name, value in (
            ("sample_ids_sha256", self.sample_ids_sha256),
            ("dataset_fingerprint", self.dataset_fingerprint),
            ("archive_sha256", self.archive_sha256),
        ):
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        for value in self.source_calibration_sha256:
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(
                    "source_calibration_sha256 entries must be SHA-256 digests"
                )
        if self.fusion_config_sha256 is not None and (
            len(self.fusion_config_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.fusion_config_sha256)
        ):
            raise ValueError("fusion_config_sha256 must be a lowercase SHA-256 digest")

    @property
    def image_threshold_normalized(self) -> float:
        return (self.image_threshold_raw - self.image_center) / self.image_scale

    @property
    def pixel_threshold_normalized(self) -> float:
        return (self.pixel_threshold_raw - self.pixel_center) / self.pixel_scale

    def normalize_image(self, value: float) -> float:
        return (float(value) - self.image_center) / self.image_scale

    def normalize_map(self, values: np.ndarray) -> np.ndarray:
        array = np.asarray(values, dtype=np.float32)
        if not np.isfinite(array).all():
            raise ValueError("Anomaly maps must contain only finite values")
        return (array - np.float32(self.pixel_center)) / np.float32(self.pixel_scale)


def fit_score_calibration(
    *,
    model_name: str,
    category: str,
    image_scores: list[float] | np.ndarray,
    anomaly_maps: list[np.ndarray],
    sample_ids: list[str],
    quantile: float,
    dataset_fingerprint: str,
    archive_sha256: str,
    inference_scales: tuple[float, ...] = (1.0,),
    source_calibration_sha256: tuple[str, ...] = (),
    fusion_config_sha256: str | None = None,
    calibration_version: str = "phase11-normal-calibration-v1",
) -> ScoreCalibration:
    """Fit robust normalizers and upper-tail thresholds using normal samples only."""
    scores = _finite_array(image_scores, name="image_scores")
    if len(scores) != len(sample_ids) or len(scores) < 5:
        raise ValueError(
            "At least five matching normal image scores and sample IDs are required"
        )
    if len(set(sample_ids)) != len(sample_ids) or any(not sid for sid in sample_ids):
        raise ValueError("Calibration sample IDs must be non-empty and unique")
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between zero and one")
    flattened_maps = [_finite_array(item, name="anomaly_map") for item in anomaly_maps]
    if len(flattened_maps) != len(scores):
        raise ValueError("One anomaly map is required for every calibration score")
    image_center, image_scale, image_method = _robust_location_scale(scores)
    pixel_values = np.concatenate(flattened_maps)
    pixel_center, pixel_scale, pixel_method = _robust_location_scale(pixel_values)
    sample_digest = hashlib.sha256(
        json.dumps(
            sorted(sample_ids), ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()
    return ScoreCalibration(
        model_name=model_name,
        category=category,
        calibration_version=calibration_version,
        quantile=float(quantile),
        sample_count=len(scores),
        pixel_count=int(pixel_values.size),
        image_center=image_center,
        image_scale=image_scale,
        image_threshold_raw=float(np.quantile(scores, quantile, method="linear")),
        pixel_center=pixel_center,
        pixel_scale=pixel_scale,
        pixel_threshold_raw=float(np.quantile(pixel_values, quantile, method="linear")),
        image_scale_method=image_method,
        pixel_scale_method=pixel_method,
        sample_ids_sha256=sample_digest,
        dataset_fingerprint=dataset_fingerprint,
        archive_sha256=archive_sha256,
        inference_scales=tuple(float(value) for value in inference_scales),
        source_calibration_sha256=source_calibration_sha256,
        fusion_config_sha256=fusion_config_sha256,
    )


def fit_global_score_calibration(
    *,
    model_name: str,
    category_data: dict[str, tuple[list[float], list[np.ndarray], list[str]]],
    quantile: float,
    dataset_fingerprint: str,
    archive_sha256: str,
    inference_scales: tuple[float, ...] = (1.0,),
) -> ScoreCalibration:
    """Fit a global normalizer by pooling only caller-designated normal CALIBRATION records.

    Category-specific calibration is preferable when operating points vary by
    category. This helper exists for explicitly configured global deployments;
    category identities remain visible in the sample-ID digest inputs.
    """
    if not category_data:
        raise ValueError("At least one category calibration set is required")
    score_values: list[float] = []
    map_values: list[np.ndarray] = []
    identities: list[str] = []
    for category in sorted(category_data):
        scores, maps, sample_ids = category_data[category]
        if len(scores) != len(maps) or len(scores) != len(sample_ids):
            raise ValueError(f"Global calibration records do not align for {category}")
        score_values.extend(float(value) for value in scores)
        map_values.extend(maps)
        identities.extend(f"{category}:{sample_id}" for sample_id in sample_ids)
    return fit_score_calibration(
        model_name=model_name,
        category="__global__",
        image_scores=score_values,
        anomaly_maps=map_values,
        sample_ids=identities,
        quantile=quantile,
        dataset_fingerprint=dataset_fingerprint,
        archive_sha256=archive_sha256,
        inference_scales=inference_scales,
        calibration_version="phase11-global-normal-calibration-v1",
    )


def save_calibration(calibration: ScoreCalibration, path: str | Path) -> None:
    """Write strict deterministic JSON without replacing an existing calibration."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(calibration)
    payload["inference_scales"] = list(calibration.inference_scales)
    payload["image_threshold_normalized"] = calibration.image_threshold_normalized
    payload["pixel_threshold_normalized"] = calibration.pixel_threshold_normalized
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def load_calibration(path: str | Path) -> ScoreCalibration:
    """Load and validate a calibration JSON envelope."""
    payload = json.loads(
        Path(path).read_text(encoding="utf-8"), parse_constant=_reject_constant
    )
    if not isinstance(payload, dict):
        raise TypeError("Calibration document must be a JSON object")
    payload.pop("image_threshold_normalized", None)
    payload.pop("pixel_threshold_normalized", None)
    payload["inference_scales"] = tuple(payload.get("inference_scales", ()))
    payload["source_calibration_sha256"] = tuple(
        payload.get("source_calibration_sha256", ())
    )
    return ScoreCalibration(**payload)


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-standard JSON numeric token is not allowed: {value}")
