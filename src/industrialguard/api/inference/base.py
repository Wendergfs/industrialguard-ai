"""Framework-independent inference provider contract."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class InferenceInput:
    """RGB image as a finite HWC float32 array in the [0, 1] range."""

    pixels: np.ndarray
    width: int
    height: int
    metadata: Mapping[str, str | int | float]

    def __post_init__(self) -> None:
        if not isinstance(self.pixels, np.ndarray):
            raise TypeError("InferenceInput pixels must be a NumPy array")
        values = np.array(self.pixels, dtype=np.float32, order="C", copy=True)
        if (
            values.ndim != 3
            or values.shape[2] != 3
            or values.shape[1] != self.width
            or values.shape[0] != self.height
            or self.width < 1
            or self.height < 1
            or not np.isfinite(values).all()
            or values.min() < 0
            or values.max() > 1
        ):
            raise ValueError(
                "InferenceInput must be finite HWC RGB float32 with matching dimensions and range [0, 1]"
            )
        values.setflags(write=False)
        object.__setattr__(self, "pixels", values)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True, slots=True)
class InferenceResult:
    predicted_class: str
    anomaly_score: float
    threshold: float
    is_anomaly: bool
    model_name: str
    model_version: str
    inference_time_ms: float
    anomaly_map: tuple[tuple[float, ...], ...] | None = None
    anomaly_map_metadata: dict[str, Any] | None = None
    synthetic: bool = False


@dataclass(frozen=True, slots=True)
class ModelInfo:
    model_id: str
    name: str
    version: str
    provider: str
    available: bool
    synthetic: bool
    metadata: dict[str, str | int | float]


@runtime_checkable
class InferenceProvider(Protocol):
    provider_name: str

    def is_available(self) -> bool: ...

    def predict(self, image: InferenceInput) -> InferenceResult: ...

    def list_models(self) -> list[ModelInfo]: ...
