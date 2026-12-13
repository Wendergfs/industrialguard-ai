"""Small adapters preserving model-specific inference call signatures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, cast

import torch

from industrialguard.models.base import AnomalyOutput


class ModelAdapter(Protocol):
    model_name: str

    def predict(
        self, model: Any, images: torch.Tensor, sample_ids: Sequence[str]
    ) -> AnomalyOutput: ...

    def diagnostics(
        self, model: Any, expected_count: int
    ) -> list[Mapping[str, Any] | None]: ...

    def collection_diagnostics(self, model: Any) -> Mapping[str, Any] | None: ...


class _BaseAdapter:
    model_name: str

    def validate(self, model: Any) -> None:
        observed = getattr(model, "model_name", None)
        if observed != self.model_name:
            raise TypeError(f"{self.model_name} adapter cannot wrap {observed!r}")

    @staticmethod
    def diagnostics(model: Any, expected_count: int) -> list[Mapping[str, Any] | None]:
        rows = getattr(model, "last_prediction_diagnostics", None)
        if not getattr(model, "diagnostics_enabled", False):
            return [None] * expected_count
        if (
            not isinstance(rows, list)
            or len(rows) != expected_count
            or any(not isinstance(row, Mapping) for row in rows)
        ):
            raise RuntimeError(
                "Enabled model diagnostics must provide one per-image mapping"
            )
        return [dict(row) for row in rows]

    def collection_diagnostics(self, model: Any) -> Mapping[str, Any] | None:
        """Copy model summary while excluding mutable last-inference state."""
        if not getattr(model, "diagnostics_enabled", False):
            return None
        snapshot = getattr(model, "diagnostics_snapshot", None)
        if not callable(snapshot):
            return None
        value = snapshot()
        if not isinstance(value, Mapping):
            raise TypeError("Model diagnostics_snapshot must return a mapping")
        excluded = {
            "last_prediction",
            "last_inference",
            "last_inference_call",
            "per_image",
            "component_maps",
            "snapshot_scope",
        }
        return {
            "scope": "model summary; mutable last-inference fields excluded",
            "values": {
                str(key): item for key, item in value.items() if key not in excluded
            },
        }


class PaDiMAdapter(_BaseAdapter):
    model_name = "padim"

    def predict(
        self, model: Any, images: torch.Tensor, sample_ids: Sequence[str]
    ) -> AnomalyOutput:
        self.validate(model)
        del sample_ids
        return model.predict(images)


class PatchCoreAdapter(_BaseAdapter):
    model_name = "patchcore"

    def predict(
        self, model: Any, images: torch.Tensor, sample_ids: Sequence[str]
    ) -> AnomalyOutput:
        self.validate(model)
        del sample_ids
        return model.predict(images)


class EfficientADAdapter(_BaseAdapter):
    model_name = "efficientad"

    def predict(
        self, model: Any, images: torch.Tensor, sample_ids: Sequence[str]
    ) -> AnomalyOutput:
        self.validate(model)
        return model.predict(images, sample_ids=list(sample_ids))


_ADAPTERS: dict[str, type[_BaseAdapter]] = {
    "padim": PaDiMAdapter,
    "patchcore": PatchCoreAdapter,
    "efficientad": EfficientADAdapter,
}


def adapter_for(model: Any) -> ModelAdapter:
    model_name = getattr(model, "model_name", None)
    if not isinstance(model_name, str):
        raise TypeError("Benchmark models must expose a string model_name")
    adapter_type = _ADAPTERS.get(model_name)
    if adapter_type is None:
        raise ValueError(
            f"No unified benchmark adapter registered for model {model_name!r}"
        )
    adapter = adapter_type()
    adapter.validate(model)
    return cast(ModelAdapter, adapter)
