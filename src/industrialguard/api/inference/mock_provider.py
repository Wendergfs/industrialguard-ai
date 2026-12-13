"""Deterministic synthetic inference provider for development and tests."""

from __future__ import annotations

import time

import numpy as np

from .base import InferenceInput, InferenceResult, ModelInfo


class MockInferenceProvider:
    provider_name = "mock"
    model_id = "synthetic-mock-v1"
    model_name = "Synthetic Mock Detector"
    model_version = "1"
    threshold = 0.5

    def is_available(self) -> bool:
        return True

    def predict(self, image: InferenceInput) -> InferenceResult:
        started = time.perf_counter()
        pixels = image.pixels
        if (
            pixels.dtype != np.float32
            or pixels.ndim != 3
            or pixels.shape[-1] != 3
            or not np.isfinite(pixels).all()
        ):
            raise ValueError("Mock provider requires finite RGB float32 image input")
        score = float(np.mean(pixels, dtype=np.float64))
        heat = pixels.mean(axis=2)
        # Small bounded response map; it is synthetic and not a model output.
        y_indices = np.linspace(0, heat.shape[0] - 1, min(16, heat.shape[0])).astype(
            int
        )
        x_indices = np.linspace(0, heat.shape[1] - 1, min(16, heat.shape[1])).astype(
            int
        )
        anomaly_map = heat[np.ix_(y_indices, x_indices)]
        return InferenceResult(
            predicted_class="anomaly" if score >= self.threshold else "normal",
            anomaly_score=score,
            threshold=self.threshold,
            is_anomaly=score >= self.threshold,
            model_name=self.model_name,
            model_version=self.model_version,
            inference_time_ms=(time.perf_counter() - started) * 1000,
            anomaly_map=tuple(tuple(float(v) for v in row) for row in anomaly_map),
            anomaly_map_metadata={
                "kind": "synthetic_mean_intensity",
                "width": int(anomaly_map.shape[1]),
                "height": int(anomaly_map.shape[0]),
                "orientation": "top-left-origin",
            },
            synthetic=True,
        )

    def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                model_id=self.model_id,
                name=self.model_name,
                version=self.model_version,
                provider=self.provider_name,
                available=True,
                synthetic=True,
                metadata={
                    "description": "Deterministic synthetic development provider"
                },
            )
        ]
