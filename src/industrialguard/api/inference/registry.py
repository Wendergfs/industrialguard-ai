"""Explicit provider construction; real providers never load implicitly."""

from __future__ import annotations

from industrialguard.api.config import APISettings

from .base import InferenceInput, InferenceProvider, InferenceResult, ModelInfo
from .mock_provider import MockInferenceProvider


class ProviderUnavailableError(RuntimeError):
    """Raised when a requested provider has no valid model implementation."""


class UnavailableInferenceProvider:
    def __init__(self, name: str) -> None:
        self.provider_name = name

    def is_available(self) -> bool:
        return False

    def predict(self, image: InferenceInput) -> InferenceResult:
        del image
        raise ProviderUnavailableError(
            f"Provider '{self.provider_name}' has no configured validated model"
        )

    def list_models(self) -> list[ModelInfo]:
        return []


class PyTorchInferenceProvider(UnavailableInferenceProvider):
    """Reserved adapter; it never discovers or loads a checkpoint implicitly."""

    def __init__(self) -> None:
        super().__init__("pytorch")


class ONNXInferenceProvider(UnavailableInferenceProvider):
    """Reserved adapter; it never discovers or loads a model implicitly."""

    def __init__(self) -> None:
        super().__init__("onnx")


def create_provider(settings: APISettings) -> InferenceProvider:
    if settings.inference_provider == "mock":
        return MockInferenceProvider()
    if settings.inference_provider == "pytorch":
        return PyTorchInferenceProvider()
    if settings.inference_provider in {"padim", "patchcore", "ensemble"}:
        from .torch_provider import Phase11InferenceProvider

        return Phase11InferenceProvider(
            settings, model_kind=settings.inference_provider
        )
    return ONNXInferenceProvider()
