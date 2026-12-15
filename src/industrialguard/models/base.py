"""Shared model result and checkpoint interfaces."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .checkpoint_metadata import (
    CHECKPOINT_METADATA_KEY,
    build_checkpoint_metadata,
    validate_checkpoint_metadata,
)


@dataclass
class AnomalyOutput:
    """Image-level scores and pixel-level anomaly maps for a batch."""

    image_score: torch.Tensor
    anomaly_map: torch.Tensor


class BaseAnomalyModel(nn.Module, ABC):
    """Common inference and serialization interface; fit remains model-specific."""

    model_name = "base"

    def __init__(self) -> None:
        super().__init__()
        self.fitted = False
        self.model_config: dict[str, Any] = {}

    @staticmethod
    def _require_training_authorization(
        train_loader: Any,
        validation_loader: Any,
        authorization: Any,
        validation_authorization: Any = None,
    ) -> None:
        """Require a governance capability before any model fitting begins."""
        from industrialguard.benchmarking.phase10_scope import Phase10BenchmarkScope
        from industrialguard.benchmarking.synthetic_scope import (
            SyntheticExperimentScope,
        )

        if type(authorization) is Phase10BenchmarkScope:
            if validation_authorization is not authorization:
                raise PermissionError(
                    "Phase 10 fitting requires its exact runner-issued scope for calibration"
                )
            authorization.verify_loader(train_loader, role="TRAIN")
            if validation_loader is not None:
                authorization.verify_loader(validation_loader, role="CALIBRATION")
            return

        if type(authorization) is SyntheticExperimentScope:
            if (
                validation_loader is not None
                and validation_authorization is not authorization
            ):
                raise PermissionError(
                    "Synthetic training and normal calibration must use the same exact generated-data scope"
                )
            authorization.verify_loader(train_loader, role="train")
            if validation_loader is not None:
                authorization.verify_loader(validation_loader, role="calibration")
            return

        from industrialguard.data.governance_enforcement import ExecutionAuthorization

        if not isinstance(authorization, ExecutionAuthorization):
            raise PermissionError(
                "Model fitting requires validator-issued execution authorization"
            )
        validated_authorization: ExecutionAuthorization = authorization
        if not validated_authorization.is_validated:
            raise PermissionError(
                "Model fitting requires validator-issued execution authorization"
            )
        if validated_authorization.usage == "synthetic_test":
            for name, loader in (
                ("training", train_loader),
                ("validation", validation_loader),
            ):
                if loader is None:
                    continue
                if not isinstance(loader, (list, tuple)):
                    raise PermissionError(
                        "Synthetic test authorization only accepts in-memory list/tuple batches"
                    )
                for batch in loader:
                    if isinstance(batch, Mapping):
                        forbidden = {
                            "image_path",
                            "mask_path",
                            "path",
                            "filename",
                            "filepath",
                        } & set(batch)
                        if forbidden:
                            raise PermissionError(
                                f"Synthetic {name} batches cannot contain file-backed path fields"
                            )
                        dataset = batch.get("dataset")
                        if dataset is not None and dataset not in {
                            "synthetic",
                            "synthetic-fixture",
                        }:
                            raise PermissionError(
                                "Synthetic test batches must not claim a production dataset identity"
                            )
            return
        if validated_authorization.usage != "training":
            raise PermissionError("Model fitting requires TRAIN authorization")
        if (
            getattr(train_loader, "industrialguard_authorization", None)
            is not validated_authorization
        ):
            raise PermissionError(
                "Training loader is not bound to the supplied governance authorization"
            )
        if getattr(train_loader, "industrialguard_split", None) != "train":
            raise PermissionError("Model fitting requires the authorized train split")
        from industrialguard.data.torch_dataset import IndustrialAnomalyDataset

        train_dataset = getattr(train_loader, "dataset", None)
        if (
            type(train_dataset) is not IndustrialAnomalyDataset
            or train_dataset.authorization is not validated_authorization
            or train_dataset._synthetic_only
        ):
            raise PermissionError(
                "Training requires the exact archive-backed dataset bound to its capability"
            )
        if validation_loader is not None:
            validation_capability = validation_authorization
            if (
                not isinstance(validation_capability, ExecutionAuthorization)
                or not validation_capability.is_validated
                or validation_capability.usage != "validation"
            ):
                raise PermissionError(
                    "Validation loader requires a separate validation authorization"
                )
            validated_validation_capability: ExecutionAuthorization = (
                validation_capability
            )
            if (
                validated_validation_capability.dataset_id
                != validated_authorization.dataset_id
                or validated_validation_capability.dataset_version
                != validated_authorization.dataset_version
                or validated_validation_capability.manifest_fingerprint
                != validated_authorization.manifest_fingerprint
                or validated_validation_capability.split_fingerprint
                != validated_authorization.split_fingerprint
                or not set(validated_authorization.categories).issubset(
                    validated_validation_capability.categories
                )
            ):
                raise PermissionError(
                    "TRAIN and VALIDATION capabilities must bind the same dataset, manifest, and categories"
                )
            if (
                getattr(validation_loader, "industrialguard_authorization", None)
                is not validated_validation_capability
            ):
                raise PermissionError(
                    "Validation loader is not bound to the supplied governance authorization"
                )
            if (
                getattr(validation_loader, "industrialguard_split", None)
                != "validation"
            ):
                raise PermissionError(
                    "Validation loader must be the authorized validation split"
                )
            validation_dataset = getattr(validation_loader, "dataset", None)
            if (
                type(validation_dataset) is not IndustrialAnomalyDataset
                or validation_dataset.authorization
                is not validated_validation_capability
                or validation_dataset._synthetic_only
            ):
                raise PermissionError(
                    "Validation requires the exact archive-backed dataset bound to its capability"
                )
            validated_validation_capability.verify_current()
        validated_authorization.verify_current()

    @abstractmethod
    def fit(self, train_loader, validation_loader=None, **kwargs) -> BaseAnomalyModel:
        """Fit model state using normal training samples only."""

    @abstractmethod
    def predict(self, images: torch.Tensor) -> AnomalyOutput:
        """Return finite image scores and pixel anomaly maps."""

    def metadata(self) -> dict[str, Any]:
        """Describe model type and inference-relevant configuration."""
        return {
            "model": self.model_name,
            "config": self.model_config,
            "fitted": self.fitted,
        }

    def save_checkpoint(self, path: str | Path, **extra: Any) -> None:
        """Save state and metadata without serializing live Python objects."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "metadata": self.metadata(),
                CHECKPOINT_METADATA_KEY: build_checkpoint_metadata(
                    self.model_name, self.model_config
                ),
                "state_dict": self.state_dict(),
                "extra": extra,
            },
            target,
        )

    def load_state(
        self, path: str | Path, *, map_location: str | torch.device = "cpu"
    ) -> dict[str, Any]:
        """Load a checkpoint state dict and return its metadata and extras."""
        checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(checkpoint, dict):
            raise TypeError("Checkpoint payload must be a mapping")
        stored_metadata = checkpoint.get("metadata", {})
        if not isinstance(stored_metadata, dict):
            raise TypeError("Checkpoint metadata must be a mapping")
        stored_model = stored_metadata.get("model")
        if stored_model != self.model_name:
            raise ValueError(
                f"Checkpoint model {stored_model!r} cannot load into {self.model_name!r}"
            )
        stored_config = stored_metadata.get("config", {})
        if not isinstance(stored_config, dict):
            raise TypeError("Checkpoint model configuration must be a mapping")
        shared_metadata = checkpoint.get(CHECKPOINT_METADATA_KEY)
        if CHECKPOINT_METADATA_KEY in checkpoint:
            validate_checkpoint_metadata(
                shared_metadata,
                model_name=self.model_name,
                configuration=stored_config,
            )
        elif self.model_name == "padim":
            # Historical BaseAnomalyModel checkpoints remain loadable only when
            # they explicitly record the complete PaDiM inference configuration.
            required = {
                "backbone",
                "pretrained",
                "feature_dim",
                "covariance_epsilon",
                "patch_batch_size",
                "smoothing_sigma",
                "seed",
            }
            missing = sorted(required - set(stored_config))
            if missing:
                raise ValueError(
                    "Legacy PaDiM checkpoint lacks required explicit configuration: "
                    + ", ".join(missing)
                )
            for key in required - {"pretrained"}:
                if stored_config[key] != self.model_config.get(key):
                    raise ValueError(
                        f"Legacy PaDiM checkpoint {key} does not match requested configuration"
                    )
        for key in (
            "backbone_name",
            "model_size",
            "teacher_out_channels",
            "input_resolution",
            "dataset",
            "category",
        ):
            expected = self.model_config.get(key)
            observed = stored_config.get(key)
            if expected is not None and observed is not None and expected != observed:
                raise ValueError(
                    f"Checkpoint {key}={observed!r} does not match requested {expected!r}"
                )
        state = checkpoint.get("state_dict")
        if not isinstance(state, dict):
            raise TypeError("Checkpoint state_dict must be a mapping")
        if self.model_name == "padim":
            fitted = stored_metadata.get("fitted")
            if not isinstance(fitted, bool):
                raise TypeError("PaDiM checkpoint must declare a boolean fitted state")
            projection_indices = state.get("projection_indices")
            mean = state.get("mean")
            precision = state.get("precision")
            if not all(
                isinstance(value, torch.Tensor)
                for value in (projection_indices, mean, precision)
            ):
                raise TypeError("PaDiM checkpoint Gaussian buffers must be tensors")
            assert isinstance(projection_indices, torch.Tensor)
            assert isinstance(mean, torch.Tensor)
            assert isinstance(precision, torch.Tensor)
            if fitted:
                feature_dim = int(stored_config["feature_dim"])
                if (
                    projection_indices.ndim != 1
                    or projection_indices.shape[0] != feature_dim
                    or projection_indices.dtype != torch.long
                    or torch.any(projection_indices < 0)
                ):
                    raise ValueError(
                        "PaDiM projection_indices have invalid dimensions or values"
                    )
                if (
                    mean.ndim != 2
                    or mean.dtype != torch.float32
                    or mean.shape[1] != feature_dim
                    or mean.shape[0] == 0
                    or precision.dtype != torch.float32
                    or precision.shape != (mean.shape[0], feature_dim, feature_dim)
                ):
                    raise ValueError(
                        "PaDiM Gaussian buffer dimensions are incompatible"
                    )
                if (
                    not torch.isfinite(mean).all()
                    or not torch.isfinite(precision).all()
                ):
                    raise ValueError("PaDiM Gaussian buffers contain non-finite values")
            elif any(
                value.numel() != 0 for value in (projection_indices, mean, precision)
            ):
                raise ValueError(
                    "Unfitted PaDiM checkpoint must have empty Gaussian buffers"
                )
        current = self.state_dict()
        if set(state) != set(current):
            missing = sorted(set(current) - set(state))
            unexpected = sorted(set(state) - set(current))
            raise ValueError(
                f"Checkpoint state keys differ; missing={missing}, unexpected={unexpected}"
            )
        dynamic_buffers = {"projection_indices", "mean", "precision"}
        for key, value in state.items():
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"Checkpoint state entry {key!r} must be a tensor")
            if key not in dynamic_buffers and current[key].shape != value.shape:
                raise ValueError(
                    f"Checkpoint state tensor {key!r} has an incompatible shape"
                )
        for key, value in state.items():
            if key in current and current[key].shape != value.shape:
                parent_name, _, buffer_name = key.rpartition(".")
                parent = self.get_submodule(parent_name) if parent_name else self
                if buffer_name in parent._buffers:
                    parent._buffers[buffer_name] = torch.empty_like(
                        value, device=map_location
                    )
        self.load_state_dict(state)
        self.fitted = bool(stored_metadata.get("fitted", True))
        return {
            "metadata": stored_metadata,
            "extra": checkpoint.get("extra", {}),
            "checkpoint_metadata": shared_metadata,
        }

    @staticmethod
    def write_metadata(path: str | Path, metadata: dict[str, Any]) -> None:
        """Write portable JSON metadata alongside model weights if desired."""
        Path(path).write_text(
            json.dumps(metadata, indent=2, default=str), encoding="utf-8"
        )
