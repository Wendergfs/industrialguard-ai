"""PatchCore with bounded reservoir sampling, coreset selection, and tiled kNN."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .backbones import aggregate_features, build_backbone
from .base import AnomalyOutput, BaseAnomalyModel
from .checkpoint_metadata import (
    CHECKPOINT_METADATA_KEY,
    build_checkpoint_metadata,
    validate_checkpoint_metadata,
)
from .postprocessing import gaussian_smooth, image_scores

PATCHCORE_CHECKPOINT_FORMAT_VERSION = 2
_PATCHCORE_CONFIG_KEYS = (
    "backbone_name",
    "pretrained",
    "coreset_ratio",
    "max_memory_bank",
    "max_candidates",
    "patch_stride",
    "query_chunk_size",
    "smoothing_sigma",
    "seed",
)
_LEGACY_PATCHCORE_CONFIG_KEYS = tuple(
    key for key in _PATCHCORE_CONFIG_KEYS if key != "backbone_name"
) + ("backbone",)


def _images(batch: Any) -> torch.Tensor:
    return batch["image"] if isinstance(batch, dict) else batch


def _greedy_coreset_indices(
    features: torch.Tensor, size: int, seed: int = 42, projection_dim: int = 64
) -> torch.Tensor:
    """Return unique farthest-first candidate indices in projected feature space."""
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("features must be a non-empty matrix")
    size = min(max(1, size), len(features))
    if size == len(features):
        return torch.arange(len(features), device=features.device)
    generator = torch.Generator(device=features.device).manual_seed(seed)
    projected = F.normalize(
        features
        @ torch.randn(
            (features.shape[1], min(projection_dim, features.shape[1])),
            generator=generator,
            device=features.device,
            dtype=features.dtype,
        ),
        dim=1,
    )
    selected = torch.empty(size, dtype=torch.long, device=features.device)
    selected[0] = torch.randint(
        len(features), (1,), generator=generator, device=features.device
    )
    min_distance = torch.full(
        (len(features),), torch.inf, dtype=features.dtype, device=features.device
    )
    for index in range(size - 1):
        center = projected[selected[index]]
        distance = torch.sum((projected - center) ** 2, dim=1)
        min_distance = torch.minimum(min_distance, distance)
        min_distance[selected[: index + 1]] = -torch.inf
        selected[index + 1] = torch.argmax(min_distance)
    return selected


def greedy_coreset(
    features: torch.Tensor, size: int, seed: int = 42, projection_dim: int = 64
) -> torch.Tensor:
    """Select a deterministic farthest-first k-center subset of feature rows."""
    indices = _greedy_coreset_indices(features, size, seed, projection_dim)
    return features[indices]


def _tensor_fingerprint(values: torch.Tensor) -> str:
    canonical = values.detach().to(device="cpu", dtype=torch.int64).contiguous()
    return hashlib.sha256(canonical.numpy().tobytes()).hexdigest()


def _distribution(values: torch.Tensor) -> dict[str, float | int]:
    flattened = values.detach().float().reshape(-1)
    finite = flattened[torch.isfinite(flattened)]
    if finite.numel() == 0:
        return {
            "count": int(flattened.numel()),
            "finite_count": 0,
            "non_finite_count": int(flattened.numel()),
        }
    return {
        "count": int(flattened.numel()),
        "finite_count": int(finite.numel()),
        "min": float(finite.min().cpu()),
        "max": float(finite.max().cpu()),
        "mean": float(finite.mean().cpu()),
        "median": float(torch.quantile(finite, 0.5).cpu()),
        "p95": float(torch.quantile(finite, 0.95).cpu()),
        "std": float(finite.std(unbiased=False).cpu()),
        "non_finite_count": int(flattened.numel() - finite.numel()),
    }


def sanitize_diagnostic_value(value: Any) -> Any:
    """Convert nested diagnostic data to strict JSON-compatible values.

    Non-finite numbers become ``None`` (JSON ``null``). Tensor and NumPy
    containers are converted recursively; unsupported objects fail explicitly
    instead of being stringified into misleading diagnostic data.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if type(value).__module__.split(".", maxsplit=1)[0] == "numpy":
        dtype_kind = getattr(getattr(value, "dtype", None), "kind", None)
        if dtype_kind in ("i", "u"):
            return int(value)
        if dtype_kind == "f":
            return sanitize_diagnostic_value(float(value))
        if dtype_kind == "b":
            return bool(value)
        if dtype_kind in ("U", "S"):
            return str(value)
        if hasattr(value, "ndim") and value.ndim > 0:
            return sanitize_diagnostic_value(value.tolist())
        return sanitize_diagnostic_value(value.item())
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return sanitize_diagnostic_value(value.detach().cpu().item())
        return sanitize_diagnostic_value(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {
            key if isinstance(key, str) else str(key): sanitize_diagnostic_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_diagnostic_value(item) for item in value]
    raise TypeError(
        f"Unsupported PatchCore diagnostic value type: {type(value).__name__}"
    )


def serialize_diagnostic_json(value: Any, *, indent: int | None = 2) -> str:
    """Serialize diagnostic data as standards-compliant JSON."""
    return json.dumps(sanitize_diagnostic_value(value), indent=indent, allow_nan=False)


class PatchCore(BaseAnomalyModel):
    """Store representative normal patch embeddings and score nearest distances."""

    model_name = "patchcore"
    memory_bank: torch.Tensor

    def __init__(
        self,
        backbone: nn.Module | None = None,
        *,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        coreset_ratio: float = 0.05,
        max_memory_bank: int = 2048,
        max_candidates: int = 8192,
        patch_stride: int = 4,
        query_chunk_size: int = 2048,
        smoothing_sigma: float = 2.0,
        seed: int = 42,
        diagnostics_enabled: bool = False,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        if (
            not 0 < coreset_ratio <= 1
            or min(max_memory_bank, max_candidates, patch_stride, query_chunk_size) < 1
        ):
            raise ValueError(
                "PatchCore memory, stride, and chunk parameters must be positive"
            )
        if smoothing_sigma < 0:
            raise ValueError("smoothing_sigma must be non-negative")
        self.backbone = backbone or build_backbone(backbone_name, pretrained)
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.coreset_ratio = coreset_ratio
        self.max_memory_bank = max_memory_bank
        self.max_candidates = max_candidates
        self.patch_stride = patch_stride
        self.query_chunk_size = query_chunk_size
        self.smoothing_sigma = smoothing_sigma
        self.seed = seed
        self.diagnostics_enabled = diagnostics_enabled
        self._diagnostics: dict[str, Any] = {"schema_version": 1}
        self.last_prediction_diagnostics: list[dict[str, Any]] | None = None
        self.register_buffer("memory_bank", torch.empty(0))
        self.model_config = {
            "backbone_name": backbone_name,
            "pretrained": pretrained,
            "coreset_ratio": coreset_ratio,
            "max_memory_bank": max_memory_bank,
            "max_candidates": max_candidates,
            "patch_stride": patch_stride,
            "query_chunk_size": query_chunk_size,
            "smoothing_sigma": smoothing_sigma,
            "seed": seed,
        }
        self.to(device)

    def _features(self, images: torch.Tensor) -> torch.Tensor:
        output = self.backbone(images)
        if isinstance(output, torch.Tensor):
            output = {"features": output}
        return aggregate_features(output)

    def _reservoir_add(
        self,
        candidates: torch.Tensor,
        candidate_indices: torch.Tensor,
        priorities: torch.Tensor,
        patches: torch.Tensor,
        first_stream_index: int,
        generator: torch.Generator,
        limit: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Update a bounded uniform reservoir using iid random priorities.

        Random-key (priority) sampling selects a uniform subset without replacement.
        Persistent reservoir state is at most ``limit`` rows; transient workspace is
        bounded by the current batch plus that reservoir.
        """
        if patches.ndim != 2 or patches.shape[1] == 0:
            raise ValueError("PatchCore candidate features must be a non-empty matrix")
        if patches.shape[0] == 0:
            return candidates, candidate_indices, priorities
        new_priorities = torch.rand(
            len(patches),
            generator=generator,
            device=patches.device,
            dtype=torch.float64,
        )
        new_indices = torch.arange(
            first_stream_index,
            first_stream_index + len(patches),
            dtype=torch.int64,
            device=patches.device,
        )
        if candidates.numel() == 0:
            merged = patches
            merged_indices = new_indices
            merged_priorities = new_priorities
        else:
            merged = torch.cat((candidates, patches), dim=0)
            merged_indices = torch.cat((candidate_indices, new_indices), dim=0)
            merged_priorities = torch.cat((priorities, new_priorities), dim=0)
        if len(merged) > limit:
            chosen = torch.topk(merged_priorities, k=limit, sorted=False).indices
            chosen = chosen[torch.argsort(merged_indices[chosen])]
            merged = merged[chosen]
            merged_indices = merged_indices[chosen]
            merged_priorities = merged_priorities[chosen]
        return merged, merged_indices, merged_priorities

    @torch.no_grad()
    def fit(self, train_loader, validation_loader=None, **kwargs) -> PatchCore:
        authorization = kwargs.pop("authorization", None)
        validation_authorization = kwargs.pop("validation_authorization", None)
        self._require_training_authorization(
            train_loader, validation_loader, authorization, validation_authorization
        )
        del validation_loader
        candidate_limit = int(kwargs.get("max_candidates", self.max_candidates))
        if candidate_limit < 1:
            raise ValueError("max_candidates must be positive")
        candidates = torch.empty((0, 0), device=self.memory_bank.device)
        candidate_indices = torch.empty(
            (0,), dtype=torch.int64, device=self.memory_bank.device
        )
        priorities = torch.empty(
            (0,), dtype=torch.float64, device=self.memory_bank.device
        )
        generator = torch.Generator(device=self.memory_bank.device).manual_seed(
            self.seed
        )
        total_candidates = 0
        batch_count = 0
        self.backbone.eval()
        for batch in train_loader:
            batch_count += 1
            if authorization.usage != "synthetic_test":
                authorization.verify_batch(batch, usage_role="TRAIN")
            if (
                isinstance(batch, dict)
                and "label" in batch
                and torch.any(batch["label"] != 0)
            ):
                raise ValueError(
                    "PatchCore may only be fitted with normal training images"
                )
            features = self._features(_images(batch).to(self.memory_bank.device))
            if features.ndim != 4 or features.shape[1] == 0:
                raise ValueError(
                    "PatchCore backbone must return non-empty NCHW features"
                )
            patches = features[:, :, :: self.patch_stride, :: self.patch_stride]
            patches = (
                patches.permute(0, 2, 3, 1).reshape(-1, features.shape[1]).detach()
            )
            candidates, candidate_indices, priorities = self._reservoir_add(
                candidates,
                candidate_indices,
                priorities,
                patches,
                total_candidates,
                generator,
                candidate_limit,
            )
            total_candidates += len(patches)
        if total_candidates == 0 or candidates.numel() == 0:
            raise ValueError("PatchCore received no training patches")
        target_size = min(
            self.max_memory_bank,
            max(1, round(len(candidates) * self.coreset_ratio)),
        )
        coreset_indices = _greedy_coreset_indices(candidates, target_size, self.seed)
        self.memory_bank = candidates[coreset_indices]
        self.fitted = True
        self.model_config["max_candidates"] = candidate_limit
        if self.diagnostics_enabled:
            selected_stream_indices = candidate_indices[coreset_indices]
            nearest_chunks = []
            for start in range(0, len(candidates), self.query_chunk_size):
                distances = torch.cdist(
                    candidates[start : start + self.query_chunk_size], self.memory_bank
                )
                nearest_chunks.append(distances.min(dim=1).values)
            coverage = _distribution(torch.cat(nearest_chunks))
            self._diagnostics["fit"] = {
                "candidate_collection": {
                    "total_observed": total_candidates,
                    "candidate_limit": candidate_limit,
                    "retained": len(candidates),
                    "sampling_method": "seeded_random_key_reservoir_without_replacement",
                    "priority_key_dtype": "float64",
                    "seed": self.seed,
                    "batch_count": batch_count,
                    "retained_stream_indices": candidate_indices.cpu().tolist(),
                    "selection_fingerprint_sha256": _tensor_fingerprint(
                        candidate_indices
                    ),
                },
                "coreset": {
                    "memory_bank_size": len(self.memory_bank),
                    "coreset_ratio": self.coreset_ratio,
                    "max_memory_bank": self.max_memory_bank,
                    "feature_dimension": int(self.memory_bank.shape[1]),
                    "seed": self.seed,
                    "projection_dimension": min(64, int(candidates.shape[1])),
                    "projection_method": "gaussian_random_matrix",
                    "projection_normalized": True,
                    "selected_candidate_indices": coreset_indices.cpu().tolist(),
                    "selected_stream_indices": selected_stream_indices.cpu().tolist(),
                    "selected_indices_fingerprint_sha256": _tensor_fingerprint(
                        selected_stream_indices
                    ),
                    "coverage_nearest_distance": coverage,
                },
            }
        return self

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> AnomalyOutput:
        if not self.fitted or self.memory_bank.numel() == 0:
            raise RuntimeError("PatchCore must be fitted before prediction")
        images = images.to(self.memory_bank.device)
        self.backbone.eval()
        features = self._features(images)
        sampled = features[:, :, :: self.patch_stride, :: self.patch_stride]
        batch_size, channels, grid_h, grid_w = sampled.shape
        queries = sampled.permute(0, 2, 3, 1).reshape(-1, channels)
        nearest = []
        for start in range(0, len(queries), self.query_chunk_size):
            distances = torch.cdist(
                queries[start : start + self.query_chunk_size], self.memory_bank
            )
            nearest.append(distances.min(dim=1).values)
        patch_scores = torch.cat(nearest).reshape(batch_size, 1, grid_h, grid_w)
        anomaly_map = F.interpolate(
            patch_scores, size=images.shape[-2:], mode="bilinear", align_corners=False
        )
        anomaly_map = gaussian_smooth(anomaly_map, self.smoothing_sigma)
        scores = image_scores(anomaly_map)
        self.last_prediction_diagnostics = None
        if self.diagnostics_enabled:
            query_distances = torch.cat(nearest).reshape(batch_size, -1)
            self.last_prediction_diagnostics = []
            for index in range(batch_size):
                image_map = anomaly_map[index, 0]
                self.last_prediction_diagnostics.append(
                    sanitize_diagnostic_value(
                        {
                            "batch_index": index,
                            "query_count": int(query_distances[index].numel()),
                            "query_distance": _distribution(query_distances[index]),
                            "map_dimensions": list(image_map.shape),
                            "anomaly_map": _distribution(image_map),
                            "smoothing_sigma": self.smoothing_sigma,
                            "image_max_score": float(scores[index].cpu()),
                        }
                    )
                )
            self._diagnostics["inference"] = {
                "query_count": int(queries.shape[0]),
                "memory_bank_size": len(self.memory_bank),
                "query_chunk_size": self.query_chunk_size,
                "nearest_neighbor_distance": _distribution(torch.cat(nearest)),
                "non_finite_distance_count": int(
                    (~torch.isfinite(torch.cat(nearest))).sum().cpu()
                ),
                "non_finite_map_count": int((~torch.isfinite(anomaly_map)).sum().cpu()),
                "numerical_failure_count": int(
                    (~torch.isfinite(torch.cat(nearest))).sum().cpu()
                    + (~torch.isfinite(anomaly_map)).sum().cpu()
                ),
                "map_dimensions": list(anomaly_map.shape[-2:]),
                "smoothing_sigma": self.smoothing_sigma,
                "anomaly_map": _distribution(anomaly_map),
                "per_image": copy.deepcopy(self.last_prediction_diagnostics),
            }
        return AnomalyOutput(scores, anomaly_map)

    def diagnostics_snapshot(self) -> dict[str, Any]:
        """Return JSON-safe model diagnostics without copying tensor payloads."""
        return sanitize_diagnostic_value(copy.deepcopy(self._diagnostics))

    def save_checkpoint(self, path: str | Path, **extra: Any) -> None:
        if self.fitted and (
            self.memory_bank.ndim != 2
            or self.memory_bank.shape[0] == 0
            or self.memory_bank.shape[1] == 0
            or self.memory_bank.dtype != torch.float32
            or not torch.isfinite(self.memory_bank).all()
            or len(self.memory_bank) > self.max_memory_bank
        ):
            raise ValueError(
                "Fitted PatchCore memory_bank is invalid for checkpointing"
            )
        if not self.fitted and (
            self.memory_bank.ndim != 1
            or self.memory_bank.numel() != 0
            or self.memory_bank.dtype != torch.float32
        ):
            raise ValueError(
                "Unfitted PatchCore memory_bank must be an empty float32 vector"
            )
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        config = dict(self.model_config)
        if self.memory_bank.ndim == 2 and self.memory_bank.shape[1] > 0:
            config["feature_dim"] = int(self.memory_bank.shape[1])
        torch.save(
            {
                "checkpoint_format_version": PATCHCORE_CHECKPOINT_FORMAT_VERSION,
                "metadata": {
                    "model": self.model_name,
                    "config": config,
                    "fitted": self.fitted,
                },
                CHECKPOINT_METADATA_KEY: build_checkpoint_metadata(
                    self.model_name, config
                ),
                "state_dict": self.state_dict(),
                "extra": extra,
            },
            target,
        )

    def load_state(
        self, path: str | Path, *, map_location: str | torch.device = "cpu"
    ) -> dict[str, Any]:
        """Load a versioned or explicitly recognized complete legacy checkpoint."""
        try:
            checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        except Exception as exc:
            raise ValueError(
                f"Could not read PatchCore checkpoint: {type(exc).__name__}"
            ) from exc
        if not isinstance(checkpoint, dict):
            raise TypeError("PatchCore checkpoint payload must be a mapping")
        version = checkpoint.get("checkpoint_format_version")
        legacy = version is None
        if legacy:
            metadata = checkpoint.get("metadata")
            if not isinstance(metadata, dict):
                raise ValueError("Legacy PatchCore checkpoint lacks model metadata")
            if metadata.get("model") != self.model_name:
                raise ValueError(
                    f"Checkpoint model {metadata.get('model')!r} cannot load into patchcore"
                )
            if not isinstance(metadata.get("config"), dict):
                raise ValueError(
                    "Legacy PatchCore checkpoint lacks model configuration"
                )
            config = dict(metadata["config"])
            missing_legacy = sorted(set(_LEGACY_PATCHCORE_CONFIG_KEYS) - set(config))
            if missing_legacy:
                raise ValueError(
                    "Legacy PatchCore checkpoint is incomplete; missing configuration: "
                    + ", ".join(missing_legacy)
                )
            if (
                "backbone_name" in config
                and config["backbone_name"] != config["backbone"]
            ):
                raise ValueError("Legacy PatchCore backbone aliases disagree")
            config["backbone_name"] = config.pop("backbone")
        elif version != PATCHCORE_CHECKPOINT_FORMAT_VERSION:
            raise ValueError(f"Unsupported PatchCore checkpoint version: {version!r}")
        else:
            metadata = checkpoint.get("metadata")
            if not isinstance(metadata, dict):
                raise ValueError("Versioned PatchCore checkpoint lacks model metadata")
            if metadata.get("model") != self.model_name:
                raise ValueError(
                    f"Checkpoint model {metadata.get('model')!r} cannot load into patchcore"
                )
            if not isinstance(metadata.get("config"), dict):
                raise ValueError(
                    "Versioned PatchCore checkpoint lacks model configuration"
                )
            config = dict(metadata["config"])
            missing = sorted(set(_PATCHCORE_CONFIG_KEYS) - set(config))
            if missing:
                raise ValueError(
                    "PatchCore checkpoint lacks required configuration: "
                    + ", ".join(missing)
                )
        if metadata.get("model") != self.model_name:
            raise ValueError(
                f"Checkpoint model {metadata.get('model')!r} cannot load into patchcore"
            )
        for key in _PATCHCORE_CONFIG_KEYS:
            if key not in self.model_config:
                raise ValueError(f"Requested PatchCore configuration lacks {key!r}")
            # The checkpoint carries the selected backbone weights; evaluation
            # intentionally constructs with pretrained=False to avoid downloads.
            # Therefore this fit-time provenance flag must not block loading.
            if key == "pretrained":
                continue
            if config[key] != self.model_config[key]:
                raise ValueError(
                    f"Checkpoint {key}={config[key]!r} does not match requested "
                    f"{self.model_config[key]!r}"
                )
        for key in ("dataset", "category", "input_resolution"):
            if (
                key in config
                and key in self.model_config
                and config[key] != self.model_config[key]
            ):
                raise ValueError(
                    f"Checkpoint {key} does not match requested configuration"
                )

        state = checkpoint.get("state_dict")
        if not isinstance(state, dict):
            raise TypeError("PatchCore checkpoint state_dict must be a mapping")
        if not isinstance(metadata.get("fitted"), bool):
            raise TypeError("PatchCore checkpoint must declare a boolean fitted state")
        stored_fitted = metadata["fitted"]
        bank = state.get("memory_bank")
        if not isinstance(bank, torch.Tensor):
            raise TypeError("PatchCore checkpoint has no tensor memory_bank")
        if stored_fitted:
            if bank.ndim != 2 or bank.shape[0] == 0 or bank.shape[1] == 0:
                raise ValueError(
                    "Fitted PatchCore memory_bank must be a non-empty matrix"
                )
            if not bank.is_floating_point() or bank.dtype != torch.float32:
                raise ValueError("PatchCore memory_bank must use float32 values")
            if bank.shape[0] > int(config["max_memory_bank"]):
                raise ValueError("PatchCore memory_bank exceeds its configured maximum")
            if not legacy and "feature_dim" not in config:
                raise ValueError("Versioned PatchCore checkpoint lacks feature_dim")
            if config.get("feature_dim") is not None and bank.shape[1] != int(
                config["feature_dim"]
            ):
                raise ValueError(
                    "PatchCore memory_bank dimension disagrees with metadata"
                )
            if not torch.isfinite(bank).all():
                raise ValueError("PatchCore memory_bank contains non-finite values")
        elif bank.ndim != 1 or bank.numel() != 0 or bank.dtype != torch.float32:
            raise ValueError(
                "Unfitted PatchCore checkpoint must have an empty float32 memory_bank"
            )

        current_state = self.state_dict()
        if set(state) != set(current_state):
            missing = sorted(set(current_state) - set(state))
            unexpected = sorted(set(state) - set(current_state))
            raise ValueError(
                f"PatchCore state keys differ; missing={missing}, unexpected={unexpected}"
            )
        for key, current_value in current_state.items():
            stored_value = state[key]
            if not isinstance(stored_value, torch.Tensor):
                raise TypeError(f"PatchCore state entry {key!r} is not a tensor")
            if key != "memory_bank" and current_value.shape != stored_value.shape:
                raise ValueError(
                    f"PatchCore state tensor {key!r} has an incompatible shape"
                )
        shared_metadata = checkpoint.get(CHECKPOINT_METADATA_KEY)
        if CHECKPOINT_METADATA_KEY in checkpoint:
            validate_checkpoint_metadata(
                shared_metadata,
                model_name=self.model_name,
                configuration=config,
            )
        self.memory_bank = torch.empty_like(bank, device=map_location)
        try:
            self.load_state_dict(state, strict=True)
        except (RuntimeError, TypeError) as exc:
            raise ValueError("PatchCore checkpoint state is incompatible") from exc
        self.fitted = stored_fitted
        self.model_config.update(
            {key: value for key, value in config.items() if key != "feature_dim"}
        )
        return {
            "metadata": metadata,
            "extra": checkpoint.get("extra", {}),
            "checkpoint_metadata": shared_metadata,
            "legacy_checkpoint": legacy,
            "checkpoint_format_version": (
                1 if legacy else PATCHCORE_CHECKPOINT_FORMAT_VERSION
            ),
        }

    @property
    def device(self) -> torch.device:
        return (
            self.memory_bank.device
            if self.memory_bank.numel()
            else next(self.parameters(), torch.empty(0)).device
        )
