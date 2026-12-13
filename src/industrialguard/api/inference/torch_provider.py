"""Lazy CPU-capable providers for the verified Phase 10 PaDiM/PatchCore models."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from industrialguard.anomaly.calibration import ScoreCalibration, load_calibration
from industrialguard.anomaly.postprocessing import (
    classify_with_uncertainty,
    extract_regions,
    fuse_maps,
    predict_multiscale,
    regions_as_json,
)
from industrialguard.api.categories import MPDD_CATEGORIES
from industrialguard.api.config import APISettings
from industrialguard.models.padim import PaDiM
from industrialguard.models.patchcore import PatchCore

from .base import InferenceInput, InferenceResult, ModelInfo

_IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


class Phase11InferenceProvider:
    """Load checkpoint/calibration pairs on demand and bound resident model memory."""

    provider_name = "pytorch"

    def __init__(self, settings: APISettings, *, model_kind: str) -> None:
        if model_kind not in {"padim", "patchcore", "ensemble"}:
            raise ValueError("model_kind must be padim, patchcore, or ensemble")
        self.settings = settings
        self.model_kind = model_kind
        self.provider_name = model_kind
        self.model_name = {
            "padim": "PaDiM",
            "patchcore": "PatchCore",
            "ensemble": "PaDiM + PatchCore ensemble",
        }[model_kind]
        self.model_version = "phase10.8-checkpoints/phase11-calibration-v1"
        self._models: OrderedDict[tuple[str, str], tuple[Any, str]] = OrderedDict()
        self._calibrations: dict[tuple[str, str], ScoreCalibration] = {}
        self._lock = threading.RLock()
        self._device = torch.device("cpu")
        self._scales = settings.phase11_scales
        if not self._scales:
            raise ValueError("PHASE11_INFERENCE_SCALES cannot be empty")
        self._scale_key = scale_key(self._scales)
        self._ensemble_weights = _load_ensemble_weights(
            settings.phase11_ensemble_config
        )
        self._ensemble_config_sha256 = _sha256_file(settings.phase11_ensemble_config)
        self._category_status = {
            category: self._availability(category) for category in MPDD_CATEGORIES
        }

    @property
    def calibration_version(self) -> str:
        return "phase11-normal-calibration-v1"

    def is_available(self) -> bool:
        return any(self._category_status.values())

    def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                model_id=f"{self.model_kind}:{category}",
                name=self.model_name,
                version=self.model_version,
                provider=self.provider_name,
                available=self._category_status[category],
                synthetic=False,
                metadata={
                    "category": category,
                    "input_resolution": self.settings.image_size,
                    "calibration_version": self.calibration_version,
                    "calibration_method": "normal-only robust median/MAD with quantile threshold",
                    "inference_scales": ",".join(str(v) for v in self._scales),
                    "multi_scale_enabled": len(self._scales) > 1,
                },
            )
            for category in MPDD_CATEGORIES
        ]

    def predict(self, image: InferenceInput) -> InferenceResult:
        category = image.metadata.get("category")
        if not isinstance(category, str) or category not in MPDD_CATEGORIES:
            raise ValueError(
                "A supported MPDD category must be selected for real inference"
            )
        if not self._category_status[category]:
            raise RuntimeError(
                f"Model or normal calibration is unavailable for {category}"
            )
        started = time.perf_counter()
        tensor = (
            torch.from_numpy(np.array(image.pixels, copy=True))
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
        tensor = tensor.to(dtype=torch.float32, device=self._device)
        mean, std = _IMAGENET_MEAN.to(self._device), _IMAGENET_STD.to(self._device)
        tensor = (tensor - mean) / std
        if tensor.shape[-2:] != (self.settings.image_size, self.settings.image_size):
            tensor = F.interpolate(
                tensor,
                size=(self.settings.image_size, self.settings.image_size),
                mode="bilinear",
                align_corners=False,
            )
        with torch.inference_mode():
            if self.model_kind == "ensemble":
                score, normalized_map, disagreement = self._predict_ensemble(
                    category, tensor
                )
            else:
                score, normalized_map = self._predict_one(
                    self.model_kind, category, tensor
                )
                disagreement = None
        calibration = self._calibration(self.model_kind, category)
        if self.model_kind != "ensemble":
            # Base-model prediction maps are in their native model score
            # units. The API contract and pixel threshold operate in the
            # category/profile calibration space, just like the image score.
            normalized_map = calibration.normalize_map(normalized_map)
        image_score = calibration.normalize_image(float(score))
        image_threshold = calibration.image_threshold_normalized
        pixel_threshold = calibration.pixel_threshold_normalized
        decision, is_anomaly, uncertainty = classify_with_uncertainty(
            image_score,
            image_threshold,
            margin=self.settings.phase11_uncertainty_margin,
        )
        if disagreement is not None:
            uncertainty["model_disagreement_z"] = disagreement
            if disagreement > self.settings.phase11_uncertainty_margin:
                decision = "UNCERTAIN"
                uncertainty["level"] = "model_disagreement"
        regions = extract_regions(
            normalized_map,
            pixel_threshold=pixel_threshold,
            minimum_area=self.settings.phase11_minimum_region_area,
        )
        metadata: dict[str, Any] = {
            "kind": "model_anomaly_map",
            "orientation": "top-left-origin",
            "coordinate_space": "256x256 square model input after bilinear resize",
            "score_space": "robust normal-calibration z-score; not probability",
            "category": category,
            "decision": decision,
            "uncertainty": uncertainty,
            "calibration_version": calibration.calibration_version,
            "calibration_quantile": calibration.quantile,
            "calibration_sample_count": calibration.sample_count,
            "calibration_warning": (
                "Small normal calibration sample; threshold estimate has high sampling uncertainty"
                if calibration.sample_count < 10
                else None
            ),
            "image_threshold_normalized": image_threshold,
            "pixel_threshold_normalized": pixel_threshold,
            "minimum_region_area_pixels": self.settings.phase11_minimum_region_area,
            "inference_scales": list(self._scales),
            "regions": regions_as_json(regions),
            "region_score_semantics": "maximum normalized pixel anomaly score; not probability",
            "overlay_available": True,
        }
        return InferenceResult(
            predicted_class=decision.lower(),
            anomaly_score=float(image_score),
            threshold=float(image_threshold),
            is_anomaly=is_anomaly,
            model_name=self.model_name,
            model_version=self.model_version,
            inference_time_ms=(time.perf_counter() - started) * 1000.0,
            anomaly_map=tuple(tuple(float(v) for v in row) for row in normalized_map),
            anomaly_map_metadata=metadata,
            synthetic=False,
        )

    def _availability(self, category: str) -> bool:
        names = (
            ("padim", "patchcore")
            if self.model_kind == "ensemble"
            else (self.model_kind,)
        )
        try:
            for name in names:
                checkpoint = self._checkpoint_path(name, category)
                result_path = (
                    self.settings.phase11_artifact_root
                    / name
                    / category
                    / "results.json"
                )
                result = json.loads(result_path.read_text(encoding="utf-8"))
                expected = result.get("performance", {}).get("checkpoint_sha256")
                if (
                    not isinstance(expected, str)
                    or _sha256_file(checkpoint) != expected
                ):
                    return False
                self._calibration(name, category)
            if self.model_kind == "ensemble":
                self._calibration("ensemble", category)
            return True
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return False

    def _checkpoint_path(self, model_name: str, category: str) -> Path:
        path = self.settings.phase11_artifact_root / model_name / category / "model.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {model_name} checkpoint for {category}")
        return path

    def _calibration_path(self, model_name: str, category: str) -> Path:
        return (
            self.settings.phase11_calibration_root
            / self._scale_key
            / model_name
            / f"{category}.json"
        )

    def _calibration(self, model_name: str, category: str) -> ScoreCalibration:
        key = (model_name, category)
        if key not in self._calibrations:
            value = load_calibration(self._calibration_path(model_name, category))
            if value.model_name != model_name or value.category != category:
                raise ValueError(
                    "Calibration identity does not match requested model/category"
                )
            if value.inference_scales != self._scales:
                raise ValueError(
                    "Calibration scales do not match configured inference scales"
                )
            if (
                model_name == "ensemble"
                and value.fusion_config_sha256 != self._ensemble_config_sha256
            ):
                raise ValueError(
                    "Ensemble calibration does not match configured fusion weights"
                )
            self._calibrations[key] = value
        return self._calibrations[key]

    def _load_model(self, model_name: str, category: str) -> Any:
        key = (model_name, category)
        with self._lock:
            cached = self._models.get(key)
            if cached is not None:
                self._models.move_to_end(key)
                return cached[0]
            result_path = (
                self.settings.phase11_artifact_root
                / model_name
                / category
                / "results.json"
            )
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if (
                result.get("status") != "completed"
                or result.get("category") != category
            ):
                raise ValueError(
                    "Checkpoint result metadata is incomplete or mismatched"
                )
            expected_hash = result.get("performance", {}).get("checkpoint_sha256")
            checkpoint_path = self._checkpoint_path(model_name, category)
            if (
                not isinstance(expected_hash, str)
                or _sha256_file(checkpoint_path) != expected_hash
            ):
                raise ValueError(
                    f"Checkpoint integrity verification failed for {model_name}/{category}"
                )
            config = result["configuration"]["model_config"]
            model: Any
            if model_name == "padim":
                model = PaDiM(
                    backbone_name=str(config.get("backbone", "resnet18")),
                    pretrained=False,
                    feature_dim=int(config["feature_dim"]),
                    covariance_epsilon=float(config["covariance_epsilon"]),
                    patch_batch_size=int(config["patch_batch_size"]),
                    smoothing_sigma=float(config["smoothing_sigma"]),
                    seed=int(config["seed"]),
                    device=self._device,
                )
                model.model_config["pretrained"] = bool(config["pretrained"])
            else:
                model = PatchCore(
                    backbone_name=str(config["backbone_name"]),
                    pretrained=False,
                    coreset_ratio=float(config["coreset_ratio"]),
                    max_memory_bank=int(config["max_memory_bank"]),
                    max_candidates=int(config["max_candidates"]),
                    patch_stride=int(config["patch_stride"]),
                    query_chunk_size=int(config["query_chunk_size"]),
                    smoothing_sigma=float(config["smoothing_sigma"]),
                    seed=int(config["seed"]),
                    device=self._device,
                )
            model.load_state(checkpoint_path, map_location=self._device)
            model.eval()
            self._models[key] = (model, expected_hash)
            while len(self._models) > self.settings.phase11_max_loaded_models:
                self._models.popitem(last=False)
            return model

    def _predict_one(
        self, model_name: str, category: str, tensor: torch.Tensor
    ) -> tuple[float, np.ndarray]:
        model = self._load_model(model_name, category)
        output = predict_multiscale(model, tensor, scales=self._scales)
        return (
            float(output.image_score[0].detach().cpu()),
            output.anomaly_map[0, 0].detach().float().cpu().numpy(),
        )

    def _predict_ensemble(
        self, category: str, tensor: torch.Tensor
    ) -> tuple[float, np.ndarray, float]:
        padim_score, padim_map = self._predict_one("padim", category, tensor)
        patchcore_score, patchcore_map = self._predict_one(
            "patchcore", category, tensor
        )
        padim_cal = self._calibration("padim", category)
        patchcore_cal = self._calibration("patchcore", category)
        padim_normalized = padim_cal.normalize_map(padim_map)
        patchcore_normalized = patchcore_cal.normalize_map(patchcore_map)
        weights = self._ensemble_weights.get(
            category, self._ensemble_weights["default"]
        )
        fused_map = fuse_maps((padim_normalized, patchcore_normalized), weights)
        disagreement = abs(
            padim_cal.normalize_image(padim_score)
            - patchcore_cal.normalize_image(patchcore_score)
        )
        # The fused map is the source of truth for the ensemble image score.
        ensemble_cal = self._calibration("ensemble", category)
        return (
            float(np.max(fused_map)),
            ensemble_cal.normalize_map(fused_map),
            float(disagreement),
        )


def scale_key(scales: tuple[float, ...]) -> str:
    if not scales:
        raise ValueError("At least one inference scale is required")
    if scales == (1.0,):
        return "single"
    encoded = "_".join(f"{value:g}".replace(".", "p") for value in scales)
    return f"multiscale_{encoded}"


def _load_ensemble_weights(path: Path) -> dict[str, tuple[float, float]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    default = payload.get("default_weights", payload.get("weights"))
    categories = payload.get("category_weights", {})
    if not isinstance(default, dict) or not isinstance(categories, dict):
        raise TypeError(
            "Ensemble configuration must include default/category weight objects"
        )

    def parse(weights: Any) -> tuple[float, float]:
        if not isinstance(weights, dict):
            raise TypeError("Each ensemble weight entry must be an object")
        values = (
            float(weights.get("padim", math.nan)),
            float(weights.get("patchcore", math.nan)),
        )
        if (
            not all(math.isfinite(value) and value >= 0 for value in values)
            or sum(values) <= 0
        ):
            raise ValueError(
                "Ensemble weights must be finite, non-negative, and non-zero"
            )
        return values

    result = {"default": parse(default)}
    result.update(
        {str(category): parse(weights) for category, weights in categories.items()}
    )
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
