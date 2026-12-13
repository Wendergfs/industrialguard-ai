"""EfficientAD adapter using the maintained Anomalib PyTorch implementation."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from .base import AnomalyOutput, BaseAnomalyModel
from .checkpoint_metadata import (
    CHECKPOINT_METADATA_KEY,
    build_checkpoint_metadata,
    validate_checkpoint_metadata,
)
from .postprocessing import gaussian_smooth, image_scores

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
EFFICIENTAD_CHECKPOINT_FORMAT_VERSION = 1
_MAP_CALIBRATION_LOWER_QUANTILE = 0.90
_MAP_CALIBRATION_UPPER_QUANTILE = 0.995
_MAP_CALIBRATION_MIN_SAMPLES = 2
_MAP_CALIBRATION_INTERPOLATION = "linear"
_MAP_CALIBRATION_METHOD = "normal_validation_pixel_map_quantiles"
_MAP_CALIBRATION_TOLERANCE = "float32_epsilon_times_max(1,abs(lower),abs(upper))"
EFFICIENTAD_DIAGNOSTICS_SCHEMA_VERSION = 1
EFFICIENTAD_LOSS_HISTORY_SCHEMA_VERSION = 1
EFFICIENTAD_EVALUATION_SNAPSHOT_SCHEMA_VERSION = 1
_EFFICIENTAD_LOSS_COMPONENTS = (
    "student_teacher",
    "autoencoder",
    "student_autoencoder",
)
_EFFICIENTAD_LOSS_WEIGHTS = {name: 1.0 for name in _EFFICIENTAD_LOSS_COMPONENTS}
_EFFICIENTAD_ARCHITECTURE = "anomalib.EfficientAdModel"
_EFFICIENTAD_PREPROCESSING = {
    "input_color_space": "RGB",
    "model_input_tensor": "RGB NCHW normalized with ImageNet mean/std",
    "network_input_after_denormalization": "RGB [0, 1]",
    "mean": list(_MEAN),
    "std": list(_STD),
}
_EFFICIENTAD_INFERENCE_KEYS = (
    "architecture",
    "implementation",
    "anomalib_version",
    "model_size",
    "teacher_out_channels",
    "padding",
    "pad_maps",
    "smoothing_sigma",
    "input_resolution",
    "preprocessing",
    "teacher_checkpoint_sha256",
    "map_calibration",
)


def _validate_quantile_parameters(
    lower: float, upper: float, minimum_samples: int
) -> None:
    """Validate the fixed, unsupervised internal map-calibration policy."""
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in (lower, upper)
    ):
        raise ValueError("EfficientAD calibration quantiles must be finite numbers")
    if not 0 <= lower < upper <= 1:
        raise ValueError(
            "EfficientAD calibration quantiles must satisfy 0 <= lower < upper <= 1"
        )
    if (
        isinstance(minimum_samples, bool)
        or not isinstance(minimum_samples, int)
        or minimum_samples < 2
    ):
        raise ValueError(
            "EfficientAD calibration minimum_samples must be an integer >= 2"
        )


def sanitize_efficientad_diagnostic(value: Any) -> Any:
    """Convert nested diagnostic values to strict JSON-compatible structures."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return sanitize_efficientad_diagnostic(value.tolist())
    if isinstance(value, np.generic):
        return sanitize_efficientad_diagnostic(value.item())
    if isinstance(value, torch.Tensor):
        return sanitize_efficientad_diagnostic(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {
            key if isinstance(key, str) else str(key): sanitize_efficientad_diagnostic(
                item
            )
            for key, item in value.items()
        }
    if isinstance(value, (tuple, list)):
        return [sanitize_efficientad_diagnostic(item) for item in value]
    raise TypeError(
        f"Unsupported EfficientAD diagnostic value type: {type(value).__name__}"
    )


def serialize_efficientad_diagnostics(value: Any) -> str:
    """Serialize diagnostics using RFC-compliant JSON (never NaN/Infinity)."""
    return json.dumps(
        sanitize_efficientad_diagnostic(value),
        indent=2,
        sort_keys=True,
        allow_nan=False,
    )


def _diagnostic_number(value: torch.Tensor | float) -> float | None:
    numeric = (
        float(value.detach().cpu()) if isinstance(value, torch.Tensor) else float(value)
    )
    return numeric if math.isfinite(numeric) else None


def _loss_step_record(
    losses: Sequence[torch.Tensor], *, step: int, epoch: int
) -> dict[str, Any]:
    """Capture detached values for the exact three terms returned by Anomalib."""
    if len(losses) != len(_EFFICIENTAD_LOSS_COMPONENTS):
        raise ValueError(
            "EfficientAD Anomalib loss output must contain Student-Teacher, "
            "Autoencoder, and Student-Autoencoder terms"
        )
    scalar_losses: list[torch.Tensor] = []
    for name, loss in zip(_EFFICIENTAD_LOSS_COMPONENTS, losses, strict=True):
        if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
            raise TypeError(
                f"EfficientAD loss component {name!r} must be a scalar tensor"
            )
        scalar_losses.append(loss.detach().reshape(()))
    values = torch.stack(scalar_losses).cpu().tolist()
    components: dict[str, float | None] = {}
    non_finite: list[str] = []
    for name, observed in zip(_EFFICIENTAD_LOSS_COMPONENTS, values, strict=True):
        value = float(observed)
        if math.isfinite(value):
            components[name] = value
        else:
            components[name] = None
            non_finite.append(name)
    return {
        "step": step,
        "epoch": epoch,
        "components": components,
        "weights": dict(_EFFICIENTAD_LOSS_WEIGHTS),
        "total": None,
        "non_finite_components": non_finite,
    }


def _write_json_create_only(path: str | Path, payload: Any) -> Path:
    """Write strict JSON without ever replacing an existing artifact."""
    target = Path(path)
    content = serialize_efficientad_diagnostics(payload)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
        stream.write("\n")
    return target


def ensure_efficientad_diagnostic_paths_are_new(paths: Sequence[str | Path]) -> None:
    """Fail before training/evaluation writes if a create-only export exists."""
    existing = next((Path(path) for path in paths if Path(path).exists()), None)
    if existing is not None:
        raise FileExistsError(
            "EfficientAD diagnostic output already exists and is create-only: "
            f"{existing}. Choose a new output directory to preserve prior artifacts."
        )


def _anomalib_version() -> str:
    try:
        return version("anomalib")
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "Cannot version EfficientAD checkpoint: anomalib is not installed"
        ) from exc


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get_images(batch: Any) -> torch.Tensor:
    if isinstance(batch, dict):
        return batch["image"]
    if isinstance(batch, (tuple, list)):
        return batch[0]
    return batch


def _normal_training_images(batch: Any, *, split_name: str) -> torch.Tensor:
    """Validate the project's explicit dict batch contract and return images.

    Only ``{"image": NCHW tensor, "label": int64 tensor}`` batches are
    accepted. Project labels are binary: 0 means normal and 1 anomalous.
    Tuple labels from ImageFolder have class-index semantics and are therefore
    not accepted as industrial training/calibration labels.
    """
    if not isinstance(batch, dict):
        raise TypeError(
            f"EfficientAD {split_name} batches must be mappings with 'image' and "
            "binary anomaly 'label' fields (0=normal, 1=anomalous)"
        )
    alternate_label_fields = {
        "labels",
        "target",
        "targets",
        "is_anomaly",
        "is_anomalous",
    }.intersection(batch)
    if alternate_label_fields:
        raise ValueError(
            f"EfficientAD {split_name} batch has ambiguous label fields: "
            + ", ".join(sorted(alternate_label_fields))
        )
    if "image" not in batch or "label" not in batch:
        missing = sorted({"image", "label"} - set(batch))
        raise ValueError(
            f"EfficientAD {split_name} batch is missing required field(s): "
            + ", ".join(missing)
        )
    images = batch["image"]
    labels = batch["label"]
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] < 1:
        raise TypeError(
            f"EfficientAD {split_name} 'image' must be a non-empty NCHW tensor"
        )
    integer_dtypes = {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
    if not isinstance(labels, torch.Tensor) or labels.dtype not in integer_dtypes:
        raise TypeError(
            f"EfficientAD {split_name} 'label' must be an integer tensor using "
            "the project convention 0=normal, 1=anomalous"
        )
    if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
        raise ValueError(
            f"EfficientAD {split_name} labels must have shape (batch_size,) "
            f"matching {images.shape[0]} images"
        )
    invalid = (labels != 0) & (labels != 1)
    if torch.any(invalid):
        observed = torch.unique(labels[invalid]).detach().cpu().tolist()
        raise ValueError(
            f"EfficientAD {split_name} labels must be binary (0=normal, "
            f"1=anomalous); found invalid value(s): {observed}"
        )
    anomalous = torch.nonzero(labels != 0, as_tuple=False).flatten()
    if anomalous.numel():
        raise ValueError(
            f"EfficientAD requires normal-only {split_name} data (label 0); "
            f"found {anomalous.numel()} anomalous sample(s) in batch positions "
            f"{anomalous.detach().cpu().tolist()}"
        )
    return images


def _preflight_normal_loader(
    loader: Any,
    *,
    split_name: str,
    authorization: Any = None,
    usage_role: str | None = None,
) -> int:
    """Validate every batch before model state or optimizer work begins."""
    dataset = getattr(loader, "dataset", None)
    if dataset is not None:
        # The project's dataset stores authoritative split roles in its records.
        # Check those before decoding images or running stochastic transforms.
        from ..data.torch_dataset import IndustrialAnomalyDataset

        if isinstance(dataset, IndustrialAnomalyDataset):
            records = dataset.records
            if not records:
                raise ValueError(f"EfficientAD {split_name} loader is empty")
            invalid_roles = [
                (index, record.image_type)
                for index, record in enumerate(records)
                if record.image_type != "normal"
            ]
            if invalid_roles:
                raise ValueError(
                    f"EfficientAD requires normal-only {split_name} data; "
                    f"dataset records contain non-normal roles: {invalid_roles[:10]}"
                )
            if authorization is not None and usage_role is not None:
                for record in records:
                    authorization.authorized_record(
                        category=record.category,
                        image_ref=record.image_path,
                        usage_role=usage_role,
                    )
            return len(records)
    try:
        iterator = iter(loader)
    except TypeError as exc:
        raise TypeError(f"EfficientAD {split_name} loader must be iterable") from exc
    if iterator is loader:
        raise TypeError(
            f"EfficientAD {split_name} loader must be re-iterable so all labels "
            "can be validated before fitting"
        )
    batch_count = 0
    sample_count = 0
    for batch in iterator:
        images = _normal_training_images(batch, split_name=split_name)
        if authorization is not None and usage_role is not None:
            authorization.verify_batch(batch, usage_role=usage_role)
        batch_count += 1
        sample_count += int(images.shape[0])
    if batch_count == 0:
        raise ValueError(f"EfficientAD {split_name} loader is empty")
    return sample_count


def _as_raw(images: torch.Tensor, *, normalized: bool) -> torch.Tensor:
    images = images.float()
    if not normalized:
        return images
    mean = images.new_tensor(_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(_STD).view(1, 3, 1, 1)
    return images * std + mean


class EfficientAD(BaseAnomalyModel):
    """EfficientAD architecture, loss, and map computation from Anomalib.

    Fitting requires an ImageNet-pretrained teacher state dict and an external
    ImageNet penalty loader. Neither artifact is downloaded automatically.
    """

    model_name = "efficientad"
    network: Any

    def __init__(
        self,
        *,
        teacher_checkpoint: str | Path | None = None,
        model_size: str = "s",
        teacher_out_channels: int = 384,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        smoothing_sigma: float = 2.0,
        diagnostics_enabled: bool = False,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        try:
            from anomalib.models.image.efficient_ad.torch_model import (
                EfficientAdModel,
                EfficientAdModelSize,
            )
        except ImportError as exc:
            raise ImportError(
                "EfficientAD requires the optional 'models' dependencies. Install with `pip install -e '.[models]'`."
            ) from exc
        aliases = {"s": "small", "m": "medium", "small": "small", "medium": "medium"}
        if model_size.lower() not in aliases:
            raise ValueError("model_size must be 's'/'small' or 'm'/'medium'")
        numeric_values = {
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "smoothing_sigma": smoothing_sigma,
        }
        if any(
            isinstance(value, bool) or not math.isfinite(float(value))
            for value in numeric_values.values()
        ):
            raise ValueError("EfficientAD numeric configuration values must be finite")
        if learning_rate <= 0 or weight_decay < 0 or smoothing_sigma < 0:
            raise ValueError(
                "learning_rate must be positive; weight_decay and smoothing_sigma must be non-negative"
            )
        if (
            isinstance(teacher_out_channels, bool)
            or not isinstance(teacher_out_channels, int)
            or teacher_out_channels < 1
        ):
            raise ValueError("teacher_out_channels must be a positive integer")
        self.network = EfficientAdModel(
            teacher_out_channels=teacher_out_channels,
            model_size=EfficientAdModelSize(aliases[model_size.lower()]),
            padding=False,
            pad_maps=True,
        )
        self.network.teacher.requires_grad_(False)
        self.network.to(device)
        self.teacher_checkpoint = (
            Path(teacher_checkpoint) if teacher_checkpoint else None
        )
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.smoothing_sigma = smoothing_sigma
        if not isinstance(diagnostics_enabled, bool):
            raise TypeError("diagnostics_enabled must be a boolean")
        self.diagnostics_enabled = diagnostics_enabled
        self.training_losses: list[float] = []
        self.training_loss_components: list[dict[str, Any]] = []
        self.last_prediction_diagnostics: list[dict[str, Any]] | None = None
        self.last_prediction_maps: dict[str, torch.Tensor] | None = None
        self._last_prediction_summary: dict[str, Any] | None = None
        self.anomalib_version = _anomalib_version()
        self.teacher_checkpoint_sha256: str | None = None
        self.calibration_metadata: dict[str, Any] | None = None
        _validate_quantile_parameters(
            _MAP_CALIBRATION_LOWER_QUANTILE,
            _MAP_CALIBRATION_UPPER_QUANTILE,
            _MAP_CALIBRATION_MIN_SAMPLES,
        )
        self.model_config = {
            "implementation": _EFFICIENTAD_ARCHITECTURE,
            "license": "Apache-2.0",
            "model_size": aliases[model_size.lower()],
            "teacher_out_channels": teacher_out_channels,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "smoothing_sigma": smoothing_sigma,
            "padding": False,
            "pad_maps": True,
            "architecture": _EFFICIENTAD_ARCHITECTURE,
            "anomalib_version": self.anomalib_version,
            "preprocessing": _EFFICIENTAD_PREPROCESSING.copy(),
            "teacher_checkpoint_sha256": None,
            "map_calibration": None,
            # Never persist a user-specific local resource path in checkpoints.
            "teacher_checkpoint_provided": self.teacher_checkpoint is not None,
        }
        self.to(device)

    @property
    def device(self) -> torch.device:
        return next(self.network.parameters()).device

    def _load_teacher(self) -> None:
        if self.teacher_checkpoint is None or not self.teacher_checkpoint.is_file():
            raise FileNotFoundError(
                "EfficientAD fitting requires a pretrained teacher checkpoint; set teacher_checkpoint."
            )
        state = torch.load(
            self.teacher_checkpoint, map_location=self.device, weights_only=True
        )
        teacher_sha256 = _sha256_file(self.teacher_checkpoint)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if (
            isinstance(state, dict)
            and state
            and all(key.startswith("teacher.") for key in state)
        ):
            state = {
                key.removeprefix("teacher."): value for key, value in state.items()
            }
        self.network.teacher.load_state_dict(state)
        self.teacher_checkpoint_sha256 = teacher_sha256
        self.model_config["teacher_checkpoint_sha256"] = teacher_sha256
        self.network.teacher.requires_grad_(False)
        self.network.teacher.eval()

    def _checkpoint_config(self) -> dict[str, Any]:
        """Return the canonical configuration required to reproduce inference."""
        config = dict(self.model_config)
        config.update(
            {
                "architecture": _EFFICIENTAD_ARCHITECTURE,
                "implementation": _EFFICIENTAD_ARCHITECTURE,
                "anomalib_version": self.anomalib_version,
                "model_size": str(config.get("model_size", "")).lower(),
                "teacher_out_channels": int(config.get("teacher_out_channels", 0)),
                "padding": False,
                "pad_maps": True,
                "smoothing_sigma": float(self.smoothing_sigma),
                "input_resolution": config.get("input_resolution"),
                "preprocessing": _EFFICIENTAD_PREPROCESSING.copy(),
                "teacher_checkpoint_sha256": self.teacher_checkpoint_sha256,
                "map_calibration": self.calibration_metadata,
            }
        )
        return config

    @staticmethod
    def _validate_state(state: Any, expected: dict[str, torch.Tensor]) -> None:
        if not isinstance(state, dict):
            raise TypeError("EfficientAD checkpoint is missing a state_dict mapping")
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        if missing or unexpected:
            raise ValueError(
                "EfficientAD checkpoint state keys do not match this architecture; "
                f"missing={missing[:8]}, unexpected={unexpected[:8]}"
            )
        for name, reference in expected.items():
            value = state[name]
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"EfficientAD checkpoint state {name!r} is not a tensor"
                )
            if value.shape != reference.shape or value.dtype != reference.dtype:
                raise ValueError(
                    f"EfficientAD checkpoint state {name!r} has incompatible shape/dtype: "
                    f"{tuple(value.shape)}/{value.dtype}, expected {tuple(reference.shape)}/{reference.dtype}"
                )
            if value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(
                    f"EfficientAD checkpoint state {name!r} contains non-finite values"
                )
        for name in ("network.mean_std.std",):
            if torch.any(state[name] <= 0):
                raise ValueError(
                    "EfficientAD checkpoint standard deviations must be positive"
                )
        for branch in ("ae", "st"):
            lower, upper = (
                state[f"network.quantiles.qa_{branch}"],
                state[f"network.quantiles.qb_{branch}"],
            )
            if not bool(
                torch.isfinite(lower).all() and torch.isfinite(upper).all()
            ) or torch.any(upper <= lower):
                raise ValueError(
                    f"EfficientAD checkpoint {branch} quantiles must be finite and upper > lower"
                )

    def save_checkpoint(self, path: str | Path, **extra: Any) -> None:
        """Save a versioned checkpoint without local resource paths."""
        if not self.fitted:
            raise ValueError("Cannot save an unfitted EfficientAD checkpoint")
        config = self._checkpoint_config()
        self._validate_config(config)
        self._validate_state(self.state_dict(), self.state_dict())
        self._validate_calibration_state(config["map_calibration"], self.state_dict())
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "checkpoint_format_version": EFFICIENTAD_CHECKPOINT_FORMAT_VERSION,
                "metadata": {
                    "model": self.model_name,
                    "config": config,
                    "fitted": True,
                },
                CHECKPOINT_METADATA_KEY: build_checkpoint_metadata(
                    self.model_name, config
                ),
                "state_dict": self.state_dict(),
                "extra": extra,
            },
            target,
        )

    @staticmethod
    def _validate_config(config: Any) -> None:
        if not isinstance(config, dict):
            raise TypeError("EfficientAD checkpoint metadata config must be a mapping")
        missing = [key for key in _EFFICIENTAD_INFERENCE_KEYS if key not in config]
        if missing:
            raise ValueError(
                "EfficientAD checkpoint is missing inference configuration: "
                + ", ".join(missing)
            )
        if (
            config["architecture"] != _EFFICIENTAD_ARCHITECTURE
            or config["implementation"] != _EFFICIENTAD_ARCHITECTURE
        ):
            raise ValueError("EfficientAD checkpoint architecture is incompatible")
        if config["model_size"] not in {"small", "medium"}:
            raise ValueError("EfficientAD checkpoint has an unsupported model_size")
        channels = config["teacher_out_channels"]
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError(
                "EfficientAD checkpoint teacher_out_channels must be a positive integer"
            )
        sigma = config["smoothing_sigma"]
        if (
            isinstance(sigma, bool)
            or not isinstance(sigma, (int, float))
            or not math.isfinite(sigma)
            or sigma < 0
        ):
            raise ValueError(
                "EfficientAD checkpoint smoothing_sigma must be finite and non-negative"
            )
        resolution = config["input_resolution"]
        if resolution is not None and (
            isinstance(resolution, bool)
            or not isinstance(resolution, int)
            or resolution < 1
        ):
            raise ValueError(
                "EfficientAD checkpoint input_resolution must be a positive integer or explicit null"
            )
        if config["preprocessing"] != _EFFICIENTAD_PREPROCESSING:
            raise ValueError(
                "EfficientAD checkpoint preprocessing configuration is incompatible"
            )
        teacher_sha = config["teacher_checkpoint_sha256"]
        if teacher_sha is not None and (
            not isinstance(teacher_sha, str)
            or len(teacher_sha) != 64
            or any(c not in "0123456789abcdef" for c in teacher_sha)
        ):
            raise ValueError(
                "EfficientAD checkpoint teacher fingerprint is not a SHA-256 hex digest"
            )
        calibration = config["map_calibration"]
        if not isinstance(calibration, dict):
            raise TypeError(
                "EfficientAD checkpoint is missing validated map calibration metadata"
            )
        required_calibration = {
            "method",
            "lower_quantile",
            "upper_quantile",
            "interpolation",
            "minimum_samples",
            "sample_count",
            "fingerprint",
            "range_tolerance_rule",
            "range_tolerances",
            "quantile_values",
        }
        missing_calibration = sorted(required_calibration - calibration.keys())
        if missing_calibration:
            raise ValueError(
                "EfficientAD checkpoint map calibration metadata is incomplete: "
                + ", ".join(missing_calibration)
            )
        _validate_quantile_parameters(
            calibration["lower_quantile"],
            calibration["upper_quantile"],
            calibration["minimum_samples"],
        )
        if (
            calibration["method"] != _MAP_CALIBRATION_METHOD
            or calibration["lower_quantile"] != _MAP_CALIBRATION_LOWER_QUANTILE
            or calibration["upper_quantile"] != _MAP_CALIBRATION_UPPER_QUANTILE
            or calibration["interpolation"] != _MAP_CALIBRATION_INTERPOLATION
            or calibration["minimum_samples"] != _MAP_CALIBRATION_MIN_SAMPLES
            or calibration["range_tolerance_rule"] != _MAP_CALIBRATION_TOLERANCE
        ):
            raise ValueError(
                "EfficientAD checkpoint map calibration policy is incompatible"
            )
        count = calibration["sample_count"]
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < calibration["minimum_samples"]
        ):
            raise ValueError(
                "EfficientAD checkpoint calibration sample_count is invalid"
            )
        fingerprint = calibration["fingerprint"]
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in fingerprint)
        ):
            raise ValueError(
                "EfficientAD checkpoint calibration fingerprint is not a SHA-256 hex digest"
            )
        components = {"student_teacher", "student_autoencoder"}
        tolerances = calibration["range_tolerances"]
        values = calibration["quantile_values"]
        if not isinstance(tolerances, dict) or set(tolerances) != components:
            raise ValueError(
                "EfficientAD checkpoint calibration tolerances must describe both map components"
            )
        if not isinstance(values, dict) or set(values) != components:
            raise ValueError(
                "EfficientAD checkpoint quantile values must describe both map components"
            )
        for component in components:
            tolerance = tolerances[component]
            pair = values[component]
            if (
                isinstance(tolerance, bool)
                or not isinstance(tolerance, (int, float))
                or not math.isfinite(tolerance)
                or tolerance <= 0
            ):
                raise ValueError(
                    f"EfficientAD checkpoint {component} range tolerance is invalid"
                )
            if not isinstance(pair, dict) or set(pair) != {"lower", "upper"}:
                raise ValueError(
                    f"EfficientAD checkpoint {component} quantile values are malformed"
                )
            low, high = pair["lower"], pair["upper"]
            if (
                any(
                    isinstance(item, bool)
                    or not isinstance(item, (int, float))
                    or not math.isfinite(item)
                    for item in (low, high)
                )
                or high - low <= tolerance
            ):
                raise ValueError(
                    f"EfficientAD checkpoint {component} quantiles are non-finite or degenerate"
                )
            expected_tolerance = float(torch.finfo(torch.float32).eps) * max(
                1.0, abs(float(low)), abs(float(high))
            )
            if tolerance != expected_tolerance:
                raise ValueError(
                    f"EfficientAD checkpoint {component} range tolerance does not match its documented float32 rule"
                )

    @staticmethod
    def _validate_calibration_state(
        calibration: Any, state: dict[str, torch.Tensor]
    ) -> None:
        """Ensure checkpoint metadata describes the actual normalization buffers."""
        components = {
            "student_teacher": ("st",),
            "student_autoencoder": ("ae",),
        }
        for component, (branch,) in components.items():
            pair = calibration["quantile_values"][component]
            lower = float(state[f"network.quantiles.qa_{branch}"].detach().cpu())
            upper = float(state[f"network.quantiles.qb_{branch}"].detach().cpu())
            if pair["lower"] != lower or pair["upper"] != upper:
                raise ValueError(
                    f"EfficientAD checkpoint {component} calibration metadata does not match its quantile tensors"
                )

    def load_state(
        self, path: str | Path, *, map_location: str | torch.device = "cpu"
    ) -> dict[str, Any]:
        """Validate the full inference contract before mutating model state.

        Versionless checkpoints are accepted only when they carry every
        inference field explicitly (a documented transitional format). The
        historical BaseAnomalyModel format lacks these fields and is rejected.
        """
        try:
            checkpoint = torch.load(path, map_location=map_location, weights_only=True)
        except Exception as exc:
            raise ValueError(f"Could not read EfficientAD checkpoint: {exc}") from exc
        if not isinstance(checkpoint, dict):
            raise TypeError("EfficientAD checkpoint payload must be a mapping")
        version_value = checkpoint.get("checkpoint_format_version")
        legacy = version_value is None
        if not legacy and version_value != EFFICIENTAD_CHECKPOINT_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported EfficientAD checkpoint version: {version_value!r}"
            )
        metadata = checkpoint.get("metadata")
        if not isinstance(metadata, dict) or metadata.get("model") != self.model_name:
            raise ValueError(
                "EfficientAD checkpoint metadata has an invalid model identity"
            )
        if metadata.get("fitted") is not True:
            raise ValueError(
                "EfficientAD checkpoint must explicitly declare fitted=true"
            )
        stored = metadata.get("config")
        if not isinstance(stored, dict):
            raise TypeError("EfficientAD checkpoint metadata config must be a mapping")
        try:
            self._validate_config(stored)
        except ValueError as exc:
            if legacy:
                raise ValueError(
                    "Legacy EfficientAD checkpoint is incomplete and cannot establish "
                    "its inference configuration; migrate it only from a trusted source "
                    "with explicit smoothing, architecture, Anomalib version, preprocessing, "
                    "and input-resolution metadata"
                ) from exc
            raise
        current = self._checkpoint_config()
        for key in _EFFICIENTAD_INFERENCE_KEYS:
            if key == "map_calibration":
                calibration = stored[key]
                if (
                    calibration["method"] != _MAP_CALIBRATION_METHOD
                    or calibration["lower_quantile"] != _MAP_CALIBRATION_LOWER_QUANTILE
                    or calibration["upper_quantile"] != _MAP_CALIBRATION_UPPER_QUANTILE
                    or calibration["interpolation"] != _MAP_CALIBRATION_INTERPOLATION
                    or calibration["minimum_samples"] != _MAP_CALIBRATION_MIN_SAMPLES
                    or calibration["range_tolerance_rule"] != _MAP_CALIBRATION_TOLERANCE
                ):
                    raise ValueError(
                        "EfficientAD checkpoint map_calibration policy does not match the supported calibration policy"
                    )
                continue
            if key == "teacher_checkpoint_sha256":
                # Embedded teacher weights are authoritative for inference. If
                # the caller also supplied a teacher source, verify its identity.
                if self.teacher_checkpoint is not None:
                    if not self.teacher_checkpoint.is_file():
                        raise FileNotFoundError(
                            "Configured EfficientAD teacher checkpoint is unavailable for identity validation"
                        )
                    requested_sha = _sha256_file(self.teacher_checkpoint)
                    if stored[key] != requested_sha:
                        raise ValueError(
                            "EfficientAD checkpoint teacher_checkpoint_sha256 does not match the configured teacher file"
                        )
                continue
            if stored[key] != current[key]:
                raise ValueError(
                    f"EfficientAD checkpoint {key}={stored[key]!r} does not match requested {current[key]!r}"
                )
        state = checkpoint.get("state_dict")
        if not isinstance(state, dict):
            raise TypeError("EfficientAD checkpoint state_dict must be a mapping")
        self._validate_state(state, self.state_dict())
        self._validate_calibration_state(stored["map_calibration"], state)
        shared_metadata = checkpoint.get(CHECKPOINT_METADATA_KEY)
        if CHECKPOINT_METADATA_KEY in checkpoint:
            validate_checkpoint_metadata(
                shared_metadata,
                model_name=self.model_name,
                configuration=stored,
            )
        # Loading is transactional: validate first, then restore the original
        # state if PyTorch unexpectedly rejects a previously validated payload.
        previous_state = {
            key: value.detach().clone() for key, value in self.state_dict().items()
        }
        previous_fitted = self.fitted
        previous_teacher_sha = self.teacher_checkpoint_sha256
        previous_calibration_metadata = self.calibration_metadata
        previous_model_config = dict(self.model_config)
        try:
            self.load_state_dict(state, strict=True)
            self.fitted = True
            self.teacher_checkpoint_sha256 = stored["teacher_checkpoint_sha256"]
            self.calibration_metadata = stored["map_calibration"]
            self.model_config.update(stored)
            self.network.teacher.requires_grad_(False)
            self.network.teacher.eval()
            self.training_loss_components = []
            self.training_losses = []
            self.last_prediction_diagnostics = None
            self.last_prediction_maps = None
            self._last_prediction_summary = None
        except Exception:
            self.load_state_dict(previous_state, strict=True)
            self.fitted = previous_fitted
            self.teacher_checkpoint_sha256 = previous_teacher_sha
            self.calibration_metadata = previous_calibration_metadata
            self.model_config = previous_model_config
            raise
        return {
            "metadata": metadata,
            "extra": checkpoint.get("extra", {}),
            "checkpoint_metadata": shared_metadata,
            "checkpoint_format_version": 0 if legacy else version_value,
            "legacy_checkpoint": legacy,
        }

    @staticmethod
    def _tensor_statistics(values: torch.Tensor) -> dict[str, Any]:
        flattened = values.detach().float().reshape(-1)
        finite = flattened[torch.isfinite(flattened)]
        summary: dict[str, Any] = {
            "shape": [int(dimension) for dimension in values.shape],
            "value_count": int(flattened.numel()),
            "non_finite_count": int(flattened.numel() - finite.numel()),
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
        }
        if finite.numel():
            summary.update(
                min=float(finite.min().cpu()),
                max=float(finite.max().cpu()),
                mean=float(finite.mean().cpu()),
                std=float(finite.std(unbiased=False).cpu()),
            )
        return summary

    def loss_history_snapshot(self) -> dict[str, Any]:
        """Return detached per-step losses and finite-value aggregate summaries."""
        records = [dict(record) for record in self.training_loss_components]
        summaries: dict[str, Any] = {}
        for name in (*_EFFICIENTAD_LOSS_COMPONENTS, "total"):
            values = [
                record.get("components", {}).get(name)
                if name != "total"
                else record.get("total")
                for record in records
            ]
            finite = [
                float(value)
                for value in values
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
            ]
            if finite:
                mean = sum(finite) / len(finite)
                standard_deviation = math.sqrt(
                    sum((value - mean) ** 2 for value in finite) / len(finite)
                )
            else:
                mean = None
                standard_deviation = None
            summaries[name] = {
                "count": len(values),
                "finite_count": len(finite),
                "non_finite_count": len(values) - len(finite),
                "mean": mean,
                "min": min(finite) if finite else None,
                "max": max(finite) if finite else None,
                "std": standard_deviation,
            }
        return sanitize_efficientad_diagnostic(
            {
                "schema": "industrialguard.efficientad.loss_history",
                "schema_version": EFFICIENTAD_LOSS_HISTORY_SCHEMA_VERSION,
                "tracking_enabled": self.diagnostics_enabled,
                "step_count": len(records),
                "components": list(_EFFICIENTAD_LOSS_COMPONENTS),
                "weights": dict(_EFFICIENTAD_LOSS_WEIGHTS),
                "aggregation": "sum of the three Anomalib-returned components",
                "records": records,
                "summary": summaries,
            }
        )

    def diagnostics_snapshot(self) -> dict[str, Any]:
        """Return mutable model diagnostics for the most recent inference."""
        return sanitize_efficientad_diagnostic(
            {
                "schema": "industrialguard.efficientad.diagnostics",
                "schema_version": EFFICIENTAD_DIAGNOSTICS_SCHEMA_VERSION,
                "snapshot_scope": {
                    "kind": "last_inference_call",
                    "mutable_model_state": True,
                    "description": "Most recent predict call; not an evaluation collection.",
                },
                "model": self.model_name,
                "enabled": self.diagnostics_enabled,
                "smoothing_sigma": self.smoothing_sigma,
                "calibration": self.calibration_metadata,
                "loss_history": self.loss_history_snapshot()
                if self.diagnostics_enabled
                else None,
                "last_prediction": self._last_prediction_summary
                if self.diagnostics_enabled
                else None,
                "last_inference": (
                    self.last_prediction_diagnostics[-1]
                    if self.diagnostics_enabled and self.last_prediction_diagnostics
                    else None
                ),
                "component_maps": self._component_map_summary()
                if self.diagnostics_enabled
                else None,
                "per_image": self.last_prediction_diagnostics
                if self.diagnostics_enabled
                else None,
            }
        )

    @staticmethod
    def build_evaluation_snapshot(
        records: Sequence[Mapping[str, Any]],
        *,
        dataset: str,
        category: str,
        split: str = "test",
    ) -> dict[str, Any]:
        """Build an immutable collection snapshot from evaluator-owned rows.

        This method deliberately does not inspect ``last_prediction``. Missing
        IDs remain null, and an empty input is represented as an empty collection.
        """
        if not all(
            isinstance(value, str) and value for value in (dataset, category, split)
        ):
            raise ValueError(
                "EfficientAD evaluation snapshot scope fields must be non-empty strings"
            )
        required = (
            "image_score",
            "student_teacher_map",
            "student_autoencoder_map",
            "combined_map",
            "smoothed_map",
            "prediction_status",
            "numerically_valid",
        )
        per_image: list[dict[str, Any]] = []
        for index, record in enumerate(records):
            if not isinstance(record, Mapping):
                raise TypeError(
                    f"EfficientAD evaluation snapshot record {index} must be a mapping"
                )
            missing = [key for key in required if key not in record]
            if missing:
                raise ValueError(
                    f"EfficientAD evaluation snapshot record {index} is missing diagnostics: "
                    + ", ".join(missing)
                )
            sample_id = record.get("sample_id")
            if sample_id is not None and not isinstance(sample_id, str):
                raise TypeError(
                    f"EfficientAD evaluation snapshot record {index} sample_id must be a string or null"
                )
            per_image.append(
                {
                    "sample_id": sample_id,
                    **{key: record[key] for key in required},
                }
            )
        valid_count = sum(item["numerically_valid"] is True for item in per_image)
        return sanitize_efficientad_diagnostic(
            {
                "schema": "industrialguard.efficientad.evaluation_snapshot",
                "schema_version": EFFICIENTAD_EVALUATION_SNAPSHOT_SCHEMA_VERSION,
                "snapshot_scope": {
                    "kind": "evaluation_collection",
                    "split": split,
                    "dataset": dataset,
                    "category": category,
                    "record_count": len(per_image),
                    "aggregation": "per_image_records",
                },
                "summary": {
                    "record_count": len(per_image),
                    "numerically_valid_count": valid_count,
                    "numerically_invalid_count": len(per_image) - valid_count,
                    "missing_sample_id_count": sum(
                        item["sample_id"] is None for item in per_image
                    ),
                },
                "per_image": per_image,
            }
        )

    def export_evaluation_snapshot(
        self,
        path: str | Path,
        records: Sequence[Mapping[str, Any]],
        *,
        dataset: str,
        category: str,
        split: str = "test",
    ) -> Path:
        """Export an explicit collection snapshot without consulting model state."""
        if not self.diagnostics_enabled:
            raise RuntimeError(
                "EfficientAD diagnostics are disabled; enable diagnostics_enabled to export"
            )
        snapshot = self.build_evaluation_snapshot(
            records, dataset=dataset, category=category, split=split
        )
        return _write_json_create_only(path, snapshot)

    def _component_map_summary(self) -> dict[str, Any] | None:
        """Describe available CPU component maps without embedding map values."""
        if self.last_prediction_maps is None:
            return None
        return {
            "available": True,
            "storage": "detached_cpu_tensors; map values are not serialized to JSON",
            "shapes": {
                name: [int(dimension) for dimension in values.shape]
                for name, values in self.last_prediction_maps.items()
            },
        }

    def get_last_prediction_maps(self) -> dict[str, torch.Tensor]:
        """Return defensive CPU copies of the latest diagnostic component maps."""
        if not self.diagnostics_enabled:
            raise RuntimeError("EfficientAD diagnostics are disabled")
        if self.last_prediction_maps is None:
            raise RuntimeError("EfficientAD has no prediction maps to retrieve")
        return {
            name: values.clone() for name, values in self.last_prediction_maps.items()
        }

    def export_diagnostics(self, path: str | Path) -> Path:
        """Export a standalone model-generated diagnostic JSON without overwrite."""
        if not self.diagnostics_enabled:
            raise RuntimeError(
                "EfficientAD diagnostics are disabled; enable diagnostics_enabled to export"
            )
        return _write_json_create_only(path, self.diagnostics_snapshot())

    def export_loss_history(self, path: str | Path) -> Path:
        """Export loss history separately from the model checkpoint."""
        if not self.diagnostics_enabled:
            raise RuntimeError(
                "EfficientAD loss tracking is disabled; enable diagnostics_enabled to export"
            )
        return _write_json_create_only(path, self.loss_history_snapshot())

    @torch.no_grad()
    def _set_teacher_statistics(self, train_loader) -> None:
        total = 0
        sums = squares = None
        for batch in train_loader:
            images = _as_raw(
                _normal_training_images(batch, split_name="training").to(self.device),
                normalized=True,
            )
            output = self.network.teacher(images)
            values = output.double()
            batch_count = values.shape[0] * values.shape[2] * values.shape[3]
            batch_sum = values.sum(dim=(0, 2, 3))
            batch_squares = (values * values).sum(dim=(0, 2, 3))
            sums = batch_sum if sums is None else sums + batch_sum
            squares = batch_squares if squares is None else squares + batch_squares
            total += batch_count
        if total == 0 or sums is None or squares is None:
            raise ValueError("EfficientAD received no normal training samples")
        mean = (sums / total).float().view(1, -1, 1, 1)
        variance = (squares / total - (sums / total).square()).clamp_min(1e-12)
        std = variance.sqrt().float().view(1, -1, 1, 1)
        self.network.mean_std["mean"].copy_(mean)
        self.network.mean_std["std"].copy_(std)

    @torch.no_grad()
    def _set_map_quantiles(
        self, validation_loader, *, authorization: Any = None
    ) -> None:
        """Calibrate both internal map normalizers from normal validation only.

        The two component maps are validated and reduced independently. Exact
        global quantiles require retaining their flattened values; they are
        accumulated on CPU to avoid holding the complete calibration set on
        the accelerator. State is committed only after both ranges validate.
        """
        lower_q = _MAP_CALIBRATION_LOWER_QUANTILE
        upper_q = _MAP_CALIBRATION_UPPER_QUANTILE
        minimum_samples = _MAP_CALIBRATION_MIN_SAMPLES
        _validate_quantile_parameters(lower_q, upper_q, minimum_samples)
        preflight_count = _preflight_normal_loader(
            validation_loader, split_name="validation calibration"
        )
        if preflight_count < minimum_samples:
            raise ValueError(
                "EfficientAD map calibration requires at least "
                f"{minimum_samples} normal validation images; found {preflight_count}"
            )

        collected: dict[str, list[torch.Tensor]] = {
            "student_teacher": [],
            "student_autoencoder": [],
        }
        digest = hashlib.sha256()
        digest.update(b"industrialguard-efficientad-map-calibration-v1\0")
        sample_count = 0
        expected_shape: tuple[int, ...] | None = None
        for batch in validation_loader:
            if authorization is not None:
                authorization.verify_batch(batch, usage_role="VALIDATION")
            images = _normal_training_images(batch, split_name="validation calibration")
            sample_count += int(images.shape[0])
            raw_images = _as_raw(images.to(self.device), normalized=True)
            maps = self.network.get_maps(raw_images, normalize=False)
            if not isinstance(maps, (tuple, list)) or len(maps) != 2:
                raise ValueError(
                    "EfficientAD map calibration expected Student-Teacher and "
                    "Student-Autoencoder maps"
                )
            cpu_maps: dict[str, torch.Tensor] = {}
            for component, anomaly_map in zip(collected, maps, strict=True):
                if not isinstance(anomaly_map, torch.Tensor):
                    raise TypeError(
                        f"EfficientAD {component} calibration map must be a tensor"
                    )
                if (
                    anomaly_map.ndim != 4
                    or anomaly_map.shape[0] != images.shape[0]
                    or anomaly_map.shape[1] != 1
                    or anomaly_map.shape[2] < 1
                    or anomaly_map.shape[3] < 1
                    or anomaly_map.numel() == 0
                    or not anomaly_map.is_floating_point()
                    or tuple(anomaly_map.shape[-2:]) != tuple(images.shape[-2:])
                ):
                    raise ValueError(
                        f"EfficientAD {component} calibration map must be a non-empty "
                        "floating N x 1 x H x W tensor aligned to the input image dimensions"
                    )
                if not torch.isfinite(anomaly_map).all():
                    raise ValueError(
                        f"EfficientAD {component} calibration map contains NaN or infinity"
                    )
                shape = tuple(int(value) for value in anomaly_map.shape[1:])
                if expected_shape is None:
                    expected_shape = shape
                elif shape != expected_shape:
                    raise ValueError(
                        "EfficientAD calibration maps changed spatial dimensions across batches"
                    )
                cpu_map = (
                    anomaly_map.detach()
                    .to(device="cpu", dtype=torch.float32)
                    .contiguous()
                )
                collected[component].append(cpu_map.flatten())
                cpu_maps[component] = cpu_map
            for sample_index in range(images.shape[0]):
                for component in collected:
                    sample_map = cpu_maps[component][sample_index]
                    canonical = np.asarray(sample_map.numpy(), dtype="<f4", order="C")
                    digest.update(component.encode("ascii") + b"\0")
                    digest.update(str(tuple(sample_map.shape)).encode("ascii") + b"\0")
                    digest.update(canonical.tobytes(order="C"))

        if sample_count < minimum_samples or sample_count != preflight_count:
            raise ValueError(
                "EfficientAD calibration sample count changed between validation "
                f"passes (preflight={preflight_count}, maps={sample_count}); use an immutable re-iterable loader"
            )
        quantile_updates: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        quantile_values: dict[str, dict[str, float]] = {}
        range_tolerances: dict[str, float] = {}
        branch_names = {
            "student_teacher": "st",
            "student_autoencoder": "ae",
        }
        for component, branch in branch_names.items():
            if not collected[component]:
                raise ValueError(
                    f"EfficientAD {component} calibration received no maps"
                )
            values = torch.cat(collected[component])
            if values.numel() == 0 or not torch.isfinite(values).all():
                raise ValueError(
                    f"EfficientAD {component} calibration values are empty or non-finite"
                )
            lower_value = torch.quantile(
                values, lower_q, interpolation=_MAP_CALIBRATION_INTERPOLATION
            )
            upper_value = torch.quantile(
                values, upper_q, interpolation=_MAP_CALIBRATION_INTERPOLATION
            )
            if not torch.isfinite(lower_value) or not torch.isfinite(upper_value):
                raise ValueError(
                    f"EfficientAD {component} calibration produced non-finite quantiles"
                )
            low, high = float(lower_value), float(upper_value)
            tolerance = float(torch.finfo(torch.float32).eps) * max(
                1.0, abs(low), abs(high)
            )
            if high - low <= tolerance:
                raise ValueError(
                    f"EfficientAD {component} calibration range is degenerate or too small "
                    f"for float32 normalization (range={high - low:.9g}, tolerance={tolerance:.9g}); "
                    "provide more representative normal validation maps"
                )
            quantile_updates[branch] = (lower_value, upper_value)
            quantile_values[component] = {"lower": low, "upper": high}
            range_tolerances[component] = tolerance

        calibration_metadata: dict[str, Any] = {
            "method": _MAP_CALIBRATION_METHOD,
            "lower_quantile": lower_q,
            "upper_quantile": upper_q,
            "interpolation": _MAP_CALIBRATION_INTERPOLATION,
            "minimum_samples": minimum_samples,
            "sample_count": sample_count,
            "fingerprint": digest.hexdigest(),
            "range_tolerance_rule": _MAP_CALIBRATION_TOLERANCE,
            "range_tolerances": range_tolerances,
            "quantile_values": quantile_values,
        }
        self._validate_config(
            {**self._checkpoint_config(), "map_calibration": calibration_metadata}
        )
        with torch.no_grad():
            for branch, (lower_value, upper_value) in quantile_updates.items():
                self.network.quantiles[f"qa_{branch}"].copy_(lower_value)
                self.network.quantiles[f"qb_{branch}"].copy_(upper_value)
        self.calibration_metadata = calibration_metadata
        self.model_config["map_calibration"] = calibration_metadata

    def fit(
        self,
        train_loader,
        validation_loader=None,
        *,
        penalty_loader=None,
        max_steps: int = 1,
        **kwargs,
    ) -> EfficientAD:
        """Train student and autoencoder with the official three-term loss."""
        authorization = kwargs.pop("authorization", None)
        validation_authorization = kwargs.pop("validation_authorization", None)
        self._require_training_authorization(
            train_loader, validation_loader, authorization, validation_authorization
        )
        if penalty_loader is None:
            raise ValueError(
                "EfficientAD fitting requires ImageNet penalty_loader data"
            )
        if validation_loader is None:
            raise ValueError(
                "EfficientAD requires a separate normal validation loader for map calibration"
            )
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        _preflight_normal_loader(
            train_loader,
            split_name="training",
            authorization=(
                None if authorization.usage == "synthetic_test" else authorization
            ),
            usage_role=(None if authorization.usage == "synthetic_test" else "TRAIN"),
        )
        _preflight_normal_loader(
            validation_loader,
            split_name="validation",
            authorization=(
                None
                if authorization.usage == "synthetic_test"
                else validation_authorization
            ),
            usage_role=(
                None if authorization.usage == "synthetic_test" else "VALIDATION"
            ),
        )
        self.training_losses = []
        self.training_loss_components = []
        self.last_prediction_diagnostics = None
        self.last_prediction_maps = None
        self._last_prediction_summary = None
        self._load_teacher()
        self._set_teacher_statistics(train_loader)
        self.network.train()
        self.network.teacher.eval()
        optimizer = torch.optim.Adam(
            list(self.network.student.parameters())
            + list(self.network.ae.parameters()),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        penalty_iterator = iter(penalty_loader)
        self.training_losses = []
        completed = 0
        epoch = 0
        train_iterator = iter(train_loader)
        while completed < max_steps:
            try:
                batch = next(train_iterator)
            except StopIteration:
                epoch += 1
                train_iterator = iter(train_loader)
                try:
                    batch = next(train_iterator)
                except StopIteration as exc:
                    raise ValueError("EfficientAD training loader is empty") from exc
            if completed >= max_steps:
                break
            if authorization.usage != "synthetic_test":
                authorization.verify_batch(batch, usage_role="TRAIN")
            normal_images = _as_raw(
                _normal_training_images(batch, split_name="training").to(self.device),
                normalized=True,
            )
            try:
                penalty_batch = next(penalty_iterator)
            except StopIteration:
                penalty_iterator = iter(penalty_loader)
                try:
                    penalty_batch = next(penalty_iterator)
                except StopIteration as exc:
                    raise ValueError("ImageNet penalty_loader is empty") from exc
            penalty_images = _as_raw(
                _get_images(penalty_batch).to(self.device), normalized=False
            )
            self.network.train()
            self.network.teacher.eval()
            losses = cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                self.network(normal_images, penalty_images),
            )
            if not isinstance(losses, tuple) or len(losses) != 3:
                raise RuntimeError("Unexpected Anomalib EfficientAD training output")
            loss_record = (
                _loss_step_record(losses, step=completed + 1, epoch=epoch)
                if self.diagnostics_enabled
                else None
            )
            loss = losses[0] + losses[1] + losses[2]
            if loss_record is not None:
                loss_record["total"] = _diagnostic_number(loss)
                self.training_loss_components.append(loss_record)
            if not torch.isfinite(loss):
                raise FloatingPointError("EfficientAD produced a non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            self.training_losses.append(float(loss.detach().cpu()))
            completed += 1
        if completed == 0:
            raise ValueError("EfficientAD training loader yielded no batches")
        self.network.eval()
        self._set_map_quantiles(
            validation_loader,
            authorization=(
                None
                if authorization.usage == "synthetic_test"
                else validation_authorization
            ),
        )
        self.fitted = True
        return self

    @torch.inference_mode()
    def predict(
        self,
        images: torch.Tensor,
        *,
        sample_ids: Sequence[str] | None = None,
    ) -> AnomalyOutput:
        if not self.fitted:
            raise RuntimeError("EfficientAD must be fitted before prediction")
        if (
            self.diagnostics_enabled
            and sample_ids is not None
            and len(sample_ids) != images.shape[0]
        ):
            raise ValueError(
                "EfficientAD diagnostic sample_ids must match the prediction batch size"
            )
        raw = _as_raw(images.to(self.device), normalized=True)
        self.network.eval()
        map_st, map_stae = self.network.get_maps(raw, normalize=True)
        combined_map = 0.5 * map_st + 0.5 * map_stae
        anomaly_map = gaussian_smooth(combined_map, self.smoothing_sigma)
        scores = image_scores(anomaly_map)
        if self.diagnostics_enabled:
            self.last_prediction_maps = {
                "student_teacher": map_st.detach().to(device="cpu").clone(),
                "student_autoencoder": map_stae.detach().to(device="cpu").clone(),
                "combined": combined_map.detach().to(device="cpu").clone(),
            }
            per_image: list[dict[str, Any]] = []
            for index in range(images.shape[0]):
                student_teacher = self._tensor_statistics(map_st[index])
                student_autoencoder = self._tensor_statistics(map_stae[index])
                combined = self._tensor_statistics(combined_map[index])
                smoothed = self._tensor_statistics(anomaly_map[index])
                score_value = _diagnostic_number(scores[index])
                valid = score_value is not None and all(
                    summary["non_finite_count"] == 0
                    for summary in (
                        student_teacher,
                        student_autoencoder,
                        combined,
                        smoothed,
                    )
                )
                per_image.append(
                    {
                        "sample_id": str(sample_ids[index])
                        if sample_ids is not None
                        else None,
                        "image_score": score_value,
                        "student_teacher_map": student_teacher,
                        "student_autoencoder_map": student_autoencoder,
                        "combined_map": combined,
                        "smoothed_map": smoothed,
                        "prediction_status": "valid" if valid else "non_finite",
                        "numerically_valid": valid,
                    }
                )
            self.last_prediction_diagnostics = per_image
            self._last_prediction_summary = {
                "batch_size": int(images.shape[0]),
                "smoothing_sigma": self.smoothing_sigma,
                "student_teacher_map": self._tensor_statistics(map_st),
                "student_autoencoder_map": self._tensor_statistics(map_stae),
                "combined_map": self._tensor_statistics(combined_map),
                "smoothed_map": self._tensor_statistics(anomaly_map),
                "image_scores": self._tensor_statistics(scores),
            }
        else:
            self.last_prediction_diagnostics = None
            self.last_prediction_maps = None
            self._last_prediction_summary = None
        return AnomalyOutput(scores, anomaly_map)
