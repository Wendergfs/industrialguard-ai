"""Role-bound Phase 10 MPDD development benchmark.

The runner only discovers explicitly named TRAIN/VALIDATION directories. Real
model fitting additionally requires signed, validator-issued capabilities for
TRAIN, normal VALIDATION, normal CALIBRATION, and DEVELOPMENT_TEST records.
No TEST alias, implicit download, DVC, MLflow, or remote service is used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
import time
import tracemalloc
import uuid
from collections.abc import Mapping, Sequence, Sized
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from industrialguard.data.discovery import ImageRecord
from industrialguard.data.governance import require_readiness_for_targets
from industrialguard.data.governance_enforcement import authorize_targets
from industrialguard.data.torch_dataset import IndustrialAnomalyDataset
from industrialguard.data.transforms import (
    ImageTransform,
    evaluation_transform,
    training_transform,
)
from industrialguard.evaluation.metrics import select_threshold
from industrialguard.mlops.provenance import collect_source_provenance
from industrialguard.models.registry import create_model, list_models

from .metrics import image_metrics, pixel_metrics
from .phase10_dataset import (
    MPDD_CATEGORIES,
    DatasetInventory,
    discover_mpdd,
    write_dataset_manifest,
)

SCHEMA_VERSION = 1
ROLE_TO_USAGE = {
    "TRAIN": "training",
    "VALIDATION": "validation",
    "CALIBRATION": "calibration",
    "DEVELOPMENT_TEST": "benchmark",
}
GovernanceUsage = Literal[
    "training",
    "validation",
    "calibration",
    "benchmark",
    "final_evaluation",
    "commercial",
]
DEFAULT_GOVERNANCE_MANIFEST = Path(
    "reports/experiments/phase11/manifests/mpdd_governance_manifest_draft.json"
)
DEFAULT_GOVERNANCE_REGISTRY = Path("configs/governance/dataset_governance.json")
DEFAULT_CONFIG_DIR = Path("configs/models")
WEIGHT_FILENAME = "resnet18-f37072fd.pth"
WEIGHT_SHA256_PREFIX = "f37072fd"


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)


def _new_run_directory(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    while True:
        now = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        target = output_root / f"phase10-{now}-{uuid.uuid4().hex[:8]}"
        try:
            target.mkdir()
            return target
        except FileExistsError:
            continue


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionError("Governance manifest is missing or malformed") from exc
    if not isinstance(value, dict) or value.get("dataset_id") != "mpdd":
        raise PermissionError("Governance manifest must identify dataset 'mpdd'")
    records = value.get("records")
    if not isinstance(records, list):
        raise PermissionError("Governance manifest records must be a list")
    return value


def _bind_inventory_to_governance(
    inventory: DatasetInventory,
    manifest: Mapping[str, Any],
    category: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Match every discovered byte identity to exactly one signed manifest row."""
    rows = [
        row
        for row in manifest["records"]
        if isinstance(row, Mapping) and row.get("category") == category
    ]
    by_ref: dict[str, dict[str, Any]] = {}
    ids_by_role: dict[str, list[str]] = {role: [] for role in ROLE_TO_USAGE}
    seen_ids: set[str] = set()
    samples = {
        sample.image_ref: sample
        for sample in inventory.samples
        if sample.category == category
    }
    for raw in rows:
        row = dict(raw)
        ref = row.get("image_ref")
        if not isinstance(ref, str) or ref not in samples:
            raise PermissionError(
                "Governance scope contains an image outside the discovered inventory"
            )
        if ref in by_ref:
            raise PermissionError("Governance manifest duplicates an image reference")
        sample = samples[ref]
        role = row.get("role")
        sample_id = row.get("sample_id")
        if role not in ROLE_TO_USAGE or not isinstance(sample_id, str) or not sample_id:
            raise PermissionError("Governance row has a missing or unsupported role/ID")
        if sample_id in seen_ids:
            raise PermissionError("Governance manifest duplicates a sample ID")
        seen_ids.add(sample_id)
        if (
            row.get("dataset_id") != "mpdd"
            or row.get("image_sha256") != sample.image_sha256
            or row.get("label") != sample.label
            or row.get("mask_ref") != sample.mask_ref
            or row.get("mask_sha256") != sample.mask_sha256
            or row.get("quarantined") is not False
            or row.get("exposure_status")
            not in {"UNEXPOSED_VERIFIED", "RELEASED_WITH_EVIDENCE"}
        ):
            raise PermissionError(
                "Governance membership/hash differs from the discovered bytes"
            )
        if role == "TRAIN" and (sample.source_split != "train" or sample.label != 0):
            raise PermissionError(
                "TRAIN authorization must bind normal train/good files only"
            )
        if role == "VALIDATION" and (
            sample.source_split != "validation" or sample.label != 0
        ):
            raise PermissionError(
                "VALIDATION capability must bind normal validation files only"
            )
        if role == "CALIBRATION" and sample.label != 0:
            raise PermissionError(
                "CALIBRATION capability must bind normal samples only"
            )
        if role == "DEVELOPMENT_TEST" and sample.source_split != "validation":
            raise PermissionError(
                "Development evaluation must come only from explicit validation paths"
            )
        by_ref[ref] = row
        ids_by_role[role].append(sample_id)

    if set(by_ref) != set(samples):
        missing = sorted(set(samples) - set(by_ref))
        raise PermissionError(
            f"Governance manifest does not bind all discovered records ({len(missing)} missing)"
        )
    role_refs: dict[str, set[str]] = {role: set() for role in ROLE_TO_USAGE}
    for ref, row in by_ref.items():
        role_refs[str(row["role"])].add(ref)
    if (
        role_refs["TRAIN"] & role_refs["VALIDATION"]
        or role_refs["CALIBRATION"] & role_refs["DEVELOPMENT_TEST"]
    ):
        raise PermissionError("Authorized sample roles overlap")
    for role in ROLE_TO_USAGE:
        if not ids_by_role[role]:
            raise PermissionError(f"No authorized records for required role {role}")
    if any(samples[ref].label != 0 for ref in role_refs["CALIBRATION"]):
        raise PermissionError("Non-normal sample in calibration scope")
    if any(samples[ref].label != 0 for ref in role_refs["VALIDATION"]):
        raise PermissionError("Non-normal sample in model validation scope")
    return by_ref, ids_by_role


def _manifest_ids_by_role(
    manifest: Mapping[str, Any], category: str
) -> dict[str, list[str]]:
    """Read the signed role inventory before opening any image payload."""
    result: dict[str, list[str]] = {role: [] for role in ROLE_TO_USAGE}
    for row in manifest["records"]:
        if not isinstance(row, Mapping) or row.get("category") != category:
            continue
        role = row.get("role")
        sample_id = row.get("sample_id")
        if role in result and isinstance(sample_id, str):
            result[role].append(sample_id)
    return result


def _authorize_roles(
    *,
    manifest_path: Path,
    registry_path: Path,
    evidence_root: Path,
    trust_root_path: Path | None,
    trust_root_sha256: str | None,
    ids_by_role: Mapping[str, list[str]],
    category: str,
) -> dict[str, Any]:
    manifest_paths: list[str | Path] = [manifest_path]
    targets = {"mpdd": [category]}
    capabilities: dict[str, Any] = {}
    for role, usage in ROLE_TO_USAGE.items():
        typed_usage = cast(GovernanceUsage, usage)
        scope = {("mpdd", category): ids_by_role[role]}
        require_readiness_for_targets(
            [str(path) for path in manifest_paths],
            str(registry_path),
            targets=targets,
            sample_ids_by_target=scope,
            usage=typed_usage,
        )
        capabilities[role] = authorize_targets(
            manifest_paths,
            registry_path,
            targets=targets,
            sample_ids_by_target=scope,
            usage=typed_usage,
            evidence_root=evidence_root,
            trust_root_registry_path=trust_root_path,
            expected_trust_root_registry_sha256=trust_root_sha256,
        )[("mpdd", category)]
    return capabilities


def _records_for_role(
    inventory: DatasetInventory,
    bound_rows: Mapping[str, Mapping[str, Any]],
    role: str,
    category: str,
) -> list[ImageRecord]:
    selected = []
    for sample in inventory.samples:
        if sample.category != category:
            continue
        row = bound_rows[sample.image_ref]
        if row["role"] != role:
            continue
        selected.append(
            ImageRecord(
                dataset="mpdd",
                category=sample.category,
                image_path=sample.image_ref,
                image_type="anomalous" if sample.label else "normal",
                split=sample.source_split,
                defect_type=sample.defect_type,
                mask_path=sample.mask_ref or "",
                width=sample.width,
                height=sample.height,
            )
        )
    return selected


def _loader(
    records: list[ImageRecord],
    inventory: DatasetInventory,
    rows: Mapping[str, Mapping[str, Any]],
    capability: Any,
    *,
    role: str,
    image_size: int,
    batch_size: int,
    seed: int,
) -> DataLoader:
    sample_by_ref = {sample.image_ref: sample for sample in inventory.samples}
    paths = {ref: sample_by_ref[ref].image_path for ref in rows if ref in sample_by_ref}
    paths.update(
        {
            sample.mask_ref: sample.mask_path
            for sample in inventory.samples
            if sample.mask_ref and sample.mask_path
        }
    )
    transform = (
        training_transform(image_size)
        if role == "TRAIN"
        else evaluation_transform(image_size)
    )
    dataset = IndustrialAnomalyDataset(
        records,
        paths,
        transform,
        authorization=capability,
        authorized_records=rows,
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=role == "TRAIN",
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    loader.industrialguard_authorization = capability
    loader.industrialguard_split = {
        "TRAIN": "train",
        "VALIDATION": "validation",
    }.get(role, role.lower())
    return loader


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _resnet_weight_file() -> tuple[Path, str]:
    path = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHT_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"Verified local torchvision weights are required: {WEIGHT_FILENAME}; downloads are disabled"
        )
    digest = _sha256(path)
    if not digest.startswith(WEIGHT_SHA256_PREFIX):
        raise ValueError(
            "Local ResNet18 weight file does not match torchvision's published hash prefix"
        )
    return path, digest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _construct_model(
    model_name: str,
    config: Mapping[str, Any],
    device: torch.device,
    *,
    teacher: Path | None,
) -> Any:
    values = dict(config.get("hyperparameters", {}))
    if model_name in {"padim", "patchcore"}:
        pretrained = bool(config.get("pretrained", True))
        weights_path, weights_hash = (
            _resnet_weight_file() if pretrained else (None, None)
        )
        if model_name == "padim":
            kwargs = {
                "backbone_name": str(config.get("backbone", "resnet18")),
                "pretrained": False,
                "feature_dim": int(values.get("feature_dim", 50)),
                "covariance_epsilon": float(values.get("covariance_epsilon", 1e-4)),
                "patch_batch_size": int(values.get("patch_batch_size", 256)),
                "smoothing_sigma": float(values.get("smoothing_sigma", 2.0)),
                "seed": int(config.get("seed", 42)),
                "device": device,
            }
        else:
            kwargs = {
                "backbone_name": str(config.get("backbone", "resnet18")),
                "pretrained": False,
                "coreset_ratio": float(values.get("coreset_ratio", 0.05)),
                "max_memory_bank": int(values.get("max_memory_bank", 2048)),
                "max_candidates": int(values.get("max_candidates", 8192)),
                "patch_stride": int(values.get("patch_stride", 4)),
                "query_chunk_size": int(values.get("query_chunk_size", 2048)),
                "smoothing_sigma": float(values.get("smoothing_sigma", 2.0)),
                "seed": int(config.get("seed", 42)),
                "device": device,
            }
        model = create_model(model_name, **kwargs)
        backbone = cast(Any, model.backbone)
        if pretrained:
            assert weights_path is not None and weights_hash is not None
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
            if not isinstance(state, Mapping):
                raise ValueError(
                    "Torchvision ResNet18 checkpoint must be a state mapping"
                )
            state = {
                key: value for key, value in state.items() if not key.startswith("fc.")
            }
            result: Any = backbone.network.load_state_dict(state, strict=False)
            if result.missing_keys or result.unexpected_keys:
                raise ValueError(
                    "Local ResNet18 weights are incompatible with the configured backbone"
                )
            backbone.pretrained = True
        if "backbone" in model.model_config:
            model.model_config["backbone"] = kwargs["backbone_name"]
        model.model_config["pretrained"] = pretrained
        model.model_config["pretrained_weights"] = (
            "ResNet18_Weights.IMAGENET1K_V1" if pretrained else None
        )
        model.model_config["pretrained_weights_sha256"] = weights_hash
        model.model_config["pretrained_weights_source"] = (
            "local torchvision cache" if pretrained else None
        )
        return model
    if teacher is None:
        raise FileNotFoundError(
            "EfficientAD requires --efficientad-teacher-checkpoint; no download is attempted"
        )
    model = create_model(
        "efficientad",
        teacher_checkpoint=teacher,
        model_size=str(values.get("model_size", "s")),
        teacher_out_channels=int(values.get("teacher_out_channels", 384)),
        learning_rate=float(values.get("learning_rate", 1e-4)),
        weight_decay=float(values.get("weight_decay", 1e-5)),
        smoothing_sigma=float(values.get("smoothing_sigma", 2.0)),
        device=device,
    )
    model.model_config["teacher_checkpoint_sha256"] = _sha256(teacher)
    return model


def _load_config(
    model_name: str, config_dir: Path, args: argparse.Namespace
) -> dict[str, Any]:
    path = config_dir / f"{model_name}.yaml"
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Current {path.name} must be JSON-compatible YAML") from exc
    if not isinstance(config, dict) or config.get("model") != model_name:
        raise ValueError(f"Invalid model configuration in {path.name}")
    config["seed"] = args.seed if args.seed is not None else int(config.get("seed", 42))
    config["image_size"] = args.image_size or int(config.get("image_size", 256))
    config["batch_size"] = args.batch_size or int(config.get("batch_size", 16))
    return config


class _PenaltyImages(Dataset):
    """Read only explicitly supplied local ImageNet penalty images, no download."""

    def __init__(self, root: Path, image_size: int):
        self.root = root.resolve(strict=True)
        if not self.root.is_dir() or self.root.is_symlink():
            raise ValueError("EfficientAD penalty path must be a local directory")
        paths = sorted(self.root.rglob("*"))
        if any(path.is_symlink() for path in paths):
            raise PermissionError("Symlinks are not allowed in penalty-image directory")
        self.paths = [
            path
            for path in paths
            if path.is_file()
            and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        ]
        if not self.paths:
            raise ValueError("No supported local penalty images were found")
        self.transform = ImageTransform(image_size, normalize=False)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        with Image.open(self.paths[index]) as image:
            return {"image": self.transform(image.convert("RGB"))}


def _predict_loader(
    model: Any, loader: DataLoader, authorization: Any | None = None
) -> tuple[list[float], list[np.ndarray], list[int], list[np.ndarray]]:
    scores: list[float] = []
    maps: list[np.ndarray] = []
    labels: list[int] = []
    masks: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            if authorization is not None:
                authorization.verify_batch(batch, usage_role="CALIBRATION")
            images = batch["image"].to(model.device)
            output = (
                model.predict(images, sample_ids=batch["sample_id"])
                if model.model_name == "efficientad"
                else model.predict(images)
            )
            batch_scores = output.image_score.detach().float().cpu().reshape(-1).numpy()
            batch_maps = output.anomaly_map.detach().float().cpu().numpy()
            if batch_maps.ndim == 4 and batch_maps.shape[1] == 1:
                batch_maps = batch_maps[:, 0]
            if batch_maps.ndim != 3 or len(batch_scores) != len(batch_maps):
                raise ValueError("Model output dimensions do not match batch")
            scores.extend(float(value) for value in batch_scores)
            maps.extend(np.asarray(value, dtype=np.float32) for value in batch_maps)
            labels.extend(int(value) for value in batch["label"].tolist())
            masks.extend(
                np.asarray(value.squeeze().cpu(), dtype=bool) for value in batch["mask"]
            )
    return scores, maps, labels, masks


def _run_one(
    model_name: str,
    *,
    inventory: DatasetInventory,
    category: str,
    rows: Mapping[str, Mapping[str, Any]],
    capabilities: Mapping[str, Any],
    args: argparse.Namespace,
    run_dir: Path,
) -> dict[str, Any]:
    config = _load_config(model_name, args.config_dir, args)
    device = _resolve_device(args.device or str(config.get("device", "auto")))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_loader = _loader(
        _records_for_role(inventory, rows, "TRAIN", category),
        inventory,
        rows,
        capabilities["TRAIN"],
        role="TRAIN",
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        seed=config["seed"],
    )
    validation_loader = _loader(
        _records_for_role(inventory, rows, "VALIDATION", category),
        inventory,
        rows,
        capabilities["VALIDATION"],
        role="VALIDATION",
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        seed=config["seed"],
    )
    calibration_loader = _loader(
        _records_for_role(inventory, rows, "CALIBRATION", category),
        inventory,
        rows,
        capabilities["CALIBRATION"],
        role="CALIBRATION",
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        seed=config["seed"],
    )
    evaluation_loader = _loader(
        _records_for_role(inventory, rows, "DEVELOPMENT_TEST", category),
        inventory,
        rows,
        capabilities["DEVELOPMENT_TEST"],
        role="DEVELOPMENT_TEST",
        image_size=config["image_size"],
        batch_size=config["batch_size"],
        seed=config["seed"],
    )
    teacher = args.efficientad_teacher_checkpoint
    if teacher is not None:
        teacher = teacher.resolve(strict=True)
    initialization_started = time.perf_counter()
    model = _construct_model(model_name, config, device, teacher=teacher)
    initialization_seconds = time.perf_counter() - initialization_started
    fit_kwargs: dict[str, Any] = {
        "authorization": capabilities["TRAIN"],
        "validation_authorization": capabilities["VALIDATION"],
    }
    if model_name == "efficientad":
        if args.penalty_image_dir is None:
            raise ValueError("EfficientAD requires an explicit --penalty-image-dir")
        penalty_loader = DataLoader(
            _PenaltyImages(args.penalty_image_dir, config["image_size"]),
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=0,
        )
        fit_kwargs["penalty_loader"] = penalty_loader
        fit_kwargs["max_steps"] = int(args.efficientad_max_steps)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tracemalloc.start()
    started = time.perf_counter()
    try:
        model.fit(train_loader, validation_loader, **fit_kwargs)
        training_seconds = time.perf_counter() - started
        _, training_python_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    training_gpu_peak = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    calibration_auth = capabilities["CALIBRATION"]
    calibration_scores, calibration_maps, calibration_labels, _ = _predict_loader(
        model, calibration_loader, calibration_auth
    )
    if not calibration_scores or any(label != 0 for label in calibration_labels):
        raise PermissionError(
            "Threshold calibration requires non-empty authorized normal-only samples"
        )
    image_threshold = select_threshold(
        calibration_labels,
        calibration_scores,
        method="normal_quantile",
        quantile=args.threshold_quantile,
    )
    finite_normal_maps = [value[np.isfinite(value)] for value in calibration_maps]
    finite_normal_maps = [value for value in finite_normal_maps if value.size]
    if not finite_normal_maps:
        raise ValueError("No finite normal calibration pixel scores are available")
    pixel_threshold = float(
        np.quantile(np.concatenate(finite_normal_maps), args.threshold_quantile)
    )
    evaluation_scores, evaluation_maps, evaluation_labels, evaluation_masks = (
        _predict_loader(model, evaluation_loader)
    )
    image_report = image_metrics(evaluation_labels, evaluation_scores, image_threshold)
    pixel_report = (
        pixel_metrics(evaluation_masks, evaluation_maps, pixel_threshold)
        if evaluation_masks
        and all(
            sample.mask_ref
            for sample in inventory.samples
            if sample.category == category
            and rows[sample.image_ref]["role"] == "DEVELOPMENT_TEST"
            and sample.label == 1
        )
        else None
    )
    checkpoint_dir = run_dir / model_name / category
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_path = checkpoint_dir / "model.pt"
    model.save_checkpoint(checkpoint_path)
    latencies: list[float] = []
    example = next(iter(evaluation_loader))["image"][:1].to(device)
    model.eval()
    for _ in range(args.warmup_iterations):
        with torch.inference_mode():
            if model_name == "efficientad":
                model.predict(example, sample_ids=["phase10-warmup"])
            else:
                model.predict(example)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    tracemalloc.start()
    try:
        for _ in range(args.repetitions):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            mark = time.perf_counter()
            with torch.inference_mode():
                if model_name == "efficientad":
                    model.predict(example, sample_ids=["phase10-profile"])
                else:
                    model.predict(example)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - mark) * 1000)
        _, python_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    performance = {
        "initialization_seconds": initialization_seconds,
        "fit_seconds": training_seconds,
        "inference_latency_ms_per_image": {
            "median": statistics.median(latencies),
            "p95": float(np.quantile(latencies, 0.95)),
            "throughput_images_per_second": 1000 / statistics.mean(latencies),
        },
        "python_tracemalloc_peak_bytes": python_peak,
        "training_python_tracemalloc_peak_bytes": training_python_peak,
        "training_gpu_peak_allocated_bytes": training_gpu_peak,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else None,
        "parameter_count": parameters,
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "repetitions": args.repetitions,
        "warmup_iterations": args.warmup_iterations,
        "measurement": "actual model inference over a fixed authorized development image; CUDA synchronized where applicable",
    }
    effective_configuration = {
        "model": model_name,
        "architecture": model.model_config,
        "image_size": config["image_size"],
        "batch_size": config["batch_size"],
        "seed": config["seed"],
        "threshold_method": "normal_quantile",
        "threshold_quantile": args.threshold_quantile,
        "efficientad_max_steps": args.efficientad_max_steps
        if model_name == "efficientad"
        else None,
    }
    dependency_versions: dict[str, str | None] = {}
    for package in (
        "torch",
        "torchvision",
        "anomalib",
        "numpy",
        "scikit-learn",
        "scipy",
        "Pillow",
    ):
        try:
            dependency_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependency_versions[package] = None
    source = collect_source_provenance(Path.cwd())
    source_provenance = {
        key: source.get(key)
        for key in (
            "source_commit_sha",
            "source_worktree_dirty",
            "source_git_available_at_packaging",
            "runtime_git_available",
            "source_provenance_source",
            "source_provenance_status",
            "package_sha256",
        )
    }
    effective_config_fingerprint = hashlib.sha256(
        json.dumps(
            effective_configuration,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    metrics = {
        "image": image_report,
        "pixel": pixel_report,
        "thresholds": {
            "image": image_threshold,
            "pixel": pixel_threshold,
            "method": "normal_quantile",
            "quantile": args.threshold_quantile,
            "source_role": "CALIBRATION",
            "calibration_count": len(calibration_scores),
        },
        "performance": performance,
        "sample_counts": {
            "train_normal": len(cast(Sized, train_loader.dataset)),
            "validation_normal": len(cast(Sized, validation_loader.dataset)),
            "calibration_normal": len(cast(Sized, calibration_loader.dataset)),
            "development_evaluation": len(cast(Sized, evaluation_loader.dataset)),
        },
        "model_configuration": model.model_config,
        "effective_configuration": effective_configuration,
        "effective_configuration_fingerprint": effective_config_fingerprint,
        "dataset_fingerprint": inventory.fingerprint,
        "dataset_scope_fingerprint": hashlib.sha256(
            json.dumps(
                sorted(row["sample_id"] for row in rows.values()), separators=(",", ":")
            ).encode()
        ).hexdigest(),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
            "dependencies": dependency_versions,
        },
        "source_provenance": source_provenance,
        "designation": "DEVELOPMENT VALIDATION ONLY; NOT FINAL TEST PERFORMANCE",
    }
    _atomic_json(checkpoint_dir / "results.json", metrics)
    prediction_rows = []
    eval_samples = [
        sample
        for sample in inventory.samples
        if sample.category == category
        and rows[sample.image_ref]["role"] == "DEVELOPMENT_TEST"
    ]
    for sample, score, anomaly_map in zip(
        eval_samples, evaluation_scores, evaluation_maps, strict=True
    ):
        prediction_rows.append(
            {
                "sample_id": rows[sample.image_ref]["sample_id"],
                "label": sample.label,
                "image_score": score if math.isfinite(score) else "",
                "image_prediction": int(
                    math.isfinite(score) and score >= image_threshold
                ),
                "anomaly_map_shape": json.dumps(list(anomaly_map.shape)),
            }
        )
    _write_csv(checkpoint_dir / "per_image_predictions.csv", prediction_rows)
    return {"model": model_name, "category": category, "status": "completed", **metrics}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-dataset", action="store_true")
    mode.add_argument("--model", choices=[*list_models(), "all"])
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            __import__("os").environ.get(
                "INDUSTRIALGUARD_MPDD_ROOT", "data/MPDD-extracted"
            )
        ),
    )
    parser.add_argument(
        "--category", default="bracket_black", help="MPDD category or 'all'"
    )
    parser.add_argument(
        "--categories", nargs="+", choices=MPDD_CATEGORIES, default=None
    )
    parser.add_argument("--train-dir-pattern", default="MPDD/{category}/train/good")
    parser.add_argument(
        "--validation-dir-pattern", default="MPDD/{category}/validation"
    )
    parser.add_argument("--mask-dir-pattern", default="MPDD/{category}/ground_truth")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_GOVERNANCE_MANIFEST)
    parser.add_argument("--registry", type=Path, default=DEFAULT_GOVERNANCE_REGISTRY)
    parser.add_argument(
        "--evidence-root",
        type=Path,
        default=Path("reports/experiments/phase11/governance/evidence"),
    )
    parser.add_argument("--trust-root-registry", type=Path, default=None)
    parser.add_argument("--trust-root-sha256", default=None)
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/phase10/phase10_6/runs")
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--threshold-quantile", type=float, default=0.995)
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--warmup-iterations", type=int, default=5)
    parser.add_argument("--efficientad-teacher-checkpoint", type=Path, default=None)
    parser.add_argument("--penalty-image-dir", type=Path, default=None)
    parser.add_argument("--efficientad-max-steps", type=int, default=70000)
    return parser


def _write_preaccess_block(
    args: argparse.Namespace,
    categories: list[str],
    error: Exception,
) -> int:
    """Persist a blocked status without opening any image or mask payload."""
    run_dir = _new_run_directory(args.output_dir)
    names = list_models() if args.model == "all" else [args.model]
    blocked_rows = [
        {
            "model": name,
            "category": category,
            "status": "blocked_before_data_access",
            "error_type": type(error).__name__,
            "error": str(error),
        }
        for category in categories
        for name in names
    ]
    _atomic_json(
        run_dir / "benchmark_results.json",
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_dir.name,
            "created_at": datetime.now(UTC).isoformat(),
            "dataset": "mpdd",
            "designation": "BLOCKED before image access; official TEST excluded",
            "results": blocked_rows,
        },
    )
    _write_csv(
        run_dir / "model_comparison.csv",
        [
            {
                "category": row["category"],
                "model": row["model"],
                "status": row["status"],
                "image_auroc": None,
                "pixel_auroc": None,
            }
            for row in blocked_rows
        ],
    )
    print(
        json.dumps(
            {
                "status": "blocked_before_data_access",
                "run_directory": str(run_dir),
                "error_type": type(error).__name__,
                "error": str(error),
            },
            indent=2,
        )
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.repetitions < 1 or args.warmup_iterations < 0:
        raise SystemExit(
            "repetitions must be positive and warmup iterations non-negative"
        )
    category_list = list(
        args.categories
        or ([args.category] if args.category != "all" else MPDD_CATEGORIES)
    )
    if any(category not in MPDD_CATEGORIES for category in category_list):
        raise SystemExit("Unknown MPDD category")
    if args.validate_dataset:
        run_dir = _new_run_directory(args.output_dir)
        try:
            inventory = discover_mpdd(
                args.dataset_root,
                categories=category_list,
                train_dir_pattern=args.train_dir_pattern,
                validation_dir_pattern=args.validation_dir_pattern,
                mask_dir_pattern=args.mask_dir_pattern,
            )
            write_dataset_manifest(inventory, run_dir / "dataset_manifest.csv")
            _atomic_json(
                run_dir / "dataset_inventory.json",
                {
                    "schema_version": SCHEMA_VERSION,
                    "status": "validated",
                    "dataset": "mpdd",
                    "root_name": inventory.root_name,
                    "categories": list(inventory.categories),
                    "counts": inventory.counts,
                    "fingerprint": inventory.fingerprint,
                    "training_normal_only": True,
                    "only_explicit_train_and_validation_paths_read": True,
                },
            )
            print(
                json.dumps(
                    {
                        "status": "validated",
                        "run_directory": str(run_dir),
                        "counts": inventory.counts,
                        "fingerprint": inventory.fingerprint,
                    },
                    indent=2,
                )
            )
            return 0
        except (OSError, ValueError, PermissionError) as exc:
            _atomic_json(
                run_dir / "dataset_inventory.json",
                {
                    "schema_version": SCHEMA_VERSION,
                    "status": "blocked",
                    "dataset": "mpdd",
                    "categories": category_list,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "test_or_quarantined_data_read": False,
                },
            )
            print(
                json.dumps(
                    {
                        "status": "blocked",
                        "run_directory": str(run_dir),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                    indent=2,
                )
            )
            return 2

    # Fail closed before image decoding if signed role-scoped approval is absent.
    try:
        manifest = _load_manifest(args.manifest)
    except Exception as exc:  # noqa: BLE001 - record fail-closed manifest errors
        return _write_preaccess_block(args, category_list, exc)
    # The signed role gate is checked before the scanner opens or decodes any
    # image/mask. Byte hashes are then bound to the discovered inventory.
    preauthorized: dict[str, dict[str, Any]] = {}
    preauthorization_failures: dict[str, Exception] = {}
    for category in category_list:
        try:
            requested_ids = _manifest_ids_by_role(manifest, category)
            preauthorized[category] = _authorize_roles(
                manifest_path=args.manifest,
                registry_path=args.registry,
                evidence_root=args.evidence_root,
                trust_root_path=args.trust_root_registry,
                trust_root_sha256=args.trust_root_sha256,
                ids_by_role=requested_ids,
                category=category,
            )
        except Exception as exc:  # noqa: BLE001 - isolate category authorization failures
            preauthorization_failures[category] = exc
    authorized_categories = [
        category for category in category_list if category in preauthorized
    ]
    if not authorized_categories:
        first_error = next(iter(preauthorization_failures.values()))
        return _write_preaccess_block(args, category_list, first_error)
    inventory = discover_mpdd(
        args.dataset_root,
        categories=authorized_categories,
        train_dir_pattern=args.train_dir_pattern,
        validation_dir_pattern=args.validation_dir_pattern,
        mask_dir_pattern=args.mask_dir_pattern,
    )
    run_dir = _new_run_directory(args.output_dir)
    outcomes: list[dict[str, Any]] = []
    names = list_models() if args.model == "all" else [args.model]
    outcomes.extend(
        {
            "model": name,
            "category": category,
            "status": "blocked_before_data_access",
            "error_type": type(error).__name__,
            "error": str(error),
        }
        for category, error in preauthorization_failures.items()
        for name in names
    )
    for category in authorized_categories:
        try:
            bound, ids_by_role = _bind_inventory_to_governance(
                inventory, manifest, category
            )
            if any(
                set(ids) != set(preauthorized[category][role].sample_ids)
                or len(ids) != len(preauthorized[category][role].sample_ids)
                for role, ids in ids_by_role.items()
            ):
                raise PermissionError(
                    "Authorized role membership changed during inventory binding"
                )
            capabilities = preauthorized[category]
            for model_name in names:
                try:
                    outcomes.append(
                        _run_one(
                            str(model_name),
                            inventory=inventory,
                            category=category,
                            rows=bound,
                            capabilities=capabilities,
                            args=args,
                            run_dir=run_dir,
                        )
                    )
                except Exception as exc:  # noqa: BLE001 - isolate model failures
                    outcomes.append(
                        {
                            "model": model_name,
                            "category": category,
                            "status": "failed",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                    )
        except Exception as exc:  # noqa: BLE001 - record category authorization failures
            outcomes.extend(
                {
                    "model": name,
                    "category": category,
                    "status": "blocked",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                for name in names
            )
    _atomic_json(
        run_dir / "benchmark_results.json",
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_dir.name,
            "created_at": datetime.now(UTC).isoformat(),
            "dataset": "mpdd",
            "dataset_fingerprint": inventory.fingerprint,
            "designation": "DEVELOPMENT VALIDATION ONLY; official TEST excluded",
            "results": outcomes,
        },
    )
    comparison = [
        {
            "category": row["category"],
            "model": row["model"],
            "status": row["status"],
            "image_auroc": (row.get("image") or {}).get("auroc"),
            "image_average_precision": (row.get("image") or {}).get(
                "average_precision"
            ),
            "pixel_auroc": (row.get("pixel") or {}).get("auroc")
            if isinstance(row.get("pixel"), Mapping)
            else None,
            "pixel_average_precision": (row.get("pixel") or {}).get("average_precision")
            if isinstance(row.get("pixel"), Mapping)
            else None,
            "fit_seconds": (row.get("performance") or {}).get("fit_seconds"),
        }
        for row in outcomes
    ]
    _write_csv(run_dir / "model_comparison.csv", comparison)
    print(
        json.dumps(
            {
                "status": "complete"
                if outcomes and all(row["status"] == "completed" for row in outcomes)
                else "partial_or_blocked",
                "run_directory": str(run_dir),
                "results": outcomes,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return (
        0 if outcomes and all(row["status"] == "completed" for row in outcomes) else 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
