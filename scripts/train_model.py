"""Explicitly train or fit one configured anomaly model/category."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, cast

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from industrialguard.data.data_module import IndustrialDataModule
from industrialguard.data.dataset_audit import read_config
from industrialguard.data.governance import require_readiness_for_targets
from industrialguard.data.governance_enforcement import (
    authorize_targets,
    sample_ids_for_targets,
)
from industrialguard.mlops.reproducibility import (
    canonical_torch_device,
    seed_everything,
)
from industrialguard.models.efficientad import (
    EfficientAD,
    ensure_efficientad_diagnostic_paths_are_new,
    serialize_efficientad_diagnostics,
)
from industrialguard.models.patchcore import PatchCore, serialize_diagnostic_json
from industrialguard.models.registry import create_model


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _imagenet_penalty_loader(
    directory: str | Path,
    image_size: int,
    batch_size: int,
    workers: int,
    pin_memory: bool,
):
    try:
        from torchvision import datasets, transforms
    except ImportError as exc:
        raise ImportError("EfficientAD penalty loading requires torchvision") from exc
    transform = transforms.Compose(
        [
            transforms.Resize((image_size * 2, image_size * 2)),
            transforms.RandomGrayscale(p=0.3),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
        ]
    )
    dataset = datasets.ImageFolder(str(directory), transform=transform)
    if not len(dataset):
        raise ValueError(f"ImageNet penalty directory contains no images: {directory}")
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_memory,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="One configs/models/*.yaml file"
    )
    parser.add_argument("--dataset", choices=("mpdd", "mvtec"))
    parser.add_argument("--category", action="append")
    parser.add_argument("--device")
    parser.add_argument("--teacher-checkpoint")
    parser.add_argument("--imagenet-penalty-dir")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-train-images", type=int)
    parser.add_argument("--limit-per-split", type=int)
    parser.add_argument("--image-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--allow-pretrained-download",
        action="store_true",
        help="Permit torchvision to download missing ImageNet backbone weights",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing checkpoint"
    )
    parser.add_argument(
        "--random-backbone",
        action="store_true",
        help="Disable pretrained weights for isolated architecture smoke checks only",
    )
    parser.add_argument(
        "--patchcore-diagnostics",
        action="store_true",
        help="Collect optional PatchCore fit and prediction diagnostics",
    )
    parser.add_argument(
        "--governance-manifest",
        action="append",
        required=True,
        help="Scoped Phase 9 JSON manifest; repeat once per selected dataset",
    )
    parser.add_argument(
        "--governance-registry",
        default=str(
            Path(__file__).resolve().parents[1]
            / "configs"
            / "governance"
            / "dataset_governance.json"
        ),
    )
    parser.add_argument("--trust-root-registry")
    parser.add_argument("--trust-root-registry-sha256")
    args = parser.parse_args()
    config = read_config(args.config)
    model_name = config["model"]
    dataset_name = args.dataset or config["dataset"]
    categories = args.category or config["categories"]
    try:
        target_scope = {dataset_name: categories}
        train_scope = sample_ids_for_targets(
            args.governance_manifest, targets=target_scope, usage="training"
        )
        validation_scope = sample_ids_for_targets(
            args.governance_manifest, targets=target_scope, usage="validation"
        )
        require_readiness_for_targets(
            args.governance_manifest,
            args.governance_registry,
            targets={dataset_name: categories},
            sample_ids_by_target=train_scope,
            usage="training",
        )
        require_readiness_for_targets(
            args.governance_manifest,
            args.governance_registry,
            targets=target_scope,
            sample_ids_by_target=validation_scope,
            usage="validation",
        )
        authorizations = authorize_targets(
            args.governance_manifest,
            args.governance_registry,
            targets={dataset_name: categories},
            usage="training",
            sample_ids_by_target=train_scope,
            trust_root_registry_path=args.trust_root_registry,
            expected_trust_root_registry_sha256=args.trust_root_registry_sha256,
        )
        validation_authorizations = authorize_targets(
            args.governance_manifest,
            args.governance_registry,
            targets=target_scope,
            usage="validation",
            sample_ids_by_target=validation_scope,
            trust_root_registry_path=args.trust_root_registry,
            expected_trust_root_registry_sha256=args.trust_root_registry_sha256,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(
            f"Dataset governance gate failed before training/data access: {exc}"
        )
    device = _device(args.device or config.get("device", "auto"))
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    project_root = Path(__file__).resolve().parents[1]
    checkpoint_root = Path(config.get("checkpoint_dir", "checkpoints"))
    if not checkpoint_root.is_absolute():
        checkpoint_root = project_root / checkpoint_root

    for category in categories:
        target = checkpoint_root / model_name / dataset_name / category / "model.pt"
        if target.exists() and not args.overwrite:
            raise FileExistsError(
                f"Checkpoint already exists: {target}. Choose a new checkpoint_dir or pass --overwrite."
            )
        if model_name == "efficientad" and config.get("collect_diagnostics", False):
            diagnostic_outputs = (
                target.with_name("training_metadata.json"),
                target.with_name("efficientad_diagnostics.json"),
                target.with_name("efficientad_loss_history.json"),
            )
            ensure_efficientad_diagnostic_paths_are_new(diagnostic_outputs)
        pretrained = False
        if model_name in {"padim", "patchcore"}:
            pretrained = (
                bool(config.get("pretrained", True)) and not args.random_backbone
            )
            weight_file = {
                "resnet18": "resnet18-f37072fd.pth",
                "resnet34": "resnet34-b627a593.pth",
                "resnet50": "resnet50-11ad3fa6.pth",
                "wide_resnet50_2": "wide_resnet50_2-9ba9bcbe.pth",
            }.get(config["backbone"])
            torch_home = Path(
                os.environ.get("TORCH_HOME", str(Path.home() / ".cache" / "torch"))
            )
            weight_path = torch_home / "hub" / "checkpoints" / str(weight_file)
            if (
                pretrained
                and not args.allow_pretrained_download
                and (not weight_file or not weight_path.is_file())
            ):
                raise FileNotFoundError(
                    "Pretrained torchvision weights are not cached. Pass "
                    "--allow-pretrained-download to explicitly permit a download."
                )
        data = IndustrialDataModule(
            dataset_name,
            [category],
            image_size=args.image_size or int(config["image_size"]),
            batch_size=args.batch_size or int(config["batch_size"]),
            num_workers=int(config.get("num_workers", 0)),
            pin_memory=device.type == "cuda",
            seed=seed,
            validation_fraction=float(config.get("validation_fraction", 0.1)),
            cache_dir=config.get("cache_dir", ".cache/datasets"),
            limit_per_split=args.limit_per_split,
            authorization=authorizations[(dataset_name, category)],
            validation_authorization=validation_authorizations[
                (dataset_name, category)
            ],
        )
        data.setup()
        model_kwargs = dict(config.get("hyperparameters", {}))
        if model_name in {"padim", "patchcore"}:
            model_kwargs.update(
                backbone_name=config["backbone"],
                pretrained=pretrained,
                seed=seed,
            )
        if model_name == "padim" and config.get("collect_diagnostics", False):
            model_kwargs["diagnostics_enabled"] = True
        if model_name == "patchcore":
            model_kwargs["diagnostics_enabled"] = bool(
                args.patchcore_diagnostics or config.get("collect_diagnostics", False)
            )
        if model_name == "efficientad":
            model_kwargs["teacher_checkpoint"] = args.teacher_checkpoint or config.get(
                "teacher_checkpoint"
            )
            model_kwargs["diagnostics_enabled"] = bool(
                config.get("collect_diagnostics", False)
            )
        model_kwargs["device"] = device
        model = create_model(model_name, **model_kwargs)
        model.model_config.update(
            {
                "dataset": dataset_name,
                "category": category,
                "input_resolution": args.image_size or int(config["image_size"]),
                "seed": seed,
                "batch_size": args.batch_size or int(config["batch_size"]),
                "model_version": "1",
            }
        )
        training_started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if model_name == "efficientad":
            penalty_dir = args.imagenet_penalty_dir or config.get(
                "imagenet_penalty_dir"
            )
            if not penalty_dir:
                raise ValueError(
                    "EfficientAD requires --imagenet-penalty-dir or config imagenet_penalty_dir"
                )
            penalty_loader = _imagenet_penalty_loader(
                penalty_dir,
                args.image_size or int(config["image_size"]),
                int(config.get("penalty_batch_size", 1)),
                int(config.get("num_workers", 0)),
                device.type == "cuda",
            )
            model.fit(
                data.train_dataloader(),
                data.val_dataloader(),
                penalty_loader=penalty_loader,
                max_steps=args.max_steps or int(config["max_steps"]),
                authorization=authorizations[(dataset_name, category)],
                validation_authorization=validation_authorizations[
                    (dataset_name, category)
                ],
            )
        elif model_name == "padim":
            model.fit(
                data.train_dataloader(),
                data.val_dataloader(),
                max_train_images=args.max_train_images,
                authorization=authorizations[(dataset_name, category)],
                validation_authorization=validation_authorizations[
                    (dataset_name, category)
                ],
            )
        else:
            model.fit(
                data.train_dataloader(),
                data.val_dataloader(),
                authorization=authorizations[(dataset_name, category)],
                validation_authorization=validation_authorizations[
                    (dataset_name, category)
                ],
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            training_peak_memory_bytes = int(torch.cuda.max_memory_allocated(device))
        else:
            training_peak_memory_bytes = None

        model.save_checkpoint(
            target,
            category=category,
            dataset=dataset_name,
            governance_decisions={
                "training": authorizations[(dataset_name, category)].decision_trace(),
                "validation": validation_authorizations[
                    (dataset_name, category)
                ].decision_trace(),
            },
        )
        summary_path = target.with_name("training_metadata.json")
        training_metadata = {
            "model": model.metadata(),
            "dataset": dataset_name,
            "category": category,
            "training_samples": len(data.split_records["train"]),
            "validation_samples": len(data.split_records["validation"]),
            "test_records_inventory_only": sum(
                record.split == "test" for record in data.inventory_only_records
            ),
            "test_samples_materialized_during_fit": 0,
            "thresholds": None,
            "threshold_source": None,
            "training_peak_memory_bytes": training_peak_memory_bytes,
            "execution_device": canonical_torch_device(device),
            "checkpoint": str(target.relative_to(project_root))
            if target.is_relative_to(project_root)
            else target.name,
            "training_duration_seconds": time.perf_counter() - training_started,
        }
        if model_name == "padim" and model.diagnostics_enabled:
            training_metadata["padim_diagnostics"] = {
                "fit": cast(Any, model).diagnostics_snapshot(),
                "validation_per_image": [],
            }
        if (
            model_name == "patchcore"
            and isinstance(model, PatchCore)
            and model.diagnostics_enabled
        ):
            training_metadata["patchcore_diagnostics"] = {
                **model.diagnostics_snapshot(),
                "validation_per_image": [],
            }
        if model_name == "patchcore" and model.diagnostics_enabled:
            summary_text = serialize_diagnostic_json(training_metadata)
        elif (
            model_name == "efficientad"
            and isinstance(model, EfficientAD)
            and model.diagnostics_enabled
        ):
            training_metadata["efficientad_diagnostics"] = {
                **model.diagnostics_snapshot(),
                "validation_per_image": [],
            }
            summary_text = serialize_efficientad_diagnostics(training_metadata)
        else:
            summary_text = json.dumps(training_metadata, indent=2, default=str)
        summary_path.write_text(summary_text, encoding="utf-8")
        if (
            model_name == "efficientad"
            and isinstance(model, EfficientAD)
            and model.diagnostics_enabled
        ):
            model.export_diagnostics(target.with_name("efficientad_diagnostics.json"))
            model.export_loss_history(target.with_name("efficientad_loss_history.json"))
        print(f"Saved {model_name} {dataset_name}/{category} checkpoint: {target}")


if __name__ == "__main__":
    main()
