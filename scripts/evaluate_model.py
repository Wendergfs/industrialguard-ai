"""Evaluate fitted checkpoints on unchanged official test records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from industrialguard.data.data_module import IndustrialDataModule
from industrialguard.data.dataset_audit import read_config
from industrialguard.data.governance import require_readiness_for_targets
from industrialguard.data.governance_enforcement import (
    authorize_targets,
    sample_ids_for_targets,
)
from industrialguard.data.validation_manifest import create_validated_calibration_input
from industrialguard.evaluation.metrics import aggregate_by_category
from industrialguard.evaluation.runner import evaluate_model
from industrialguard.mlops.provenance import collect_source_provenance
from industrialguard.mlops.reproducibility import (
    canonical_torch_device,
    seed_everything,
)
from industrialguard.models.efficientad import (
    EfficientAD,
    ensure_efficientad_diagnostic_paths_are_new,
    serialize_efficientad_diagnostics,
)
from industrialguard.models.patchcore import serialize_diagnostic_json
from industrialguard.models.registry import create_model


def select_diagnostic_items(
    items: list[dict], policy: str, representative_limit: int = 5
) -> list[dict]:
    """Select lightweight representative rows or all rows for full diagnostics."""
    if policy not in {"representative", "all"}:
        raise ValueError(f"Unknown diagnostic policy: {policy!r}")
    if representative_limit < 1:
        raise ValueError("representative_limit must be positive")
    return items if policy == "all" else items[:representative_limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--checkpoint", help="Use one explicit checkpoint for a single category"
    )
    parser.add_argument("--dataset", choices=("mpdd", "mvtec"))
    parser.add_argument("--category", action="append")
    parser.add_argument("--device")
    parser.add_argument(
        "--limit-per-split",
        type=int,
        help="Smoke-only cap; capped metrics are not benchmark metrics",
    )
    parser.add_argument("--image-size", type=int)
    parser.add_argument(
        "--output-dir", help="Optional run-specific metrics/artifact directory"
    )
    parser.add_argument(
        "--validation-manifest",
        help="CSV manifest for an independent labeled calibration set",
    )
    parser.add_argument(
        "--validation-root",
        help="Root directory for relative paths in --validation-manifest",
    )
    parser.add_argument(
        "--provenance-metadata",
        help="Companion CSV documenting original files and collection provenance",
    )
    parser.add_argument(
        "--threshold-method",
        choices=("normal_quantile", "mad", "f1"),
        help="Calibration strategy; f1 requires independent labeled validation",
    )
    parser.add_argument("--threshold-quantile", type=float)
    parser.add_argument("--mad-multiplier", type=float)
    parser.add_argument(
        "--diagnostic-policy",
        choices=("representative", "all"),
        help="Save lightweight representative maps or diagnostics for every test image",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing evaluation outputs"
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
    parser.add_argument(
        "--governance-usage",
        choices=("benchmark", "final_evaluation"),
        default="final_evaluation",
        help="Explicit execution scope; benchmark runner passes benchmark, standalone evaluation defaults to sealed final evaluation",
    )
    parser.add_argument("--trust-root-registry")
    parser.add_argument("--trust-root-registry-sha256")
    args = parser.parse_args()
    if bool(args.validation_manifest) != bool(args.validation_root):
        parser.error(
            "--validation-manifest and --validation-root must be supplied together"
        )
    if args.provenance_metadata and not args.validation_manifest:
        parser.error("--provenance-metadata requires --validation-manifest")
    config = read_config(args.config)
    threshold_method = args.threshold_method or str(
        config.get("threshold_method", "normal_quantile")
    )
    if threshold_method == "f1" and not args.validation_manifest:
        parser.error(
            "F1 threshold selection requires an independent labeled validation manifest"
        )
    if threshold_method == "f1" and not args.provenance_metadata:
        parser.error("F1 threshold selection requires --provenance-metadata")
    if threshold_method != "f1" and (args.validation_manifest or args.validation_root):
        parser.error(
            "Normal-only calibration uses only the DataModule's "
            "archive/inventory-bound CALIBRATION source; external manifests are not accepted"
        )
    seed_everything(int(config.get("seed", 42)))
    model_name = config["model"]
    dataset_name = args.dataset or config["dataset"]
    categories = args.category or config["categories"]
    try:
        target_scope = {dataset_name: categories}
        evaluation_ids = sample_ids_for_targets(
            args.governance_manifest,
            targets=target_scope,
            usage=args.governance_usage,
        )
        validation_ids = sample_ids_for_targets(
            args.governance_manifest, targets=target_scope, usage="validation"
        )
        training_ids = sample_ids_for_targets(
            args.governance_manifest, targets=target_scope, usage="training"
        )
        calibration_ids = sample_ids_for_targets(
            args.governance_manifest, targets=target_scope, usage="calibration"
        )
        require_readiness_for_targets(
            args.governance_manifest,
            args.governance_registry,
            targets=target_scope,
            sample_ids_by_target=evaluation_ids,
            usage=args.governance_usage,
        )
        require_readiness_for_targets(
            args.governance_manifest,
            args.governance_registry,
            targets=target_scope,
            sample_ids_by_target=validation_ids,
            usage="validation",
        )
        require_readiness_for_targets(
            args.governance_manifest,
            args.governance_registry,
            targets=target_scope,
            sample_ids_by_target=training_ids,
            usage="training",
        )
        require_readiness_for_targets(
            args.governance_manifest,
            args.governance_registry,
            targets=target_scope,
            sample_ids_by_target=calibration_ids,
            usage="calibration",
        )
        authorizations = authorize_targets(
            args.governance_manifest,
            args.governance_registry,
            targets={dataset_name: categories},
            usage=args.governance_usage,
            sample_ids_by_target=evaluation_ids,
            trust_root_registry_path=args.trust_root_registry,
            expected_trust_root_registry_sha256=args.trust_root_registry_sha256,
        )
        calibration_authorizations = authorize_targets(
            args.governance_manifest,
            args.governance_registry,
            targets=target_scope,
            usage="calibration",
            sample_ids_by_target=calibration_ids,
            trust_root_registry_path=args.trust_root_registry,
            expected_trust_root_registry_sha256=args.trust_root_registry_sha256,
        )
        training_authorizations = authorize_targets(
            args.governance_manifest,
            args.governance_registry,
            targets=target_scope,
            usage="training",
            sample_ids_by_target=training_ids,
            trust_root_registry_path=args.trust_root_registry,
            expected_trust_root_registry_sha256=args.trust_root_registry_sha256,
        )
        validation_authorizations = authorize_targets(
            args.governance_manifest,
            args.governance_registry,
            targets=target_scope,
            usage="validation",
            sample_ids_by_target=validation_ids,
            trust_root_registry_path=args.trust_root_registry,
            expected_trust_root_registry_sha256=args.trust_root_registry_sha256,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"Dataset governance gate failed before model/data access: {exc}")
    calibration_provenance_sha256 = None
    if args.checkpoint and len(categories) != 1:
        parser.error("--checkpoint can be used with exactly one --category")
    device_value = args.device or config.get("device", "auto")
    device = torch.device(
        "cuda"
        if device_value == "auto" and torch.cuda.is_available()
        else "cpu"
        if device_value == "auto"
        else device_value
    )
    project_root = Path(__file__).resolve().parents[1]
    checkpoint_root = Path(config.get("checkpoint_dir", "checkpoints"))
    if not checkpoint_root.is_absolute():
        checkpoint_root = project_root / checkpoint_root
    output = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else project_root
        / "reports"
        / "model_development"
        / "results"
        / model_name
        / dataset_name
    )
    output.mkdir(parents=True, exist_ok=True)
    prior_outputs = [output / f"{category}.json" for category in categories]
    prior_outputs.append(output / "summary.json")
    if model_name == "efficientad" and config.get("collect_diagnostics", False):
        prior_outputs.extend(
            output / f"{category}_efficientad_diagnostics.json"
            for category in categories
        )
        prior_outputs.extend(
            output / f"{category}_efficientad_evaluation_snapshot.json"
            for category in categories
        )
    if not args.overwrite and any(path.exists() for path in prior_outputs):
        existing = next(path for path in prior_outputs if path.exists())
        parser.error(
            f"Evaluation output already exists: {existing}. Choose a new --output-dir or pass --overwrite."
        )
    if model_name == "efficientad" and config.get("collect_diagnostics", False):
        diagnostic_outputs = [
            output / f"{category}_efficientad_{suffix}.json"
            for category in categories
            for suffix in ("diagnostics", "evaluation_snapshot")
        ]
        try:
            ensure_efficientad_diagnostic_paths_are_new(diagnostic_outputs)
        except FileExistsError as exc:
            parser.error(str(exc))
    rows = []
    for category in categories:
        kwargs = dict(config.get("hyperparameters", {}))
        if model_name in {"padim", "patchcore"}:
            # Checkpoints already contain the backbone state; avoid weight downloads here.
            kwargs.update(
                backbone_name=config["backbone"],
                pretrained=False,
                seed=int(config.get("seed", 42)),
            )
        if model_name == "padim" and config.get("collect_diagnostics", False):
            kwargs["diagnostics_enabled"] = True
        if model_name == "patchcore" and config.get("collect_diagnostics", False):
            kwargs["diagnostics_enabled"] = True
        if model_name == "efficientad":
            kwargs["teacher_checkpoint"] = config.get("teacher_checkpoint")
            kwargs["diagnostics_enabled"] = bool(
                config.get("collect_diagnostics", False)
            )
        kwargs["device"] = device
        model = create_model(model_name, **kwargs)
        model.model_config.update(
            {
                "dataset": dataset_name,
                "category": category,
                "input_resolution": args.image_size or int(config["image_size"]),
                "seed": int(config.get("seed", 42)),
                "batch_size": int(config["batch_size"]),
                "model_version": "1",
            }
        )
        checkpoint = (
            Path(args.checkpoint)
            if args.checkpoint
            else (checkpoint_root / model_name / dataset_name / category / "model.pt")
        )
        model.load_state(checkpoint, map_location=device)
        model.eval()
        data = IndustrialDataModule(
            dataset_name,
            [category],
            image_size=args.image_size or int(config["image_size"]),
            batch_size=int(config["batch_size"]),
            num_workers=int(config.get("num_workers", 0)),
            seed=int(config.get("seed", 42)),
            validation_fraction=float(config.get("validation_fraction", 0.1)),
            cache_dir=config.get("cache_dir", ".cache/datasets"),
            limit_per_split=args.limit_per_split,
            authorization=authorizations[(dataset_name, category)],
            training_authorization=training_authorizations[(dataset_name, category)],
            validation_authorization=validation_authorizations[
                (dataset_name, category)
            ],
            calibration_authorization=calibration_authorizations[
                (dataset_name, category)
            ],
            evaluation_authorization=authorizations[(dataset_name, category)],
        )
        data.setup()
        calibration_input = None
        calibration_source = None
        if (
            threshold_method == "f1"
            and args.validation_manifest
            and args.validation_root
        ):
            try:
                calibration_input = create_validated_calibration_input(
                    args.validation_manifest,
                    args.provenance_metadata,
                    args.validation_root,
                    categories={category},
                    source_datasets={dataset_name},
                    image_size=args.image_size or int(config["image_size"]),
                    authorization=calibration_authorizations[(dataset_name, category)],
                )
                calibration_input.verify_current()
            except (ValueError, RuntimeError, PermissionError) as exc:
                parser.error(f"Invalid supervised calibration manifest: {exc}")
            calibration_provenance_sha256 = calibration_input.provenance_metadata_sha256
        if threshold_method != "f1":
            try:
                calibration_source = data.calibration_source()
            except (PermissionError, ValueError, OSError) as exc:
                parser.error(f"Invalid archive-backed calibration source: {exc}")
        report = evaluate_model(
            model,
            data,
            device=device,
            threshold_quantile=(
                args.threshold_quantile
                if args.threshold_quantile is not None
                else float(config.get("threshold_quantile", 0.995))
            ),
            threshold_method=threshold_method,
            mad_multiplier=(
                args.mad_multiplier
                if args.mad_multiplier is not None
                else float(config.get("mad_multiplier", 3.5))
            ),
            calibration_source=calibration_source,
            calibration_input=calibration_input,
            provenance=collect_source_provenance(project_root),
        )
        report["governance_decision"] = authorizations[
            (dataset_name, category)
        ].decision_trace()
        if calibration_provenance_sha256:
            report["calibration_provenance_metadata_sha256"] = (
                calibration_provenance_sha256
            )
        report["limited_smoke_run"] = args.limit_per_split is not None
        diagnostic_policy = args.diagnostic_policy or str(
            config.get("diagnostic_policy", "representative")
        )
        report["execution_device"] = canonical_torch_device(device)
        report["diagnostic_policy"] = diagnostic_policy
        _save_outcome_diagnostics(
            model,
            data,
            report,
            category,
            device,
            output / "images",
            policy=diagnostic_policy,
        )
        category_result = report["per_category"][0]
        per_image_payload = {
            "dataset": dataset_name,
            "category": category,
            "rows": category_result["per_image"],
        }
        patchcore_diagnostics = model_name == "patchcore" and bool(
            config.get("collect_diagnostics", False)
        )
        efficientad_diagnostics = (
            model_name == "efficientad"
            and isinstance(model, EfficientAD)
            and bool(config.get("collect_diagnostics", False))
        )
        if patchcore_diagnostics:
            per_image_text = serialize_diagnostic_json(per_image_payload)
            result_text = serialize_diagnostic_json(report)
        elif efficientad_diagnostics:
            per_image_text = serialize_efficientad_diagnostics(per_image_payload)
            result_text = serialize_efficientad_diagnostics(report)
        else:
            per_image_text = json.dumps(per_image_payload, indent=2)
            result_text = json.dumps(report, indent=2, default=str)
        (output / f"{category}_per_image.json").write_text(
            per_image_text, encoding="utf-8"
        )
        (output / f"{category}_selected_thresholds.json").write_text(
            json.dumps(
                {
                    "dataset": dataset_name,
                    "category": category,
                    "method": report["threshold_source"],
                    **report["thresholds_by_category"][category],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        result_path = output / f"{category}.json"
        result_path.write_text(result_text, encoding="utf-8")
        if efficientad_diagnostics and isinstance(model, EfficientAD):
            model.export_diagnostics(
                output / f"{category}_efficientad_diagnostics.json"
            )
            model.export_evaluation_snapshot(
                output / f"{category}_efficientad_evaluation_snapshot.json",
                category_result["per_image"],
                dataset=dataset_name,
                category=category,
                split="test",
            )
        rows.extend(report["per_category"])
        print(f"Saved per-category test metrics: {result_path}")
    summary = {
        "model": model_name,
        "dataset": dataset_name,
        "category_count": len(rows),
        "aggregation": "macro mean across categories; test samples are not pooled",
        "dataset_macro_mean": aggregate_by_category(rows)[dataset_name]["macro_mean"],
        "limited_smoke_run": args.limit_per_split is not None,
        "diagnostic_policy": args.diagnostic_policy
        or str(config.get("diagnostic_policy", "representative")),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def _save_outcome_diagnostics(
    model,
    data,
    report: dict,
    category: str,
    device,
    output: Path,
    limit: int = 5,
    *,
    policy: str = "representative",
) -> None:
    """Save representative diagnostics or every per-image map and overlay."""
    if policy not in {"representative", "all"}:
        raise ValueError(f"Unknown diagnostic policy: {policy!r}")
    if limit < 1:
        raise ValueError("representative diagnostic limit must be positive")
    output.mkdir(parents=True, exist_ok=True)
    dataset = data._datasets["test"]
    sample_indices = {
        f"{record.dataset}:{record.category}:{record.image_path}": index
        for index, record in enumerate(dataset.records)
    }
    row = next(item for item in report["per_category"] if item["category"] == category)
    outcomes: dict[str, list[dict]] = {name: [] for name in ("fp", "fn", "tp", "tn")}
    for item in row["per_image"]:
        outcomes[item["image_outcome"]].append(item)
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    image_threshold = float(row["image_threshold"])
    pixel_threshold = float(row["pixel_threshold"])
    palette: list[int] = []
    for value in range(256):
        palette.extend((value, min(255, value * 2), max(0, 255 - value * 2)))
    palette.extend([0] * (768 - len(palette)))
    model.eval()
    with torch.inference_mode():
        for outcome, items in outcomes.items():
            selected_items = select_diagnostic_items(items, policy, limit)
            for item in selected_items:
                index = sample_indices[item["sample_id"]]
                sample = dataset[index]
                image = sample["image"].unsqueeze(0).to(device)
                prediction = model.predict(image)
                rgb = (
                    (sample["image"].cpu() * std + mean)
                    .clamp(0, 1)
                    .permute(1, 2, 0)
                    .numpy()
                    * 255
                ).astype(np.uint8)
                mask = (sample["mask"][0].numpy() > 0).astype(np.uint8) * 255
                heat = prediction.anomaly_map[0, 0].detach().float().cpu().numpy()
                low, high = float(heat.min()), float(heat.max())
                scaled = (
                    np.zeros_like(heat, dtype=np.uint8)
                    if high <= low
                    else ((heat - low) / (high - low) * 255).astype(np.uint8)
                )
                predicted_mask = (heat >= pixel_threshold).astype(np.uint8) * 255
                overlay = rgb.copy()
                positive = predicted_mask > 0
                overlay[positive] = (
                    0.55 * overlay[positive] + 0.45 * np.array([255, 0, 0])
                ).astype(np.uint8)
                stem = f"{category}_{outcome}_{index:04d}"
                Image.fromarray(rgb).save(output / f"{stem}_image.png")
                Image.fromarray(mask).save(output / f"{stem}_ground_truth.png")
                np.save(output / f"{stem}_raw_map.npy", heat.astype(np.float32))
                Image.fromarray(scaled).save(output / f"{stem}_normalized_map.png")
                heatmap = Image.fromarray(scaled).convert("P")
                heatmap.putpalette(palette)
                heatmap.save(output / f"{stem}_heatmap.png")
                Image.fromarray(predicted_mask).save(
                    output / f"{stem}_predicted_mask.png"
                )
                Image.fromarray(overlay).save(output / f"{stem}_overlay.png")
                (output / f"{stem}_metrics.json").write_text(
                    json.dumps(
                        {
                            **item,
                            "image_threshold": image_threshold,
                            "pixel_threshold": pixel_threshold,
                            "raw_map_min": low,
                            "raw_map_max": high,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )


if __name__ == "__main__":
    main()
