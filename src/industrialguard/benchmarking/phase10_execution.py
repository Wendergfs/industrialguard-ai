"""Official MPDD train/test comparison runner for Phase 10.8.

TEST is used for model comparison and selection; it is not an independent
post-selection estimate. Production governance configuration is unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import statistics
import threading
import time
import uuid
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Self, cast
from zipfile import ZipFile

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader

from industrialguard.data.transforms import evaluation_transform, mask_to_l
from industrialguard.evaluation.metrics import select_threshold
from industrialguard.mlops.provenance import collect_source_provenance

from .metrics import image_metrics, pixel_metrics
from .phase10_dataset import MPDD_CATEGORIES, inventory_mpdd_archive
from .phase10_runner import (
    _construct_model,
    _load_config,
    _resnet_weight_file,
    _resolve_device,
)
from .phase10_scope import (
    Phase10ArchiveDataset,
    bind_phase10_loader,
    issue_phase10_scope,
)

EXPECTED_ARCHIVE_SHA256 = (
    "6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7"
)
SELECTION_RULE = (
    "macro image AUROC, then pixel AUROC, AUPRO, lower latency, smaller checkpoint"
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _PeakRssSampler:
    """Sample process RSS during one model/category run when psutil is present."""

    def __init__(self, interval_seconds: float = 0.05) -> None:
        self.interval_seconds = interval_seconds
        self.peak_bytes: int | None = None
        self._process: Any = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> Self:
        try:
            import psutil
        except ImportError:
            return self
        self._process = psutil.Process()
        self.peak_bytes = int(self._process.memory_info().rss)
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def _sample(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            try:
                current = int(self._process.memory_info().rss)
            except (OSError, RuntimeError):
                return
            self.peak_bytes = max(self.peak_bytes or 0, current)

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            try:
                current = int(self._process.memory_info().rss)
            except (OSError, RuntimeError):
                return
            self.peak_bytes = max(self.peak_bytes or 0, current)


def _validate_payloads(archive_path: Path, inventory: dict[str, Any]):
    by_category: dict[str, list[dict[str, Any]]] = {
        category: [] for category in MPDD_CATEGORIES
    }
    seen_images: dict[str, str] = {}
    with ZipFile(archive_path) as archive:
        for row in inventory["records"]:
            member = str(row["archive_member"])
            image_bytes = archive.read(member)
            image_sha = _sha(image_bytes)
            if image_sha in seen_images:
                raise ValueError(
                    f"Duplicate image payload: {member}, {seen_images[image_sha]}"
                )
            seen_images[image_sha] = member
            with Image.open(BytesIO(image_bytes)) as image:
                image.verify()
            with Image.open(BytesIO(image_bytes)) as image:
                image.convert("RGB").load()
                size = [int(image.width), int(image.height)]
            if min(size) < 1:
                raise ValueError(f"Invalid dimensions for {member}")
            row["image_sha256"], row["image_size"] = image_sha, size
            mask_member = row.get("mask_member")
            if mask_member:
                mask_bytes = archive.read(str(mask_member))
                with Image.open(BytesIO(mask_bytes)) as image:
                    image.verify()
                with Image.open(BytesIO(mask_bytes)) as image:
                    mask = mask_to_l(image)
                    mask.load()
                if list(mask.size) != size:
                    raise ValueError(
                        f"Image/mask dimensions differ: {member}, {mask_member}"
                    )
                # MPDD ground-truth PNGs can contain grayscale antialiasing.
                # Match the project MaskTransform semantics: every non-zero
                # grayscale pixel is foreground, then resize with nearest-neighbor.
                if row["label"] == 1 and mask.getbbox() is None:
                    raise ValueError(f"Empty anomaly mask: {mask_member}")
                row["mask_sha256"], row["mask_size"] = _sha(mask_bytes), size
            elif row["label"] == 1:
                raise ValueError(f"Anomalous sample lacks a mask: {member}")
            else:
                row["mask_sha256"], row["mask_size"] = None, None
            by_category[row["category"]].append(row)
    if _sha_file(archive_path) != inventory["archive"]["sha256"]:
        raise PermissionError("MPDD archive changed during validation")
    inventory["payload_validation"] = {
        "status": "passed",
        "decoded_images": len(inventory["records"]),
        "validated_masks": sum(bool(r["mask_member"]) for r in inventory["records"]),
        "image_mask_geometry_checked": True,
        "mask_semantics": "existing MaskTransform: grayscale non-zero foreground; nearest-neighbor resize; threshold > 0",
        "duplicate_image_content_count": 0,
        "test_decoded_for_integrity": True,
        "test_scores_used_before_benchmark": False,
    }
    content_rows = [
        {
            key: row.get(key)
            for key in (
                "sample_id",
                "category",
                "physical_split",
                "archive_member",
                "label",
                "image_sha256",
                "mask_member",
                "mask_sha256",
                "image_size",
            )
        }
        for row in sorted(inventory["records"], key=lambda item: item["sample_id"])
    ]
    inventory["content_inventory_fingerprint_sha256"] = hashlib.sha256(
        json.dumps(
            {"schema_version": 1, "records": content_rows},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return by_category


def _split_train(rows: list[dict[str, Any]], seed: int, fraction: float):
    normal = sorted(
        (r for r in rows if r["physical_split"] == "train" and r["label"] == 0),
        key=lambda r: r["sample_id"],
    )
    if len(normal) < 2:
        raise ValueError("Category needs at least two normal TRAIN images")
    order = list(range(len(normal)))
    random.Random(seed).shuffle(order)
    n_calibration = max(1, min(len(normal) - 1, round(len(normal) * fraction)))
    calibration_indices = set(order[:n_calibration])
    train: list[dict[str, Any]] = []
    calibration: list[dict[str, Any]] = []
    for index, source in enumerate(normal):
        row = {
            **source,
            "role": "CALIBRATION" if index in calibration_indices else "TRAIN",
        }
        (calibration if index in calibration_indices else train).append(row)
    return train, calibration


def _loader(archive, rows, role, scope, args):
    dataset = Phase10ArchiveDataset(
        archive,
        rows,
        role=role,
        transform=evaluation_transform(args.image_size),
        scope=scope,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=role == "TRAIN",
        num_workers=0,
        generator=torch.Generator(device="cpu").manual_seed(args.seed),
    )
    bind_phase10_loader(loader, scope, role)
    return loader


def _predict(model, loader, scope, role):
    scores, maps, labels, masks, ids, latencies = [], [], [], [], [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            scope.verify_batch(batch, usage_role=role)
            start = time.perf_counter()
            output = model.predict(batch["image"])
            elapsed = 1000 * (time.perf_counter() - start) / len(batch["label"])
            score = output.image_score.detach().float().cpu().reshape(-1).numpy()
            anomaly = output.anomaly_map.detach().float().cpu().numpy()
            if anomaly.ndim == 4 and anomaly.shape[1] == 1:
                anomaly = anomaly[:, 0]
            if anomaly.ndim != 3 or anomaly.shape[-2:] != batch["image"].shape[-2:]:
                raise ValueError("Model anomaly-map output shape is invalid")
            scores.extend(float(x) for x in score)
            maps.extend(np.asarray(x, dtype=np.float32) for x in anomaly)
            labels.extend(int(x) for x in batch["label"].tolist())
            masks.extend(
                np.asarray(x.squeeze().cpu(), dtype=bool) for x in batch["mask"]
            )
            ids.extend(str(x) for x in batch["sample_id"])
            latencies.extend([elapsed] * len(score))
    if len(ids) != len(set(loader.dataset.sample_ids)) or set(ids) != set(
        loader.dataset.sample_ids
    ):
        raise PermissionError(
            f"{role} samples were missing, duplicated, or unauthorized"
        )
    return scores, maps, labels, masks, ids, latencies


def _run_one(name, category, archive, archive_sha, rows, run_dir, args):
    train, calibration = _split_train(rows, args.seed, args.calibration_fraction)
    test = [{**r, "role": "TEST"} for r in rows if r["physical_split"] == "test"]
    if {r["label"] for r in test} != {0, 1}:
        raise ValueError(f"{category} TEST does not contain both labels")
    scope = issue_phase10_scope(
        archive_sha256=archive_sha,
        records_by_role={"TRAIN": train, "CALIBRATION": calibration, "TEST": test},
    )
    train_loader = _loader(archive, train, "TRAIN", scope, args)
    cal_loader = _loader(archive, calibration, "CALIBRATION", scope, args)
    test_loader = _loader(archive, test, "TEST", scope, args)
    config = _load_config(name, args.config_dir, args)
    config["pretrained"] = True
    device = _resolve_device(args.device)
    model = _construct_model(name, config, device, teacher=None)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    model.fit(
        train_loader,
        cal_loader,
        authorization=scope,
        validation_authorization=scope,
    )
    fit_seconds = time.perf_counter() - started
    cal_scores, cal_maps, cal_labels, _, _, _ = _predict(
        model, cal_loader, scope, "CALIBRATION"
    )
    if not cal_scores or any(label != 0 for label in cal_labels):
        raise PermissionError("Calibration must contain normal samples only")
    image_threshold = float(
        select_threshold(
            cal_labels,
            cal_scores,
            method="normal_quantile",
            quantile=args.threshold_quantile,
        )
    )
    finite_maps = [m[np.isfinite(m)] for m in cal_maps]
    finite_maps = [m for m in finite_maps if m.size]
    if not finite_maps:
        raise ValueError("Calibration maps contain no finite scores")
    pixel_threshold = float(
        np.quantile(np.concatenate(finite_maps), args.threshold_quantile)
    )

    scores, maps, labels, masks, ids, latencies = _predict(
        model, test_loader, scope, "TEST"
    )
    image_report = image_metrics(labels, scores, image_threshold)
    pixel_report = pixel_metrics(masks, maps, pixel_threshold)
    checkpoint_dir = run_dir / name / category
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = checkpoint_dir / "model.pt"
    model.save_checkpoint(
        checkpoint,
        phase="10.8",
        dataset="mpdd",
        category=category,
        archive_sha256=archive_sha,
        train_sample_ids=[r["sample_id"] for r in train],
        calibration_sample_ids=[r["sample_id"] for r in calibration],
        official_test_model_comparison=True,
        independent_post_selection_test=False,
    )
    result = {
        "model": name,
        "category": category,
        "status": "completed",
        "image": image_report,
        "pixel": pixel_report,
        "thresholds": {
            "image": image_threshold,
            "pixel": pixel_threshold,
            "method": "normal_quantile",
            "quantile": args.threshold_quantile,
            "source_role": "CALIBRATION",
            "calibration_count": len(cal_scores),
        },
        "counts": {
            "train_normal": len(train),
            "calibration_normal": len(calibration),
            "test_normal": labels.count(0),
            "test_anomalous": labels.count(1),
        },
        "performance": {
            "fit_seconds": fit_seconds,
            "median_inference_latency_ms_per_image": statistics.median(latencies),
            "p95_inference_latency_ms_per_image": float(np.quantile(latencies, 0.95)),
            "throughput_images_per_second": 1000 / statistics.mean(latencies),
            "checkpoint_size_bytes": checkpoint.stat().st_size,
            "checkpoint_sha256": _sha_file(checkpoint),
            "cuda_peak_memory_bytes": int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else None,
        },
        "configuration": {
            "seed": args.seed,
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "threshold_quantile": args.threshold_quantile,
            "model_config": model.model_config,
        },
        "dataset_archive_sha256": archive_sha,
        "owner_exploratory_use_accepted": True,
        "legal_clearance_claimed": False,
        "official_test_used_for_comparison": True,
        "independent_post_selection_evaluation": False,
    }
    with (checkpoint_dir / "test_predictions.json").open(
        "x", encoding="utf-8", newline="\n"
    ) as stream:
        json.dump(
            [
                {
                    "sample_id": sample_id,
                    "label": label,
                    "image_score": score,
                    "prediction": int(score >= image_threshold),
                }
                for sample_id, label, score in zip(ids, labels, scores, strict=True)
            ],
            stream,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")
    return result


def _mean(rows, section, key):
    values = [r[section][key] for r in rows if r[section][key] is not None]
    return float(statistics.fmean(values)) if values else None


def _make_split_manifest(by_category, args) -> dict[str, Any]:
    categories: dict[str, Any] = {}
    for category in args.categories:
        train, calibration = _split_train(
            by_category[category], args.seed, args.calibration_fraction
        )
        test = [row for row in by_category[category] if row["physical_split"] == "test"]
        assigned: dict[str, list[dict[str, Any]]] = {}
        for role, rows in (
            ("TRAIN", train),
            ("CALIBRATION", calibration),
            ("TEST", test),
        ):
            assigned[role] = [
                {
                    "sample_id": row["sample_id"],
                    "archive_member": row["archive_member"],
                    "physical_split": row["physical_split"],
                    "label": row["label"],
                    "image_sha256": row["image_sha256"],
                    "mask_member": row.get("mask_member"),
                    "mask_sha256": row.get("mask_sha256"),
                }
                for row in rows
            ]
        categories[category] = assigned
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "algorithm": "sort by sample_id; random.Random(seed).shuffle indices; first round(n*fraction) assigned CALIBRATION; remaining normal TRAIN; official physical test remains TEST",
        "seed": args.seed,
        "calibration_fraction": args.calibration_fraction,
        "test_role": "official MPDD TEST used only for benchmark comparison after thresholds are fixed",
        "categories": categories,
    }
    manifest["split_fingerprint_sha256"] = hashlib.sha256(
        json.dumps(
            manifest,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--accept-owner-exploratory-use", action="store_true", required=True
    )
    parser.add_argument(
        "--archive", type=Path, default=Path("data/raw/mpdd/MPDD (1).zip")
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs/models"))
    parser.add_argument(
        "--output-root", type=Path, default=Path("reports/phase10/phase10_8/runs")
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("padim", "patchcore"),
        default=["padim", "patchcore"],
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=MPDD_CATEGORIES,
        default=list(MPDD_CATEGORIES),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--calibration-fraction", type=float, default=0.1)
    parser.add_argument("--threshold-quantile", type=float, default=0.995)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    if not 0 < args.calibration_fraction < 0.5 or not 0 < args.threshold_quantile < 1:
        parser.error("Calibration fraction and quantile must be in (0, 1)")
    archive = args.archive.resolve(strict=True)
    inventory = cast(dict[str, Any], inventory_mpdd_archive(archive, verify_crc=True))
    if inventory["archive"]["sha256"] != EXPECTED_ARCHIVE_SHA256:
        raise SystemExit("MPDD archive SHA-256 differs from the verified reference")
    by_category = _validate_payloads(archive, inventory)
    archive_sha = str(inventory["archive"]["sha256"])
    run_id = f"phase10-8-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    run_dir = args.output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    split_manifest = _make_split_manifest(by_category, args)
    with (run_dir / "split_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(split_manifest, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    with (run_dir / "dataset_inventory.json").open("x", encoding="utf-8") as stream:
        json.dump(inventory, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    model_configs: dict[str, dict[str, Any]] = {}
    for name in args.models:
        config_path = args.config_dir / f"{name}.yaml"
        config = _load_config(name, args.config_dir, args)
        config["categories"] = list(args.categories)
        config["pretrained"] = True
        model_configs[name] = {
            "source_sha256": _sha_file(config_path),
            "effective_config": config,
        }
    try:
        import psutil

        available_ram = int(psutil.virtual_memory().available)
        total_ram = int(psutil.virtual_memory().total)
    except ImportError:
        available_ram = None
        total_ram = None
    dependency_versions: dict[str, str | None] = {}
    for package in (
        "torch",
        "torchvision",
        "anomalib",
        "numpy",
        "scipy",
        "scikit-learn",
        "Pillow",
        "torchmetrics",
        "psutil",
    ):
        try:
            dependency_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            dependency_versions[package] = None
    pretrained_file, pretrained_sha256 = _resnet_weight_file()
    run_configuration = {
        "schema_version": 1,
        "run_id": run_id,
        "archive_filename": archive.name,
        "archive_sha256": archive_sha,
        "inventory_fingerprint": inventory["inventory_fingerprint"],
        "content_inventory_fingerprint_sha256": inventory[
            "content_inventory_fingerprint_sha256"
        ],
        "split_fingerprint_sha256": split_manifest["split_fingerprint_sha256"],
        "models": model_configs,
        "pretrained_weights": {
            "filename": pretrained_file.name,
            "sha256": pretrained_sha256,
            "identity": "ResNet18_Weights.IMAGENET1K_V1",
        },
        "seed": args.seed,
        "categories": args.categories,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "calibration_fraction": args.calibration_fraction,
        "threshold_quantile": args.threshold_quantile,
        "resolved_device": str(_resolve_device(args.device)),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_model": platform.processor() or None,
            "cpu_count": os.cpu_count(),
            "total_ram_bytes": total_ram,
            "dependency_versions": dependency_versions,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pillow": importlib.metadata.version("pillow"),
            "cuda_available": torch.cuda.is_available(),
            "available_ram_bytes": available_ram,
            "peak_memory_note": "GPU peak allocation is recorded per result when CUDA is available; CPU peak memory is not measured by this runner.",
        },
    }
    run_configuration["run_configuration_fingerprint_sha256"] = hashlib.sha256(
        json.dumps(
            run_configuration,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    with (run_dir / "effective_configuration.json").open(
        "x", encoding="utf-8"
    ) as stream:
        json.dump(run_configuration, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    results, failures = [], []
    for name in args.models:
        for category in args.categories:
            try:
                with _PeakRssSampler() as memory_sampler:
                    result = _run_one(
                        name,
                        category,
                        archive,
                        archive_sha,
                        by_category[category],
                        run_dir,
                        args,
                    )
                result["performance"]["cpu_sampled_peak_process_rss_bytes"] = (
                    memory_sampler.peak_bytes
                )
                result["performance"]["cpu_peak_memory_sampling_interval_ms"] = 50
                result["run_configuration_fingerprint_sha256"] = run_configuration[
                    "run_configuration_fingerprint_sha256"
                ]
                result_path = run_dir / name / category / "results.json"
                with result_path.open("x", encoding="utf-8", newline="\n") as stream:
                    json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False)
                    stream.write("\n")
                results.append(result)
            except Exception as exc:  # noqa: BLE001 - isolate model/category failures
                failures.append(
                    {
                        "model": name,
                        "category": category,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                print(json.dumps(failures[-1]), flush=True)
    if failures:
        with (run_dir / "model_failures.json").open("x", encoding="utf-8") as stream:
            json.dump(failures, stream, sort_keys=True, indent=2, allow_nan=False)
    summaries = {}
    for name in args.models:
        rows = [r for r in results if r["model"] == name]
        if rows:
            summaries[name] = {
                "completed_categories": len(rows),
                "macro_image_auroc": _mean(rows, "image", "auroc"),
                "macro_pixel_auroc": _mean(rows, "pixel", "auroc"),
                "macro_aupro": _mean(rows, "pixel", "aupro"),
                "mean_latency_ms": statistics.fmean(
                    r["performance"]["median_inference_latency_ms_per_image"]
                    for r in rows
                ),
                "mean_checkpoint_size_bytes": statistics.fmean(
                    r["performance"]["checkpoint_size_bytes"] for r in rows
                ),
            }
    selection_ready = len(args.models) >= 2 and set(args.categories) == set(
        MPDD_CATEGORIES
    )
    eligible = [
        n
        for n, s in summaries.items()
        if selection_ready and s["completed_categories"] == len(args.categories)
    ]
    selected = (
        max(
            eligible,
            key=lambda n: (
                summaries[n]["macro_image_auroc"] or float("-inf"),
                summaries[n]["macro_pixel_auroc"] or float("-inf"),
                summaries[n]["macro_aupro"] or float("-inf"),
                -summaries[n]["mean_latency_ms"],
                -summaries[n]["mean_checkpoint_size_bytes"],
            ),
        )
        if eligible
        else None
    )
    provenance = collect_source_provenance(Path.cwd())
    output = {
        "schema_version": 1,
        "phase": "10.8",
        "run_id": run_id,
        "status": "completed"
        if len(results) == len(args.models) * len(args.categories)
        else "partial",
        "dataset": "MPDD",
        "archive_sha256": archive_sha,
        "inventory_fingerprint": inventory["inventory_fingerprint"],
        "content_inventory_fingerprint_sha256": inventory[
            "content_inventory_fingerprint_sha256"
        ],
        "split_fingerprint_sha256": split_manifest["split_fingerprint_sha256"],
        "run_configuration_fingerprint_sha256": run_configuration[
            "run_configuration_fingerprint_sha256"
        ],
        "protocol": {
            "train": "official train/good only; calibration samples excluded from fitting",
            "calibration": "normal-only normal_quantile; thresholds fixed before TEST prediction",
            "test": "official TEST used for model comparison and selection; not independent post-selection evaluation",
            "selection_rule": SELECTION_RULE,
        },
        "effective_configuration": {
            "models": args.models,
            "categories": args.categories,
            "seed": args.seed,
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "calibration_fraction": args.calibration_fraction,
            "threshold_quantile": args.threshold_quantile,
            "device": str(_resolve_device(args.device)),
        },
        "environment": run_configuration["environment"],
        "source_provenance": {
            k: provenance.get(k)
            for k in (
                "source_commit_sha",
                "source_worktree_dirty",
                "runtime_git_available",
            )
        },
        "results": results,
        "model_summaries": summaries,
        "selected_model": selected,
        "selection_basis": (
            "official TEST model-comparison benchmark"
            if selected is not None
            else "none: selection requires at least two models and all six MPDD categories"
        ),
        "failures": failures,
        "efficientad_status": "not run: Teacher checkpoint and ImageNet penalty-image directory unavailable",
    }
    with (run_dir / "benchmark_results.json").open("x", encoding="utf-8") as stream:
        json.dump(output, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    fields = [
        "status",
        "model",
        "category",
        "image_auroc",
        "image_average_precision",
        "image_precision",
        "image_recall",
        "image_f1",
        "pixel_auroc",
        "pixel_average_precision",
        "aupro",
        "pixel_precision",
        "pixel_recall",
        "pixel_dice",
        "pixel_iou",
        "fit_seconds",
        "median_latency_ms_per_image",
        "p95_latency_ms_per_image",
        "throughput_images_per_second",
        "checkpoint_size_bytes",
        "checkpoint_sha256",
        "cpu_sampled_peak_process_rss_bytes",
        "cpu_peak_memory_sampling_interval_ms",
        "cuda_peak_memory_bytes",
        "error",
        "limitation",
    ]
    with (run_dir / "model_comparison.csv").open(
        "x", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "status": r["status"],
                    "model": r["model"],
                    "category": r["category"],
                    "image_auroc": r["image"]["auroc"],
                    "image_average_precision": r["image"]["average_precision"],
                    "image_precision": r["image"]["precision"],
                    "image_recall": r["image"]["recall"],
                    "image_f1": r["image"]["f1"],
                    "pixel_auroc": r["pixel"]["auroc"],
                    "pixel_average_precision": r["pixel"]["average_precision"],
                    "aupro": r["pixel"]["aupro"],
                    "pixel_precision": r["pixel"]["precision"],
                    "pixel_recall": r["pixel"]["recall"],
                    "pixel_dice": r["pixel"]["dice"],
                    "pixel_iou": r["pixel"]["iou"],
                    "fit_seconds": r["performance"]["fit_seconds"],
                    "median_latency_ms_per_image": r["performance"][
                        "median_inference_latency_ms_per_image"
                    ],
                    "p95_latency_ms_per_image": r["performance"][
                        "p95_inference_latency_ms_per_image"
                    ],
                    "throughput_images_per_second": r["performance"][
                        "throughput_images_per_second"
                    ],
                    "checkpoint_size_bytes": r["performance"]["checkpoint_size_bytes"],
                    "checkpoint_sha256": r["performance"]["checkpoint_sha256"],
                    "cpu_sampled_peak_process_rss_bytes": r["performance"][
                        "cpu_sampled_peak_process_rss_bytes"
                    ],
                    "cpu_peak_memory_sampling_interval_ms": r["performance"][
                        "cpu_peak_memory_sampling_interval_ms"
                    ],
                    "cuda_peak_memory_bytes": r["performance"][
                        "cuda_peak_memory_bytes"
                    ],
                }
            )
        for failure in failures:
            writer.writerow(
                {
                    "status": "failed",
                    "model": failure["model"],
                    "category": failure["category"],
                    "error": failure["error"],
                }
            )
        writer.writerow(
            {
                "status": "not_run_missing_resources",
                "model": "efficientad",
                "category": "all",
                "limitation": "Teacher checkpoint and ImageNet penalty-image directory unavailable locally; no downloads were attempted",
            }
        )
    print(
        json.dumps(
            {
                "status": output["status"],
                "run_directory": str(run_dir),
                "selected_model": selected,
                "summaries": summaries,
                "failures": failures,
            },
            indent=2,
            allow_nan=False,
        ),
        flush=True,
    )
    return 0 if output["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
