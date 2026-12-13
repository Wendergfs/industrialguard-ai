"""Run one fixed, explicitly exploratory Phase 11 comparison on MPDD TEST.

Thresholds and model/configuration choices are loaded from the completed
Phase 11 normal-only calibration and Phase 10.8 baseline artifacts. This tool
does not fit or alter any model, threshold, or calibration and refuses to
overwrite its root-level result files.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import statistics
import time
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any, cast
from zipfile import ZipFile

import numpy as np
from PIL import Image

from industrialguard.anomaly.calibration import load_calibration
from industrialguard.api.config import APISettings
from industrialguard.api.inference.base import InferenceInput
from industrialguard.api.inference.torch_provider import (
    MPDD_CATEGORIES,
    Phase11InferenceProvider,
)
from industrialguard.benchmarking.metrics import image_metrics, pixel_metrics
from industrialguard.benchmarking.phase10_dataset import inventory_mpdd_archive
from industrialguard.data.transforms import ImageTransform, MaskTransform
from industrialguard.mlops.provenance import collect_source_provenance

ARCHIVE_SHA256 = "6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7"
PHASE10_RUN_ID = "phase10-8-20261213T150230Z-707415a8"
PHASE10_RUN = Path("reports/phase10/phase10_8/runs") / PHASE10_RUN_ID
CALIBRATION_ROOT = Path("reports/phase11/calibration/v2")
SCALES = {"single": (1.0,), "multiscale": (0.85, 1.0, 1.15)}
CONFIGURATIONS = (
    ("padim", "single"),
    ("patchcore", "single"),
    ("ensemble", "single"),
    ("padim", "multiscale"),
    ("patchcore", "multiscale"),
    ("ensemble", "multiscale"),
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _load_split(
    path: Path, inventory: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    split = json.loads(path.read_text(encoding="utf-8"))
    claimed = split.get("split_fingerprint_sha256")
    unsigned = {
        key: value for key, value in split.items() if key != "split_fingerprint_sha256"
    }
    if claimed != _canonical_digest(unsigned):
        raise ValueError("Phase 10 split manifest fingerprint mismatch")
    if split.get("seed") != 42:
        raise ValueError("Unexpected Phase 10 split seed")
    actual_by_id = {row["sample_id"]: row for row in inventory["records"]}
    test_by_category: dict[str, list[dict[str, Any]]] = {}
    for category in MPDD_CATEGORIES:
        rows = split.get("categories", {}).get(category, {}).get("TEST")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Missing TEST membership for {category}")
        expected_test_ids = {
            row["sample_id"]
            for row in inventory["records"]
            if row["category"] == category and row["physical_split"] == "test"
        }
        seen: set[str] = set()
        checked: list[dict[str, Any]] = []
        for row in rows:
            sample_id = row.get("sample_id")
            actual = actual_by_id.get(sample_id)
            if (
                not isinstance(sample_id, str)
                or sample_id in seen
                or actual is None
                or actual["category"] != category
                or actual["physical_split"] != "test"
                or row.get("physical_split") != "test"
                or actual["archive_member"] != row.get("archive_member")
                or actual["label"] != row.get("label")
                or actual.get("mask_member") != row.get("mask_member")
            ):
                raise ValueError(f"Invalid or duplicated TEST membership in {category}")
            seen.add(sample_id)
            checked.append(row)
        if {int(row["label"]) for row in checked} != {0, 1}:
            raise ValueError(f"TEST needs both image labels for {category}")
        if seen != expected_test_ids:
            raise ValueError(
                f"Split manifest does not bind every official TEST image in {category}"
            )
        test_by_category[category] = checked
    return test_by_category


def _read_sample(
    archive: ZipFile,
    row: dict[str, Any],
    category: str,
    image_transform: ImageTransform,
    mask_transform: MaskTransform,
) -> tuple[InferenceInput, np.ndarray]:
    image_bytes = archive.read(row["archive_member"])
    if _sha256(image_bytes) != row["image_sha256"]:
        raise ValueError(
            f"Image hash mismatch for authorized TEST sample {row['sample_id']}"
        )
    with Image.open(BytesIO(image_bytes)) as source:
        source.verify()
    with Image.open(BytesIO(image_bytes)) as source:
        rgb = source.convert("RGB")
        image_tensor = image_transform(rgb)
    if row["label"]:
        mask_bytes = archive.read(row["mask_member"])
        if _sha256(mask_bytes) != row["mask_sha256"]:
            raise ValueError(
                f"Mask hash mismatch for authorized TEST sample {row['sample_id']}"
            )
        with Image.open(BytesIO(mask_bytes)) as source:
            source.verify()
        with Image.open(BytesIO(mask_bytes)) as source:
            mask = mask_transform(source).squeeze(0).bool().numpy()
    else:
        if row.get("mask_member") is not None or row.get("mask_sha256") is not None:
            raise ValueError("Normal TEST record unexpectedly references a defect mask")
        mask = np.zeros((256, 256), dtype=bool)
    pixels = image_tensor.permute(1, 2, 0).contiguous().numpy()
    return (
        InferenceInput(
            pixels=pixels,
            width=256,
            height=256,
            metadata={
                "category": category,
                "sample_id": str(row["sample_id"]),
            },
        ),
        mask,
    )


def _macro(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def _evaluate_configuration(
    model_kind: str,
    profile: str,
    test_by_category: dict[str, list[dict[str, Any]]],
    archive_path: Path,
    artifact_root: Path,
    ensemble_config: Path,
) -> list[dict[str, Any]]:
    settings = APISettings(
        inference_provider=model_kind,
        image_size=256,
        phase11_artifact_root=artifact_root,
        phase11_calibration_root=CALIBRATION_ROOT,
        phase11_ensemble_config=ensemble_config,
        phase11_scales=SCALES[profile],
        phase11_max_loaded_models=2,
    )
    provider = Phase11InferenceProvider(settings, model_kind=model_kind)
    if not provider.is_available():
        raise RuntimeError(f"Phase 11 provider unavailable: {model_kind}/{profile}")
    image_transform = ImageTransform(256, normalize=False)
    mask_transform = MaskTransform(256)
    scale_key = "single" if profile == "single" else "multiscale_0p85_1_1p15"
    category_results: list[dict[str, Any]] = []
    with ZipFile(archive_path) as archive:
        for category in MPDD_CATEGORIES:
            rows = test_by_category[category]
            scores: list[float] = []
            maps: list[np.ndarray] = []
            masks: list[np.ndarray] = []
            labels: list[int] = []
            sample_records: list[dict[str, Any]] = []
            latencies: list[float] = []
            for row in rows:
                input_image, mask = _read_sample(
                    archive, row, category, image_transform, mask_transform
                )
                prediction = provider.predict(input_image)
                if prediction.synthetic or prediction.anomaly_map is None:
                    raise ValueError("Real provider did not return a real anomaly map")
                anomaly_map = np.asarray(prediction.anomaly_map, dtype=np.float32)
                if (
                    anomaly_map.shape != (256, 256)
                    or not np.isfinite(anomaly_map).all()
                ):
                    raise ValueError(
                        f"Invalid Phase 11 anomaly map for {row['sample_id']}"
                    )
                scores.append(prediction.anomaly_score)
                maps.append(anomaly_map)
                masks.append(mask)
                labels.append(int(row["label"]))
                latencies.append(prediction.inference_time_ms)
                sample_records.append(
                    {
                        "sample_id": row["sample_id"],
                        "image_sha256": row["image_sha256"],
                        "mask_sha256": row.get("mask_sha256"),
                        "label": int(row["label"]),
                        "image_score": prediction.anomaly_score,
                        "image_prediction": int(prediction.is_anomaly),
                    }
                )
            calibration_model = "ensemble" if model_kind == "ensemble" else model_kind
            calibration = load_calibration(
                CALIBRATION_ROOT / scale_key / calibration_model / f"{category}.json"
            )
            calibration_path = (
                CALIBRATION_ROOT / scale_key / calibration_model / f"{category}.json"
            )
            checkpoint_hashes: dict[str, str] = {}
            checkpoint_sizes: dict[str, int] = {}
            model_configs: dict[str, dict[str, Any]] = {}
            checkpoint_models = (
                ("padim", "patchcore") if model_kind == "ensemble" else (model_kind,)
            )
            for checkpoint_model in checkpoint_models:
                result_path = (
                    artifact_root / checkpoint_model / category / "results.json"
                )
                model_result = json.loads(result_path.read_text(encoding="utf-8"))
                checkpoint_path = (
                    artifact_root / checkpoint_model / category / "model.pt"
                )
                expected_hash = model_result.get("performance", {}).get(
                    "checkpoint_sha256"
                )
                if (
                    not isinstance(expected_hash, str)
                    or _sha256_file(checkpoint_path) != expected_hash
                ):
                    raise ValueError(
                        f"Checkpoint identity changed for {checkpoint_model}/{category}"
                    )
                checkpoint_hashes[checkpoint_model] = expected_hash
                checkpoint_sizes[checkpoint_model] = checkpoint_path.stat().st_size
                model_configs[checkpoint_model] = model_result["configuration"][
                    "model_config"
                ]
            image_report = image_metrics(
                labels, scores, calibration.image_threshold_normalized
            )
            pixel_report = pixel_metrics(
                masks, maps, calibration.pixel_threshold_normalized
            )
            warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
            category_results.append(
                {
                    "model": model_kind,
                    "profile": profile,
                    "category": category,
                    "image": image_report,
                    "pixel": pixel_report,
                    "thresholds": {
                        "image_normalized": calibration.image_threshold_normalized,
                        "pixel_normalized": calibration.pixel_threshold_normalized,
                        "method": "normal-only robust calibration with q=0.995 threshold",
                        "source_role": "CALIBRATION",
                        "calibration_count": calibration.sample_count,
                        "calibration_sha256": _sha256_file(calibration_path),
                    },
                    "checkpoint_sha256": checkpoint_hashes,
                    "checkpoint_size_bytes": checkpoint_sizes,
                    "model_configs": model_configs,
                    "counts": {
                        "test_images": len(rows),
                        "normal": labels.count(0),
                        "anomalous": labels.count(1),
                        "test_masks_used_for_metrics": labels.count(1),
                    },
                    "performance": {
                        "median_warm_provider_latency_ms": statistics.median(
                            warm_latencies
                        ),
                        "p95_warm_provider_latency_ms": float(
                            np.quantile(warm_latencies, 0.95)
                        ),
                        "cold_first_call_latency_ms_included_separately": latencies[0],
                    },
                    "sample_predictions": sample_records,
                }
            )
            del scores, maps, masks, labels, sample_records
    return category_results


def _historical_baseline() -> list[dict[str, Any]]:
    baseline: list[dict[str, Any]] = []
    for model in ("padim", "patchcore"):
        for category in MPDD_CATEGORIES:
            path = PHASE10_RUN / model / category / "results.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            if (
                result.get("status") != "completed"
                or result.get("official_test_used_for_comparison") is not True
            ):
                raise ValueError(
                    f"Invalid historical Phase 10 baseline metadata: {path}"
                )
            baseline.append(
                {
                    "model": model,
                    "category": category,
                    "image": result["image"],
                    "pixel": result["pixel"],
                    "thresholds": result["thresholds"],
                    "performance": result["performance"],
                    "source": PHASE10_RUN_ID,
                    "independent_evaluation": False,
                }
            )
    return baseline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--accept-owner-exploratory-use", action="store_true", required=True
    )
    parser.add_argument(
        "--archive", type=Path, default=Path("data/raw/mpdd/MPDD (1).zip")
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("reports/phase11/phase11_comparison.json"),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("reports/phase11/phase11_comparison.csv"),
    )
    parser.add_argument("--artifact-root", type=Path, default=PHASE10_RUN)
    parser.add_argument(
        "--ensemble-config",
        type=Path,
        default=Path("configs/inference/phase11_ensemble.json"),
    )
    args = parser.parse_args()
    if args.output_json.exists() or args.output_csv.exists():
        raise FileExistsError(
            "Refusing to overwrite existing Phase 11 comparison output"
        )
    source_provenance = collect_source_provenance(Path(__file__).resolve().parents[1])
    archive_path = args.archive.resolve(strict=True)
    inventory = cast(
        dict[str, Any], inventory_mpdd_archive(archive_path, verify_crc=True)
    )
    if inventory["archive"]["sha256"] != ARCHIVE_SHA256:
        raise PermissionError(
            "MPDD archive SHA-256 differs from the verified Phase 10.8 archive"
        )
    split_path = PHASE10_RUN / "split_manifest.json"
    test_by_category = _load_split(split_path, inventory)
    calibration_index = json.loads(
        (CALIBRATION_ROOT / "phase11_calibration_index.json").read_text(
            encoding="utf-8"
        )
    )
    prior_inventory = json.loads(
        (PHASE10_RUN / "dataset_inventory.json").read_text(encoding="utf-8")
    )
    if (
        calibration_index.get("archive_sha256") != ARCHIVE_SHA256
        or calibration_index.get("test_accessed") is not False
        or calibration_index.get("split_fingerprint_sha256")
        != json.loads(split_path.read_text(encoding="utf-8"))[
            "split_fingerprint_sha256"
        ]
        or prior_inventory.get("archive", {}).get("sha256") != ARCHIVE_SHA256
        or calibration_index.get("content_inventory_fingerprint_sha256")
        != prior_inventory.get("content_inventory_fingerprint_sha256")
    ):
        raise PermissionError(
            "Normal-only calibration provenance does not match this fixed test protocol"
        )
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    for model_kind, profile in CONFIGURATIONS:
        print(
            f"Evaluating fixed Phase 11 configuration: {model_kind}/{profile}",
            flush=True,
        )
        results.extend(
            _evaluate_configuration(
                model_kind,
                profile,
                test_by_category,
                archive_path,
                args.artifact_root,
                args.ensemble_config,
            )
        )
    for result in results:
        image_rows = [
            row["image"]
            for row in results
            if row["model"] == result["model"] and row["profile"] == result["profile"]
        ]
        pixel_rows = [
            row["pixel"]
            for row in results
            if row["model"] == result["model"] and row["profile"] == result["profile"]
        ]
        result["macro"] = {
            "image_auroc": _macro(image_rows, "auroc"),
            "image_average_precision": _macro(image_rows, "average_precision"),
            "pixel_auroc": _macro(pixel_rows, "auroc"),
            "pixel_average_precision": _macro(pixel_rows, "average_precision"),
            "aupro": _macro(pixel_rows, "aupro"),
            "dice": _macro(pixel_rows, "dice"),
            "iou": _macro(pixel_rows, "iou"),
            "mean_category_median_latency_ms": float(
                np.mean(
                    [
                        row["performance"]["median_warm_provider_latency_ms"]
                        for row in results
                        if row["model"] == result["model"]
                        and row["profile"] == result["profile"]
                    ]
                )
            ),
        }
    run_id = f"phase11-exploratory-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    effective_configuration = {
        "dataset": "MPDD",
        "archive_sha256": ARCHIVE_SHA256,
        "inventory_fingerprint": inventory["inventory_fingerprint"],
        "content_inventory_fingerprint_sha256": calibration_index[
            "content_inventory_fingerprint_sha256"
        ],
        "split_fingerprint_sha256": json.loads(split_path.read_text(encoding="utf-8"))[
            "split_fingerprint_sha256"
        ],
        "categories": list(MPDD_CATEGORIES),
        "profiles": {key: list(value) for key, value in SCALES.items()},
        "configurations": [list(item) for item in CONFIGURATIONS],
        "ensemble_config_sha256": _sha256_file(args.ensemble_config),
        "calibration_index_sha256": _sha256_file(
            CALIBRATION_ROOT / "phase11_calibration_index.json"
        ),
        "calibration_artifact_sha256": {
            path.relative_to(CALIBRATION_ROOT).as_posix(): _sha256_file(path)
            for path in sorted(CALIBRATION_ROOT.rglob("*.json"))
            if path.name != "phase11_calibration_index.json"
        },
        "model_config_fingerprints_sha256": {
            f"{model}/{category}": _canonical_digest(
                json.loads(
                    (PHASE10_RUN / model / category / "results.json").read_text(
                        encoding="utf-8"
                    )
                )["configuration"]["model_config"]
            )
            for model in ("padim", "patchcore")
            for category in MPDD_CATEGORIES
        },
        "image_size": 256,
        "device": "cpu",
        "threshold_quantile": calibration_index["threshold_quantile"],
        "threshold_source": "normal-only CALIBRATION",
        "phase10_baseline_run_id": PHASE10_RUN_ID,
    }
    payload = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "completed",
        "designation": "EXPLORATORY — official TEST was previously used for Phase 10.8 model selection; not independent validation",
        "owner_exploratory_use_accepted": True,
        "legal_clearance_claimed": False,
        "commercial_use_authorized": False,
        "dataset": "MPDD",
        "archive_sha256": ARCHIVE_SHA256,
        "inventory_fingerprint": inventory["inventory_fingerprint"],
        "content_inventory_fingerprint_sha256": calibration_index[
            "content_inventory_fingerprint_sha256"
        ],
        "split_fingerprint_sha256": json.loads(split_path.read_text(encoding="utf-8"))[
            "split_fingerprint_sha256"
        ],
        "test_role": "official TEST; accessed only after all normal-only calibrations were fixed",
        "test_selection_or_threshold_tuning": False,
        "calibration": {
            "root": "reports/phase11/calibration/v2",
            "normal_only": True,
            "quantile": calibration_index["threshold_quantile"],
            "test_accessed_during_calibration": False,
            "small_category_warning": "metal_plate uses five normal calibration samples",
        },
        "configuration": {
            "fixed_profiles": {key: list(value) for key, value in SCALES.items()},
            "ensemble_weights": json.loads(
                args.ensemble_config.read_text(encoding="utf-8")
            ),
            "category_order": list(MPDD_CATEGORIES),
            "device": "cpu",
            "preprocessing": "project ImageTransform bilinear 256x256, RGB [0,1], then ImageNet normalization in real provider; mask nearest-neighbor binary",
            "phase10_baseline_run_id": PHASE10_RUN_ID,
        },
        "effective_configuration": effective_configuration,
        "effective_configuration_fingerprint_sha256": _canonical_digest(
            effective_configuration
        ),
        "source_provenance": source_provenance,
        "source_snapshot_note": "Git commit and dirty state captured at comparison start; no package archive was used.",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": importlib.metadata.version("torch"),
            "torchvision": importlib.metadata.version("torchvision"),
            "numpy": np.__version__,
            "pillow": importlib.metadata.version("pillow"),
            "device": "cpu",
            "peak_memory_bytes": None,
            "peak_memory_note": "Not sampled by this evaluator.",
        },
        "runtime_seconds": time.perf_counter() - started,
        "historical_phase10_baseline": _historical_baseline(),
        "phase11_results": results,
    }
    payload["run_configuration_fingerprint_sha256"] = payload[
        "effective_configuration_fingerprint_sha256"
    ]
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    csv_rows: list[dict[str, Any]] = []
    for row in results:
        csv_rows.append(
            {
                "model": row["model"],
                "profile": row["profile"],
                "category": row["category"],
                "test_images": row["counts"]["test_images"],
                "image_auroc": row["image"]["auroc"],
                "image_average_precision": row["image"]["average_precision"],
                "pixel_auroc": row["pixel"]["auroc"],
                "pixel_average_precision": row["pixel"]["average_precision"],
                "aupro": row["pixel"]["aupro"],
                "dice": row["pixel"]["dice"],
                "iou": row["pixel"]["iou"],
                "image_threshold": row["thresholds"]["image_normalized"],
                "pixel_threshold": row["thresholds"]["pixel_normalized"],
                "warm_median_latency_ms": row["performance"][
                    "median_warm_provider_latency_ms"
                ],
                "cold_first_call_latency_ms": row["performance"][
                    "cold_first_call_latency_ms_included_separately"
                ],
            }
        )
    fields = list(csv_rows[0])
    with args.output_csv.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Completed {run_id}: {len(results)} category/configuration records")
    print(f"Results: {args.output_json} and {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
