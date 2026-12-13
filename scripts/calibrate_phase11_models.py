"""Fit Phase 11 score calibrations from the frozen normal-only CALIBRATION split.

This script performs inference only on normal samples whose physical archive
members are under MPDD/<category>/train/good. It never reads physical TEST
members and refuses to overwrite an existing calibration version.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from industrialguard.anomaly.calibration import fit_score_calibration, save_calibration
from industrialguard.anomaly.postprocessing import fuse_maps, predict_multiscale
from industrialguard.benchmarking.phase10_dataset import MPDD_CATEGORIES
from industrialguard.data.transforms import ImageTransform
from industrialguard.models.padim import PaDiM
from industrialguard.models.patchcore import PatchCore

EXPECTED_ARCHIVE_SHA256 = (
    "6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7"
)
DEFAULT_RUN = Path("reports/phase10/phase10_8/runs/phase10-8-20261213T150230Z-707415a8")
PROFILES = {"single": (1.0,), "multiscale_0p85_1_1p15": (0.85, 1.0, 1.15)}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_model(model_name: str, category: str, run_root: Path, device: torch.device):
    result_path = run_root / model_name / category / "results.json"
    checkpoint_path = run_root / model_name / category / "model.pt"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    expected = result.get("performance", {}).get("checkpoint_sha256")
    if result.get("status") != "completed" or result.get("category") != category:
        raise ValueError(
            f"Incomplete Phase 10 result metadata for {model_name}/{category}"
        )
    if not isinstance(expected, str) or _sha256_file(checkpoint_path) != expected:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {model_name}/{category}")
    config = result["configuration"]["model_config"]
    model: Any
    if model_name == "padim":
        model = PaDiM(
            backbone_name=str(config["backbone"]),
            pretrained=False,
            feature_dim=int(config["feature_dim"]),
            covariance_epsilon=float(config["covariance_epsilon"]),
            patch_batch_size=int(config["patch_batch_size"]),
            smoothing_sigma=float(config["smoothing_sigma"]),
            seed=int(config["seed"]),
            device=device,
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
            device=device,
        )
    model.load_state(checkpoint_path, map_location=device)
    model.eval()
    return model


def _calibration_samples(
    split_manifest: dict[str, Any], category: str
) -> list[dict[str, Any]]:
    rows = split_manifest.get("categories", {}).get(category, {}).get("CALIBRATION")
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError(f"No usable normal CALIBRATION records for {category}")
    if any(
        row.get("label") != 0
        or row.get("physical_split") != "train"
        or not str(row.get("archive_member", "")).startswith(
            f"MPDD/{category}/train/good/"
        )
        for row in rows
    ):
        raise PermissionError(
            f"Calibration role contains a non-normal or non-train record: {category}"
        )
    ids = [row.get("sample_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(
        set(ids)
    ):
        raise ValueError(f"Calibration IDs are invalid or duplicated: {category}")
    return rows


def _predict_calibration(
    archive: ZipFile,
    model: Any,
    rows: list[dict[str, Any]],
    transform: ImageTransform,
    scales: tuple[float, ...],
    device: torch.device,
) -> tuple[list[str], list[float], list[np.ndarray]]:
    sample_ids: list[str] = []
    scores: list[float] = []
    maps: list[np.ndarray] = []
    with torch.inference_mode():
        for row in rows:
            reference = str(row["archive_member"])
            payload = archive.read(reference)
            if hashlib.sha256(payload).hexdigest() != row["image_sha256"]:
                raise PermissionError(f"Calibration payload hash mismatch: {reference}")
            with Image.open(BytesIO(payload)) as image:
                image.load()
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            output = predict_multiscale(model, tensor, scales=scales)
            score = float(output.image_score[0].detach().cpu())
            anomaly_map = output.anomaly_map[0, 0].detach().float().cpu().numpy()
            if not np.isfinite(score) or not np.isfinite(anomaly_map).all():
                raise ValueError(f"Non-finite calibration output: {reference}")
            sample_ids.append(str(row["sample_id"]))
            scores.append(score)
            maps.append(np.asarray(anomaly_map, dtype=np.float32))
    return sample_ids, scores, maps


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=Path("data/raw/mpdd/MPDD (1).zip")
    )
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/phase11/calibration/v2")
    )
    parser.add_argument("--threshold-quantile", type=float, default=0.995)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not 0 < args.threshold_quantile < 1 or args.image_size < 1:
        raise SystemExit("Quantile must be in (0,1) and image size positive")
    archive_path = args.archive.resolve(strict=True)
    if _sha256_file(archive_path) != EXPECTED_ARCHIVE_SHA256:
        raise SystemExit(
            "MPDD archive digest does not match the Phase 10.8 verified archive"
        )
    run_root = args.run_root.resolve(strict=True)
    effective = json.loads(
        (run_root / "effective_configuration.json").read_text(encoding="utf-8")
    )
    split_manifest = json.loads(
        (run_root / "split_manifest.json").read_text(encoding="utf-8")
    )
    archive_sha = effective.get("archive_sha256")
    split_fp = split_manifest.get("split_fingerprint_sha256")
    inventory_fp = effective.get("content_inventory_fingerprint_sha256")
    if archive_sha != EXPECTED_ARCHIVE_SHA256 or not all(
        isinstance(v, str) and len(v) == 64 for v in (split_fp, inventory_fp)
    ):
        raise ValueError("Phase 10.8 run provenance is incomplete or mismatched")
    unsigned_split = dict(split_manifest)
    unsigned_split.pop("split_fingerprint_sha256", None)
    calculated_split_fp = hashlib.sha256(
        json.dumps(
            unsigned_split,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    if calculated_split_fp != split_fp:
        raise ValueError(
            "Frozen split-manifest fingerprint does not match effective configuration"
        )
    out_root = args.output_dir
    out_root.mkdir(parents=True, exist_ok=False)
    fusion_config_path = Path("configs/inference/phase11_ensemble.json").resolve(
        strict=True
    )
    fusion_config = json.loads(fusion_config_path.read_text(encoding="utf-8"))
    default_weights = fusion_config.get("default_weights", fusion_config.get("weights"))
    category_weights = fusion_config.get("category_weights", {})
    if not isinstance(default_weights, dict) or not isinstance(category_weights, dict):
        raise TypeError("Ensemble config must define default and category weights")
    fusion_config_sha256 = _sha256_file(fusion_config_path)
    transform = ImageTransform(args.image_size, normalize=True)
    device = torch.device(args.device)
    index: dict[str, Any] = {
        "schema_version": 1,
        "phase": "11",
        "dataset": "MPDD",
        "archive_sha256": archive_sha,
        "content_inventory_fingerprint_sha256": inventory_fp,
        "split_fingerprint_sha256": split_fp,
        "source_run_id": effective.get("run_id"),
        "calibration_role": "CALIBRATION",
        "calibration_source": "normal-only physical MPDD TRAIN/good samples only",
        "test_accessed": False,
        "threshold_quantile": args.threshold_quantile,
        "image_size": args.image_size,
        "profiles": {},
        "categories": {},
    }
    with ZipFile(archive_path) as archive:
        for category in MPDD_CATEGORIES:
            rows = _calibration_samples(split_manifest, category)
            index["categories"][category] = {
                "sample_count": len(rows),
                "sample_count_warning": (
                    "only five normal calibration samples; high sampling uncertainty"
                    if len(rows) < 10
                    else None
                ),
                "sample_ids_sha256": hashlib.sha256(
                    json.dumps(
                        sorted(row["sample_id"] for row in rows), separators=(",", ":")
                    ).encode()
                ).hexdigest(),
                "normal_only": True,
                "physical_split": "train",
                "ensemble_weights_by_profile": {},
            }
            for profile_name, scales in PROFILES.items():
                profile_dir = out_root / profile_name
                profile_dir.mkdir(parents=True, exist_ok=True)
                outputs: dict[
                    str, tuple[list[str], list[float], list[np.ndarray], str]
                ] = {}
                for model_name in ("padim", "patchcore"):
                    model = _load_model(model_name, category, run_root, device)
                    ids, scores, maps = _predict_calibration(
                        archive, model, rows, transform, scales, device
                    )
                    calibration = fit_score_calibration(
                        model_name=model_name,
                        category=category,
                        image_scores=scores,
                        anomaly_maps=maps,
                        sample_ids=ids,
                        quantile=args.threshold_quantile,
                        dataset_fingerprint=inventory_fp,
                        archive_sha256=archive_sha,
                        inference_scales=scales,
                    )
                    path = profile_dir / model_name / f"{category}.json"
                    save_calibration(calibration, path)
                    outputs[model_name] = (ids, scores, maps, _sha256_file(path))
                    del model
                    gc.collect()
                padim_cal = fit_score_calibration(
                    model_name="padim",
                    category=category,
                    image_scores=outputs["padim"][1],
                    anomaly_maps=outputs["padim"][2],
                    sample_ids=outputs["padim"][0],
                    quantile=args.threshold_quantile,
                    dataset_fingerprint=inventory_fp,
                    archive_sha256=archive_sha,
                    inference_scales=scales,
                )
                patchcore_cal = fit_score_calibration(
                    model_name="patchcore",
                    category=category,
                    image_scores=outputs["patchcore"][1],
                    anomaly_maps=outputs["patchcore"][2],
                    sample_ids=outputs["patchcore"][0],
                    quantile=args.threshold_quantile,
                    dataset_fingerprint=inventory_fp,
                    archive_sha256=archive_sha,
                    inference_scales=scales,
                )
                selected_weights = category_weights.get(category, default_weights)
                weights = (
                    float(selected_weights.get("padim", -1)),
                    float(selected_weights.get("patchcore", -1)),
                )
                if (
                    any(value < 0 or not np.isfinite(value) for value in weights)
                    or sum(weights) <= 0
                ):
                    raise ValueError(
                        f"Invalid configured ensemble weights for {category}"
                    )
                ensemble_maps = [
                    fuse_maps(
                        (
                            padim_cal.normalize_map(left),
                            patchcore_cal.normalize_map(right),
                        ),
                        weights,
                    )
                    for left, right in zip(
                        outputs["padim"][2], outputs["patchcore"][2], strict=True
                    )
                ]
                ensemble_scores = [float(np.max(value)) for value in ensemble_maps]
                ensemble = fit_score_calibration(
                    model_name="ensemble",
                    category=category,
                    image_scores=ensemble_scores,
                    anomaly_maps=ensemble_maps,
                    sample_ids=outputs["padim"][0],
                    quantile=args.threshold_quantile,
                    dataset_fingerprint=inventory_fp,
                    archive_sha256=archive_sha,
                    inference_scales=scales,
                    source_calibration_sha256=(
                        outputs["padim"][3],
                        outputs["patchcore"][3],
                    ),
                    fusion_config_sha256=fusion_config_sha256,
                )
                save_calibration(
                    ensemble, profile_dir / "ensemble" / f"{category}.json"
                )
                index["profiles"][profile_name] = {
                    "scales": list(scales),
                    "multi_scale": len(scales) > 1,
                    "fusion_config_sha256": fusion_config_sha256,
                }
                index["categories"][category]["ensemble_weights_by_profile"][
                    profile_name
                ] = {"padim": weights[0], "patchcore": weights[1]}
                print(
                    f"calibrated {category} / {profile_name}: {len(rows)} normal samples"
                )
    index_path = out_root / "phase11_calibration_index.json"
    with index_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(index, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
