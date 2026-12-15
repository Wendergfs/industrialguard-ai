"""Deterministic, synthetic-only DVC pipeline for a small PaDiM experiment.

All pipeline inputs and outputs live under ``.cache/phase2_synthetic``. This
pipeline never discovers or opens MPDD/MVTec archives or project dataset roots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from industrialguard.benchmarking.engine import (
    SyntheticBenchmarkRunner,
    SyntheticSample,
)
from industrialguard.benchmarking.synthetic_scope import (
    SyntheticExperimentScope,
    tensor_sha256,
)
from industrialguard.data.transforms import PairedTransform, mask_to_l
from industrialguard.models.padim import PaDiM

GENERATOR_ID = "industrialguard.phase2.synthetic.v1"
SYNTHETIC_ID = "synthetic-phase2-industrial-v1"
ROOT_RELATIVE = Path(".cache/phase2_synthetic")


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path.name}")
    return value


def _draw_sample(
    seed: int, size: int, defect: str | None
) -> tuple[Image.Image, Image.Image]:
    """Create a geometric synthetic component; no source imagery is used."""
    rng = np.random.default_rng(seed)
    # Encode deterministic surface variation so low-resolution fixtures remain
    # content-distinct across roles while still looking like the same part.
    base = 40 + (seed % 180)
    image = Image.new("RGB", (size, size), (28, 37, 49))
    draw = ImageDraw.Draw(image)
    margin = max(5, size // 8)
    x0, y0, x1, y1 = margin, margin, size - margin, size - margin
    draw.rounded_rectangle(
        (x0, y0, x1, y1),
        radius=max(2, size // 16),
        fill=(base, base + 8, base + 13),
        outline=(175, 190, 198),
        width=max(1, size // 64),
    )
    center = size // 2
    radius = max(3, size // 10)
    draw.ellipse(
        (center - radius, center - radius, center + radius, center + radius),
        fill=(28, 37, 49),
        outline=(195, 205, 210),
        width=max(1, size // 64),
    )
    for offset in (size // 4, 3 * size // 4):
        draw.ellipse((offset - 2, y0 + 3, offset + 2, y0 + 7), fill=(205, 210, 213))
    mask = Image.new("L", (size, size), 0)
    mask_draw = ImageDraw.Draw(mask)
    if defect == "scratch":
        sx = int(rng.integers(x0 + 3, max(x0 + 4, x1 - size // 5)))
        sy = int(rng.integers(y0 + size // 4, max(y0 + size // 4 + 1, y1 - size // 5)))
        ex, ey = min(x1 - 2, sx + size // 4), min(y1 - 2, sy + size // 7)
        draw.line((sx, sy, ex, ey), fill=(218, 228, 233), width=max(2, size // 32))
        mask_draw.line((sx, sy, ex, ey), fill=255, width=max(2, size // 32))
    elif defect == "contamination":
        cx = int(rng.integers(x0 + size // 4, x1 - size // 4))
        cy = int(rng.integers(y0 + size // 4, y1 - size // 4))
        r = max(2, size // 16)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(28, 80, 98))
        mask_draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    elif defect == "missing_component":
        box = (x1 - size // 5, y1 - size // 5, x1 - 2, y1 - 2)
        draw.rectangle(box, fill=(28, 37, 49))
        mask_draw.rectangle(box, fill=255)
    return image, mask


def generate_data(root: Path, params: dict[str, Any]) -> Path:
    generation = params["generation"]
    seed, size = int(generation["seed"]), int(generation["image_size"])
    counts = generation["samples"]
    output = root / ROOT_RELATIVE / "raw"
    if output.exists():
        shutil.rmtree(output)
    records: list[dict[str, Any]] = []
    groups = (
        ("train", 0, int(counts["train_normal"]), None, 0),
        ("calibration", 0, int(counts["calibration_normal"]), None, 1000),
        ("test", 0, int(counts["test_normal"]), None, 2000),
    )
    for split, label, count, defect, seed_offset in groups:
        for index in range(count):
            records.append(
                _generate_record(
                    output, split, label, index, seed + seed_offset, size, defect
                )
            )
    defect_names = ("scratch", "contamination", "missing_component")
    for index in range(int(counts["test_anomalous"])):
        defect = defect_names[index % len(defect_names)]
        records.append(
            _generate_record(output, "test", 1, index, seed + 5000, size, defect)
        )
    records.sort(key=lambda row: (row["split"], row["sample_id"]))
    manifest = {
        "schema_version": 1,
        "data_designation": "SYNTHETIC",
        "dataset_id": SYNTHETIC_ID,
        "generator": GENERATOR_ID,
        "seed": seed,
        "image_size": [size, size],
        "records": records,
    }
    manifest["dataset_fingerprint"] = sha256_bytes(canonical_json(records))
    _write_json(output / "dataset_manifest.json", manifest)
    _write_json(
        output / "synthetic_provenance.json",
        {
            "data_designation": "SYNTHETIC",
            "dataset_id": SYNTHETIC_ID,
            "generator": GENERATOR_ID,
            "seed": seed,
            "notice": "Generated geometric fixtures; not real industrial data or evidence of industrial performance.",
        },
    )
    return output


def _generate_record(
    output: Path,
    split: str,
    label: int,
    index: int,
    seed: int,
    size: int,
    defect: str | None,
) -> dict[str, Any]:
    sample_id = f"{split}-{'anomaly' if label else 'normal'}-{index:04d}"
    image, mask = _draw_sample(seed + index, size, defect)
    image_rel = Path("images") / split / f"{sample_id}.png"
    mask_rel = Path("masks") / split / f"{sample_id}.png"
    (output / image_rel).parent.mkdir(parents=True, exist_ok=True)
    (output / mask_rel).parent.mkdir(parents=True, exist_ok=True)
    image.save(output / image_rel, format="PNG", optimize=False)
    mask.save(output / mask_rel, format="PNG", optimize=False)
    return {
        "sample_id": sample_id,
        "split": split,
        "label": label,
        "defect_class": defect,
        "image_path": image_rel.as_posix(),
        "mask_path": mask_rel.as_posix(),
        "image_size": [size, size],
        "image_sha256": sha256_file(output / image_rel),
        "mask_sha256": sha256_file(output / mask_rel),
    }


def validate_data(root: Path) -> Path:
    raw = root / ROOT_RELATIVE / "raw"
    manifest_path = raw / "dataset_manifest.json"
    manifest = _read_json(manifest_path)
    provenance = _read_json(raw / "synthetic_provenance.json")
    if (
        manifest.get("data_designation") != "SYNTHETIC"
        or provenance.get("generator") != GENERATOR_ID
    ):
        raise PermissionError(
            "Phase 2 accepts only data generated by its synthetic generator"
        )
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Synthetic dataset has no records")
    if manifest.get("dataset_fingerprint") != sha256_bytes(canonical_json(records)):
        raise ValueError("Synthetic dataset inventory fingerprint is invalid")
    ids: set[str] = set()
    roles: dict[str, set[str]] = {
        name: set() for name in ("train", "calibration", "test")
    }
    image_hashes: set[str] = set()
    for row in records:
        if not isinstance(row, dict):
            raise TypeError("Synthetic dataset record must be an object")
        sample_id = str(row.get("sample_id", ""))
        split, label = row.get("split"), row.get("label")
        if (
            not sample_id
            or sample_id in ids
            or split not in roles
            or label not in (0, 1)
        ):
            raise ValueError("Synthetic sample identity, role, or label is invalid")
        if split in {"train", "calibration"} and label != 0:
            raise ValueError(
                "Synthetic train and calibration splits must be normal-only"
            )
        ids.add(sample_id)
        roles[split].add(sample_id)
        for key in ("image_path", "mask_path"):
            candidate = raw / str(row[key])
            if candidate.is_symlink():
                raise PermissionError("Synthetic data records cannot use symlinks")
            path = candidate.resolve(strict=True)
            if raw.resolve() not in path.parents or path.is_symlink():
                raise PermissionError(
                    "Synthetic record path escapes its generated data root"
                )
            expected = row["image_sha256" if key == "image_path" else "mask_sha256"]
            if sha256_file(path) != expected:
                raise ValueError(f"Synthetic file digest mismatch for {sample_id}")
        with Image.open(raw / row["image_path"]) as image:
            image.verify()
        with Image.open(raw / row["mask_path"]) as mask:
            mask.verify()
        with (
            Image.open(raw / row["image_path"]) as image,
            Image.open(raw / row["mask_path"]) as mask_source,
        ):
            binary_mask = mask_to_l(mask_source)
            if image.size != binary_mask.size or list(image.size) != row["image_size"]:
                raise ValueError("Synthetic image and mask dimensions are inconsistent")
            if label == 1 and binary_mask.getbbox() is None:
                raise ValueError("Synthetic anomalous sample requires a non-empty mask")
            if label == 0 and binary_mask.getbbox() is not None:
                raise ValueError("Synthetic normal sample must have an empty mask")
        image_hash = str(row["image_sha256"])
        if image_hash in image_hashes:
            raise ValueError("Duplicate synthetic image content detected")
        image_hashes.add(image_hash)
    if (
        not all(roles.values())
        or roles["train"] & roles["calibration"]
        or roles["train"] & roles["test"]
        or roles["calibration"] & roles["test"]
    ):
        raise ValueError("Synthetic split membership is empty or overlaps")
    report = {
        "status": "PASS",
        "data_designation": "SYNTHETIC",
        "dataset_id": manifest["dataset_id"],
        "dataset_fingerprint": manifest["dataset_fingerprint"],
        "sample_counts": {split: len(values) for split, values in roles.items()},
        "validated_image_count": len(records),
        "leakage_checks": "sample IDs and image content disjoint across splits",
    }
    path = root / ROOT_RELATIVE / "validation_report.json"
    _write_json(path, report)
    return path


def preprocess(root: Path, params: dict[str, Any]) -> Path:
    raw = root / ROOT_RELATIVE / "raw"
    source = _read_json(raw / "dataset_manifest.json")
    validation = _read_json(root / ROOT_RELATIVE / "validation_report.json")
    if validation.get("status") != "PASS" or validation.get(
        "dataset_fingerprint"
    ) != source.get("dataset_fingerprint"):
        raise PermissionError(
            "Synthetic data must pass validation before preprocessing"
        )
    size = int(params["preprocessing"]["image_size"])
    transform = PairedTransform(
        size, normalize=bool(params["preprocessing"]["normalize"])
    )
    output = root / ROOT_RELATIVE / "prepared"
    if output.exists():
        shutil.rmtree(output)
    prepared_records: list[dict[str, Any]] = []
    for row in source["records"]:
        image_path = (raw / row["image_path"]).resolve(strict=True)
        mask_path = (raw / row["mask_path"]).resolve(strict=True)
        if (
            raw.resolve() not in image_path.parents
            or raw.resolve() not in mask_path.parents
        ):
            raise PermissionError(
                "Synthetic preprocessing path escaped the generated root"
            )
        if (
            sha256_file(image_path) != row["image_sha256"]
            or sha256_file(mask_path) != row["mask_sha256"]
        ):
            raise PermissionError("Synthetic source file changed after validation")
        with (
            Image.open(image_path) as image,
            Image.open(mask_path) as mask_source,
        ):
            image_tensor, mask_tensor = transform(image, mask_to_l(mask_source))
        tensor_path = Path("tensors") / f"{row['sample_id']}.pt"
        (output / tensor_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"image": image_tensor, "mask": mask_tensor}, output / tensor_path)
        prepared_records.append(
            {
                "sample_id": row["sample_id"],
                "split": row["split"],
                "label": row["label"],
                "defect_class": row["defect_class"],
                "source_image_sha256": row["image_sha256"],
                "source_mask_sha256": row["mask_sha256"],
                "tensor_path": tensor_path.as_posix(),
                "tensor_sha256": tensor_sha256(image_tensor),
                "mask_tensor_sha256": tensor_sha256(mask_tensor),
            }
        )
    prepared_manifest = {
        "schema_version": 1,
        "data_designation": "SYNTHETIC",
        "dataset_id": source["dataset_id"],
        "generator": GENERATOR_ID,
        "source_manifest_sha256": sha256_bytes(canonical_json(source)),
        "transform": {
            "name": "IndustrialGuard PairedTransform",
            "image_size": [size, size],
            "normalize": bool(params["preprocessing"]["normalize"]),
        },
        "records": prepared_records,
    }
    prepared_manifest["prepared_fingerprint"] = sha256_bytes(
        canonical_json(prepared_records)
    )
    _write_json(output / "prepared_manifest.json", prepared_manifest)
    return output


def _load_tensor_records(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prepared = root / ROOT_RELATIVE / "prepared"
    manifest = _read_json(prepared / "prepared_manifest.json")
    rows: list[dict[str, Any]] = []
    for row in manifest["records"]:
        path = (prepared / row["tensor_path"]).resolve(strict=True)
        if prepared.resolve() not in path.parents:
            raise PermissionError("Prepared tensor path escapes its output root")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        image, mask = payload.get("image"), payload.get("mask")
        if not isinstance(image, torch.Tensor) or not isinstance(mask, torch.Tensor):
            raise TypeError("Prepared tensor file has an invalid schema")
        if (
            tensor_sha256(image) != row["tensor_sha256"]
            or tensor_sha256(mask) != row["mask_tensor_sha256"]
        ):
            raise ValueError("Prepared tensor content differs from its manifest")
        rows.append({**row, "image": image, "mask": mask})
    return manifest, rows


def _batches(rows: list[dict[str, Any]], dataset_id: str) -> list[dict[str, Any]]:
    return [
        {
            "image": torch.stack([row["image"] for row in rows]),
            "label": torch.tensor([row["label"] for row in rows], dtype=torch.long),
            "sample_id": [row["sample_id"] for row in rows],
            "tensor_sha256": [row["tensor_sha256"] for row in rows],
            "dataset": dataset_id,
            "synthetic": True,
        }
    ]


def _model(params: dict[str, Any]) -> PaDiM:
    config = params["model"]
    if (
        config["name"] != "padim"
        or config["backbone"] != "resnet18"
        or config["pretrained"] is not False
    ):
        raise ValueError(
            "Phase 2 uses only PaDiM/ResNet18 with pretrained weights disabled"
        )
    return PaDiM(
        backbone_name=config["backbone"],
        pretrained=False,
        feature_dim=int(config["feature_dim"]),
        covariance_epsilon=float(config["covariance_epsilon"]),
        patch_batch_size=int(config["patch_batch_size"]),
        smoothing_sigma=float(config["smoothing_sigma"]),
        seed=int(params["generation"]["seed"]),
        diagnostics_enabled=True,
        device=str(config["device"]),
    )


def _seeded_model(params: dict[str, Any]) -> PaDiM:
    """Initialize random (non-pretrained) backbone weights reproducibly."""
    seed = int(params["generation"]["seed"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return _model(params)


def train(root: Path, params: dict[str, Any]) -> Path:
    prepared_manifest_path = (
        root / ROOT_RELATIVE / "prepared" / "prepared_manifest.json"
    )
    source_manifest_path = root / ROOT_RELATIVE / "raw" / "dataset_manifest.json"
    prepared, rows = _load_tensor_records(root)
    source_manifest = _read_json(root / ROOT_RELATIVE / "raw" / "dataset_manifest.json")
    scope = SyntheticExperimentScope.from_manifests(
        source_manifest_path, prepared_manifest_path
    )
    train_rows = [row for row in rows if row["split"] == "train"]
    calibration_rows = [row for row in rows if row["split"] == "calibration"]
    model = _seeded_model(params)
    started = time.perf_counter()
    SyntheticBenchmarkRunner(seed=int(params["generation"]["seed"])).fit(
        model,
        _batches(train_rows, str(prepared["dataset_id"])),
        _batches(calibration_rows, str(prepared["dataset_id"])),
        authorization=scope,
    )
    duration = time.perf_counter() - started
    output = root / ROOT_RELATIVE / "model"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "padim_synthetic.pt"
    metadata = {
        "data_designation": "SYNTHETIC",
        "dataset_id": prepared["dataset_id"],
        "dataset_fingerprint": source_manifest["dataset_fingerprint"],
        "preprocessed_fingerprint": prepared["prepared_fingerprint"],
        "config": params["model"],
        "seed": int(params["generation"]["seed"]),
        "train_count": len(train_rows),
        "normal_calibration_count": len(calibration_rows),
        "training_duration_seconds": duration,
        "device": str(model.device),
        "environment": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "platform": platform.platform(),
        },
    }
    model.save_checkpoint(checkpoint, synthetic_experiment=metadata)
    metadata["checkpoint_sha256"] = sha256_file(checkpoint)
    _write_json(output / "training_metadata.json", metadata)
    return output


def evaluate(root: Path, params: dict[str, Any]) -> Path:
    prepared_manifest_path = (
        root / ROOT_RELATIVE / "prepared" / "prepared_manifest.json"
    )
    source_manifest_path = root / ROOT_RELATIVE / "raw" / "dataset_manifest.json"
    prepared, rows = _load_tensor_records(root)
    scope = SyntheticExperimentScope.from_manifests(
        source_manifest_path, prepared_manifest_path
    )
    model = _seeded_model(params)
    checkpoint = root / ROOT_RELATIVE / "model" / "padim_synthetic.pt"
    model.load_state(checkpoint, map_location=str(params["model"]["device"]))
    calibration = [
        SyntheticSample(
            sample_id=row["sample_id"],
            image=row["image"],
            label=int(row["label"]),
            mask=row["mask"],
            dataset_id=str(prepared["dataset_id"]),
        )
        for row in rows
        if row["split"] == "calibration"
    ]
    test = [
        SyntheticSample(
            sample_id=row["sample_id"],
            image=row["image"],
            label=int(row["label"]),
            mask=row["mask"],
            dataset_id=str(prepared["dataset_id"]),
        )
        for row in rows
        if row["split"] == "test"
    ]
    result = SyntheticBenchmarkRunner(
        seed=int(params["generation"]["seed"]),
        threshold_quantile=float(params["evaluation"]["threshold_quantile"]),
    ).run(
        model,
        calibration,
        test,
        authorization=scope,
        device=str(params["model"]["device"]),
        checkpoint_path=checkpoint,
    )
    payload = result.to_dict()
    output = root / ROOT_RELATIVE / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "evaluation_report.json", payload)
    image, pixel = payload["image_metrics"], payload["pixel_metrics"]
    metric_values = {
        "image_auroc": image.get("auroc"),
        "image_average_precision": image.get("average_precision"),
        "image_precision": image.get("precision"),
        "image_recall": image.get("recall"),
        "image_f1": image.get("f1"),
        "pixel_auroc": pixel.get("auroc"),
        "pixel_average_precision": pixel.get("average_precision"),
        "pixel_precision": pixel.get("precision"),
        "pixel_recall": pixel.get("recall"),
        "pixel_f1": pixel.get("f1"),
    }
    _write_json(
        output / "metrics.json",
        {
            "data_designation": "SYNTHETIC",
            "dataset_id": payload["dataset_id"],
            "sample_count": payload["sample_count"],
            "metrics": metric_values,
        },
    )
    return output


def export(root: Path, params: dict[str, Any]) -> Path:
    base = root / ROOT_RELATIVE
    target = base / "export"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    files = {
        "dataset_manifest.json": base / "raw" / "dataset_manifest.json",
        "synthetic_provenance.json": base / "raw" / "synthetic_provenance.json",
        "validation_report.json": base / "validation_report.json",
        "prepared_manifest.json": base / "prepared" / "prepared_manifest.json",
        "training_metadata.json": base / "model" / "training_metadata.json",
        "model.pt": base / "model" / "padim_synthetic.pt",
        "evaluation_report.json": base / "evaluation" / "evaluation_report.json",
        "metrics.json": base / "evaluation" / "metrics.json",
    }
    checksums: dict[str, str] = {}
    for name, source in files.items():
        if not source.is_file():
            raise FileNotFoundError(f"Required Phase 2 export file is missing: {name}")
        destination = target / name
        shutil.copyfile(source, destination)
        checksums[name] = sha256_file(destination)
    _write_json(target / "effective_params.json", params)
    checksums["effective_params.json"] = sha256_file(target / "effective_params.json")
    _write_json(
        target / "checksums.json",
        {
            "data_designation": "SYNTHETIC",
            "algorithm": "SHA-256",
            "files": checksums,
        },
    )
    return target


def run_step(step: str, root: Path, params: dict[str, Any]) -> None:
    actions = {
        "generate_data": lambda: generate_data(root, params),
        "validate_data": lambda: validate_data(root),
        "preprocess": lambda: preprocess(root, params),
        "train": lambda: train(root, params),
        "evaluate": lambda: evaluate(root, params),
        "export": lambda: export(root, params),
    }
    try:
        action = actions[step]
    except KeyError as exc:
        raise ValueError(f"Unknown Phase 2 pipeline stage: {step}") from exc
    result = action()
    print(f"{step}: complete (SYNTHETIC); output={result.relative_to(root).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=(
            "generate_data",
            "validate_data",
            "preprocess",
            "train",
            "evaluate",
            "export",
        ),
    )
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()
    values = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise TypeError("params.yaml must contain an object")
    run_step(args.step, Path.cwd(), values)


if __name__ == "__main__":
    main()
