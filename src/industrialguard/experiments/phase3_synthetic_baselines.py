"""Build a paired synthetic-only PaDiM/PatchCore Phase 3 comparison."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from industrialguard.benchmarking.engine import (
    SyntheticBenchmarkRunner,
    SyntheticSample,
)
from industrialguard.benchmarking.synthetic_scope import SyntheticExperimentScope
from industrialguard.experiments.phase2_synthetic_pipeline import (
    ROOT_RELATIVE,
    _batches,
    _load_tensor_records,
    canonical_json,
    sha256_file,
)
from industrialguard.mlops.provenance import collect_source_provenance
from industrialguard.mlops.synthetic_tracking import (
    REGISTRY_NAMES,
    configure_phase3_remote,
    load_verified_model_state,
    log_synthetic_run,
    register_synthetic_model,
)
from industrialguard.models.padim import PaDiM
from industrialguard.models.patchcore import PatchCore

OUTPUT = Path(".cache/phase3_synthetic")


def _dvc_output_hashes(lock_path: Path) -> dict[str, dict[str, str]]:
    """Read upstream outputs from the existing lock without touching remotes."""
    if not lock_path.is_file():
        return {}
    lock = yaml.safe_load(lock_path.read_text(encoding="utf-8")) or {}
    stages = lock.get("stages", {})
    result: dict[str, dict[str, str]] = {}
    for stage_name in ("generate_data", "preprocess", "train", "evaluate", "export"):
        stage = stages.get(stage_name, {})
        for output in stage.get("outs", []):
            if not isinstance(output, dict):
                continue
            path = output.get("path")
            algorithm = output.get("hash") or "md5"
            digest = output.get(algorithm)
            if isinstance(path, str) and isinstance(digest, str):
                result[f"{stage_name}:{path}"] = {
                    "algorithm": str(algorithm),
                    "digest": digest,
                }
    return result


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _model(name: str, params: dict[str, Any]) -> torch.nn.Module:
    seed = int(params["generation"]["seed"])
    torch.manual_seed(seed)
    model = dict(params["model"])
    device = str(model.get("device", "cpu"))
    if name == "padim":
        return PaDiM(
            backbone_name=str(model["backbone"]),
            pretrained=False,
            feature_dim=int(model["feature_dim"]),
            covariance_epsilon=float(model["covariance_epsilon"]),
            patch_batch_size=int(model["patch_batch_size"]),
            smoothing_sigma=float(model["smoothing_sigma"]),
            seed=seed,
            diagnostics_enabled=True,
            device=device,
        )
    if name == "patchcore":
        config = params.get("phase3", {}).get("patchcore", {})
        return PatchCore(
            backbone_name=str(model["backbone"]),
            pretrained=False,
            coreset_ratio=float(config.get("coreset_ratio", 0.1)),
            max_memory_bank=int(config.get("max_memory_bank", 512)),
            max_candidates=int(config.get("max_candidates", 2048)),
            patch_stride=int(config.get("patch_stride", 4)),
            query_chunk_size=int(config.get("query_chunk_size", 512)),
            smoothing_sigma=float(model["smoothing_sigma"]),
            seed=seed,
            diagnostics_enabled=True,
            device=device,
        )
    raise ValueError(f"Unsupported synthetic baseline: {name}")


def _samples(rows: list[dict[str, Any]], dataset_id: str) -> list[SyntheticSample]:
    return [
        SyntheticSample(
            sample_id=str(row["sample_id"]),
            image=row["image"],
            label=int(row["label"]),
            mask=row["mask"],
            dataset_id=dataset_id,
        )
        for row in rows
    ]


def _numeric_metrics(report: dict[str, Any]) -> dict[str, float]:
    selected: dict[str, float] = {}
    for scope in ("image_metrics", "pixel_metrics"):
        for key, value in report[scope].items():
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and np.isfinite(value)
            ):
                selected[f"{scope}.{key}"] = float(value)
    for key, value in report["performance"].items():
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and np.isfinite(value)
        ):
            selected[f"performance.{key}"] = float(value)
    return selected


def execute(root: Path, params: dict[str, Any]) -> Path:
    """Fit/evaluate only generated records and optionally log to DagsHub."""
    source_manifest_path = root / ROOT_RELATIVE / "raw" / "dataset_manifest.json"
    prepared_manifest_path = (
        root / ROOT_RELATIVE / "prepared" / "prepared_manifest.json"
    )
    prepared_manifest, rows = _load_tensor_records(root)
    dataset_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    scope = SyntheticExperimentScope.from_manifests(
        source_manifest_path, prepared_manifest_path
    )
    dataset_id = str(dataset_manifest["dataset_id"])
    train_rows = [row for row in rows if row["split"] == "train"]
    calibration_rows = [row for row in rows if row["split"] == "calibration"]
    test_rows = [row for row in rows if row["split"] == "test"]
    if not (train_rows and calibration_rows and test_rows):
        raise ValueError("Synthetic baseline requires train/calibration/test fixtures")
    train_loader = _batches(train_rows, dataset_id)
    calibration_loader = _batches(calibration_rows, dataset_id)
    out = root / OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    pipeline_fingerprint = hashlib.sha256(
        canonical_json(
            {
                "params": params,
                "dvc_yaml_sha256": sha256_file(root / "dvc.yaml"),
                "dataset_manifest_sha256": sha256_file(source_manifest_path),
                "prepared_manifest_sha256": sha256_file(prepared_manifest_path),
            }
        )
    ).hexdigest()
    lock_path = root / "dvc.lock"
    dvc_lock_hash = sha256_file(lock_path) if lock_path.is_file() else "unavailable"
    dvc_output_hashes = _dvc_output_hashes(lock_path)
    source_provenance = collect_source_provenance(root)
    try:
        dvc_version = importlib.metadata.version("dvc")
    except importlib.metadata.PackageNotFoundError:
        dvc_version = "unavailable"
    tracking = params.get("phase3", {}).get("tracking", {})
    tracking_value = tracking.get("enabled", False)
    initialize_value = tracking.get("initialize_remote_experiment", False)
    if not isinstance(tracking_value, bool) or not isinstance(initialize_value, bool):
        raise TypeError("Phase 3 tracking controls must be YAML booleans")
    tracking_enabled = tracking_value
    remote = None
    if tracking_enabled:
        import mlflow

        configure_phase3_remote(
            root,
            mlflow,
            initialize_experiment=initialize_value,
        )
        experiment = mlflow.get_experiment_by_name(
            "IndustrialGuard-Phase3-Synthetic-Baselines"
        )
        if experiment is None:
            raise RuntimeError("Phase 3 DagsHub experiment is unavailable")
        remote = (mlflow, str(experiment.experiment_id), mlflow.tracking.MlflowClient())

    statuses = []
    for name in ("padim", "patchcore"):
        model: Any = _model(name, params)
        started = time.perf_counter()
        SyntheticBenchmarkRunner(seed=int(params["generation"]["seed"])).fit(
            model,
            train_loader,
            calibration_loader,
            authorization=scope,
        )
        fit_seconds = time.perf_counter() - started
        model_dir = out / name
        model_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = model_dir / "model.pt"
        model.save_checkpoint(checkpoint, data_designation="SYNTHETIC")
        restored: Any = _model(name, params)
        restored.load_state(
            checkpoint, map_location=str(params["model"].get("device", "cpu"))
        )
        probe = calibration_rows[0]["image"].unsqueeze(0).to(model.device)
        with torch.inference_mode():
            before = model.predict(probe)
            after = restored.predict(probe)
        if not torch.equal(before.image_score, after.image_score) or not torch.equal(
            before.anomaly_map, after.anomaly_map
        ):
            raise RuntimeError(
                f"{name} checkpoint round-trip changed synthetic predictions"
            )
        calibration = [row for row in _samples(calibration_rows, dataset_id)]
        evaluation = _samples(test_rows, dataset_id)
        runner = SyntheticBenchmarkRunner(
            seed=int(params["generation"]["seed"]),
            threshold_quantile=float(params["evaluation"]["threshold_quantile"]),
        )
        result = runner.run(
            model,
            calibration,
            evaluation,
            authorization=scope,
            device=str(params["model"].get("device", "cpu")),
            checkpoint_path=checkpoint,
            performance={"fit_duration_seconds": fit_seconds},
        ).to_dict()
        report_path = model_dir / "evaluation_report.json"
        metrics_path = model_dir / "metrics.json"
        _write_json(report_path, result)
        metrics = _numeric_metrics(result)
        _write_json(metrics_path, {"data_designation": "SYNTHETIC", "metrics": metrics})
        config = dict(model.model_config)
        config_path = model_dir / "model_config.json"
        _write_json(config_path, config)
        metadata = {
            "data_designation": "SYNTHETIC",
            "dataset_id": dataset_id,
            "dataset_fingerprint": dataset_manifest["dataset_fingerprint"],
            "prepared_fingerprint": prepared_manifest["prepared_fingerprint"],
            "configuration_fingerprint": hashlib.sha256(
                canonical_json({"model": config, "params": params})
            ).hexdigest(),
            "pipeline_fingerprint": pipeline_fingerprint,
            "dvc_lock_sha256_at_execution": dvc_lock_hash,
            "upstream_dvc_output_hashes": dvc_output_hashes,
            "dvc_version": dvc_version,
            "source_commit_sha": source_provenance["source_commit_sha"],
            "source_worktree_dirty": source_provenance["source_worktree_dirty"],
            "runtime_git_available": source_provenance["runtime_git_available"],
            "package_sha256": source_provenance["package_sha256"],
            "generation_config": params["generation"],
            "preprocessing_config": params["preprocessing"],
            "model_name": name,
            "seed": int(params["generation"]["seed"]),
            "train_count": len(train_rows),
            "calibration_count": len(calibration_rows),
            "synthetic_evaluation_count": len(test_rows),
            "fit_duration_seconds": fit_seconds,
            "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_round_trip_prediction_equal": True,
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
        }
        metadata_path = model_dir / "reproducibility.json"
        _write_json(metadata_path, metadata)
        source_manifest_copy = model_dir / "dataset_manifest.json"
        prepared_manifest_copy = model_dir / "prepared_manifest.json"
        shutil.copyfile(source_manifest_path, source_manifest_copy)
        shutil.copyfile(prepared_manifest_path, prepared_manifest_copy)
        checksums_path = model_dir / "checksums.json"
        _write_json(
            checksums_path,
            {
                "schema_version": 1,
                "data_designation": "SYNTHETIC",
                "algorithm": "SHA-256",
                "files": {
                    "model.pt": sha256_file(checkpoint),
                    "evaluation_report.json": sha256_file(report_path),
                    "metrics.json": sha256_file(metrics_path),
                    "model_config.json": sha256_file(config_path),
                    "reproducibility.json": sha256_file(metadata_path),
                    "dataset_manifest.json": sha256_file(source_manifest_copy),
                    "prepared_manifest.json": sha256_file(prepared_manifest_copy),
                },
            },
        )
        run_id = None
        registry_version = None
        if remote is not None:
            mlflow, experiment_id, client = remote
            record = {
                **metadata,
                "metrics": metrics,
                "params": {
                    **config,
                    "training_method": "normal_patch_statistics"
                    if name == "padim"
                    else "normal_patch_memory_bank",
                    "optimizer": "not_applicable",
                    "learning_rate": "not_applicable",
                    "epoch_count": "not_applicable",
                    "batch_size": len(train_rows),
                    "image_width": int(params["preprocessing"]["image_size"]),
                    "image_height": int(params["preprocessing"]["image_size"]),
                    "random_seed": int(params["generation"]["seed"]),
                    "synthetic_train_count": len(train_rows),
                    "normal_calibration_count": len(calibration_rows),
                    "synthetic_evaluation_count": len(test_rows),
                    "training_duration_seconds": fit_seconds,
                    "dvc_stage": "phase3_synthetic_baselines",
                    "dvc_pipeline_fingerprint": pipeline_fingerprint,
                    "upstream_dvc_output_hashes": json.dumps(
                        dvc_output_hashes, sort_keys=True, separators=(",", ":")
                    ),
                    "generation_config": json.dumps(
                        params["generation"], sort_keys=True, separators=(",", ":")
                    ),
                    "preprocessing_config": json.dumps(
                        params["preprocessing"], sort_keys=True, separators=(",", ":")
                    ),
                    "dvc_version": dvc_version,
                    "source_commit_sha": source_provenance["source_commit_sha"]
                    or "unknown",
                    "source_worktree_dirty": source_provenance["source_worktree_dirty"],
                    "package_sha256": source_provenance["package_sha256"] or "unknown",
                },
                "dataset_id": dataset_id,
                "data_designation": "SYNTHETIC",
                "dataset_fingerprint": metadata["dataset_fingerprint"],
                "configuration_fingerprint": metadata["configuration_fingerprint"],
                "dvc_lock_sha256": dvc_lock_hash,
                "checkpoint_sha256": metadata["checkpoint_sha256"],
                "model_name": name,
            }
            artifacts = {
                "model/model.pt": checkpoint,
                "evaluation/evaluation_report.json": report_path,
                "evaluation/metrics.json": metrics_path,
                "config/model_config.json": config_path,
                "reproducibility.json": metadata_path,
                "checksums.json": checksums_path,
                "dataset/dataset_manifest.json": source_manifest_copy,
                "dataset/prepared_manifest.json": prepared_manifest_copy,
                "pipeline/params.yaml": root / "params.yaml",
                "pipeline/dvc.yaml": root / "dvc.yaml",
            }
            run_id = log_synthetic_run(
                mlflow,
                experiment_id=experiment_id,
                record=record,
                artifact_files=artifacts,
            )
            registry_version = register_synthetic_model(
                client,
                model_name=REGISTRY_NAMES[name],
                run_id=run_id,
                checkpoint_sha256=metadata["checkpoint_sha256"],
            )
            registered = client.get_model_version(
                REGISTRY_NAMES[name], registry_version
            )
            if (
                str(getattr(registered, "run_id", "")) != run_id
                or (getattr(registered, "tags", {}) or {}).get(
                    "industrialguard.data_designation"
                )
                != "SYNTHETIC"
            ):
                raise RuntimeError(
                    "Retrieved registry version identity or synthetic tag is invalid"
                )
            with tempfile.TemporaryDirectory(
                prefix="industrialguard-phase3-registry-"
            ) as temporary:
                registry_model: Any = _model(name, params)
                load_verified_model_state(
                    client,
                    registry_model,
                    run_id=run_id,
                    artifact_path="model/model.pt",
                    expected_sha256=metadata["checkpoint_sha256"],
                    destination=Path(temporary),
                    map_location=str(params["model"].get("device", "cpu")),
                )
                with torch.inference_mode():
                    registry_prediction = registry_model.predict(probe)
                if not torch.equal(
                    before.image_score, registry_prediction.image_score
                ) or not torch.equal(
                    before.anomaly_map, registry_prediction.anomaly_map
                ):
                    raise RuntimeError(
                        "Retrieved registry checkpoint changes synthetic predictions"
                    )
        statuses.append(
            {
                "model_name": name,
                "status": "complete_synthetic",
                "metrics_path": report_path.name,
                "checkpoint_sha256": metadata["checkpoint_sha256"],
                "mlflow_run_id": run_id,
                "registry_version": registry_version,
            }
        )
    status = {
        "data_designation": "SYNTHETIC",
        "tracking_enabled": tracking_enabled,
        "tracking_status": "not_requested" if not tracking_enabled else "completed",
        "models": statuses,
    }
    _write_json(out / "phase3_status.json", status)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    args = parser.parse_args()
    root = args.root.resolve()
    params_path = args.params if args.params.is_absolute() else root / args.params
    params = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    try:
        result = execute(root, params)
    except Exception as exc:
        if params.get("phase3", {}).get("tracking", {}).get("enabled") is True:
            from industrialguard.mlops.tracking import redact_mlflow_error

            raise SystemExit(
                "Phase 3 remote tracking failed: " + redact_mlflow_error(exc)
            ) from None
        raise
    print(f"phase3_synthetic_baselines: {result}")


if __name__ == "__main__":
    main()
