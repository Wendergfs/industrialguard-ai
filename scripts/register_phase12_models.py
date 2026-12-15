"""Migrate verified historical Phase 12 versions into DagsHub without training."""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from industrialguard.mlops.dagshub_registry import DagsHubModelRegistry
from industrialguard.mlops.model_lifecycle import (
    FilesystemModelRegistry,
    configuration_fingerprint,
    sha256_file,
    validate_manifest,
)
from industrialguard.mlops.model_tracking import (
    configure_phase12_tracking,
    log_imported_version,
    preflight_dagshub_registry_migration,
    register_dagshub_model_version,
)

PHASE10_RUN = "phase10-8-20261213T150230Z-707415a8"
PHASE11_RUN = "phase11-exploratory-20261213T170312Z"
MODELS = ("padim", "patchcore", "ensemble")
CATEGORIES = (
    "bracket_black",
    "bracket_brown",
    "bracket_white",
    "connector",
    "metal_plate",
    "tubes",
)
PROFILES = {
    "single": ("single", [1.0]),
    "multiscale": ("multiscale_0p85_1_1p15", [0.85, 1.0, 1.15]),
}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _historical_metrics(row: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for source, target in (("image", "image"), ("pixel", "pixel"), ("macro", "macro")):
        block = row.get(source, {})
        for name in (
            "auroc",
            "average_precision",
            "aupro",
            "dice",
            "iou",
            "precision",
            "recall",
            "f1",
        ):
            value = block.get(name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"{target}_{name}"] = float(value)
    performance = row.get("performance", {})
    for name in ("median_warm_provider_latency_ms", "p95_warm_provider_latency_ms"):
        value = performance.get(name)
        if isinstance(value, (int, float)):
            metrics[name] = float(value)
    size_values = row.get("checkpoint_size_bytes", {})
    if size_values:
        metrics["checkpoint_size_bytes"] = float(sum(size_values.values()))
    metrics["calibration_sample_count"] = float(row["thresholds"]["calibration_count"])
    return metrics


def build_registrations(
    project_root: Path,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    phase10_dir = project_root / "reports/phase10/phase10_8/runs" / PHASE10_RUN
    phase10 = _read(phase10_dir / "benchmark_results.json")
    phase11 = _read(project_root / "reports/phase11/phase11_comparison.json")
    if phase10.get("run_id") != PHASE10_RUN or phase11.get("run_id") != PHASE11_RUN:
        raise ValueError(
            "Historical source run identity differs from the reviewed Phase 10/11 records"
        )
    if phase11.get("designation", "").startswith("EXPLORATORY") is False:
        raise ValueError("Phase 11 result is not explicitly marked exploratory")
    phase10_config = phase10.get("effective_configuration", {})
    if (
        phase10_config.get("image_size") != 256
        or phase10_config.get("seed") != 42
        or phase10_config.get("threshold_quantile") != 0.995
    ):
        raise ValueError(
            "Phase 10 image size, seed, or normal threshold configuration differs from the declared scope"
        )
    calibration_index = _read(
        project_root / "reports/phase11/calibration/v2/phase11_calibration_index.json"
    )
    if (
        calibration_index.get("calibration_role") != "CALIBRATION"
        or calibration_index.get("calibration_source")
        != "normal-only physical MPDD TRAIN/good samples only"
        or calibration_index.get("archive_sha256") != phase11.get("archive_sha256")
    ):
        raise ValueError(
            "Phase 11 calibration index does not establish the expected normal-only source"
        )
    phase10_rows = {(row["model"], row["category"]): row for row in phase10["results"]}
    phase11_rows = {
        (row["model"], row["profile"], row["category"]): row
        for row in phase11["phase11_results"]
    }
    registry = FilesystemModelRegistry(
        project_root, project_root / "reports/phase12/model_registry"
    )
    registrations = []
    counters = {model: 0 for model in MODELS}
    created_at = datetime.now(UTC).isoformat()
    software = {
        "python": platform.python_version(),
        "torch": _version("torch"),
        "mlflow": _version("mlflow"),
        "industrialguard": _version("industrialguard-ai"),
    }
    for profile, (calibration_profile, scales) in PROFILES.items():
        for model in MODELS:
            for category in CATEGORIES:
                row = phase11_rows[(model, profile, category)]
                calibration_path = (
                    project_root
                    / "reports/phase11/calibration/v2"
                    / calibration_profile
                    / model
                    / f"{category}.json"
                )
                calibration = _read(calibration_path)
                calibration_digest = sha256_file(calibration_path)
                calibration_key = f"{calibration_profile}/{model}/{category}.json"
                indexed_digest = (
                    phase11.get("effective_configuration", {})
                    .get("calibration_artifact_sha256", {})
                    .get(calibration_key)
                )
                if indexed_digest != calibration_digest:
                    raise ValueError(
                        f"Calibration SHA-256 differs from Phase 11 provenance index: {calibration_key}"
                    )
                if (
                    calibration.get("model_name") != model
                    or calibration.get("category") != category
                ):
                    raise ValueError(
                        f"Calibration identity mismatch for {model}/{category}/{profile}"
                    )
                if calibration.get("inference_scales") != scales:
                    raise ValueError(
                        f"Calibration scale mismatch for {model}/{category}/{profile}"
                    )
                expected_source_calibrations = []
                checkpoints = []
                for component, expected_hash in row["checkpoint_sha256"].items():
                    checkpoint_path = phase10_dir / component / category / "model.pt"
                    observed_hash = sha256_file(checkpoint_path)
                    if observed_hash != expected_hash:
                        raise ValueError(
                            f"Checkpoint hash mismatch for {component}/{category}"
                        )
                    # For base models, cross-check the original benchmark record too.
                    if component in {"padim", "patchcore"}:
                        original = phase10_rows[(component, category)]
                        original_hash = original.get("performance", {}).get(
                            "checkpoint_sha256"
                        )
                        if original_hash != observed_hash:
                            raise ValueError(
                                f"Phase 10 checkpoint record mismatch for {component}/{category}"
                            )
                        component_calibration_path = (
                            project_root
                            / "reports/phase11/calibration/v2"
                            / calibration_profile
                            / component
                            / f"{category}.json"
                        )
                        expected_source_calibrations.append(
                            sha256_file(component_calibration_path)
                        )
                    checkpoints.append(
                        {
                            "kind": "checkpoint",
                            "component_model": component,
                            "path": checkpoint_path.relative_to(
                                project_root
                            ).as_posix(),
                            "sha256": observed_hash,
                            "size_bytes": checkpoint_path.stat().st_size,
                        }
                    )
                if (
                    model == "ensemble"
                    and calibration.get("source_calibration_sha256")
                    != expected_source_calibrations
                ):
                    raise ValueError(
                        f"Ensemble calibration source mismatch for {category}/{profile}"
                    )
                counters[model] += 1
                config = {
                    "model_config": row.get("model_configs", {}),
                    "image_size": 256,
                    "category": category,
                    "profile": profile,
                    "inference_scales": scales,
                    "calibration_quantile": calibration["quantile"],
                    "calibration_sample_count": calibration["sample_count"],
                    "archive_sha256": calibration["archive_sha256"],
                    "dataset_fingerprint": calibration["dataset_fingerprint"],
                }
                version = str(counters[model])
                source_device = phase11.get("configuration", {}).get("device")
                if not isinstance(source_device, str) or not source_device:
                    raise ValueError(
                        "Phase 11 source device is missing; refusing to invent runtime metadata"
                    )
                manifest = {
                    "schema_version": 1,
                    "model_name": model,
                    "model_version": version,
                    "registry_key": f"{model}:{category}:{profile}",
                    "category": category,
                    "profile": profile,
                    "checkpoint_artifacts": checkpoints,
                    "calibration_artifact": {
                        "kind": "calibration",
                        "path": calibration_path.relative_to(project_root).as_posix(),
                        "sha256": calibration_digest,
                    },
                    "image_size": 256,
                    "calibration_quantile": calibration["quantile"],
                    "calibration_sample_count": calibration["sample_count"],
                    "inference_scales": scales,
                    "configuration": config,
                    "configuration_fingerprint": configuration_fingerprint(config),
                    "software": software,
                    "device": source_device,
                    "random_seed": 42,
                    "created_at": created_at,
                    "source_execution_run_id": PHASE10_RUN,
                    "source_evaluation_run_id": PHASE11_RUN,
                    "source_mlflow_run_id": None,
                    "lifecycle_status": "imported_existing_checkpoint",
                    "evaluation_designation": "EXPLORATORY_TEST_REUSED_NOT_INDEPENDENT_VALIDATION",
                    "metric_provenance": "copied from existing Phase 11 comparison; no evaluation performed during registration",
                }
                manifest_path = (
                    registry.registry_dir / model / f"{counters[model]}.json"
                )
                if manifest_path.is_file():
                    prior = _read(manifest_path)
                    immutable_fields = (
                        "configuration_fingerprint",
                        "checkpoint_artifacts",
                        "calibration_artifact",
                        "source_execution_run_id",
                        "source_evaluation_run_id",
                    )
                    if any(
                        prior.get(field) != manifest.get(field)
                        for field in immutable_fields
                    ):
                        raise ValueError(
                            "Existing model version conflicts with source artifacts: "
                            f"{model}/{counters[model]}"
                        )
                    manifest = prior
                validate_manifest(manifest)
                registry.verify_artifacts(manifest)
                registrations.append((manifest, _historical_metrics(row)))
    return registrations


def _version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--initialize-remote-experiment",
        action="store_true",
        help="Explicitly create the Phase 12 remote experiment if absent",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("reports/experiments/phase15_2/registry_migration_report.json"),
        help="New migration report path; existing files are never overwritten",
    )
    args = parser.parse_args()
    root = args.project_root.resolve()
    report_path = (
        (root / args.report).resolve()
        if not args.report.is_absolute()
        else args.report.resolve()
    )
    if not report_path.is_relative_to(root) or report_path.exists():
        raise SystemExit("Migration report path must be new and inside the project")
    registrations = build_registrations(root)
    import mlflow

    tracking_uri = configure_phase12_tracking(
        root, mlflow, initialize_remote_experiment=args.initialize_remote_experiment
    )
    preflight_dagshub_registry_migration(
        mlflow, [manifest for manifest, _ in registrations]
    )
    rows = []
    for manifest, metrics in registrations:
        with tempfile.TemporaryDirectory(
            prefix="industrialguard-registry-migration-"
        ) as tmp:
            manifest_path = Path(tmp) / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            run_id = log_imported_version(
                mlflow,
                manifest=manifest,
                metrics=metrics,
                manifest_path=manifest_path,
                project_root=root,
            )
        remote_version = register_dagshub_model_version(
            mlflow, manifest=manifest, run_id=run_id
        )
        rows.append(
            {
                "model_name": manifest["model_name"],
                "version": remote_version,
                "registry_key": manifest["registry_key"],
                "checkpoint_sha256": [
                    item["sha256"] for item in manifest["checkpoint_artifacts"]
                ],
                "calibration_sha256": manifest["calibration_artifact"]["sha256"],
                "source_execution_run_id": manifest["source_execution_run_id"],
                "mlflow_import_run_id": run_id,
                "training_executed": False,
                "status": manifest["lifecycle_status"],
            }
        )
    remote_registry = DagsHubModelRegistry(root, client=mlflow.tracking.MlflowClient())
    for manifest, _ in registrations:
        remote = remote_registry.resolve(
            manifest["model_name"], manifest["model_version"], verify=True
        )
        if remote.manifest["registry_key"] != manifest["registry_key"]:
            raise RuntimeError("Remote registry read-back identity mismatch")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {"schema_version": 1, "tracking_uri": tracking_uri, "models": rows},
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Migrated/reused {len(rows)} historical model versions in DagsHub; report={report_path}"
    )
    return 0


def main() -> int:
    try:
        return _main()
    except Exception as exc:  # noqa: BLE001 - SDK errors may include request context.
        import sys

        print(
            f"Historical registry migration failed ({type(exc).__name__}); "
            "details omitted to protect credentials and private paths.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
