"""Privacy-conscious experiment metadata and required DagsHub MLflow setup."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import threading
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

MLFLOW_BACKEND_ENV = "INDUSTRIALGUARD_MLFLOW_BACKEND"
DAGSHUB_TRACKING_URI_ENV = "MLFLOW_TRACKING_URI"
DAGSHUB_USERNAME_ENV = "MLFLOW_TRACKING_USERNAME"
DAGSHUB_PASSWORD_ENV = "MLFLOW_TRACKING_PASSWORD"
TEAM_MEMBER_ENV = "INDUSTRIALGUARD_TEAM_MEMBER"
DAGSHUB_TRACKING_URI = "https://dagshub.com/Wendergfs/industrialguard-ai.mlflow"
PHASE8_EXPERIMENT_NAME = "IndustrialGuard-Phase8-Multi-Category-Benchmark"
_DAGSHUB_INIT_LOCK = threading.Lock()
_DAGSHUB_INITIALIZED = False


def select_mlflow_backend(environ: Mapping[str, str] | None = None) -> str:
    """Require the sole supported project tracking backend: DagsHub."""
    environment = os.environ if environ is None else environ
    backend = environment.get(MLFLOW_BACKEND_ENV, "dagshub").strip().lower()
    if backend != "dagshub":
        raise ValueError(
            f"{MLFLOW_BACKEND_ENV} must be 'dagshub'; local MLflow backends are disabled"
        )
    return "dagshub"


def _initialize_dagshub_once() -> None:
    """Use the supported DagsHub client initializer once per process."""
    global _DAGSHUB_INITIALIZED
    if _DAGSHUB_INITIALIZED:
        return
    with _DAGSHUB_INIT_LOCK:
        if _DAGSHUB_INITIALIZED:
            return
        dagshub = importlib.import_module("dagshub")
        dagshub.init(
            repo_owner="Wendergfs", repo_name="industrialguard-ai", mlflow=True
        )
        _DAGSHUB_INITIALIZED = True


def _validate_dagshub_environment(environ: Mapping[str, str]) -> str:
    required = (
        DAGSHUB_TRACKING_URI_ENV,
        DAGSHUB_USERNAME_ENV,
        DAGSHUB_PASSWORD_ENV,
    )
    missing = [name for name in required if not environ.get(name, "").strip()]
    if missing:
        raise ValueError(
            "DagsHub MLflow configuration is incomplete; set: " + ", ".join(missing)
        )
    if environ.get("MLFLOW_TRACKING_TOKEN", "").strip():
        raise ValueError(
            "Unset MLFLOW_TRACKING_TOKEN; use the required DagsHub username/token pair"
        )
    if environ.get("MLFLOW_TRACKING_INSECURE_TLS", "").strip().lower() == "true":
        raise ValueError("MLFLOW_TRACKING_INSECURE_TLS must not be enabled")
    uri = environ[DAGSHUB_TRACKING_URI_ENV].strip()
    try:
        parsed = urlsplit(uri)
        valid = (
            parsed.scheme == "https"
            and parsed.hostname == "dagshub.com"
            and parsed.path == "/Wendergfs/industrialguard-ai.mlflow"
            and parsed.username is None
            and parsed.password is None
            and parsed.port is None
            and not parsed.query
            and not parsed.fragment
        )
    except ValueError:
        valid = False
    if not valid or uri != DAGSHUB_TRACKING_URI:
        raise ValueError(
            "MLFLOW_TRACKING_URI must be the configured HTTPS DagsHub endpoint: "
            f"{DAGSHUB_TRACKING_URI}"
        )
    return uri


def _validate_dagshub_artifact_uri(artifact_uri: Any) -> str:
    """Accept only DagsHub's server-managed MLflow artifact proxy URI."""
    if not isinstance(artifact_uri, str):
        raise RuntimeError(  # noqa: TRY004 — remote metadata is invalid, not a caller type
            "Remote experiment has no valid artifact URI"
        )
    parsed = urlsplit(artifact_uri)
    if (
        parsed.scheme != "mlflow-artifacts"
        or parsed.netloc
        or not parsed.path.strip("/")
        or parsed.query
        or parsed.fragment
    ):
        raise RuntimeError(
            "Remote experiment artifact URI is not DagsHub-managed; refusing to log artifacts"
        )
    return artifact_uri


def redact_mlflow_text(text: str, environ: Mapping[str, str] | None = None) -> str:
    """Remove configured authentication values and common auth header forms."""
    environment = os.environ if environ is None else environ
    for name in (
        DAGSHUB_USERNAME_ENV,
        DAGSHUB_PASSWORD_ENV,
        "MLFLOW_TRACKING_TOKEN",
    ):
        value = environment.get(name, "")
        if value:
            text = text.replace(value, "<redacted>")
    message = re.sub(
        r"(?i)(?:ya29\.|GOCSPX-|1//)[A-Za-z0-9_./+=-]{12,}",
        "<redacted>",
        text,
    )
    message = re.sub(
        r"(?i)(authorization\s*[:=]\s*(?:basic|bearer)\s+)[^\s,]+",
        r"\1<redacted>",
        message,
    )
    message = re.sub(
        r"(?i)(https?://)[^/@\s:]+:[^/@\s]+@",
        r"\1<redacted>@",
        message,
    )
    return message


def redact_mlflow_error(
    error: BaseException, environ: Mapping[str, str] | None = None
) -> str:
    """Return an MLflow error summary with configured auth values removed."""
    return redact_mlflow_text(f"{type(error).__name__}: {error}", environ=environ)


def configure_mlflow_backend(
    project_root: Path,
    mlflow_module=None,
    *,
    experiment_name: str = PHASE8_EXPERIMENT_NAME,
    backend: str | None = None,
    initialize_remote_experiment: bool = False,
    environ: MutableMapping[str, str] | None = None,
) -> str:
    """Configure the exclusive shared DagsHub tracking and registry endpoint.

    Remote experiment creation is opt-in. Existing remote experiments must use
    the server-managed ``mlflow-artifacts:/`` storage URI.
    """
    del project_root
    environment = os.environ if environ is None else environ
    selected = select_mlflow_backend(environment) if backend is None else backend
    if selected != "dagshub":
        raise ValueError("Local MLflow backends are disabled; use DagsHub")
    uri = _validate_dagshub_environment(environment)
    configured_name = environment.get("MLFLOW_EXPERIMENT_NAME", "").strip()
    if configured_name and configured_name != experiment_name:
        raise ValueError(
            "MLFLOW_EXPERIMENT_NAME conflicts with the configured shared experiment"
        )
    if mlflow_module is None:
        mlflow_module = importlib.import_module("mlflow")
    configure_dagshub_client(mlflow_module, environ=environment)

    try:
        experiment = mlflow_module.get_experiment_by_name(experiment_name)
    except Exception as exc:  # noqa: BLE001 — remote SDK exceptions vary by version
        raise RuntimeError(
            "DagsHub MLflow preflight failed before run creation "
            f"({type(exc).__name__}); check network access and account permission. "
            "Credentials were omitted."
        ) from None
    if experiment is None:
        if not initialize_remote_experiment:
            raise RuntimeError(
                "Shared DagsHub experiment does not exist. Create it through "
                "the explicit --initialize-remote-experiment path."
            )
        try:
            mlflow_module.create_experiment(experiment_name)
            experiment = mlflow_module.get_experiment_by_name(experiment_name)
        except Exception as exc:  # noqa: BLE001 — remote SDK exceptions vary by version
            raise RuntimeError(
                "DagsHub experiment initialization failed before run creation "
                f"({type(exc).__name__}); credentials were omitted."
            ) from None
    if experiment is None or not getattr(experiment, "experiment_id", None):
        raise RuntimeError("DagsHub did not return the initialized experiment")
    configured_id = environment.get("MLFLOW_EXPERIMENT_ID", "").strip()
    if configured_id and configured_id != str(experiment.experiment_id):
        raise ValueError(
            "MLFLOW_EXPERIMENT_ID conflicts with the configured shared experiment"
        )
    _validate_dagshub_artifact_uri(getattr(experiment, "artifact_location", None))
    try:
        mlflow_module.set_experiment(experiment_id=experiment.experiment_id)
    except Exception as exc:  # noqa: BLE001 — remote SDK exceptions vary by version
        raise RuntimeError(
            "DagsHub experiment selection failed before run creation "
            f"({type(exc).__name__}); credentials were omitted."
        ) from None
    environment["MLFLOW_EXPERIMENT_ID"] = str(experiment.experiment_id)
    environment["MLFLOW_EXPERIMENT_NAME"] = experiment_name
    return uri


def configure_dagshub_client(
    mlflow_module=None,
    *,
    environ: MutableMapping[str, str] | None = None,
) -> str:
    """Configure remote MLflow/Registry transport without selecting an experiment."""
    environment = os.environ if environ is None else environ
    if select_mlflow_backend(environment) != "dagshub":
        raise ValueError("DagsHub is the only supported MLflow backend")
    uri = _validate_dagshub_environment(environment)
    if mlflow_module is None:
        mlflow_module = importlib.import_module("mlflow")
    if environment is os.environ:
        try:
            _initialize_dagshub_once()
        except Exception as exc:  # noqa: BLE001 - SDK exceptions vary by version.
            raise RuntimeError(
                "DagsHub client initialization failed before MLflow access "
                f"({type(exc).__name__}); credentials were omitted."
            ) from None
    mlflow_module.set_tracking_uri(uri)
    set_registry_uri = getattr(mlflow_module, "set_registry_uri", None)
    if callable(set_registry_uri):
        set_registry_uri(uri)
    return uri


def team_member_tag(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return an optional safe, non-secret team member tag."""
    environment = os.environ if environ is None else environ
    member = environment.get(TEAM_MEMBER_ENV, "").strip()
    if not member:
        return {}
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,47}", member):
        raise ValueError(f"{TEAM_MEMBER_ENV} must be a short non-secret identifier")
    return {"team_member": member}


def canonical_json(value: Any) -> str:
    """Serialize configuration deterministically for fingerprints and artifacts."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def experiment_id(
    *,
    dataset: str,
    category: str,
    model: str,
    seed: int,
    config: dict[str, Any],
) -> str:
    """Stable ID for one fully specified model/category experiment."""
    identity = {
        "dataset": dataset,
        "category": category,
        "model": model,
        "seed": seed,
        "config": config,
    }
    digest = hashlib.sha256(canonical_json(identity).encode()).hexdigest()[:12]
    return f"{dataset}-{category}-{model}-s{seed}-{digest}"


def redact_config(value: Any, key: str = "") -> Any:
    """Remove local data/resource paths and secret-like values from artifacts."""
    private_keys = {
        "archive",
        "teacher_checkpoint",
        "imagenet_penalty_dir",
        "cache_dir",
        "checkpoint_dir",
    }
    if isinstance(value, dict):
        return {k: redact_config(v, k.lower()) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_config(item, key) for item in value]
    if key in private_keys:
        return "<local path omitted>" if value else None
    if any(
        token in key.lower()
        for token in ("password", "secret", "token", "credential", "api_key")
    ):
        return "<redacted>" if value else None
    return value


def tracking_uri(project_root: Path | None = None) -> str:
    """Return the sole supported remote tracking URI."""
    del project_root
    return DAGSHUB_TRACKING_URI


def configure_local_mlflow(
    project_root: Path,
    mlflow_module=None,
    *,
    experiment_name: str = "IndustrialGuard-Phase4-Benchmark",
) -> str:
    """Reject legacy local backend requests without touching local storage."""
    del project_root, mlflow_module, experiment_name
    raise RuntimeError("Local MLflow configuration is disabled; DagsHub is required")


def latest_attempt_state(experiment_dir: Path) -> str | None:
    """Read latest immutable attempt state used by benchmark resume logic."""
    attempts = []
    for status_path in experiment_dir.glob("attempt-*/status.json"):
        suffix = status_path.parent.name.removeprefix("attempt-")
        if suffix.isdecimal():
            attempts.append((int(suffix), status_path))
    if not attempts:
        return None
    latest = max(attempts, key=lambda item: item[0])[1]
    return json.loads(latest.read_text(encoding="utf-8")).get("state")


def next_attempt_number(experiment_dir: Path) -> int:
    """Choose a new attempt directory without overwriting any past attempt."""
    numbers = []
    for path in experiment_dir.glob("attempt-*"):
        match = path.name.removeprefix("attempt-")
        if match.isdecimal():
            numbers.append(int(match))
    return max(numbers, default=0) + 1


def select_benchmark_categories(
    dataset: str,
    requested: list[str] | None,
    *,
    all_categories: bool,
    dataset_categories: dict[str, list[str]],
    prioritized_categories: dict[str, list[str]],
) -> list[str]:
    """Resolve explicit or configured priority categories with validation."""
    available = dataset_categories.get(dataset)
    if available is None:
        raise ValueError(f"Unknown dataset {dataset!r}")
    if all_categories:
        selected = prioritized_categories.get(dataset)
        if not isinstance(selected, list) or not selected:
            raise ValueError(f"No benchmark categories configured for {dataset!r}")
    else:
        selected = requested
    if not selected:
        raise ValueError("At least one benchmark category must be selected")
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError(f"Unknown {dataset} categories: {unknown}")
    if len(selected) != len(set(selected)):
        raise ValueError("Duplicate category selections are not allowed")
    return list(selected)


def metric_scalars(row: dict[str, Any]) -> dict[str, float]:
    """Select defined numeric metrics suitable for MLflow scalar logging."""
    output: dict[str, float] = {}
    for key, value in row.items():
        if (
            isinstance(value, (float, int))
            and not isinstance(value, bool)
            and key
            not in {
                "category",
                "test_images",
                "normal_images",
                "anomalous_images",
            }
        ):
            output[key] = float(value)
    return output


def benchmark_run_parameters(
    *,
    config: dict[str, Any],
    config_sha256: str,
    training_samples: int | None = None,
    validation_samples: int | None = None,
    test_samples: int | None = None,
    image_threshold: float | None = None,
    pixel_threshold: float | None = None,
) -> dict[str, str | int | float | bool]:
    """Build explicit, non-secret MLflow parameters from observed run data."""
    parameters: dict[str, str | int | float | bool] = {
        "seed": int(config["seed"]),
        "architecture": str(config.get("architecture", config["model"])),
        "input_resolution": int(config["image_size"]),
        "batch_size": int(config["batch_size"]),
        "threshold_method": str(config["threshold_method"]),
        "requested_device": str(config.get("device", "auto")),
        "diagnostic_policy": str(config.get("diagnostic_policy", "representative")),
        "validation_fraction": float(config.get("validation_fraction", 0.1)),
        "export_manifest_schema_version": 1,
        "config_sha256": config_sha256,
        "hyperparameters": canonical_json(config.get("hyperparameters", {}))[:450],
        "preprocessing": canonical_json(config.get("preprocessing", {}))[:450],
    }
    if config["threshold_method"] == "normal_quantile":
        parameters["threshold_quantile"] = float(
            config.get("threshold_quantile", 0.995)
        )
    elif config["threshold_method"] == "mad":
        parameters["mad_multiplier"] = float(config.get("mad_multiplier", 3.5))
    observed = {
        "training_samples": training_samples,
        "validation_samples": validation_samples,
        "test_samples": test_samples,
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
    }
    for key, value in observed.items():
        if value is not None:
            parameters[key] = value
    if "pretrained" in config:
        parameters["pretrained"] = bool(config["pretrained"])
    if "backbone" in config:
        parameters["backbone"] = str(config["backbone"])
    return parameters


def dataset_model_macro_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate categories separately by dataset and model, skipping undefined metrics."""
    suffixes = {
        "auroc",
        "average_precision",
        "aupro",
        "dice",
        "iou",
        "precision",
        "recall",
        "f1",
    }
    runtime_keys = (
        "runtime_latency_ms_per_image",
        "runtime_fps",
        "runtime_peak_memory_bytes",
        "training_duration_seconds",
    )
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["model_name"]), []).append(row)
    output = []
    for (dataset, model), group in sorted(grouped.items()):
        keys = {
            key for row in group for key in row if key.rsplit("_", 1)[-1] in suffixes
        }
        keys.update(key for key in runtime_keys if any(key in row for row in group))
        means = {}
        for key in sorted(keys):
            values = [
                row[key]
                for row in group
                if isinstance(row.get(key), (int, float))
                and not isinstance(row.get(key), bool)
            ]
            means[key] = sum(values) / len(values) if values else None
        output.append(
            {
                "dataset": dataset,
                "model": model,
                "category_count": len(group),
                **means,
            }
        )
    return output
