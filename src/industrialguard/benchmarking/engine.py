"""Synthetic-only benchmark runner with explicit normal calibration isolation."""

from __future__ import annotations

import hashlib
import os
import platform
import random
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from industrialguard.benchmarking.synthetic_scope import SyntheticExperimentScope
from industrialguard.evaluation.diagnostic_contract import build_per_image_diagnostic
from industrialguard.evaluation.metrics import select_threshold
from industrialguard.mlops.provenance import collect_source_provenance

from .adapters import adapter_for
from .contracts import (
    BENCHMARK_SCHEMA_VERSION,
    BenchmarkResult,
    fingerprint_json,
    utc_now,
)
from .metrics import image_metrics, pixel_metrics

if TYPE_CHECKING:
    from industrialguard.data.governance_enforcement import ExecutionAuthorization


@dataclass(frozen=True)
class SyntheticSample:
    sample_id: str
    image: torch.Tensor
    label: int
    mask: torch.Tensor | np.ndarray | None = None
    dataset_id: str = "synthetic-phase10"


class SyntheticBenchmarkRunner:
    """An intentionally synthetic-only runner; real manifests need the Phase 9 gate."""

    def __init__(self, *, seed: int = 42, threshold_quantile: float = 0.995):
        if not 0 < threshold_quantile < 1:
            raise ValueError("threshold_quantile must be in (0, 1)")
        self.seed = int(seed)
        self.threshold_quantile = float(threshold_quantile)

    @staticmethod
    def _require_synthetic_authorization(
        authorization: Any,
    ) -> ExecutionAuthorization | SyntheticExperimentScope:
        if type(authorization) is SyntheticExperimentScope:
            authorization.verify_current()
            return authorization
        from industrialguard.data.governance_enforcement import ExecutionAuthorization

        if (
            not isinstance(authorization, ExecutionAuthorization)
            or not authorization.is_validated
        ):
            raise PermissionError(
                "Synthetic benchmark requires a validator-issued synthetic_test authorization"
            )
        if (
            authorization.usage != "synthetic_test"
            or not authorization.dataset_id.startswith("synthetic-")
        ):
            raise PermissionError(
                "Phase 10 runner accepts only synthetic_test authorization"
            )
        authorization.verify_current()
        return authorization

    @staticmethod
    def _validate_samples(
        samples: Sequence[SyntheticSample], *, role: str
    ) -> list[SyntheticSample]:
        if not samples:
            raise ValueError(f"{role} samples cannot be empty")
        output = list(samples)
        ids: set[str] = set()
        for row in output:
            if not isinstance(row, SyntheticSample):
                raise TypeError(f"{role} records must be SyntheticSample instances")
            if (
                not isinstance(row.sample_id, str)
                or not row.sample_id
                or row.sample_id in ids
            ):
                raise ValueError(f"{role} sample IDs must be non-empty and unique")
            sample_path = PureWindowsPath(row.sample_id)
            if (
                sample_path.is_absolute()
                or PurePosixPath(row.sample_id).is_absolute()
                or ".." in sample_path.parts
            ):
                raise ValueError(
                    "Synthetic sample IDs cannot be absolute or traversal paths"
                )
            ids.add(row.sample_id)
            if not isinstance(row.dataset_id, str) or not row.dataset_id.startswith(
                "synthetic"
            ):
                raise PermissionError(
                    "Synthetic benchmark records must use synthetic dataset IDs"
                )
            if isinstance(row.label, bool) or row.label not in (0, 1):
                raise ValueError("Synthetic sample labels must be binary")
            if not isinstance(row.image, torch.Tensor) or row.image.ndim != 3:
                raise ValueError("Synthetic sample image must be a CHW tensor")
            if not torch.isfinite(row.image).all():
                raise ValueError("Synthetic sample images must be finite")
        image_hashes = [_image_fingerprint(row.image) for row in output]
        if len(set(image_hashes)) != len(image_hashes):
            raise ValueError(f"{role} samples contain duplicate image content")
        return output

    def fit(
        self,
        model,
        train_loader,
        validation_loader=None,
        *,
        authorization: Any,
        penalty_loader=None,
        **fit_kwargs,
    ):
        """Call native model fit only with in-memory normal synthetic batches."""
        auth = self._require_synthetic_authorization(authorization)
        for split_name, loader in (
            ("training", train_loader),
            ("validation", validation_loader),
            ("penalty", penalty_loader),
        ):
            if loader is None:
                continue
            if not isinstance(loader, (list, tuple)):
                raise PermissionError(
                    f"Synthetic {split_name} loader must be an in-memory list/tuple"
                )
            if split_name != "penalty" and not loader:
                raise ValueError(f"Synthetic {split_name} loader cannot be empty")
            for batch in loader:
                if not isinstance(batch, Mapping) or not isinstance(
                    batch.get("image"), torch.Tensor
                ):
                    raise TypeError(
                        f"Synthetic {split_name} batches require an image tensor"
                    )
                if {"path", "image_path", "mask_path", "filepath"} & set(batch):
                    raise PermissionError(
                        "Synthetic loader cannot contain file-backed paths"
                    )
                dataset = batch.get("dataset")
                if dataset is not None and (
                    not isinstance(dataset, str) or not dataset.startswith("synthetic")
                ):
                    raise PermissionError(
                        "Synthetic benchmark batch cannot claim a real dataset identity"
                    )
                if split_name != "penalty" and "label" not in batch:
                    raise ValueError(
                        f"Synthetic {split_name} batch must provide binary labels"
                    )
                if split_name != "penalty":
                    labels = torch.as_tensor(batch["label"])
                    allowed = labels.new_tensor((0, 1))
                    if not torch.isin(labels, allowed).all() or torch.any(labels != 0):
                        raise ValueError(
                            f"Phase 10 {split_name} samples must be normal-only"
                        )
        kwargs = dict(fit_kwargs)
        kwargs["authorization"] = auth
        if validation_loader is not None:
            kwargs["validation_authorization"] = auth
        if penalty_loader is not None:
            kwargs["penalty_loader"] = penalty_loader
        with _isolated_seed(self.seed):
            model.fit(train_loader, validation_loader, **kwargs)
        return model

    @staticmethod
    def _predict(
        model, samples: Sequence[SyntheticSample], device: str | torch.device
    ) -> tuple[list[float], list[np.ndarray], list[int], list[dict[str, Any] | None]]:
        scores: list[float] = []
        maps: list[np.ndarray] = []
        non_finite: list[int] = []
        native_diagnostics: list[dict[str, Any] | None] = []
        adapter = adapter_for(model)
        grouped: dict[tuple[int, ...], list[int]] = {}
        for index, sample in enumerate(samples):
            grouped.setdefault(tuple(sample.image.shape), []).append(index)
        scores = [0.0] * len(samples)
        maps = [np.empty((0, 0), dtype=np.float64)] * len(samples)
        non_finite = [0] * len(samples)
        native_diagnostics = [None] * len(samples)
        model.eval()
        with torch.inference_mode():
            for indexes in grouped.values():
                image_batch = torch.stack(
                    [samples[index].image for index in indexes]
                ).to(device)
                sample_ids = [samples[index].sample_id for index in indexes]
                output = adapter.predict(model, image_batch, sample_ids)
                batch_scores = (
                    output.image_score.detach().float().cpu().reshape(-1).numpy()
                )
                batch_maps = output.anomaly_map.detach().float().cpu().numpy()
                if batch_maps.ndim == 4 and batch_maps.shape[1] == 1:
                    batch_maps = batch_maps[:, 0]
                if batch_maps.ndim != 3 or batch_maps.shape[0] != len(indexes):
                    raise ValueError("Anomaly maps must have shape B,H,W or B,1,H,W")
                if batch_scores.shape != (len(indexes),):
                    raise ValueError(
                        "Image scores must contain one scalar per input sample"
                    )
                diagnostics = adapter.diagnostics(model, len(indexes))
                for offset, index in enumerate(indexes):
                    score = float(batch_scores[offset])
                    anomaly_map = batch_maps[offset].astype(np.float64, copy=False)
                    scores[index] = score
                    maps[index] = anomaly_map
                    non_finite[index] = int(not np.isfinite(score)) + int(
                        (~np.isfinite(anomaly_map)).sum()
                    )
                    diagnostic = diagnostics[offset]
                    native_diagnostics[index] = (
                        dict(diagnostic) if diagnostic is not None else None
                    )
        return scores, maps, non_finite, native_diagnostics

    @staticmethod
    def _sample_fingerprint(samples: Sequence[SyntheticSample]) -> str:
        records = []
        for sample in sorted(samples, key=lambda row: row.sample_id):
            image = sample.image.detach().cpu().contiguous().numpy()
            mask_hash = None
            if sample.mask is not None:
                mask = (
                    sample.mask.detach().cpu().numpy()
                    if isinstance(sample.mask, torch.Tensor)
                    else np.asarray(sample.mask)
                )
                mask_hash = hashlib.sha256(
                    str(mask.dtype).encode("ascii")
                    + b"\0"
                    + np.ascontiguousarray(mask).tobytes()
                ).hexdigest()
            records.append(
                {
                    "sample_id": sample.sample_id,
                    "dataset_id": sample.dataset_id,
                    "label": sample.label,
                    "image_shape": list(image.shape),
                    "image_dtype": str(image.dtype),
                    "image_sha256": _image_fingerprint(sample.image),
                    "mask_sha256": mask_hash,
                }
            )
        return fingerprint_json(records)

    def run(
        self,
        model,
        calibration_samples: Sequence[SyntheticSample],
        evaluation_samples: Sequence[SyntheticSample],
        *,
        authorization: Any,
        device: str | torch.device = "cpu",
        model_version: str | None = None,
        checkpoint_path: str | Path | None = None,
        created_at: str | None = None,
        performance: Mapping[str, Any] | None = None,
    ) -> BenchmarkResult:
        auth = self._require_synthetic_authorization(authorization)
        calibration = self._validate_samples(calibration_samples, role="calibration")
        evaluation = self._validate_samples(evaluation_samples, role="evaluation")
        if isinstance(auth, SyntheticExperimentScope):
            auth.verify_samples(calibration, role="calibration")
            auth.verify_samples(evaluation, role="test")
        dataset_ids = {sample.dataset_id for sample in (*calibration, *evaluation)}
        if len(dataset_ids) != 1:
            raise ValueError(
                "All calibration/evaluation records must share one dataset identity"
            )
        if any(sample.label != 0 for sample in calibration):
            raise ValueError("Threshold calibration may consume normal samples only")
        for sample in calibration:
            if sample.mask is not None:
                raw_mask = (
                    sample.mask.detach().cpu().numpy()
                    if isinstance(sample.mask, torch.Tensor)
                    else np.asarray(sample.mask)
                )
                if (
                    not np.isfinite(raw_mask).all()
                    or not np.isin(raw_mask, (0, 1, False, True)).all()
                    or np.asarray(raw_mask).any()
                ):
                    raise ValueError(
                        f"Normal calibration sample {sample.sample_id} must have an empty binary mask"
                    )
        overlap = {item.sample_id for item in calibration} & {
            item.sample_id for item in evaluation
        }
        if overlap:
            raise ValueError(
                f"Calibration/evaluation sample identity overlap: {sorted(overlap)}"
            )
        calibration_image_hashes = {
            _image_fingerprint(sample.image) for sample in calibration
        }
        evaluation_image_hashes = {
            _image_fingerprint(sample.image) for sample in evaluation
        }
        if calibration_image_hashes & evaluation_image_hashes:
            raise ValueError(
                "Exact image content overlap between calibration and evaluation samples"
            )
        if not bool(getattr(model, "fitted", False)):
            raise RuntimeError("Synthetic benchmark requires a fitted model")

        # Calibration is completed and frozen before evaluation records are read.
        calibration_timestamp = utc_now()
        calibration_scores, calibration_maps, calibration_invalid, _ = self._predict(
            model, calibration, device
        )
        if any(calibration_invalid):
            raise ValueError("Normal calibration produced non-finite model outputs")
        image_threshold = select_threshold(
            np.zeros(len(calibration_scores), dtype=np.uint8),
            calibration_scores,
            method="normal_quantile",
            quantile=self.threshold_quantile,
        )
        pixel_calibration = np.concatenate(
            [item.reshape(-1) for item in calibration_maps]
        )
        pixel_threshold = float(np.quantile(pixel_calibration, self.threshold_quantile))

        evaluation_scores, evaluation_maps, invalid_counts, model_diagnostics = (
            self._predict(model, evaluation, device)
        )
        labels = [sample.label for sample in evaluation]
        masks: list[np.ndarray] = []
        valid_mask_maps: list[np.ndarray] = []
        missing_mask_ids: list[str] = []
        for sample, anomaly_map in zip(evaluation, evaluation_maps, strict=True):
            if sample.mask is None:
                missing_mask_ids.append(sample.sample_id)
                continue
            mask = (
                sample.mask.detach().cpu().numpy()
                if isinstance(sample.mask, torch.Tensor)
                else np.asarray(sample.mask)
            )
            if (
                not np.isfinite(mask).all()
                or not np.isin(mask, (0, 1, False, True)).all()
            ):
                raise ValueError(
                    f"Mask for {sample.sample_id} must contain finite binary values"
                )
            mask = np.squeeze(mask).astype(bool)
            if mask.shape != anomaly_map.shape:
                raise ValueError(
                    f"Mask and anomaly map dimensions differ for {sample.sample_id}"
                )
            if sample.label == 0 and mask.any():
                raise ValueError(
                    f"Normal sample {sample.sample_id} has a non-empty mask"
                )
            if sample.label == 1 and not mask.any():
                raise ValueError(
                    f"Anomalous sample {sample.sample_id} requires a non-empty mask"
                )
            masks.append(mask)
            valid_mask_maps.append(anomaly_map)

        image_report = image_metrics(labels, evaluation_scores, image_threshold)
        pixel_report = (
            pixel_metrics(masks, valid_mask_maps, pixel_threshold)
            if masks
            else {
                "auroc": None,
                "average_precision": None,
                "aupro": None,
                "precision": None,
                "recall": None,
                "dice": None,
                "iou": None,
                "confusion": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
                "ground_truth_defect_pixels": 0,
                "predicted_defect_pixels": 0,
                "false_positive_background_pixels": 0,
                "non_finite_score_count": 0,
                "undefined_behavior": "pixel metrics unavailable because no masks were provided",
            }
        )
        predictions = [
            int(np.isfinite(score) and score >= image_threshold)
            for score in evaluation_scores
        ]
        rows = []
        mask_by_id = {
            sample.sample_id: (sample.mask, sample.label) for sample in evaluation
        }
        pixel_rows: dict[str, dict[str, int]] = {}
        for sample, anomaly_map in zip(evaluation, evaluation_maps, strict=True):
            if sample.mask is None:
                continue
            record_mask, _ = mask_by_id[sample.sample_id]
            if record_mask is None:
                continue
            truth = (
                record_mask.detach().cpu().numpy()
                if isinstance(record_mask, torch.Tensor)
                else np.asarray(record_mask)
            )
            truth = np.squeeze(truth).astype(bool)
            predicted = np.isfinite(anomaly_map) & (anomaly_map >= pixel_threshold)
            counts = {
                "tp": int(np.logical_and(truth, predicted).sum()),
                "fp": int(np.logical_and(~truth, predicted).sum()),
                "fn": int(np.logical_and(truth, ~predicted).sum()),
                "tn": int(np.logical_and(~truth, ~predicted).sum()),
            }
            pixel_rows[sample.sample_id] = counts
        for sample, score, anomaly_map, prediction, invalid in zip(
            evaluation,
            evaluation_scores,
            evaluation_maps,
            predictions,
            invalid_counts,
            strict=True,
        ):
            classification = (
                "tp"
                if sample.label == 1 and prediction
                else "fn"
                if sample.label == 1
                else "fp"
                if prediction
                else "tn"
            )
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "label": sample.label,
                    "image_score": score if np.isfinite(score) else None,
                    "image_prediction": prediction,
                    "image_outcome": classification,
                    "anomaly_map_shape": list(anomaly_map.shape),
                    "input_shape": list(sample.image.shape),
                    "non_finite_value_count": invalid,
                    "ground_truth_available": sample.mask is not None,
                    "pixel_confusion": pixel_rows.get(sample.sample_id),
                    "predicted_defect_pixels": (
                        pixel_rows[sample.sample_id]["tp"]
                        + pixel_rows[sample.sample_id]["fp"]
                    )
                    if sample.sample_id in pixel_rows
                    else None,
                    "ground_truth_defect_pixels": (
                        pixel_rows[sample.sample_id]["tp"]
                        + pixel_rows[sample.sample_id]["fn"]
                    )
                    if sample.sample_id in pixel_rows
                    else None,
                    "predicted_to_ground_truth_area_ratio": _area_ratio(
                        pixel_rows.get(sample.sample_id)
                    ),
                }
            )
            rows[-1]["diagnostic_record"] = build_per_image_diagnostic(
                model_name=str(getattr(model, "model_name", type(model).__name__)),
                sample_id=sample.sample_id,
                image_score=score,
                input_shape=tuple(int(value) for value in sample.image.shape),
                anomaly_map_shape=tuple(int(value) for value in anomaly_map.shape),
                thresholds={
                    "image": image_threshold,
                    "pixel": pixel_threshold,
                    "selection": "normal_quantile",
                },
                threshold_source="synthetic normal-only calibration",
                ground_truth_available=sample.mask is not None,
                model_diagnostic=model_diagnostics[len(rows) - 1],
            ).to_dict()
        raw_model_config = getattr(model, "model_config", {})
        model_config = _safe_configuration(raw_model_config)
        config_fingerprint = fingerprint_json(model_config)
        if checkpoint_path is not None and not Path(checkpoint_path).is_file():
            raise FileNotFoundError(
                f"Checkpoint fingerprint source does not exist: {checkpoint_path}"
            )
        checkpoint_fingerprint = (
            _sha256(checkpoint_path) if checkpoint_path is not None else None
        )
        data_fingerprint = self._sample_fingerprint([*calibration, *evaluation])
        calibration_fingerprint = self._sample_fingerprint(calibration)
        provenance = {
            "image": {
                "value": image_threshold,
                "type": "normal_quantile",
                "quantile": self.threshold_quantile,
                "source": "synthetic normal-only calibration",
                "split": "synthetic_calibration",
                "sample_count": len(calibration),
                "dataset_id": calibration[0].dataset_id,
                "sample_fingerprint": calibration_fingerprint,
                "calibration_run_id": f"synthetic-calibration-{calibration_fingerprint[:20]}",
                "calibration_timestamp": calibration_timestamp,
                "protocol": "normal scores only; threshold frozen before evaluation",
            },
            "pixel": {
                "value": pixel_threshold,
                "type": "normal_quantile",
                "quantile": self.threshold_quantile,
                "source": "synthetic normal-only calibration",
                "split": "synthetic_calibration",
                "sample_count": len(calibration),
                "dataset_id": calibration[0].dataset_id,
                "sample_fingerprint": calibration_fingerprint,
                "calibration_run_id": f"synthetic-calibration-{calibration_fingerprint[:20]}",
                "calibration_timestamp": calibration_timestamp,
                "protocol": "normal map scores only; threshold frozen before evaluation",
            },
        }
        metrics_payload = {"image": image_report, "pixel": pixel_report}
        source_provenance = collect_source_provenance(Path.cwd())
        safe_source_provenance = {
            key: source_provenance.get(key)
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
        model_name = str(getattr(model, "model_name", type(model).__name__))
        model_version = model_version or getattr(model, "model_version", None)
        environment = _environment(device)
        random_seeds = {
            "benchmark": self.seed,
            "model": model_config.get("seed")
            if isinstance(model_config, Mapping)
            and isinstance(model_config.get("seed"), int)
            else None,
        }
        result_core = {
            "schema_version": BENCHMARK_SCHEMA_VERSION,
            "model_name": model_name,
            "model_version": model_version,
            "model_configuration": model_config,
            "model_config_fingerprint": config_fingerprint,
            "checkpoint_fingerprint": checkpoint_fingerprint,
            "dataset_id": next(iter(dataset_ids)),
            "dataset_split": "synthetic_evaluation",
            "dataset_fingerprint": data_fingerprint,
            "sample_count": len(evaluation),
            "metrics": metrics_payload,
            "threshold_provenance": provenance,
            "diagnostic_rows": rows,
            "source_provenance": safe_source_provenance,
            "performance": performance or {},
            "environment": environment,
            "random_seeds": random_seeds,
        }
        results_fingerprint = fingerprint_json(_fingerprint_view(result_core))
        native = adapter_for(model).collection_diagnostics(model)
        return BenchmarkResult(
            schema_version=BENCHMARK_SCHEMA_VERSION,
            run_id=f"synthetic-{uuid.uuid4().hex}",
            created_at=created_at or utc_now(),
            model_name=model_name,
            model_version=model_version,
            model_configuration=model_config,
            model_config_fingerprint=config_fingerprint,
            checkpoint_fingerprint=checkpoint_fingerprint,
            dataset_id=next(iter(dataset_ids)),
            dataset_split="synthetic_evaluation",
            dataset_authorization_status=(
                "synthetic_scope_verified"
                if isinstance(auth, SyntheticExperimentScope)
                else f"authorized:{auth.usage}"
            ),
            data_designation="synthetic",
            sample_count=len(evaluation),
            image_metrics=image_report,
            pixel_metrics=pixel_report,
            threshold_provenance=provenance,
            performance=dict(performance or {}),
            environment=environment,
            random_seeds=random_seeds,
            source_provenance=safe_source_provenance,
            dataset_fingerprint=data_fingerprint,
            results_fingerprint=results_fingerprint,
            diagnostics={
                "per_image": rows,
                "native": {model_name: native} if native is not None else None,
                "missing_mask_sample_ids": missing_mask_ids,
                "invalid_output_values": sum(invalid_counts),
            },
            warnings=(
                "SYNTHETIC ONLY: this result is not evidence of industrial performance.",
            )
            + (
                ("Pixel metrics are unavailable for samples with missing masks.",)
                if missing_mask_ids
                else ()
            ),
        )


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _image_fingerprint(image: torch.Tensor) -> str:
    value = image.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _fingerprint_view(value: Any) -> Any:
    """Exclude run/time identifiers while retaining measured result content."""
    if isinstance(value, Mapping):
        return {
            key: _fingerprint_view(item)
            for key, item in value.items()
            if key not in {"created_at", "calibration_timestamp", "run_id"}
        }
    if isinstance(value, list):
        return [_fingerprint_view(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_fingerprint_view(item) for item in value)
    return value


def _safe_configuration(value: Any) -> Any:
    """Remove credential and local-path fields before storing model config."""
    blocked = (
        "token",
        "secret",
        "password",
        "credential",
        "authorization",
        "filepath",
        "file_path",
        "checkpoint_path",
        "teacher_checkpoint",
        "path",
    )
    if isinstance(value, Mapping):
        return {
            str(key): _safe_configuration(item)
            for key, item in value.items()
            if not any(fragment in str(key).lower() for fragment in blocked)
        }
    if isinstance(value, (list, tuple)):
        return [_safe_configuration(item) for item in value]
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, Path):
        return None
    if isinstance(value, str) and (
        PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute()
    ):
        return None
    return value


def _area_ratio(counts: Mapping[str, int] | None) -> float | None:
    if counts is None:
        return None
    ground_truth = counts["tp"] + counts["fn"]
    if ground_truth == 0:
        return None
    return (counts["tp"] + counts["fp"]) / ground_truth


class _isolated_seed:
    """Seed one synthetic fit while restoring caller RNG/global cuDNN state."""

    def __init__(self, seed: int):
        self.seed = seed

    def __enter__(self):
        import copy

        self.python_state = random.getstate()
        self.numpy_state = np.random.get_state()
        self.torch_state = torch.random.get_rng_state()
        self.cuda_states = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        self.cudnn_deterministic = torch.backends.cudnn.deterministic
        self.cudnn_benchmark = torch.backends.cudnn.benchmark
        self.numpy_state = copy.deepcopy(self.numpy_state)
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        random.setstate(self.python_state)
        np.random.set_state(self.numpy_state)
        torch.random.set_rng_state(self.torch_state)
        if self.cuda_states is not None:
            torch.cuda.set_rng_state_all(self.cuda_states)
        torch.backends.cudnn.deterministic = self.cudnn_deterministic
        torch.backends.cudnn.benchmark = self.cudnn_benchmark
        return False


def _environment(device: str | torch.device) -> dict[str, Any]:
    resolved = torch.device(device)
    cuda = resolved.type == "cuda" and torch.cuda.is_available()
    gpu = torch.cuda.get_device_properties(resolved) if cuda else None
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "platform": platform.system(),
        "device_requested": str(device),
        "device_resolved": str(resolved),
        "gpu_name": torch.cuda.get_device_name(resolved) if gpu else None,
        "gpu_vram_bytes": int(gpu.total_memory) if gpu else None,
        "compute_capability": list(torch.cuda.get_device_capability(resolved))
        if gpu
        else None,
        "cpu_count": os.cpu_count(),
    }
