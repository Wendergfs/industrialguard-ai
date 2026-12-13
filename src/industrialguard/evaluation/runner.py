"""Leakage-safe validation thresholding and test evaluation."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from ..data.calibration_contracts import (
    AuthorizedCalibrationSource,
    VerifiedCalibrationSample,
)
from ..data.governance_enforcement import ExecutionAuthorization
from ..data.validation_manifest import (
    ValidatedCalibrationInput,
)
from .collection_snapshot import build_collection_snapshot
from .diagnostic_contract import build_per_image_diagnostic
from .metadata_contract import build_evaluation_metadata
from .metrics import (
    aggregate_by_category,
    measure_inference,
    pixel_ranking_metrics,
    ranking_metrics,
    segmentation_metrics,
    select_threshold,
    threshold_sweep,
)


def bind_calibration_loader(
    loader,
    authorization: ExecutionAuthorization,
    *,
    categories: set[str],
):
    """Reject legacy generic loaders; metadata attributes are not provenance."""
    del loader, authorization, categories
    raise PermissionError(
        "Generic calibration DataLoaders are no longer accepted; use an "
        "AuthorizedCalibrationSource issued by IndustrialDataModule"
    )


def _collect_calibration_source(
    model,
    data_module,
    source: AuthorizedCalibrationSource,
    device: str | torch.device,
) -> dict[str, dict[str, Any]]:
    """Consume verified samples in controlled batches before thresholding."""
    if type(source) is not AuthorizedCalibrationSource:
        raise PermissionError("Normal calibration requires AuthorizedCalibrationSource")
    authorization = source.authorization
    if (
        not authorization.is_validated
        or authorization.usage != "calibration"
        or getattr(data_module, "calibration_authorization", None) is not authorization
        or source.dataset_id != getattr(data_module, "dataset_name", None)
        or set(getattr(data_module, "categories", ())) != {source.category}
    ):
        raise PermissionError(
            "Calibration source does not match the DataModule capability scope"
        )
    iterator_factory = getattr(data_module, "iter_calibration_samples", None)
    if not callable(iterator_factory):
        raise PermissionError(
            "DataModule does not provide verified calibration samples"
        )

    expected_ids = set(source.expected_sample_ids)
    observed_ids: set[str] = set()
    consumed: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "labels": [],
            "scores": [],
            "maps": [],
            "masks": [],
            "sample_ids": [],
            "canonical_sample_ids": [],
            "diagnostics": [],
            "input_shape": None,
            "ground_truth_available": [],
        }
    )
    batch_size = getattr(data_module, "batch_size", 1)
    if type(batch_size) is not int or batch_size < 1:
        raise PermissionError("DataModule calibration batch size is invalid")
    pending: list[VerifiedCalibrationSample] = []
    model.eval()
    diagnostics_enabled = bool(getattr(model, "diagnostics_enabled", False))

    def predict_pending(samples: list[VerifiedCalibrationSample]) -> None:
        if not samples:
            return
        authorization.verify_current()
        images = torch.stack([sample.image_tensor for sample in samples]).to(device)
        masks = torch.stack([sample.mask_tensor for sample in samples]).to(device)
        for index, sample in enumerate(samples):
            if (
                sample.source is not source
                or sample.role != "CALIBRATION"
                or sample.dataset_id != source.dataset_id
                or sample.category != source.category
                or sample.label != 0
                or sample.sample_id not in expected_ids
            ):
                raise PermissionError(
                    "Consumed sample differs from the authorized source"
                )
            row = authorization.authorized_record(
                category=sample.category,
                image_ref=sample.image_ref,
                usage_role="CALIBRATION",
            )
            source_row = source.record_for(sample.sample_id)
            if (
                row.get("sample_id") != sample.sample_id
                or row.get("image_sha256") != sample.image_bytes_sha256
                or row.get("role") != "CALIBRATION"
                or row.get("label") != 0
                or sample.archive_ref != source_row["archive_ref"]
                or sample.inventory_ref != source_row["inventory_ref"]
                or sample.image_file_identity != source_row["image_file_identity"]
                or sample.transform_identity != source.transform_identity
            ):
                raise PermissionError(
                    "Sample provenance differs from its authorized source record"
                )
            sample.verify_tensor_integrity()
            sample.verify_tensors(images[index], masks[index])

        if getattr(model, "model_name", None) == "efficientad":
            output = model.predict(
                images, sample_ids=[sample.sample_id for sample in samples]
            )
        else:
            output = model.predict(images)
        # Detect models that mutate their input tensors in place. These outputs
        # are discarded by raising before they can enter threshold selection.
        for index, sample in enumerate(samples):
            sample.verify_tensors(images[index], masks[index])

        maps = output.anomaly_map.detach().float().cpu().numpy()
        scores = output.image_score.detach().float().cpu().numpy()
        prediction_diagnostics = getattr(model, "last_prediction_diagnostics", None)
        if diagnostics_enabled and (
            prediction_diagnostics is None or len(prediction_diagnostics) != len(scores)
        ):
            raise RuntimeError(
                "Enabled model diagnostics must provide one summary per image"
            )
        if diagnostics_enabled:
            assert prediction_diagnostics is not None
        for index, sample in enumerate(samples):
            bucket = consumed[sample.category]
            if bucket["input_shape"] is None:
                bucket["input_shape"] = tuple(int(value) for value in images.shape[1:])
            bucket["labels"].append(0)
            bucket["scores"].append(float(scores[index]))
            bucket["maps"].append(maps[index, 0])
            bucket["masks"].append(masks[index, 0].detach().cpu().numpy().astype(bool))
            bucket["sample_ids"].append(sample.sample_id)
            bucket["canonical_sample_ids"].append(sample.sample_id)
            bucket["ground_truth_available"].append(False)
            if diagnostics_enabled:
                assert prediction_diagnostics is not None
                bucket["diagnostics"].append(prediction_diagnostics[index])

    for sample in iterator_factory(source):
        if type(sample) is not VerifiedCalibrationSample:
            raise PermissionError(
                "DataModule yielded a non-verified calibration sample"
            )
        if sample.sample_id not in expected_ids or sample.sample_id in observed_ids:
            raise PermissionError(
                "Calibration stream contains an extra or duplicate sample ID"
            )
        observed_ids.add(sample.sample_id)
        pending.append(sample)
        if len(pending) == batch_size:
            predict_pending(pending)
            pending = []
    if pending:
        predict_pending(pending)
    if observed_ids != expected_ids:
        raise PermissionError(
            "Calibration stream omitted one or more authorized sample IDs"
        )
    return consumed


def _collect(
    model,
    loader,
    device: str | torch.device,
    *,
    authorization: ExecutionAuthorization | None = None,
    usage_role: str | None = None,
) -> dict[str, dict[str, Any]]:
    diagnostics_enabled = bool(getattr(model, "diagnostics_enabled", False))
    collected: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "labels": [],
            "scores": [],
            "maps": [],
            "masks": [],
            "sample_ids": [],
            "canonical_sample_ids": [],
            "diagnostics": [],
            "input_shape": None,
            "ground_truth_available": [],
        }
    )
    consumed_sample_ids: list[str] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            if authorization is not None:
                if usage_role is None:
                    raise ValueError(
                        "Governed collection requires an explicit usage role"
                    )
                authorization.verify_batch(batch, usage_role=usage_role)
                raw_ids = batch["sample_id"]
                consumed_sample_ids.extend(
                    [raw_ids] if isinstance(raw_ids, str) else list(raw_ids)
                )
            images = batch["image"].to(device)
            if getattr(model, "model_name", None) == "efficientad":
                output = model.predict(images, sample_ids=batch.get("sample_id"))
            else:
                output = model.predict(images)
            maps = output.anomaly_map.detach().float().cpu().numpy()
            scores = output.image_score.detach().float().cpu().numpy()
            labels = batch["label"].detach().cpu().numpy()
            masks = batch["mask"].detach().cpu().numpy()
            prediction_diagnostics = getattr(model, "last_prediction_diagnostics", None)
            if diagnostics_enabled and (
                prediction_diagnostics is None
                or len(prediction_diagnostics) != len(scores)
            ):
                raise RuntimeError(
                    "Enabled model diagnostics must provide one summary per image"
                )
        if diagnostics_enabled:
            assert prediction_diagnostics is not None
        for index, category in enumerate(batch["category"]):
            bucket = collected[category]
            if bucket["input_shape"] is None:
                bucket["input_shape"] = tuple(
                    int(dimension) for dimension in images.shape[1:]
                )
            bucket["labels"].append(int(labels[index]))
            bucket["scores"].append(float(scores[index]))
            bucket["maps"].append(maps[index, 0])
            bucket["masks"].append(masks[index, 0].astype(bool))
            bucket["ground_truth_available"].append("mask" in batch)
            sample_ids = batch.get("sample_id")
            canonical_sample_id = (
                str(sample_ids[index])
                if sample_ids is not None and sample_ids[index] is not None
                else None
            )
            bucket["canonical_sample_ids"].append(canonical_sample_id)
            bucket["sample_ids"].append(
                canonical_sample_id
                if canonical_sample_id is not None
                else str(len(bucket["labels"]) - 1)
            )
            if diagnostics_enabled:
                assert prediction_diagnostics is not None
                bucket["diagnostics"].append(prediction_diagnostics[index])
    if authorization is not None and Counter(consumed_sample_ids) != Counter(
        authorization.sample_ids
    ):
        raise PermissionError(
            "Calibration batches must consume each authorized sample exactly once"
        )
    return collected


def evaluate_model(
    model,
    data_module,
    *,
    device: str | torch.device = "cpu",
    threshold_quantile: float = 0.995,
    threshold_method: str = "normal_quantile",
    mad_multiplier: float = 3.5,
    calibration_loader=None,
    calibration_source: AuthorizedCalibrationSource | None = None,
    calibration_input: ValidatedCalibrationInput | None = None,
    provenance: Mapping[str, Any] | None = None,
    dataset_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Calibrate per category on validation data and score the official test once.

    F1 calibration retains its separately validated ``ValidatedCalibrationInput``
    path. Normal-only calibration requires an archive/inventory-bound
    ``AuthorizedCalibrationSource``; generic loaders are rejected.
    """
    authorization = getattr(data_module, "authorization", None)
    if (
        not isinstance(authorization, ExecutionAuthorization)
        or not authorization.is_validated
    ):
        raise PermissionError(
            "Evaluation runner requires a validator-issued governance authorization"
        )
    if authorization.usage not in {"benchmark", "final_evaluation", "synthetic_test"}:
        raise PermissionError(
            "Evaluation requires benchmark or final_evaluation authorization scope"
        )
    if authorization.usage != "synthetic_test" and not set(
        getattr(data_module, "categories", ())
    ).issubset(authorization.categories):
        raise PermissionError(
            "Evaluation categories exceed the governance authorization scope"
        )
    authorization.verify_current()
    validation = None
    if threshold_method == "f1":
        if calibration_loader is not None or calibration_source is not None:
            raise ValueError("F1 calibration accepts only ValidatedCalibrationInput")
        if type(calibration_input) is not ValidatedCalibrationInput:
            raise ValueError(
                "F1 calibration requires a ValidatedCalibrationInput from supervised preflight"
            )
        expected_category_set = set(getattr(data_module, "categories", ()))
        if expected_category_set and not expected_category_set.issubset(
            set(calibration_input.categories)
        ):
            raise ValueError(
                "Validated calibration input does not cover evaluation categories"
            )
        calibration_input.verify_current()
        loader = calibration_input.loader(
            batch_size=int(getattr(data_module, "batch_size", 1)),
            categories=expected_category_set or None,
        )
    else:
        if calibration_input is not None:
            raise ValueError(
                "ValidatedCalibrationInput is reserved for supervised F1 calibration"
            )
        if calibration_loader is not None:
            raise PermissionError(
                "Generic calibration DataLoaders are not accepted; use "
                "AuthorizedCalibrationSource"
            )
        if (
            authorization.usage == "synthetic_test"
            and calibration_source is None
            and hasattr(data_module, "val_dataloader")
        ):
            # Preserve the isolated synthetic test adapter; production callers
            # must provide a separately authorized CALIBRATION loader.
            loader = data_module.val_dataloader()
            validation = _collect(model, loader, device)
        else:
            if calibration_source is None:
                source_factory = getattr(data_module, "calibration_source", None)
                if not callable(source_factory):
                    raise PermissionError(
                        "Normal-only calibration requires an archive/inventory-bound source"
                    )
                calibration_source = source_factory()
            if type(calibration_source) is not AuthorizedCalibrationSource:
                raise PermissionError(
                    "Normal-only calibration requires AuthorizedCalibrationSource"
                )
            validation = _collect_calibration_source(
                model, data_module, calibration_source, device
            )
    if validation is None:
        validation = _collect(model, loader, device)
    thresholds: dict[str, dict[str, Any]] = {}
    for category, validation_data in validation.items():
        labels = np.asarray(validation_data["labels"], dtype=np.uint8)
        scores = np.asarray(validation_data["scores"], dtype=np.float64)
        maps = np.stack(validation_data["maps"])
        masks = np.stack(validation_data["masks"])
        thresholds[category] = {
            "image": select_threshold(
                labels,
                scores,
                method=threshold_method,
                quantile=threshold_quantile,
                mad_multiplier=mad_multiplier,
            ),
            "pixel": select_threshold(
                masks.reshape(-1).astype(np.uint8),
                maps.reshape(-1),
                method=threshold_method,
                quantile=threshold_quantile,
                mad_multiplier=mad_multiplier,
            ),
            "selection": threshold_method,
            "quantile": threshold_quantile,
            "mad_multiplier": mad_multiplier if threshold_method == "mad" else None,
            "validation_normal_images": int((labels == 0).sum()),
            "validation_anomalous_images": int((labels == 1).sum()),
        }
        image_candidates = np.unique(np.quantile(scores, np.linspace(0, 1, 101)))
        pixel_values = maps.reshape(-1)
        pixel_candidates = np.unique(np.quantile(pixel_values, np.linspace(0, 1, 101)))
        thresholds[category]["validation_image_curve"] = threshold_sweep(
            labels, scores, image_candidates
        )
        thresholds[category]["validation_pixel_curve"] = threshold_sweep(
            masks.reshape(-1).astype(np.uint8), pixel_values, pixel_candidates
        )
    expected_categories = getattr(data_module, "categories", None)
    if expected_categories is not None:
        missing_calibration = sorted(set(expected_categories) - set(thresholds))
        if missing_calibration:
            raise ValueError(
                "Independent calibration data is missing categories: "
                + ", ".join(missing_calibration)
            )
    # Freeze all thresholds before the test loader is read or any test score is
    # computed. This keeps the evaluation boundary explicit in the code path.
    test_loader = data_module.test_dataloader()
    if authorization.usage != "synthetic_test":
        test_authorization = getattr(test_loader, "industrialguard_authorization", None)
        if (
            not isinstance(test_authorization, ExecutionAuthorization)
            or test_authorization.usage not in {"benchmark", "final_evaluation"}
            or getattr(test_loader, "industrialguard_split", None) != "test"
            or not set(getattr(data_module, "categories", ())).issubset(
                test_authorization.categories
            )
        ):
            raise PermissionError(
                "Evaluation requires an explicitly authorized evaluation/test loader"
            )
        test_authorization.verify_current()
    test = _collect(model, test_loader, device)
    rows = []
    for category, data in test.items():
        if category not in thresholds:
            raise ValueError(
                f"No validation calibration samples for category {category}"
            )
        labels = np.asarray(data["labels"], dtype=np.uint8)
        scores = np.asarray(data["scores"], dtype=np.float64)
        masks = np.stack(data["masks"])
        maps = np.stack(data["maps"])
        image_metrics = ranking_metrics(labels, scores)
        pixel_metrics = pixel_ranking_metrics(masks, maps)
        image_segmentation = segmentation_metrics(
            labels, scores, thresholds[category]["image"]
        )
        pixel_segmentation = segmentation_metrics(
            masks, maps, thresholds[category]["pixel"]
        )
        image_threshold = thresholds[category]["image"]
        pixel_threshold = thresholds[category]["pixel"]
        per_image = []
        for index, sample_id in enumerate(data["sample_ids"]):
            image_prediction = bool(scores[index] >= image_threshold)
            image_label = bool(labels[index])
            image_outcome = (
                "tp"
                if image_label and image_prediction
                else "fn"
                if image_label
                else "fp"
                if image_prediction
                else "tn"
            )
            pixel_counts = segmentation_metrics(
                masks[index], maps[index], pixel_threshold
            )
            image_row = {
                "sample_id": sample_id,
                "label": int(labels[index]),
                "image_score": float(scores[index]),
                "image_prediction": int(image_prediction),
                "image_outcome": image_outcome,
                "pixel_tp": pixel_counts["tp"],
                "pixel_fp": pixel_counts["fp"],
                "pixel_fn": pixel_counts["fn"],
                "pixel_tn": pixel_counts["tn"],
                "pixel_precision": pixel_counts["precision"],
                "pixel_recall": pixel_counts["recall"],
                "pixel_dice": pixel_counts["dice"],
                "pixel_iou": pixel_counts["iou"],
            }
            model_diagnostic = (
                data["diagnostics"][index] if data["diagnostics"] else None
            )
            if data["diagnostics"]:
                image_row.update(data["diagnostics"][index])
            # Set the canonical record last so native diagnostics cannot replace it.
            image_row["diagnostic_record"] = build_per_image_diagnostic(
                model_name=(
                    getattr(model, "model_name", None)
                    or model.metadata().get("model", "unknown")
                ),
                sample_id=data["canonical_sample_ids"][index],
                image_score=scores[index],
                input_shape=data["input_shape"],
                anomaly_map_shape=tuple(int(size) for size in maps[index].shape),
                thresholds=thresholds[category],
                threshold_source=(
                    "independent labeled validation"
                    if threshold_method == "f1"
                    else "normal validation only"
                ),
                ground_truth_available=data["ground_truth_available"][index],
                model_diagnostic=model_diagnostic,
            ).to_dict()
            per_image.append(image_row)
        result = {
            "dataset": data_module.dataset_name,
            "category": category,
            "test_images": len(labels),
            "per_image": per_image,
            "normal_images": int((labels == 0).sum()),
            "anomalous_images": int((labels == 1).sum()),
            "image_threshold": image_threshold,
            "pixel_threshold": pixel_threshold,
            **{f"image_{key}": value for key, value in image_metrics.items()},
            **{f"pixel_{key}": value for key, value in pixel_metrics.items()},
            **{f"image_{key}": value for key, value in image_segmentation.items()},
            **{
                f"segmentation_{key}": value
                for key, value in pixel_segmentation.items()
            },
        }
        rows.append(result)
    first_batch = next(iter(data_module.test_dataloader()))["image"][:1].to(device)
    runtime = measure_inference(model, first_batch)
    first_input_shape = next(
        (
            data["input_shape"]
            for data in test.values()
            if data["input_shape"] is not None
        ),
        None,
    )
    evaluation_metadata = build_evaluation_metadata(
        model,
        input_shape=first_input_shape,
        thresholds=thresholds,
        threshold_source=(
            "independent labeled validation"
            if threshold_method == "f1"
            else "normal validation only"
        ),
        provenance=provenance,
        dataset_fingerprint=dataset_fingerprint,
    )
    canonical_metadata = evaluation_metadata.to_dict()
    snapshot_provenance = {
        "source_revision": canonical_metadata["source_revision"],
        "source_dirty": canonical_metadata["source_dirty"],
        "package_fingerprint": canonical_metadata["package_fingerprint"],
        "dataset_fingerprint": canonical_metadata["dataset_fingerprint"],
    }
    model_name = canonical_metadata["model_name"]
    model_version = canonical_metadata["model_version"]
    for result in rows:
        records = [image_row["diagnostic_record"] for image_row in result["per_image"]]
        result["diagnostic_snapshot"] = build_collection_snapshot(
            records,
            dataset=data_module.dataset_name,
            category=result["category"],
            split="test",
            model_name=model_name,
            model_version=model_version,
            provenance=snapshot_provenance,
        ).to_dict()
    if calibration_input is not None:
        calibration_data_sha256 = calibration_input.data_sha256
    elif calibration_source is not None:
        calibration_data_sha256 = calibration_source.snapshot_sha256
    else:
        calibration_data_sha256 = getattr(
            getattr(loader, "dataset", None), "data_sha256", None
        )
    return {
        "model": model.metadata(),
        "evaluation_metadata": canonical_metadata,
        "dataset": data_module.dataset_name,
        "calibration_data_sha256": calibration_data_sha256,
        "threshold_source": (
            "independent labeled validation"
            if threshold_method == "f1"
            else "normal validation only"
        ),
        "thresholds_by_category": thresholds,
        "per_category": rows,
        "dataset_macro_mean": aggregate_by_category(rows)[data_module.dataset_name][
            "macro_mean"
        ],
        "runtime": runtime,
    }
