"""Validated unified metric calculations built on existing project metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from industrialguard.evaluation.metrics import (
    pixel_ranking_metrics,
    ranking_metrics,
    segmentation_metrics,
)


def binary_confusion(labels: Any, predictions: Any) -> dict[str, int]:
    truth = np.asarray(labels)
    predicted = np.asarray(predictions)
    if (
        truth.ndim != 1
        or predicted.ndim != 1
        or truth.size != predicted.size
        or not truth.size
    ):
        raise ValueError("labels and predictions must be non-empty aligned vectors")
    if not np.isin(truth, (0, 1)).all() or not np.isin(predicted, (0, 1)).all():
        raise ValueError("labels and predictions must be binary")
    tp = int(np.logical_and(truth == 1, predicted == 1).sum())
    fp = int(np.logical_and(truth == 0, predicted == 1).sum())
    tn = int(np.logical_and(truth == 0, predicted == 0).sum())
    fn = int(np.logical_and(truth == 1, predicted == 0).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def image_metrics(
    labels: Sequence[int], scores: Sequence[float], threshold: float
) -> dict[str, Any]:
    target = np.asarray(labels)
    values = np.asarray(scores, dtype=np.float64)
    if (
        target.ndim != 1
        or values.ndim != 1
        or target.size != values.size
        or not target.size
    ):
        raise ValueError("image labels and scores must be non-empty aligned vectors")
    if not np.isin(target, (0, 1)).all() or not np.isfinite(threshold):
        raise ValueError("image labels must be binary and threshold finite")
    finite = np.isfinite(values)
    ranking = ranking_metrics(target, values)
    pred = np.where(finite, values >= threshold, False).astype(np.uint8)
    confusion = binary_confusion(target.astype(np.uint8), pred)
    segmentation = segmentation_metrics(
        target.astype(bool), np.where(finite, values, -np.inf), threshold
    )
    return {
        "positive_class": 1,
        "score_direction": "higher_is_more_anomalous",
        "auroc": ranking["auroc"],
        "average_precision": ranking["average_precision"],
        "precision": segmentation["precision"],
        "recall": segmentation["recall"],
        "f1": segmentation["f1"],
        "confusion": confusion,
        "non_finite_score_count": int((~finite).sum()),
        "undefined_behavior": "ranking metrics are null for empty or single-class labels; precision/recall are null when denominator is zero",
    }


def pixel_metrics(
    masks: Sequence[np.ndarray], maps: Sequence[np.ndarray], threshold: float
) -> dict[str, Any]:
    if len(masks) != len(maps) or not masks:
        raise ValueError("pixel masks and maps must be non-empty and aligned")
    for index, (mask, anomaly_map) in enumerate(zip(masks, maps, strict=True)):
        if np.asarray(mask).shape != np.asarray(anomaly_map).shape:
            raise ValueError(f"mask/map dimensions differ for record {index}")
    truth_rows = [np.asarray(mask, dtype=bool) for mask in masks]
    score_rows = [np.asarray(anomaly_map, dtype=np.float64) for anomaly_map in maps]
    finite_rows = [np.isfinite(score) for score in score_rows]
    valid_truth = np.concatenate(
        [truth[finite] for truth, finite in zip(truth_rows, finite_rows, strict=True)]
    )
    valid_scores = np.concatenate(
        [score[finite] for score, finite in zip(score_rows, finite_rows, strict=True)]
    )
    ranking = (
        ranking_metrics(valid_truth.astype(np.uint8), valid_scores)
        if valid_scores.size
        else {"auroc": None, "average_precision": None}
    )
    # The existing AUPRO implementation accepts regular arrays. Keep its
    # collection semantics for equal shapes; for ragged images report the
    # arithmetic mean of defined per-image AUPRO values explicitly.
    if all(finite.all() for finite in finite_rows):
        try:
            if len({score.shape for score in score_rows}) == 1:
                pro = pixel_ranking_metrics(np.stack(truth_rows), np.stack(score_rows))[
                    "aupro"
                ]
            else:
                per_image_pro = [
                    pixel_ranking_metrics([truth], [score])["aupro"]
                    for truth, score in zip(truth_rows, score_rows, strict=True)
                ]
                defined = [float(value) for value in per_image_pro if value is not None]
                pro = float(np.mean(defined)) if defined else None
        except (ValueError, FloatingPointError):
            pro = None
    else:
        pro = None
    predicted_rows = [
        np.where(finite, score >= threshold, False)
        for score, finite in zip(score_rows, finite_rows, strict=True)
    ]
    confusion = binary_confusion(
        np.concatenate([truth.reshape(-1) for truth in truth_rows]).astype(np.uint8),
        np.concatenate([row.reshape(-1) for row in predicted_rows]).astype(np.uint8),
    )
    tp, fp, fn = confusion["tp"], confusion["fp"], confusion["fn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    iou = tp / (tp + fp + fn) if tp + fp + fn else None
    return {
        "positive_class": 1,
        "score_direction": "higher_is_more_anomalous",
        "auroc": ranking["auroc"],
        "average_precision": ranking["average_precision"],
        "aupro": pro,
        "precision": precision,
        "recall": recall,
        "dice": dice,
        "iou": iou,
        "confusion": confusion,
        "ground_truth_defect_pixels": int(sum(row.sum() for row in truth_rows)),
        "predicted_defect_pixels": int(sum(row.sum() for row in predicted_rows)),
        "false_positive_background_pixels": fp,
        "non_finite_score_count": int(sum((~finite).sum() for finite in finite_rows)),
        "aupro_aggregation": "collection-level for equal-sized images; mean of defined per-image AUPRO for different image dimensions",
        "undefined_behavior": "ranking metrics are null for single-class pixels; AUPRO is null when undefined or any map score is non-finite; overlap metrics are null for zero denominators",
    }
