# Phase 10.4 — Unified metrics and edge cases

The implementation reuses `evaluation.metrics.ranking_metrics`, `segmentation_metrics`, `pixel_ranking_metrics`, and `select_threshold`, with validation and explicit counters in `benchmarking.metrics`.

Positive class is anomaly (`1`); higher scores mean more anomalous; predictions use `score >= threshold`. Image AUROC/AP are null for empty/single-class targets under the existing project convention. Precision is null when there are no predicted positives; recall is null when there are no positives; F1/Dice/IoU are null when their denominator is zero. Pixel ranking metrics exclude non-finite score pixels and report their count. AUPRO is null for non-finite maps or mathematically undefined inputs. Pixel precision/recall/Dice/IoU and TP/FP/TN/FN are threshold dependent.

Ragged image dimensions are supported by flattening valid pixel observations for ranking/confusion; AUPRO uses the existing collection method for equal-sized images, and macro mean of defined per-image AUPRO for ragged sizes. The aggregation mode is recorded. Masks must match the individual anomaly-map shape and be finite binary data; there is no implicit resizing.

Thresholds are normal-quantile only in this runner. Image and pixel thresholds separately record method, quantile, source, split, sample count, dataset ID and calibration sample fingerprint. Evaluation labels and masks are not used to select them. Synthetic tests cover perfect/inverted, all-normal/all-anomalous, empty/full/single-pixel masks, non-finite scores, missing masks, ragged dimensions, and score direction.
