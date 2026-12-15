# Phase 8.6.2 ? PaDiM visual diagnostic report

## Scope and provenance

This report describes only the 18 pre-existing representative diagnostic cases in `phase8-baseline-export.zip`. The export was opened read-only. No checkpoint was loaded and no inference, training, evaluation, benchmark, or threshold selection was run. The historical export manifest reports 313 payloads; CRC and every recorded payload size/SHA-256 check passed.

- Dataset/category/model: MPDD / `bracket_black` / PaDiM
- Test set: 79 images (32 normal, 47 anomalous)
- Historical confusion: TN 29, FP 3, FN 41, TP 6
- Representative images shown: FN 5, FP 3, TN 5, TP 5 (18 total)
- Image threshold: `33423.90915039061`
- Pixel threshold: `907.9015954589754`
- Selection: `normal_quantile`, quantile `0.995`, source `normal validation only`, anomalous validation images `0`
- Source export SHA-256: `3de9871ed7267799c2a74ad191a06442019b483f6b68a1319ac08e7a04960a30`

The 18 examples are representative and are not exhaustive of the 79 test images. Per-image scores and image classifications exist for all 79 in the original export; visual input/mask/map assets exist for the selected 18 only.

## Historical metrics

| Metric | Recorded value |
| --- | ---: |
| Image AUROC | 0.781250 |
| Image Average Precision | 0.764469 |
| Pixel AUROC | 0.831738 |
| Pixel Average Precision | 0.00326084 |
| AUPRO | 0.569504 |
| Pixel Dice | 0.007205 |
| Pixel IoU | 0.003615 |

These are copied from the existing result artifacts; this viewer does not recalculate or change them.

## Visual observations from the 18 exported cases

- **False negatives:** several selected examples have sparse ground-truth regions while the predicted binary mask and overlay include larger or spatially broader areas. The image-level classification remains negative for these rows. This shows that image-level and pixel-level decisions can differ under the stored thresholds; it does not establish why the scores behaved that way.
- **False positives:** the selected ground-truth masks are empty, while predicted masks contain positive regions on or near the object. The examples show false alarms, but do not establish whether texture, illumination, pose, or another factor caused them.
- **True negatives:** the selected ground-truth masks are empty and the predicted binary masks are mostly empty. Continuous heatmaps still contain visible responses in some examples; the visual response alone is not a positive classification.
- **True positives:** the selected cases are image-level detections. Predicted regions are often broader than the white ground-truth regions, with variable overlap. This is consistent with weak pixel Dice/IoU but is not a causal explanation.

The displayed heatmaps/normalized maps are per-image visual normalizations from the original diagnostic artifacts; their colors should not be compared as if they shared a calibrated cross-image scale. Stored raw float maps and fixed thresholds remain in the source export.

## Artifact coverage and limits

For each of the 18 selected samples, the source export contains an RGB input view, ground-truth mask, predicted binary mask, heatmap, normalized map, overlay, raw float32 map, and case metrics JSON. The PNGs are 256?256 (the model input resolution), not original-resolution dataset files. The visual files are mirrored in the benchmark attempt and MLflow artifact areas of the export.

The export does not include visual maps/masks for the other 61 test images or the original MPDD archive. A complete 79-image visual review would require a separately approved diagnostic-only recovery using the existing checkpoint, original test data and saved thresholds. That recovery is outside this phase.

## Generated viewer

Open `index.html` in a local browser. It groups the existing cases by outcome and shows the fixed confusion matrix and thresholds. The four `contact_sheets/` images provide quick comparisons; `viewer_manifest.json` records the source export fingerprint, case identities and stored scores.
