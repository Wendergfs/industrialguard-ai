# Phase 8.3 — PaDiM Diagnostic & Optimization Audit

**Audit type:** read-only review of source code, existing audit inventories, and the supplied Phase 8 baseline export.  
**Scope:** MPDD `bracket_black`, PaDiM / ResNet18, image size 256, seed 42.  
**Disposition:** baseline artifacts validate; pixel localization is poor, but no single implementation defect is established as its cause. Future model selection requires an independent labeled development set. The official test set remains reserved.

## 1. Executive summary

The export archive is readable and internally consistent: `ZipFile.testzip()` returned `None`, its completion manifest declares 313 payload files, and each declared payload's byte length and SHA-256 matched the ZIP member. The ZIP contains 315 entries in total: those payloads, the manifest, and the execution controller. The MLflow child and parent IDs, run statuses, configuration, and sample counts agree with the supplied experiment identity.

The reported metrics were independently read from the exported `bracket_black.json`; all supplied values match. Pixel AUROC is 0.8317, while pixel AP is 0.00326 and thresholded Dice is 0.00720. There are 101,398 false-positive pixels for 383 true-positive pixels. The inspected diagnostic examples show broad predicted regions on fixture/background structure against much smaller ground-truth regions. This supports over-segmentation on those examples, but does not prove a universal background or illumination cause.

The code-level pipeline uses paired image/mask resizing and normal-only validation threshold selection. PaDiM's 64×64 feature grid is expanded to 256×256, so localization is interpolated from stride-4 features. This is a plausible limitation for small defects, not a demonstrated code bug. The 99.5th-percentile pixel threshold is calibrated on 29 normal validation images; the resulting test false-positive rate is about 1.96% of background pixels. The discrepancy suggests threshold transfer or normal-distribution variability deserves investigation on development data, but the official test result must not be used to tune it.

## 2. Baseline experiment identity

| Field | Verified value |
|---|---|
| Dataset/category | MPDD / `bracket_black` |
| Model/backbone | PaDiM / ResNet18, ImageNet pretrained |
| Input | 256×256 RGB |
| Feature dimension | 50 selected channels from the 448-channel concatenation of ResNet layers 1–3 |
| Covariance epsilon / patch batch / smoothing | 0.0001 / 256 locations / sigma 2.0 |
| Seed | 42 |
| Split sizes | 260 train normals, 29 validation normals, 79 official test (32 normal, 47 anomalous) |
| Threshold | `normal_quantile`, q=0.995; image=33423.90915, pixel=907.90160 |
| MLflow child / parent | `c13f6adb334c43b8b17d4db90d36f76a` / `1c7c1ef61ba4449ca932bd807183c3a9` |
| Execution | Completed; both MLflow runs `FINISHED`; device observed as Tesla T4 (`cuda:0`) |
| Export | Complete manifest, schema 1; all 313 listed payloads verified |

The export's `source_archive_sha256` matches the local Phase 8 source ZIP fingerprint. The baseline's Git commit SHA and dirty-worktree values are null because it ran from a source archive rather than a Git checkout.

## 3. Verified baseline metrics

Metrics below come from the immutable export, not a new evaluation. Image F1/IoU/precision/recall and pixel segmentation metrics use the validation-derived thresholds recorded in the artifact.

| Metric | Baseline |
|---|---:|
| Image AUROC / AP | 0.781250 / 0.764469 |
| Image precision / recall / F1 / IoU | 0.666667 / 0.127660 / 0.214286 / 0.120000 |
| Image TP / FP / FN / TN | 6 / 3 / 41 / 29 |
| Pixel AUROC / AP / AUPRO | 0.831738 / 0.003261 / 0.569504 |
| Pixel precision / recall / Dice / IoU | 0.003763 / 0.084398 / 0.007205 / 0.003615 |
| Pixel TP / FP / FN / TN | 383 / 101398 / 4155 / 5071408 |

There are 4,538 positive pixels among 5,177,344 test pixels (about 0.0876%). Pixel AP is therefore highly sensitive to class prevalence; it is low, but is not directly comparable to image AP. At the selected pixel threshold, false positives are approximately 1.96% of the 5,172,806 background pixels.

## 4. Confirmed code-level findings

### 4.1 Data integrity and preprocessing

| Severity | Finding and evidence | Confidence | Recommended action |
|---|---|---|---|
| Low | The project audit inventory records all 79 `bracket_black` test images at 1024×1024 and all 47 anomalous records with 1024×1024 masks; the inventory has no missing masks for this category. The audit report records zero invalid/missing masks across MPDD. This is evidence from existing inventory/audit outputs, not a fresh archive-to-mask-pixel comparison. | High for inventory; medium for baseline runtime pairing | On a future data-validation pass, compare the current archive's exact image/mask members to the inventory without changing the dataset. Keep the test split sealed from tuning. |
| Medium | Images resize with bilinear interpolation and masks with nearest-neighbor, both to the same square size; masks are binarized with `> 0`. The baseline inventory shows 1024×1024 source dimensions, so 256×256 resizing is a uniform 4× downscale without aspect-ratio distortion. Small mask regions can nevertheless lose pixel detail at that scale. See [`transforms.py`](../../../src/industrialguard/data/transforms.py#L24) and [`torch_dataset.py`](../../../src/industrialguard/data/torch_dataset.py#L32). | High | Measure defect area before and after resize on a separately approved development set; consider higher input resolution only as a controlled experiment. |
| Medium | `IndustrialAnomalyDataset.__getitem__` converts masks to `L` before `MaskTransform` applies its stricter `mask_to_l` semantics. For ordinary grayscale binary MPDD masks this is consistent; for RGBA, palette-alpha, or colored masks the pre-conversion can discard alpha/color distinctions before validation. Existing audit output reports no invalid masks, but does not establish the original mode semantics for every baseline mask. | Medium | Add mode-specific image/mask integrity tests and validate original mask modes before conversion. Do not reinterpret existing baseline masks without evidence. |
| Low | Discovery pairs a mask using category, defect directory, and filename stem (removing `_mask` from the mask stem). The baseline inventory and diagnostics are consistent with the expected pairing, and the audit reports no missing masks; the inventory alone cannot prove every pair's pixel semantics. See [`discovery.py`](../../../src/industrialguard/data/discovery.py#L41). | Medium | Add pairing regression fixtures for repeated stems across defect folders and verify image/mask identity against the archive during a future approved audit. |
| Low | Training augmentation flags are false in the recorded configuration. The transform implementation applies optional flips to image and mask together; train/validation/test use the same resize and normalization apart from train-only optional augmentation. See [`transforms.py`](../../../src/industrialguard/data/transforms.py#L88) and [`experiment.yaml`](../../../configs/experiment.yaml). | High | Preserve paired-transform behavior; add a deterministic paired-geometry test if augmentation is enabled later. |

`IndustrialDataModule.setup()` materializes train and validation records and defers official test archive members until `test_dataloader()` is requested. The baseline trainer uses training and validation loaders only; the evaluator freezes thresholds before calling the test loader. See [`data_module.py`](../../../src/industrialguard/data/data_module.py#L190), [`train_model.py`](../../../scripts/train_model.py#L190), and [`runner.py`](../../../src/industrialguard/evaluation/runner.py#L147).

### 4.2 PaDiM feature extraction and Gaussian model

ResNet18 emits `layer1`, `layer2`, and `layer3`; layer1 is the finest map (stride 4 at 256 input, 64×64). Deeper maps are bilinearly resized to that grid and concatenated, yielding 64+128+256=448 channels. The model selects 50 channels by a seeded `torch.randperm`, then estimates a separate mean and covariance at each of 4,096 spatial locations. See [`backbones.py`](../../../src/industrialguard/models/backbones.py#L49) and [`padim.py`](../../../src/industrialguard/models/padim.py#L75).

| Severity | Finding and evidence | Confidence | Recommended action |
|---|---|---|---|
| Medium | The 64×64 grid is interpolated to 256×256 after Mahalanobis scoring, so the final map has no independently estimated detail finer than the stride-4 grid. Small defects can be spatially diluted. This is an architectural resolution constraint, not proof that it caused the baseline score. | High for grid behavior; medium for causal impact | Prioritize layer/resolution comparisons on an independent labeled development set. |
| Medium | Randomly retaining 50 of 448 channels is deterministic for the recorded seed and environment but discards most channels. A different channel subset, layer combination, or dimension may change localization. No artifact demonstrates that this particular selection was unusually poor. | High for selection behavior; low for causal impact | Compare predeclared dimensions/layer combinations with new run IDs and identical splits, seed policy, and evaluation code. |
| Low | Covariance uses double-precision sufficient statistics and unbiased sample covariance (n−1); the implementation adds scale-relative diagonal regularization, uses Cholesky decomposition/inversion, and retries with increasing jitter if needed. With 260 train samples and 50 dimensions, sample count exceeds feature dimension. The checkpoint and completed run show no failure, but no covariance diagnostics record whether extra jitter was needed or conditioning by location. | High | Add diagnostics for minimum Cholesky status/condition summaries in future runs. Avoid changing epsilon without a controlled validation study. |

No confirmed numerical defect was found in the per-location Gaussian estimate or squared Mahalanobis distance. Prediction clamps tiny negative roundoff to zero, computes in float32 after fitting, and processes spatial locations in batches of 256. A square root is unnecessary for ranking because it is monotonic, though the threshold's numeric units are squared-distance units.

### 4.3 Anomaly map and image score

PaDiM computes the quadratic form `deltaᵀ precision delta`, reshapes it to 64×64, bilinearly interpolates to the input image size, then applies Gaussian smoothing with sigma 2.0. The image score is the maximum map value. See [`padim.py`](../../../src/industrialguard/models/padim.py#L164) and [`postprocessing.py`](../../../src/industrialguard/models/postprocessing.py#L9).

The map generation is spatially/numerically consistent with the saved 256×256 raw maps. The exported `.npy` maps are 256×256 float32 arrays. No code-level channel/spatial transposition or train/evaluation preprocessing mismatch was identified. Smoothing and the coarse feature grid are plausible contributors to small-defect misses; smoothing sigma must be tested, not inferred from the result.

### 4.4 Thresholding and metrics

The 29 validation images are all normal. Both the image threshold and pixel threshold use the configured q=0.995 normal quantile; the pixel quantile pools validation-normal map values. The saved threshold artifact states 29 validation normals and zero validation anomalies. Evaluation computes and freezes both thresholds before materializing/scoring the official test set. The Phase 8 benchmark CLI permits `normal_quantile` or `mad`, not F1. See [`metrics.py`](../../../src/industrialguard/evaluation/metrics.py#L144), [`runner.py`](../../../src/industrialguard/evaluation/runner.py#L101), and [`run_benchmark.py`](../../../scripts/run_benchmark.py#L545).

The code computes AUROC/AP from continuous scores, thresholded precision/recall/F1/Dice/IoU from fixed thresholds, and pixel confusion counts over all pixels (micro aggregation). AUPRO labels connected regions with 8-neighbor connectivity and pools background pixels when computing FPR. These are explicit evaluator conventions; comparisons must keep the same definitions or document differences. Empty/one-class ranking inputs return `None`; segmentation returns `None` for undefined positive-class metrics.

| Severity | Finding and evidence | Confidence | Recommended action |
|---|---|---|---|
| High | The pixel q=0.995 threshold comes from only 29 normal validation images. Its nominal per-pixel tail probability does not ensure transfer to test normals, and spatially correlated pixels are not independent calibration units. The test false-positive rate is ~1.96%, materially above the nominal 0.5% tail. | High for counts and calculation; medium for cause | Before selecting a threshold policy, expand independent normal development coverage or quantify uncertainty by resampling at the image level. Use only normal development data for threshold selection; do not use test labels. |
| Medium | The official test has a very low positive-pixel prevalence (~0.0876%), which depresses pixel AP and makes precision especially sensitive to false-positive area. This is an evaluation property, not a metric bug. | High | Report prevalence and confusion counts with AP; add image-wise and defect-size-stratified summaries on development data. |
| Low | AUPRO uses explicit 8-connectivity and pooled background FPR; pixel AP/AUROC are globally flattened. Different tools may use different connectivity/aggregation conventions. | High | Freeze and document these definitions for all Phase 8.3 comparisons; do not compare to external values without matching protocols. |

Phase 8's `run_benchmark.py` prevents F1 threshold selection. The separate evaluation CLI contains a supervised-F1 mode, but requires an independent validated calibration input and is not used by this baseline. No test label was used to choose the recorded thresholds, based on code and saved validation metadata.

## 5. Visual diagnostic findings

The archive includes raw maps, per-image scores, thresholded masks, ground-truth masks, input images, heatmaps, and predicted-mask overlays. I read a false negative (test index 32), a false positive (index 17), and a true positive (index 41) directly from ZIP members in memory; no files were extracted to the project.

- On the inspected false negative, the ground-truth region is small while the predicted mask contains much broader scattered regions; the heatmap has responses beyond the annotated defect.
- On the inspected false positive, the ground-truth mask is empty while the prediction highlights substantial object structure and scattered surrounding pixels.
- On the inspected true positive, the prediction still covers far more area than the small ground-truth region.

These examples support over-segmentation and possible sensitivity to object boundaries/appearance variation in those samples. They do **not** establish that all false positives are caused by background, edges, reflections, or texture; only a small representative subset was visually inspected. The diagnostic `_overlay.png` is the input with predicted-positive pixels tinted red; it does not overlay the ground truth. Ground-truth masks are separate files. `normalized_map.png` is scaled independently per image and is qualitative only; its colors must not be compared quantitatively across images.

## 6. Reproducibility and MLOps

Verified from the archive:

- The completion manifest is `complete`; all 313 declared payload hashes and sizes match, and ZIP CRC validation passes.
- Child and parent MLflow runs are both `FINISHED`; child tags identify the recorded parent, execution, category, model, dataset, and threshold method.
- Parameters include seed, architecture, backbone, pretrained flag, batch size, resolution, threshold method/quantile, requested and resolved device, sample counts, thresholds, preprocessing, and effective config SHA.
- Metadata contains dataset archive, inventory, experiment config, effective run config, and pretrained-weight SHA-256 fingerprints.
- Environment records Python, PyTorch, torchvision, NumPy, scikit-learn, SciPy, CUDA, GPU model/VRAM/compute capability, observed execution device, runtime, and source archive SHA-256.
- The source archive SHA-256 is present and matches the local `industrialguard_colab_phase8.zip` inspected for this audit.

| Severity | Finding | Confidence | Recommended action |
|---|---|---|---|
| Medium | `git_commit_sha` and `git_worktree_dirty` are null. The source ZIP hash gives an exact package identity, but this run cannot be tied directly to a Git commit or dirty-tree state. | High | For future runs, record a Git commit plus dirty state when using a checkout; when using an archive, preserve its SHA and optionally a source-file manifest. |
| Medium | The current Colab source package includes `reports/dataset_audit/mpdd_summary.json`, which contains an absolute local Windows archive path. The path is not reproduced here. This is outside the verified baseline experiment ZIP, which contained no Windows absolute paths or OAuth-token/client-secret patterns. | High | Sanitize that audit summary before distributing a future source archive. This read-only audit did not alter the ZIP or source report. |
| Low | Run metadata and export identities are internally consistent, and no missing mandatory export artifacts were found. Git history is not available from the Colab execution itself. | High | Keep the baseline ZIP immutable and attach future experiment manifests to their new MLflow IDs. |

Observed runtime metadata: Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, Tesla T4, 9.43 ms/image and 106.07 FPS as recorded by the benchmark runtime routine. Training duration was 18.11 seconds, with recorded peak allocated CUDA memory of about 591 MB. These are single-run recorded values, not performance guarantees.

## 7. Ranked root-cause hypotheses

These are hypotheses, not established defects.

1. **Normal-validation to test-normal threshold transfer (High priority, Medium confidence).** The pixel q=0.995 threshold was estimated from 29 normal images; test background FPR is about 1.96%. A small validation set or normal appearance variation could explain the excess false-positive area. Verify with a larger independent normal development sample and image-level bootstrap, without test-driven threshold adjustment.
2. **Spatial resolution and interpolation limit small-defect localization (High priority, Medium confidence).** Input images/masks shrink 4× to 256, PaDiM's finest feature map is 64×64, and the map is interpolated back. Exported examples show small ground-truth regions and broad predictions. Test higher resolution / finer feature layers using labeled development defects.
3. **Appearance/background sensitivity and normal surface variation (High priority, Medium-low confidence).** Inspected false positives respond to object structure and nearby background; they may reflect normal surface/lighting variation or localization mismatch. More representative normal development images and adjudicated diagnostics are required.
4. **Random 50-channel selection and multi-layer concatenation (Medium priority, Low confidence).** The model keeps 50 of 448 channels; a seed-fixed alternative subset or layer combination could change defect salience. No evidence isolates this factor.
5. **Global pooled pixel quantile and severe positive-pixel imbalance (Medium priority, High confidence as a measurement factor; low as a sole cause).** Pixel thresholding pools all normal validation pixels, while test positives are only 0.0876%; a small threshold shift creates many false positives and low precision. Compare predeclared calibration rules on development data, but retain normal-only threshold selection.

Covariance instability, mask misalignment, and a defective metric implementation are not supported as primary causes by this audit. They remain regression-test or data-integrity checks, not asserted explanations.

## 8. Prioritized controlled experiment matrix (not executed)

**Prerequisite:** the current 29-image validation partition contains no anomalies and cannot support AUROC/AP/AUPRO or pixel-recall model selection. Before localization optimization, provide a separate, provenance-validated development set with normal images, real defects, and pixel masks, independent of the official test and historical baseline. Use its defect labels to select model settings only; continue deriving operational thresholds from normal-only calibration data. Do not tune on the official test.

For every experiment: create new MLflow run IDs, leave the historical baseline untouched, pin the source/config/data fingerprints, keep seed and split protocol fixed, and evaluate the official test only once after settings and threshold procedure are locked.

| Priority / experiment | Hypothesis; independent variable | Fixed variables | Evaluation protocol / diagnostic value | Overfit risk | Compute |
|---|---|---|---|---|---|
| 0. Reproducibility and data contract | Confirm mask/image pairing, modes, dimensions, and source artifacts | Baseline code/config/checkpoint; no threshold change | Synthetic regression tests; validate approved development inventory and provenance; no official-test tuning | Low | CPU, minutes |
| 1. Resolution / feature-layer granularity | Finer maps retain small defects; vary input resolution and/or selected feature layers | Seed, split, training normals, threshold rule, covariance settings | Compare image/pixel AUROC/AP/AUPRO and size-stratified Dice on labeled development data; inspect maps | Medium | T4-class GPU; memory and runtime increase with resolution |
| 2. Smoothing | Sigma 2 may broaden small detections; vary sigma (including 0) | Same fitted features/checkpoint where mathematically valid; same calibration protocol | Development map metrics and defect-size strata; q from normals only | Medium | Low; mostly inference |
| 3. Feature dimension / channel subset | 50 channels may discard useful evidence; vary predeclared dimensions and fixed seeds | Backbone, layers, input, covariance and split | Paired runs; repeat subset seeds on development only; report variability | High if many choices are tried | T4-class; PaDiM re-fit per variant |
| 4. Covariance regularization | Relative epsilon may under/over-regularize some locations | Feature subset, resolution, seed, data | Record Cholesky/jitter diagnostics plus development localization metrics | Medium | T4-class; re-fit and inference |
| 5. Interpolation / map postprocessing | Bilinear map resize and Gaussian smoothing may soften or spread activations | Fitted checkpoint and calibration samples; fixed threshold method | Compare predeclared interpolation/smoothing alternatives using development masks | Medium | Low-to-moderate |
| 6. PaDiM vs PatchCore (then EfficientAD) | A different memory/scoring method may localize defects better | Same development split, input size, backbone where supported, threshold policy | New independent runs; compare metrics and resource use after configuration is frozen | High due model-selection multiplicity | PaDiM low; PatchCore/EfficientAD higher memory/compute |
| 7. Threshold operating point | q=0.995 may not match acceptable normal FPR | Fitted model unchanged; normal-only calibration data | Predeclare candidate quantiles and choose by normal-only FPR/reliability targets; do not optimize on defect labels or test | Medium | Low |

Small-vs-large defect reporting should stratify by ground-truth mask area using thresholds defined on development data. Keep defect-type results separate (the existing inventory records `hole` and `scratches`) and avoid claiming generalization beyond this category.

## 9. Required regression tests

Before implementation/optimization, add or retain tests for:

1. Image RGB conversion, mask mode validation, RGBA/alpha semantics, binary conversion, nearest-neighbor resizing, and exact paired geometric transforms.
2. MPDD mask pairing by category/defect/stem, duplicate semantic mask keys, missing pairs, and source image/mask dimension checks before resize.
3. Split reproducibility and assertions that all train/validation records are normal and official test records remain disjoint and unmaterialized until final evaluation.
4. ResNet layer names, output resolutions, channel concatenation order, seeded feature selection, and identical selected channels for a fixed environment/seed.
5. Gaussian mean/covariance against a small hand-computed fixture; positive-definiteness, regularization, jitter fallback, and finite non-negative squared distances.
6. Mahalanobis map shape, interpolation alignment, smoothing behavior, image max-score aggregation, and checkpoint round-trip of thresholds/model metadata.
7. Metric definitions on known arrays: AUROC/AP, micro pixel confusion, Dice/IoU, AUPRO connectivity/FPR conventions, all-empty masks, and single-class inputs.
8. Evaluation ordering via loader spies: threshold selection uses only normal validation records, thresholds freeze before test loader access, and diagnostic policy does not change metric values.
9. Artifact/export identity, source ZIP fingerprint, manifest hashes, and preservation of the immutable baseline export.

## 10. Risks, limitations, and roadmap

- The MPDD dataset archive was not opened or revalidated in this audit. Existing dataset-audit inventory and validation reports were read; they report 1024×1024 records and no invalid/missing masks, but the audit does not re-verify baseline image-mask bytes against the source archive.
- The inspected visuals are only representative samples, not a full categorized visual review. No background/edge/reflection cause is asserted globally.
- The 29 normal validation images are too few independent image units to characterize high-quantile calibration uncertainty robustly.
- One MPDD category cannot establish cross-category or external generalization.
- The source package contains an absolute local archive path in the audit summary; sanitize it before distribution under a separately authorized change.
- No train/evaluate/benchmark, threshold search, dataset archive read, DVC access, MLflow run creation, Git commit, or push occurred.

Recommended order:

1. Preserve and checksum the existing baseline ZIP and its 313-file manifest.
2. Sanitize local-path metadata in a future approved source package; do not rewrite the baseline.
3. Obtain a separate provenance-validated labeled development holdout and adequate independent normal calibration data.
4. Add the regression tests above and validate data contracts without accessing test labels for selection.
5. Run a small preregistered sequence of one-factor experiments with new MLflow IDs; use development data for model selection and normal-only data for thresholds.
6. Freeze the selected protocol and configuration, then perform a single final evaluation on the official test set and report it beside—not in place of—the historical baseline.

## 11. Files and checks inspected

Code/configuration: `src/industrialguard/data/{discovery,split_manager,transforms,torch_dataset,data_module}.py`; `src/industrialguard/models/{backbones,padim,postprocessing,base}.py`; `src/industrialguard/evaluation/{runner,metrics}.py`; `scripts/{train_model,evaluate_model,run_benchmark}.py`; `configs/{dataset,experiment,benchmark}.yaml`; `configs/models/padim.yaml`; `src/industrialguard/mlops/{tracking,reproducibility,artifact_export}.py`.

Artifacts/reports: `reports/experiments/phase8/padim/mpdd/bracket_black/phase8-baseline-export.zip`; `reports/dataset_audit/{mpdd_inventory.csv,mpdd_summary.json,validation_report.json}`; `industrialguard_colab_phase8.zip` (privacy-marker scan only).

Checks performed: baseline ZIP `testzip`; streamed SHA-256 and byte-size verification for all 313 manifest payloads; comparison of recorded metrics, thresholds, MLflow run identity, status, metadata, and configuration to the supplied baseline; direct in-memory inspection of three exported diagnostic examples; inspection of the existing audit inventory and summary. No pytest, Ruff, Mypy, model, or dataset-archive checks were run because this was a read-only scientific audit and none were needed to inspect the frozen artifacts.
