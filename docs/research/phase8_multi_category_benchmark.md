# Phase 8: multi-category benchmark protocol

## Scope

The initial comparison covers PaDiM, PatchCore, and EfficientAD on these eight
categories:

| Dataset | Categories |
|---|---|
| MPDD | `bracket_black`, `bracket_brown`, `bracket_white`, `connector`, `metal_plate`, `tubes` |
| MVTec AD | `screw`, `metal_nut` |

These priorities are defined in `configs/benchmark.yaml`. `--all-categories`
selects those configured priorities, not every category in the dataset
taxonomy. An explicit `--category` selects one or more taxonomy categories.
Datasets and models are selected independently; `all` means both configured
datasets or all three registered models.

## Dataset layout and sample roles

The checked-in inventories use the standard archive layouts:

- MPDD: `MPDD/<category>/train/good/`, `test/good/`,
  `test/<defect>/`, and `ground_truth/<defect>/`.
- MVTec AD: `<category>/train/good/`, `test/good/`, `test/<defect>/`,
  and `ground_truth/<defect>/`.

The archive discovery code strips the configured MPDD `expected_root`, while
MVTec paths start at the category. An anomalous test image is paired with a
mask in the same category and defect directory using the image stem and the
mask's optional `_mask` suffix. Normal images receive empty masks. The data
module now fails before fitting if an anomalous inventory record has no mask.
The loaders apply the same RGB conversion, ImageNet normalization, and image
resize to both datasets; masks are binarized and resized with nearest-neighbor
sampling. PaDiM and PatchCore use configured torchvision ResNet backbones;
EfficientAD uses the Anomalib EfficientAD architecture and its own teacher and
penalty-data inputs.

The input archive and audit inventory must remain unchanged during an
experiment. The runner records SHA-256 fingerprints of each archive and
inventory (when available), the effective configuration, implementation, and
resource inputs. Archives are read by the existing cache pipeline; the source
archives are not extracted in place or modified.

## Split and threshold rules

For each category, `IndustrialDataModule` uses the fixed seed and configured
`validation_fraction` (default 0.1) to split only normal `train/good` records
into model-fit training and normal validation. The split function sorts source
paths before seeded shuffling, so identical inventory, fraction, and seed
produce identical membership. It rejects anomalous training records and
checks that an image path does not occur in multiple splits. Official `test`
records are copied unchanged into the test split and never enter fitting or
threshold selection.

Phase 8 uses only normal-only threshold methods: `normal_quantile` (default
99.5th percentile) or `mad`. F1 and other supervised threshold selection are
not available through `scripts/run_benchmark.py`; external validation
manifests are rejected there. Phase 7's separately gated, provenance-checked
evaluation workflow remains a distinct operation. Validation curves and
thresholds are calculated from the training-derived normal validation split;
test labels and masks are read only after threshold selection is complete.

For each category, final test reporting includes image AUROC and average
precision; pixel AUROC, average precision, and AUPRO; thresholded image and
pixel precision, recall, Dice/F1, and IoU; plus latency, throughput, and peak
inference memory when available. Training duration and peak CUDA allocation
are recorded when supplied by the training process. Undefined metrics and
unavailable resource values remain null/absent; the runner does not infer or
fill them.

## Identity, resumption, and tracking

An experiment identity hashes dataset, category, model, seed, effective
configuration, and resource fingerprints. Each attempt gets a new immutable
`attempt-NNN` directory. A completed identity is skipped. Failed or
interrupted identities are retried in the next attempt directory; the runner
does not resume optimizer state from a partially written attempt. Attempt
directory creation is exclusive, so a collision stops without overwriting an
existing attempt. Duplicate categories in one selection are rejected.

MLflow uses a dedicated local experiment,
`IndustrialGuard-Phase8-Multi-Category-Benchmark`, backed by the project-local
SQLite store. Runs record dataset/category/model tags; architecture, backbone
and pretrained configuration; seed, resolution, batch size, effective config
fingerprint; observed train/validation/test counts; selected threshold method
and thresholds; evaluation metrics; runtime and memory metrics; and available
Git, dataset, weight, teacher, and penalty-data fingerprints. Git commit SHA
is recorded when available with a dirty-worktree marker. Local paths and
credentials are redacted from MLflow's portable configuration artifact.

Runs above three model/category combinations require `--allow-massive`.
EfficientAD additionally requires an existing teacher checkpoint and a
nonempty ImageNet penalty directory. PaDiM/PatchCore pretrained ResNet weights
must already be cached unless the operator explicitly passes
`--allow-pretrained-download`. This protocol itself performs no download,
training, calibration, or benchmark execution.

## Preparation and launch commands

Set only local archive variables; the checked-in dataset config contains no
machine-specific paths:

```powershell
$env:INDUSTRIALGUARD_MPDD_ARCHIVE = 'D:/datasets/MPDD.zip'
$env:INDUSTRIALGUARD_MVTEC_ARCHIVE = 'D:/datasets/mvtec_anomaly_detection.tar.xz'
```

Select the first category/model experiment after verifying the archives,
inventories, Python dependencies, and cached ResNet weights:

```powershell
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset mpdd --model padim --category bracket_black --seed 42 --device cuda
```

Select all eight priority categories for all three models (24
model/category combinations). EfficientAD paths must point to separately
authorized, already available resources; no path below is a project default:

```powershell
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset all --model all --all-categories --seed 42 --device cuda --allow-massive --teacher-checkpoint 'D:/resources/efficientad/pretrained_teacher_small.pth' --imagenet-penalty-dir 'D:/resources/imagenette2/train'
```

For a single MVTec category across all models, use:

```powershell
.\.venv\Scripts\python.exe scripts/run_benchmark.py --dataset mvtec --model all --category screw --seed 42 --device cuda --teacher-checkpoint 'D:/resources/efficientad/pretrained_teacher_small.pth' --imagenet-penalty-dir 'D:/resources/imagenette2/train'
```

Use `--run-kind smoke_test --limit-per-split N` only for a deliberately
capped smoke run; capped results are not benchmark results. Do not combine
smoke output with baseline/final reports.
