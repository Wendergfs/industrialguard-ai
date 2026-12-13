# Phase 10.6 — MPDD benchmark implementation and execution report

**Status: IMPLEMENTED / SYNTHETICALLY VERIFIED / REAL MPDD BENCHMARK BLOCKED**

This report describes the Phase 10.6 runner, tests, and actual preflight result. It does not claim model performance where no authorized MPDD samples were consumed.

## Summary

An independent Phase 10 runner now inventories an explicitly configured extracted MPDD layout and can orchestrate PaDiM, PatchCore, and EfficientAD under role-scoped governance capabilities. It does not invoke the historic test-coupled benchmark CLI. In model mode it validates governance readiness before opening image or mask payloads, then binds each discovered sample to the approved manifest reference, label, image hash, and mask hash. It requires four distinct capability sets: normal TRAIN, normal VALIDATION, normal CALIBRATION, and mixed DEVELOPMENT_TEST. Thresholds use only normal CALIBRATION scores/maps; development labels are used only after thresholds are frozen.

No real model run was possible in this environment. Both configured MPDD paths are absent, the only known cache is incomplete and unverified, the current governance manifest is a blocked draft and the registry authorizes no MPDD usage, ResNet18 weights are not cached, and CUDA is unavailable. The runner stopped before opening image data.

## Implemented files

- `src/industrialguard/benchmarking/phase10_dataset.py` — direct-path TRAIN/VALIDATION discovery, normal-only TRAIN enforcement, exact validation defect-mask pairing, image/mask integrity and deterministic content inventory.
- `src/industrialguard/benchmarking/phase10_runner.py` — validation CLI and role-bound per-model orchestration, local run records, normal-only threshold selection, metrics and actual inference resource measurements. Run directories are unique and output files use create-only semantics.
- `scripts/prepare_mpdd_phase10.py` — manual acquisition/hash/layout helper. It has no network, archive extraction, or TEST traversal behavior.
- `tests/test_phase10_runner.py` — synthetic scanner, hash, mask, path-safety, role-binding, and pre-data governance-gate regressions.
- `notebooks/phase10_benchmark_model_selection.ipynb` — Phase 10.6 cells added to the existing dedicated notebook. The Phase 12–18 notebook was not edited. Installation, Drive mount, validation, all model runs, and export default to disabled.

## Dataset handling contract

The runner expects an extraction parent with the following explicit layout:

```text
DATASET_ROOT/
└── MPDD/
    └── <category>/
        ├── train/good/<normal image>
        ├── validation/
        │   ├── good/<normal image>
        │   └── <defect-class>/<anomalous image>
        └── ground_truth/<defect-class>/<matching-stem>[_mask].<extension>
```

Categories supported: `bracket_black`, `bracket_brown`, `bracket_white`, `connector`, `metal_plate`, and `tubes`. The scanner visits only those explicit paths; it does not recursively scan a parent directory, follow directory symlinks, or interpret `test/` as `validation/`. It rejects path traversal, paths outside the selected root, unsupported files, duplicate image or mask bytes, missing or unmatched masks, empty defect masks, and image/mask dimension mismatches. CSV inventory references are relative; the canonical fingerprint includes deterministic records and content SHA-256 values.

The official README describes a normal training subset and a mixed validation subset, and links to a VUT SharePoint download. The repository does not publish a stable direct archive URL. The owner must open the [official MPDD README](https://github.com/stepanje/MPDD), follow its `Download link`, and download manually. The README also requests citation of Jezek et al. (2021), DOI [10.1109/ICUMT54235.2021.9631567](https://doi.org/10.1109/ICUMT54235.2021.9631567). The linked SharePoint target could not be fetched through the read-only browser, so no claim is made about its current content. No download or archive extraction was performed here.

The helper compares a supplied archive's whole-file SHA-256 to the historical reference `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`. A mismatch exits nonzero. A matching digest establishes byte equality to that reference, not by itself the source or the archive's legal status. The helper never extracts the archive. If the archive layout differs from the explicit `validation/` structure above, stop; do not rename or map any `test/` directory.

## Governance and leakage safeguards

The runner does not create a capability or accept a caller-provided readiness boolean. Before model-mode discovery or image decoding it invokes the existing readiness evaluator and capability issuer for all four roles, using the exact sample IDs recorded in the governance manifest. It then verifies exact inventory membership and SHA-256 fields. Roles must be disjoint; TRAIN and VALIDATION and CALIBRATION must be normal-only; DEVELOPMENT_TEST records must be from the explicit physical validation path. Each loaded archive-backed sample is rechecked by the existing `IndustrialAnomalyDataset` payload-hash verification. A TEST/quarantined role, missing evidence, absent registry, role mismatch, changed bytes, or unverified exposure blocks execution.

The current MPDD registry remains `AUDIT_PENDING`, its `authorized_usages` list is empty, and the existing manifest is explicitly an unapproved draft. No governance status, trust root, signature, manifest, or permission was changed. The project owner's statement of risk acceptance is not silently converted into a validator-issued production capability. No new license-review phase was created.

### Threshold and evaluation protocol

1. Fit PaDiM feature statistics or PatchCore memory bank on authorized normal TRAIN only; fit EfficientAD on authorized normal TRAIN with its separately supplied local Teacher checkpoint and ImageNet penalty images.
2. Pass the separate normal VALIDATION loader to model fit. EfficientAD uses this input for its internal normal-map calibration according to its implementation.
3. Predict only the separate normal CALIBRATION role. Set image and pixel thresholds using `normal_quantile` (`0.995` default) on normal scores/maps. No F1 threshold selection exists in this runner.
4. Freeze both thresholds, then score DEVELOPMENT_TEST samples. Image AUROC/AP and threshold metrics use those development labels; pixel metrics are computed only when the exact defect-mask pairs are available. These are development metrics, not final test claims.
5. Measure fit time, initialization time, synchronized single-image inference latency (median/P95/throughput), GPU peak memory when available, Python allocation peak, parameter count, and checkpoint size. Process RSS is not claimed because no portable process-memory dependency is required.

## Model integration and resource requirements

| Model | Fit path | Pretrained/resource contract | Real execution |
|---|---|---|---|
| PaDiM | Existing `PaDiM.fit`; normal authorized TRAIN loader; separate normal VALIDATION loader | Current config uses ResNet18 ImageNet V1. If `pretrained=true`, the verified local torchvision cache file `resnet18-f37072fd.pth` is required. Downloads are disabled. Official torchvision calls this `ResNet18_Weights.IMAGENET1K_V1`; the official tutorial documents its model URL as `https://download.pytorch.org/models/resnet18-f37072fd.pth` ([torchvision docs](https://docs.pytorch.org/vision/stable/models.html), [PyTorch tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)). | Not run: no dataset, authorization, CUDA, or local weights. |
| PatchCore | Existing `PatchCore.fit`; normal authorized TRAIN loader; bounded candidate/coreset implementation retained | Same local ResNet18 weight verification as PaDiM; no implicit download. | Not run: same shared blockers. |
| EfficientAD | Existing `EfficientAD.fit`; normal authorized TRAIN and VALIDATION loaders | Explicit `--efficientad-teacher-checkpoint` and `--penalty-image-dir` are mandatory; neither is downloaded. The configured values in `configs/models/efficientad.yaml` are null. | Not run: dataset/authorization absent, Teacher and penalty resources unset, CUDA unavailable. |

Effective configuration, dependency versions, data/config fingerprints, source Git/package provenance where available, thresholds, run identity, results, and per-image scalar predictions are written to each new run directory. Sensitive paths are not included in result metadata. Model errors are recorded per model so one model's resource failure does not prevent other authorized model attempts.

## Verification and actual execution

### Environment facts observed

- `INDUSTRIALGUARD_MPDD_ARCHIVE`: absent.
- `INDUSTRIALGUARD_MPDD_ROOT`: absent.
- Default extraction path `data/MPDD-extracted`: absent.
- Only prior cache known: `.cache/datasets/mpdd/bbb59d94b91751620dd0/`; it was previously found to contain eight `bracket_black/train/good` images only, has no validation directory, and lacks verified archive identity. It was not used or opened in this task.
- PyTorch: `2.14.0+cpu`; CUDA unavailable; GPU: none.
- Torchvision and Anomalib package modules are installed, but no install or upgrade was performed.
- ResNet18 weight file `resnet18-f37072fd.pth`: not present in the active Torch hub cache.
- EfficientAD Teacher checkpoint and penalty-image directory: not configured in its model config; no substitutes were created.
- Current governance registry and draft manifest do not authorize any MPDD execution role.

### Commands and outcomes

- `python -m pytest tests/test_phase10_runner.py tests/test_phase10_notebook.py -q` — **17 passed, 1 skipped** (directory symlink creation unavailable on this Windows host).
- `python -m pytest -q` — **537 passed, 8 skipped**, 14 warnings (third-party `asyncio.iscoroutinefunction` and SQLAlchemy deprecation warnings).
- `python -m ruff check src/industrialguard/benchmarking/phase10_dataset.py src/industrialguard/benchmarking/phase10_runner.py scripts/prepare_mpdd_phase10.py tests/test_phase10_runner.py tests/test_phase10_notebook.py` — **passed**.
- `python -m ruff format` on the four new/modified Python files — **passed**; final format check is also required below.
- `python -m mypy src/industrialguard/benchmarking/phase10_dataset.py src/industrialguard/benchmarking/phase10_runner.py scripts/prepare_mpdd_phase10.py` — **passed**.
- `python scripts/prepare_mpdd_phase10.py --category bracket_black` — **blocked**, explicit extraction root absent; helper confirmed no automatic download/extraction.
- `python -m industrialguard.benchmarking.phase10_runner --validate-dataset --category bracket_black` — **blocked** with `FileNotFoundError` for `data/MPDD-extracted`. It created a status-only record under `reports/phase10/phase10_6/runs/phase10-20261213T124547Z-1cd09c35/`; no dataset CSV was emitted.
- `python -m industrialguard.benchmarking.phase10_runner --model all --category bracket_black` — **blocked before data access** by the existing governance gate: `governance_not_approved`, `license_usage_not_authorized`, `protocol_blocked`, `protocol_not_locked`, `protocol_registry_blocked`, `protocol_registry_invalid`, `record_not_approved`. A status-only model comparison was written under `reports/phase10/phase10_6/runs/phase10-20261213T124655Z-f89aafbc/`.
- No model was initialized, fitted, predicted, calibrated, or evaluated on real images. No test or quarantined dataset paths were traversed. No archive, checkpoint, DVC remote, Drive, DagsHub, external MLflow, or external storage was accessed.

`reports/phase10/model_comparison.csv` is a pre-existing Phase 10 artifact and was not overwritten. Root `reports/phase10/benchmark_results.json` and `reports/phase10/dataset_manifest.csv` did not exist at the start; Phase 10.6 records were written in versioned per-run subdirectories so prior files remain untouched and no empty/fabricated inventory is presented as real data.

## Exact next steps to enable a real run

1. The owner manually acquires the archive through the official README's SharePoint link, preserves the original outside Git, and sets `INDUSTRIALGUARD_MPDD_ARCHIVE`. Run the helper to compare the historical whole-archive SHA-256; stop on mismatch. Do not download or substitute another copy through this tool.
2. Manually prepare an extraction parent containing only the eligible source records in the explicit `MPDD/<category>/train/good`, `validation/<class>`, and paired `ground_truth/<class>` structure. Do not extract or relabel a physical `test/` directory. Set `INDUSTRIALGUARD_MPDD_ROOT` and run dataset validation.
3. Provide a reviewed, validator-accepted, signed governance manifest with exact image/mask hashes and disjoint TRAIN, normal VALIDATION, normal CALIBRATION, and DEVELOPMENT_TEST roles, plus the independently configured trust-root pin required by the existing governance architecture. The existing draft is not executable.
4. Manually place the exact torchvision ResNet18 checkpoint in the active Torch hub cache if PaDiM/PatchCore `pretrained=true`; verify its SHA-256 prefix and record full digest. Do not set a download-enabled option.
5. For EfficientAD, manually prepare and verify the intended local Teacher checkpoint and ImageNet penalty-image directory. If those are unavailable, run PaDiM/PatchCore independently after the shared dataset/governance gates pass.
6. On a compatible GPU runtime, record its actual GPU/VRAM and use the commands below. Review every unique run directory; compare only completed runs with matching dataset/split/protocol.

```powershell
$env:INDUSTRIALGUARD_MPDD_ARCHIVE = 'E:\data\MPDD (1).zip'
$env:INDUSTRIALGUARD_MPDD_ROOT = 'E:\data\mpdd-phase10'
python scripts\prepare_mpdd_phase10.py --archive $env:INDUSTRIALGUARD_MPDD_ARCHIVE --dataset-root $env:INDUSTRIALGUARD_MPDD_ROOT --category bracket_black
python -m industrialguard.benchmarking.phase10_runner --validate-dataset --dataset-root $env:INDUSTRIALGUARD_MPDD_ROOT --category bracket_black
```

After the user has supplied executable signed role scopes, add the approved manifest and trust-root pin explicitly; the defaults intentionally refer to the current blocked draft. EfficientAD additionally needs the two local resources:

```powershell
python -m industrialguard.benchmarking.phase10_runner --model padim --category bracket_black --dataset-root $env:INDUSTRIALGUARD_MPDD_ROOT --manifest 'PATH_TO_APPROVED_MANIFEST' --registry 'PATH_TO_APPROVED_REGISTRY' --trust-root-registry 'PATH_TO_PINNED_TRUST_ROOT' --trust-root-sha256 'OWNER_CONFIGURED_PIN'
python -m industrialguard.benchmarking.phase10_runner --model patchcore --category bracket_black --dataset-root $env:INDUSTRIALGUARD_MPDD_ROOT --manifest 'PATH_TO_APPROVED_MANIFEST' --registry 'PATH_TO_APPROVED_REGISTRY' --trust-root-registry 'PATH_TO_PINNED_TRUST_ROOT' --trust-root-sha256 'OWNER_CONFIGURED_PIN'
python -m industrialguard.benchmarking.phase10_runner --model efficientad --category bracket_black --dataset-root $env:INDUSTRIALGUARD_MPDD_ROOT --manifest 'PATH_TO_APPROVED_MANIFEST' --registry 'PATH_TO_APPROVED_REGISTRY' --trust-root-registry 'PATH_TO_PINNED_TRUST_ROOT' --trust-root-sha256 'OWNER_CONFIGURED_PIN' --efficientad-teacher-checkpoint 'PATH_TO_TEACHER' --penalty-image-dir 'PATH_TO_IMAGENET_PENALTY_IMAGES'
```

Do not replace placeholders with secrets in reports or commit local paths. The runner produces fresh unique outputs under `reports/phase10/phase10_6/runs/` and never overwrites the previous Phase 10 comparison CSV.

## Readiness decision

**Real benchmark: NO-GO in this environment.** Software runner and synthetic regression coverage are ready for an authorized, local execution attempt once exact data, verified resources, and genuine scoped governance authorization are available. Architecture/code readiness does not equal dataset or experiment readiness. No model winner is selected and no real metric is claimed.


## Phase 10.8 ? Real MPDD benchmark execution (13 Dec 2026)

### Designation and scope

**EXPLORATORY ? NOT GOVERNANCE APPROVED ? NOT FOR COMMERCIAL OR REDISTRIBUTION USE.** The owner authorized this scoped exploratory run while the provenance/license and production governance decisions remain unchanged. No legal clearance is asserted. Official MPDD TEST was deliberately used as a **model-comparison benchmark** and for the requested selection; these numbers are not an independent post-selection estimate and must not be represented as one.

The input archive was `data/raw/mpdd/MPDD (1).zip`, SHA-256 `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`. ZIP CRC validation passed. Inventory fingerprint: `4ecc765d32cacbe034db01f56a80b86642bbecd3fdff5e31d26a0c77de81cdeb`. Decoded-content inventory fingerprint: `65c12efa2f66bd4f5c7d3fc1c323294fe86dadf67a8c0636d695bc19cdb0da38`. Deterministic split fingerprint: `de7e04ab27c4d66add3b98f6a9c32af957541404deb79f24e7b32f776fa43068`. Preflight decoded 1,346 image payloads, validated 282 image-mask pairs and dimensions, and found no exact duplicate image payloads. MPDD masks include grayscale antialias values; validation and evaluation follow the existing project convention: grayscale non-zero pixels are foreground, masks resize with nearest-neighbor and are binarized at `>0`.

### Split and fixed configuration

| Category | Fit TRAIN normals | Normal CALIBRATION | TEST normals | TEST anomalies | TEST masks |
|---|---:|---:|---:|---:|---:|
| bracket_black | 260 | 29 | 32 | 47 | 47 |
| bracket_brown | 167 | 18 | 26 | 51 | 51 |
| bracket_white | 99 | 11 | 30 | 30 | 30 |
| connector | 115 | 13 | 30 | 14 | 14 |
| metal_plate | 49 | 5 | 26 | 71 | 71 |
| tubes | 110 | 12 | 32 | 69 | 69 |

Calibration is a deterministic, normal-only 10% subset of each category's official normal TRAIN samples (Python `random.Random(42)` after sorting by sample ID); those records are excluded from fitting. For each model/category, image and pixel thresholds were calculated at normal quantile 0.995 from CALIBRATION outputs and fixed before TEST prediction. TEST scores did not select thresholds or hyperparameters. The same sample assignments, seed, resolution, and threshold protocol were used for both models.

Effective run configuration: seed 42; 256?256; batch size 2; CPU (`torch 2.14.0+cpu`, `torchvision 0.29.2+cpu`); 0.10 calibration fraction; normal quantile 0.995. Pretrained weights were torchvision ResNet18 `ResNet18_Weights.IMAGENET1K_V1`, cached checkpoint `resnet18-f37072fd.pth`, SHA-256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. Model-specific settings and file hashes are recorded in `phase10_8/runs/phase10-8-20261213T150230Z-707415a8/effective_configuration.json` and each result JSON.

### Measured results

All 12 PaDiM/PatchCore category runs completed; there were no model/category failures. Values are from this one fixed configuration.

| Model | Category | Image AUROC | Image AP | Image F1* | Pixel AUROC | Pixel AP | AUPRO | Pixel Dice | Pixel IoU | Median ms/image | Fit seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| padim | bracket_black | 0.7606 | 0.7403 | 0.1154 | 0.8277 | 0.0031 | 0.5614 | 0.0070 | 0.0035 | 53.07 | 32.91 |
| padim | bracket_brown | 0.9600 | 0.9501 | 0.5143 | 0.6835 | 0.0084 | 0.2640 | 0.0187 | 0.0094 | 133.60 | 30.74 |
| padim | bracket_white | 0.9244 | 0.9114 | 0.8276 | 0.7731 | 0.0009 | 0.2693 | 0.0010 | 0.0005 | 119.98 | 22.23 |
| padim | connector | 0.7500 | 0.5062 | 0.0000 | 0.8714 | 0.0359 | 0.5972 | 0.0812 | 0.0423 | 123.18 | 27.87 |
| padim | metal_plate | 0.5748 | 0.8136 | 0.5926 | 0.9118 | 0.4689 | 0.7062 | 0.3148 | 0.1868 | 122.66 | 9.99 |
| padim | tubes | 0.5675 | 0.7604 | 0.3596 | 0.8074 | 0.0216 | 0.4515 | 0.0110 | 0.0055 | 104.03 | 24.74 |
| patchcore | bracket_black | 0.5938 | 0.6532 | 0.0408 | 0.8995 | 0.0050 | 0.5819 | 0.0093 | 0.0047 | 45.37 | 43.03 |
| patchcore | bracket_brown | 0.3590 | 0.6263 | 0.2333 | 0.9360 | 0.0365 | 0.8404 | 0.0364 | 0.0185 | 45.79 | 16.85 |
| patchcore | bracket_white | 0.2856 | 0.4234 | 0.1395 | 0.8983 | 0.0014 | 0.5860 | 0.0000 | 0.0000 | 49.82 | 15.60 |
| patchcore | connector | 0.4881 | 0.3372 | 0.1053 | 0.9503 | 0.0939 | 0.8296 | 0.1448 | 0.0781 | 44.78 | 19.26 |
| patchcore | metal_plate | 0.1647 | 0.5741 | 0.1915 | 0.9441 | 0.6101 | 0.7970 | 0.2069 | 0.1154 | 47.60 | 6.61 |
| patchcore | tubes | 0.6975 | 0.8595 | 0.5161 | 0.9234 | 0.1367 | 0.7303 | 0.2048 | 0.1141 | 46.11 | 16.83 |

*Thresholded image precision, recall and F1 use the corresponding normal-only calibration threshold. Pixel precision, recall, Dice and IoU use the calibration pixel threshold. Full metrics, confusion counts, undefined values, latency p95, throughput, checkpoint size/SHA, and sampled CPU process peak RSS are in `reports/phase10/model_comparison.csv` and per-category `results.json`. CPU peak RSS is sampled at 50 ms intervals and is therefore a sampled process-wide high-water estimate; CUDA peak memory is unavailable because this run used CPU.

| Model | Categories | Macro image AUROC | Macro pixel AUROC | Macro AUPRO | Mean median latency (ms/image) | Mean checkpoint |
|---|---:|---:|---:|---:|---:|---:|
| padim | 6/6 | 0.7562 | 0.8125 | 0.4749 | 109.42 | 82.56 MiB |
| patchcore | 6/6 | 0.4314 | 0.9252 | 0.7275 | 46.58 | 43.41 MiB |

Thresholds selected exclusively from normal CALIBRATION maps/scores:

| Model | Category | Image threshold | Pixel threshold | Source and method |
|---|---|---:|---:|---|
| padim | bracket_black | 142059.1613 | 1768.954834 | CALIBRATION / normal_quantile / q=0.995 |
| padim | bracket_brown | 341578.3063 | 1300.975342 | CALIBRATION / normal_quantile / q=0.995 |
| padim | bracket_white | 18107.36094 | 920.6442871 | CALIBRATION / normal_quantile / q=0.995 |
| padim | connector | 1803526.702 | 6935.01416 | CALIBRATION / normal_quantile / q=0.995 |
| padim | metal_plate | 1971835.746 | 54689.01562 | CALIBRATION / normal_quantile / q=0.995 |
| padim | tubes | 176344.6677 | 11857.48145 | CALIBRATION / normal_quantile / q=0.995 |
| patchcore | bracket_black | 7.963093834 | 6.494327545 | CALIBRATION / normal_quantile / q=0.995 |
| patchcore | bracket_brown | 6.854697258 | 5.563949585 | CALIBRATION / normal_quantile / q=0.995 |
| patchcore | bracket_white | 6.558418655 | 5.576012135 | CALIBRATION / normal_quantile / q=0.995 |
| patchcore | connector | 6.979187164 | 6.038490295 | CALIBRATION / normal_quantile / q=0.995 |
| patchcore | metal_plate | 6.85344408 | 5.224829197 | CALIBRATION / normal_quantile / q=0.995 |
| patchcore | tubes | 6.738251784 | 6.042076111 | CALIBRATION / normal_quantile / q=0.995 |

### Model selection and limitations

Selection rule fixed in the runner before the complete run: maximize macro image AUROC, then macro pixel AUROC, then macro AUPRO; ties prefer lower median latency and smaller checkpoints. Under that declared rule, **PaDiM is the selected model for this MPDD benchmark comparison** (macro image AUROC 0.7562 versus PatchCore 0.4314). This is a rule-specific benchmark choice, not a production recommendation. PatchCore had higher macro pixel AUROC (0.9252 vs 0.8125) and AUPRO (0.7275 vs 0.4749), and lower median latency (mean category median 46.58 vs 109.42 ms/image). Task requirements therefore favor different models depending on whether image-level detection or pixel localization/latency is primary.

EfficientAD was **not run**: no local compatible Teacher checkpoint and ImageNet penalty-image directory were available. No download was attempted. This is not a three-model comparison. No run was made on GPU; results describe this CPU runtime only.

The preliminary PaDiM `bracket_black` technical smoke run is retained separately at `reports/phase10/phase10_8/smoke_runs/phase10-8-20261213T145838Z-a4fa1102`; it used the same model parameters and did not affect selection. No parameters were changed after observing TEST metrics. The full benchmark directory is `reports/phase10/phase10_8/runs/phase10-8-20261213T150230Z-707415a8/`.

### Generated artifacts and validation

- Root outputs: `reports/phase10/dataset_inventory.json`, `reports/phase10/model_comparison.csv`, and `reports/phase10/benchmark_results.json` mirror the verified full-run outputs. The earlier structural-only inventory and `NOT_EXECUTED` CSV were preserved as `dataset_inventory_structural_preflight.json` and `model_comparison_preflight_not_executed.csv` inside the versioned run directory.
- Versioned outputs include exact split memberships/hashes, effective configuration and software environment, all 12 checkpoints, per-category strict JSON metrics and test image-score predictions, full inventory, root comparison CSV, and benchmark result JSON. Checkpoint SHAs and byte sizes were recomputed; strict JSON, role disjointness, normal-only TRAIN/CALIBRATION, TEST membership, fixed threshold source, and output row counts passed validation.
- Run ID `phase10-8-20261213T150230Z-707415a8`; source commit `90bf34f77346ed0616abd8c9d67edf656f493b87`; worktree dirty at run `True`; run-configuration SHA-256 `e97417390242fb8ef828450bfbaa87b8c3d500f1c28e9ae0d6c2cb29703c6117`. Runtime host reported 12 logical CPUs, Intel64 Family 6 Model 154 Stepping 4, 16,890,978,304 bytes RAM; no CUDA GPU. Runtime package versions: torch 2.14.0+cpu, torchvision 0.29.2+cpu, anomalib 2.7.0, numpy 2.4.6, scipy 1.18.1, scikit-learn 1.9.1, Pillow 12.3.0, torchmetrics 1.9.0 and psutil 7.2.2. CPU process RSS is sampled every 50 ms per model/category run; it is an absolute process-wide sampled peak (including the run baseline), not an isolated model allocation counter or exact hardware high-water counter.
- Final verification: full pytest **547 passed, 8 skipped, 14 warnings**; focused Phase 10 tests **27 passed, 1 skipped**. Targeted Ruff and formatting passed; full Mypy `src scripts` passed. Full-repository Ruff still reports 22 findings in unrelated files (none in the Phase 10 runner, execution scope, model base, or new tests); full format check reports two unrelated pre-existing test files. `pip check` remains blocked by `asyncssh 2.24.1` requiring `cryptography>=48.0.1` while `cryptography 43.0.3` is installed; dependencies were not changed. `git diff --check` passed (only existing LF/CRLF normalization warnings).
- No DVC, Drive, DagsHub, remote MLflow, Git staging, commit or push was used. The Phase 12 PaDiM notebook, Phase 8 baseline and historical benchmark artifacts were not accessed or modified.


### Exact commands used

The PaDiM smoke check and complete comparison used the same fixed seed, resolution, batch size, calibration fraction and threshold quantile; the smoke output was not used for model selection.

```powershell
& '.\.venv\Scripts\python.exe' -m industrialguard.benchmarking.phase10_execution --accept-owner-exploratory-use --models padim --categories bracket_black --output-root reports/phase10/phase10_8/smoke_runs --seed 42 --image-size 256 --batch-size 2 --calibration-fraction 0.1 --threshold-quantile 0.995 --device cpu
& '.\.venv\Scripts\python.exe' -m industrialguard.benchmarking.phase10_execution --accept-owner-exploratory-use --models padim patchcore --categories bracket_black bracket_brown bracket_white connector metal_plate tubes --output-root reports/phase10/phase10_8/runs --seed 42 --image-size 256 --batch-size 2 --calibration-fraction 0.1 --threshold-quantile 0.995 --device cpu
```

### Interpretation caveats

The 10% split leaves only five calibration images for `metal_plate`; its q=0.995 image threshold is consequently a weakly estimated tail statistic. Per-pixel calibration also has spatially correlated samples, so the apparent pixel count is not an independent-sample count. `connector` test image precision is undefined when the fixed threshold predicts no positives and is correctly recorded as null. These limitations were not corrected by looking at TEST or changing thresholds.

**Phase 10.8 outcome:** the real-data comparison is completed for PaDiM and PatchCore across all six categories, with PaDiM selected only under the declared image-AUROC-first rule. EfficientAD could not be executed with available local resources. This does not complete a three-model comparison and does not authorize production use.
