# Phase 12.1 — MPDD Recovery and GPU Readiness Report

**Date:** 2026-11-30
**Result:** `DATASET_RECOVERED_AND_VERIFIED — GPU_EXECUTION_NOT_READY`

No training, inference, calibration, benchmark, evaluation, download, DVC access, or external service access was performed. Archive integrity and sample identity checks used byte hashing and ZIP member metadata only; no image or mask was decoded or displayed.

## 1. Archive discovery and identity

`INDUSTRIALGUARD_MPDD_ARCHIVE` and `INDUSTRIALGUARD_MPDD_ROOT` were unset. The dataset configuration uses `${INDUSTRIALGUARD_MPDD_ARCHIVE}` for MPDD. Filename-only searches found:

| Candidate | Size | SHA-256 | Assessment |
|---|---:|---|---|
| `D:\downloads\MPDD (1).zip` | 1,825,041,283 bytes | `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7` | Exact match to the historical digest; accepted as the original archive for this preflight. |
| `D:\downloads\MPDD.zip` | 569 bytes | `008798490d88a74afd6e07dd653847629488106a6dbf44119b862e6d1607b170` | Does not match; not used or substituted. |

The SHA-256 was calculated by streaming each file. The matching archive's `ZipFile.testzip()` returned `None` (no CRC failure). It contains 1,628 non-directory members. No file was extracted by this task.

## 2. Inventory comparison

Archive member names were discovered with the project's existing `discover_images()` logic and compared to `reports/dataset_audit/mpdd_inventory.csv` using dataset category, image path, mask path, image type, split, and defect type.

| Check | Result |
|---|---:|
| Discovered image records | 1,346 |
| Existing audit inventory rows | 1,346 |
| Discovery warnings | 0 |
| Missing inventory records | 0 |
| Unexpected records | 0 |
| Record sets exactly equal | Yes |

The audit CSV contains paths and image/mask metadata, but no content-hash columns. Content hashes were therefore checked against the existing Phase 11 draft governance manifest, not inferred from the CSV.

## 3. Cache identity and coverage

The extracted cache is `.cache/datasets/mpdd/bbb59d94b91751620dd0/`. Its `manifest.json` names `D:\downloads\MPDD (1).zip` as the source and records the same source size and current modification timestamp as that archive. Those cache metadata fields are supporting evidence, not cryptographic proof by themselves.

For the permitted `bracket_black` TRAIN/VALIDATION scope only, the cache contains 8 of 289 image files. All 8 present files have byte SHA-256 values matching both the archive and the draft manifest. The remaining 281 scope images are absent from the cache. I did not hash cache test/quarantined image or mask files. The cache is a partial, sample-verified extraction from the same source archive; it is not a complete dataset copy and should not be treated as one.

## 4. Exact authorized-scope candidate

The Phase 11 draft manifest has 1,346 records. In category `bracket_black`, its proposed scope contains 260 `TRAIN` and 29 `VALIDATION` records. All 289 are label `0`, have no mask reference, are marked not quarantined, and reference `MPDD/bracket_black/train/good/`. Their sample IDs are unique and the TRAIN and VALIDATION sets are disjoint.

All 289 manifest image SHA-256 values were compared with the corresponding original ZIP members; all matched. Thus, the exact draft membership is bound to the matching archive bytes. The manifest reports:

- Manifest fingerprint: `198cfaae1e3cce7990e7aaeb1c7773427cee57b558a34e26b05a4a31aaa80852`
- Dataset fingerprint: `fdbe364fb571035a58c66c2e4730a85e6b3e872ffc62ca0163af0a0190eedd0b`
- Split fingerprint: `caf932b6287d3f59a3ccef17977416d93d27fe6cb4755a97eaa4d071bcdffcb3`
- Phase 12.1 scope membership digest (sorted `sample_id|role|image_ref` rows): `22d464cd411ced044eb35007e696236c2d6bd3365e4f598445f644cedb7e7652`

The 29 validation IDs are:

```text
mpdd-bracket_black-train-good-025
mpdd-bracket_black-train-good-056
mpdd-bracket_black-train-good-063
mpdd-bracket_black-train-good-069
mpdd-bracket_black-train-good-070
mpdd-bracket_black-train-good-073
mpdd-bracket_black-train-good-077
mpdd-bracket_black-train-good-079
mpdd-bracket_black-train-good-083
mpdd-bracket_black-train-good-088
mpdd-bracket_black-train-good-090
mpdd-bracket_black-train-good-096
mpdd-bracket_black-train-good-105
mpdd-bracket_black-train-good-108
mpdd-bracket_black-train-good-117
mpdd-bracket_black-train-good-128
mpdd-bracket_black-train-good-129
mpdd-bracket_black-train-good-132
mpdd-bracket_black-train-good-139
mpdd-bracket_black-train-good-155
mpdd-bracket_black-train-good-171
mpdd-bracket_black-train-good-176
mpdd-bracket_black-train-good-185
mpdd-bracket_black-train-good-188
mpdd-bracket_black-train-good-192
mpdd-bracket_black-train-good-201
mpdd-bracket_black-train-good-203
mpdd-bracket_black-train-good-247
mpdd-bracket_black-train-good-270
```

TRAIN is exactly the `mpdd-bracket_black-train-good-NNN` records for `NNN=000..288`, excluding those 29 validation IDs. These are manifest roles only; this report does not create or approve an execution authorization. No test/quarantined sample was included in scope hash comparisons.

## 5. Hardware and dependencies

Checks used the existing project virtual environment; no packages were installed or changed.

| Item | Observed |
|---|---|
| PyTorch | `2.14.0+cpu` |
| torchvision | `0.29.2+cpu` |
| PyTorch CUDA build | None (`torch.version.cuda is None`) |
| CUDA available | No |
| GPU model / VRAM | Not available in this environment |
| torchvision import | Successful |

The installed torch/torchvision pair imports successfully, but it provides no CUDA capability. This local environment is not ready for the requested GPU experiment. A Colab GPU runtime is the preferred next execution environment; it must record its actual PyTorch, torchvision, CUDA, GPU model, and VRAM rather than assuming a particular accelerator.

## 6. Pretrained ResNet18 weights

The configuration requests pretrained ResNet18. The installed torchvision package identifies the explicit weights as `ResNet18_Weights.IMAGENET1K_V1`, sourced from:

`https://download.pytorch.org/models/resnet18-f37072fd.pth`

The expected filename is `resnet18-f37072fd.pth`; torchvision's filename provides the hash prefix `f37072fd`, not a full SHA-256. The file was not found in the known Torch Hub/project cache or `D:\downloads`; no full file SHA or local weight identity can be verified. No download was attempted. The artifact size and final cache destination must be checked and reported before any future download; record the full SHA-256 after obtaining the file and verify it before model construction.

## 7. Governance and preservation

No production governance files were changed. MPDD remains `AUDIT_PENDING`, license status remains `UNVERIFIED`, `authorized_usages` remains empty, the Trust Root remains unchanged, and quarantined records remain quarantined. No `ExecutionAuthorization` was issued. No override was added in this readiness phase.

No model, MLflow run, checkpoint, output directory, or benchmark artifact was created. The existing `configs/models/padim.yaml` already contains the requested image size, batch size, seed, backbone, feature dimension, epsilon, patch batch size, and smoothing settings; it was not modified. Device selection would resolve to CPU locally, but the missing CUDA runtime and pretrained weights block the requested GPU/pretrained execution.

## 8. Remaining blockers and next actions

| Priority | Blocker | Required action |
|---|---|---|
| Blocking for requested GPU run | Current environment has CPU-only PyTorch and no GPU. | Use a Colab GPU runtime and record actual hardware/software versions. |
| Blocking for pretrained reproducibility | The exact ResNet18 weight file is absent; only its official URL and torchvision hash prefix are known locally. | Before downloading, report source, artifact size, and destination; then obtain the file, calculate full SHA-256, and record it. |
| Required before execution | Production training remains gated and cannot accept an exploratory exception. | Implement and review a dedicated Phase 12 runner with explicit risk opt-in, separate from production train/evaluate entry points. It must recheck the archive digest, exact 289 sample IDs and hashes, normal-only roles, and exclude quarantine before decoding. |
| Operational setup | Archive variable is not configured in this process. | In the eventual execution process set `INDUSTRIALGUARD_MPDD_ARCHIVE` to `D:\downloads\MPDD (1).zip`; recompute the SHA there before use. |

The original archive, CRC, inventory membership, and the 289-row manifest-to-archive content binding pass. GPU execution readiness does not. This phase authorizes no training; wait until the GPU/weights prerequisites and isolated runner are ready, then repeat the archive and scope gates in the execution environment.

## 9. Commands and files

Read-only commands/checks included:

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'D:\downloads\MPDD (1).zip'
& .\.venv\Scripts\python.exe -c "import zipfile; z=zipfile.ZipFile(r'D:\downloads\MPDD (1).zip'); print(z.testzip())"
& .\.venv\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
git diff --check
```

The archive SHA was independently calculated with Python streaming SHA-256; `ZipFile.testzip()` returned `None`; `git diff --check` exited `0` with existing LF/CRLF warnings. No tests were run because no source code changed.

Only this report was created for Phase 12.1: `reports/experiments/phase12/phase12_1_recovery_and_gpu_readiness_report.md`. Existing working-tree modifications were preserved; nothing was staged, committed, pushed, reset, cleaned, or deleted.
