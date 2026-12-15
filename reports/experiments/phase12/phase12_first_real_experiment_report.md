# Phase 12 — First Real MPDD Experiment: Preflight Report

**Experiment ID:** `phase12_mpdd_bracket_black_padim_exploratory_v1`

**Requested output root:** `reports/experiments/phase12/`

**Status:** `BLOCKED_BEFORE_TRAINING`

> **EXPLORATORY — NOT GOVERNANCE APPROVED — NOT FOR COMMERCIAL OR REDISTRIBUTION USE**

No experiment was run. This report records the preflight findings and the reason execution stopped. The owner's acceptance of exploratory use is recorded as task authorization only; it does not establish legal clearance, dataset ownership, governance approval, or redistribution rights.

## 1. Stop condition

The configured dataset archive is `${INDUSTRIALGUARD_MPDD_ARCHIVE}`, but that environment variable is absent from this execution process. No `MPDD*.zip` archive was found in the project root, project `.cache`, the usual local user folders searched, `D:\data`, `D:\datasets`, or the root of `D:\`. The search inspected filenames only.

An extracted-cache directory exists at `.cache/datasets/mpdd/bbb59d94b91751620dd0/`. Its name and presence do not establish that it was derived from the historical archive, nor bind its image bytes to the draft manifest. No images or masks from it were opened. The archive SHA-256 was **not recalculated**; therefore the required comparison with `6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7` could not be made. This is not a hash mismatch; it is an unavailable-input block. No archive-backed data was consumed.

The pretrained ResNet18 weights are also not cached, and this environment has CPU-only PyTorch. No download was attempted. The requested pretrained configuration cannot currently be honored without obtaining the exact weights; no random-backbone substitution was made.

Because the archive identity check is a mandatory precondition, execution stopped before dataset loading, model construction, fitting, validation inference, artifact creation, or MLflow run creation.

## 2. Draft manifest scope audit

The draft manifest `reports/experiments/phase11/manifests/mpdd_governance_manifest_draft.json` contains 1,346 dataset records. For `bracket_black`, it declares:

| Role | Count | Label | Quarantine/exposure in draft |
|---|---:|---|---|
| TRAIN | 260 | Normal (`0`) | Not quarantined; `UNEXPOSED_VERIFIED` |
| VALIDATION | 29 | Normal (`0`) | Not quarantined; `UNEXPOSED_VERIFIED` |
| QUARANTINED test | 79 | 32 normal, 47 anomalous | Quarantined; `AUDIT_PENDING` |

The 260 TRAIN and 29 VALIDATION sample IDs are unique and disjoint in the draft. Their image references are under `MPDD/bracket_black/train/good/`; their draft mask references are empty. The 29 VALIDATION IDs are:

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

The TRAIN membership is the set of `mpdd-bracket_black-train-good-NNN` records for `NNN` from `000` through `288`, excluding the 29 IDs above. This summarizes the manifest's declared identity only; it is **not** verification against the unavailable archive. The manifest metadata reports dataset version `archive-sha256:6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7`, manifest fingerprint `198cfaae1e3cce7990e7aaeb1c7773427cee57b558a34e26b05a4a31aaa80852`, and split fingerprint `caf932b6287d3f59a3ccef17977416d93d27fe6cb4755a97eaa4d071bcdffcb3`. A separate manifest-derived membership digest over sorted sample ID, role, and image reference is `22d464cd411ced044eb35007e696236c2d6bd3365e4f598445f644cedb7e7652`.

## 3. Governance and execution boundary

Governance files were read but not changed. MPDD remains `AUDIT_PENDING`, `license_status=UNVERIFIED`, `authorized_usages=[]`; the quarantined records remain quarantined. No Trust Root, registry, manifest, license status, or production authorization was changed.

The current production entry point `scripts/train_model.py` requires validator-issued training and validation authorizations. `IndustrialDataModule` also requires those capabilities and binds archive membership and consumed content to the manifest. Direct `PaDiM.fit()` likewise requires a validator-issued authorization. The existing production path therefore cannot honor this exploratory exception under the current governance state. No bypass or experimental override was implemented in this blocked attempt. A future execution needs a separately reviewed, explicit-opt-in Phase 12 runner that is not accepted by production train/evaluate CLIs and that enforces the archive digest, exact 289-row scope, normal-only roles, quarantined-test exclusion, and owner risk acceptance before decoding any samples.

## 4. Requested configuration and environment

| Setting | Requested value | Preflight result |
|---|---|---|
| Dataset/category | MPDD / `bracket_black` | Draft scope found; archive binding unavailable |
| Backbone | ResNet18 pretrained | Configured; weights file `resnet18-f37072fd.pth` not cached |
| Input size | 256 × 256 | Existing PaDiM config agrees |
| Batch size | 16 | Existing PaDiM config agrees |
| Feature dimension | 50 | Existing PaDiM config agrees |
| Seed | 42 | Existing PaDiM config agrees |
| Epsilon | 0.0001 | Existing PaDiM config agrees |
| Patch batch size | 256 | Existing PaDiM config agrees |
| Gaussian sigma | 2.0 | Existing PaDiM config agrees |
| Device | Detect available hardware | CPU only; `torch.cuda.is_available() = false` |
| Threshold calibration | Disabled | Not invoked |
| Final/test evaluation | Prohibited | Not invoked; no test records read |
| MLflow run | No run created | `MLFLOW_TRACKING_URI` not configured; no tracking initialization |

Environment versions observed from the project virtual environment: `torch 2.14.0+cpu`, `torchvision 0.29.2+cpu`, `mlflow 3.18.0`. The requested experiment config file hash is `fe3b2e54ecb51315df380895f691f58c570fdd5d827180d894034896ad28d0fe`; the config file was not modified.

No effective execution configuration, dataset integrity result, training log, validation score distribution, checkpoint, runtime, or memory measurement exists for this attempt. No performance metrics are claimed.

## 5. Commands and checks

Read-only preflight commands executed included:

```powershell
git status --short
git diff --cached --stat
python -c "import os; print({n: bool(os.environ.get(n)) for n in ['INDUSTRIALGUARD_MPDD_ARCHIVE','INDUSTRIALGUARD_MPDD_ROOT']})"
& .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)"
git diff --check
```

The environment check returned both MPDD variables absent. No archive hashing command or training command was run. `git diff --check` completed with exit code 0; Git emitted only existing LF/CRLF conversion warnings. No tests were run because no code was changed and the preflight stopped before execution.

## 6. Resume requirements

To resume preflight, make the exact historical archive available and set `INDUSTRIALGUARD_MPDD_ARCHIVE` in the same PowerShell process. Then recompute its SHA-256 and stop if it does not exactly match the expected digest. Do not substitute the extracted cache or update the historical digest. Separately, obtain/cache the exact pretrained ResNet18 weights and verify their identity without allowing an implicit download. After those checks, validate every declared sample ID and image hash against the archive, then use a separately reviewed Phase 12 opt-in runner. The production registry, quarantine state, and governance files must remain unchanged.

**Final execution status:** `BLOCKED_BEFORE_TRAINING`

**Result label:** `EXPLORATORY — NOT GOVERNANCE APPROVED — NOT FOR COMMERCIAL OR REDISTRIBUTION USE`
