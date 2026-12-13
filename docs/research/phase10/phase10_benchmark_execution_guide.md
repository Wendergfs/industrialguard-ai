# Phase 10.4 — Benchmark Execution Guide

## Current state: gated, not runnable end-to-end

This guide specifies the future ordered procedure and records the commands that actually exist. It does **not** authorize or execute them. Today the benchmark remains blocked by archive absence, license/governance status, split mismatch, and lack of a TEST-isolated real-data development runner.

### Existing command behavior

- `scripts/run_dataset_audit.py` audits both configured archives, runs whole-ZIP integrity checking, and validates image/mask payloads. It can touch TEST/quarantined members and overwrites its output directory by default. **Do not run it under this protocol.**
- `scripts/run_benchmark.py` supports model/category selection, but Phase 8's threshold comes from a normal split carved from training data and its final evaluation is the unchanged official test split. Its `--validation-manifest` option is explicitly rejected as unsupported. **Do not run it for Phase 10 development evaluation.**
- `scripts/evaluate_model.py` describes and performs evaluation on unchanged official test records. **Do not run it.**
- `src/industrialguard/benchmarking/SyntheticBenchmarkRunner` accepts synthetic-only samples and synthetic authorization. Its outputs are software-contract checks, not an MPDD benchmark.
- `scripts/train_model.py` can train one model/category under governance capabilities and uses normal training data plus the project's derived normal-only validation split. It does not supply the required official mixed-validation anomaly evaluation. It is not authorized now.

Thus there is currently **no safe command sequence** that performs all requested real-data Phase 10 tracks without accessing TEST or weakening governance. A dedicated role-aware development adapter is prerequisite to evaluation. Do not copy a baseline command from Phase 8 and assume it evaluates the MPDD README validation set.

## Ordered future procedure and gates

### 0. Owner-controlled setup

Complete Phase 10.4 blockers first: license clarification, signed/approved governance scope, archive identity, split map, and the TEST-isolated development runner. Keep the dataset and weights outside Git. Do not modify the historical notebook or baseline artifacts.

After owner acquisition, the following PowerShell command computes a **container-level** SHA-256 without extracting or decoding members:

```powershell
$archive = $env:INDUSTRIALGUARD_MPDD_ARCHIVE
if (-not $archive -or -not (Test-Path -LiteralPath $archive -PathType Leaf)) {
    throw 'Set INDUSTRIALGUARD_MPDD_ARCHIVE to the owner-acquired MPDD ZIP.'
}
$actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
$expected = '6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7'
if ($actual -ne $expected) { throw "Archive SHA-256 mismatch; stop and preserve the historical reference." }
$actual
```

This reads the archive bytes as one file fingerprint. It does not establish source authenticity by itself. Do not run full `zipfile.testzip()` or `scripts/run_dataset_audit.py` under the current no-quarantined-data policy because those operations process every archive member. A reviewed verifier must do central-directory metadata checks and only process explicitly approved members.

### 1. Metadata-only structure and role inventory

**No existing safe command currently implements this step.** Do not substitute `run_dataset_audit.py`. A reviewed tool must accept the verified archive and exact category/role allowlists, emit a fresh JSON/CSV inventory for only allowed TRAIN and DEVELOPMENT records, and fail on unknown roles, path ambiguity, duplicate IDs/content, missing labels, or invalid mask pairings. It must not extract or decode images. It must not reclassify a `test` or `QUARANTINED` path as `validation`.

Expected output: archive digest, categories present/missing, per-role normal/anomalous counts, approved member references, mask-pair counts, per-member hashes for approved records, inventory fingerprint, and blocking errors. TEST/quarantine counts and identities are omitted; no test rows are copied into the development inventory.

### 2. Governance validation

Once a signed scoped manifest and independently pinned trust-root registry exist, the current syntax for schema/fingerprint validation is:

```powershell
& .\.venv\Scripts\python.exe scripts\validate_dataset_governance.py validate --manifest <approved-scoped-manifest.json>
```

The current CLI's schema/fingerprint validation does not establish that current image bytes match archive members; the separate role-aware verifier must do that. A readiness gate can be evaluated for an explicit usage and approved sample IDs:

```powershell
& .\.venv\Scripts\python.exe scripts\validate_dataset_governance.py gate `
  --manifest <approved-scoped-manifest.json> `
  --registry configs\governance\dataset_governance.json `
  --trust-root-registry <owner-approved-trust-root-registry.json> `
  --trust-root-registry-sha256 <out-of-band-pinned-registry-sha256> `
  --category bracket_black `
  --sample-id <each-explicit-approved-id> `
  --usage training
```

Repeat separately for each allowed role (`training`, `validation`, or a future explicitly approved development usage supported by the registry). Do not reuse a TRAIN capability for development evaluation. This command is not runnable until approved artifacts and IDs are available; do not invent them.

### 3. Environment and resources

Choose a Colab GPU runtime only after data/governance gates pass. GPU availability and type vary; record the actual assigned GPU, VRAM, CUDA, driver, Python, Torch, Torchvision, Anomalib, NumPy, SciPy and scikit-learn versions. A T4-class 16 GB GPU is a provisional starting target, not a guaranteed Colab allocation or a verified upper bound for all models. Verify peak memory in an approved small run before scaling.

Install only after selecting the runtime and producing a reviewed lock:

```bash
python -m pip install -e ".[models,evaluation,governance]"
python -m pip check
```

The source `pyproject.toml` declares open minimum-version ranges, so this command alone is not a reproducible lock. On Colab, inspect the preinstalled CUDA-enabled Torch build first. Do not download weights automatically. Cache and hash the exact torchvision ResNet18 weights manually for PaDiM/PatchCore. EfficientAD also requires a verified Teacher checkpoint and ImageNet penalty images, both currently unset in `configs/models/efficientad.yaml`.

### 4. Training / memory-bank construction

After a separate explicit execution authorization, `train_model.py` is the existing single-model entry point. The following is a template, **not an authorization to run**:

```powershell
$manifest = '<approved-scoped-manifest.json>'
$trustRoot = '<owner-approved-trust-root-registry.json>'
$trustPin = '<out-of-band-pinned-registry-sha256>'
$common = @(
  '--dataset','mpdd','--category','bracket_black','--device','cuda',
  '--governance-manifest',$manifest,
  '--governance-registry','configs/governance/dataset_governance.json',
  '--trust-root-registry',$trustRoot,
  '--trust-root-registry-sha256',$trustPin
)
& .\.venv\Scripts\python.exe scripts\train_model.py --config configs\models\padim.yaml @common
& .\.venv\Scripts\python.exe scripts\train_model.py --config configs\models\patchcore.yaml @common
```

EfficientAD additionally requires explicit verified local resources:

```powershell
& .\.venv\Scripts\python.exe scripts\train_model.py `
  --config configs\models\efficientad.yaml @common `
  --teacher-checkpoint '<verified-local-teacher-checkpoint>' `
  --imagenet-penalty-dir '<verified-local-penalty-images>'
```

The existing trainer expects its governance manifest to authorize its TRAIN and normal-only VALIDATION scopes. It does not train against or evaluate the official mixed validation set described by the README. Check that output destinations are new attempt-specific paths before any future invocation; do not use `--overwrite`.

Expected outputs: checkpoint plus checkpoint metadata, effective configuration, run logs, sample counts, source/environment provenance, and model-specific fit diagnostics. A completed fit is not an evaluation result.

### 5. Development inference and metrics — BLOCKED until adapter exists

There is no existing safe CLI command for this step. Do **not** use `run_benchmark.py` or `evaluate_model.py`; their current contract targets official TEST. A reviewed Phase 10 development runner must:

- load only separately authorized DEVELOPMENT records and masks;
- get image/pixel thresholds from a disjoint normal-only CALIBRATION role, never anomalous dev labels;
- keep calibration, development, and any future sealed final evaluation sample IDs and hashes disjoint;
- run one inference pass and preserve scores/maps before metrics;
- compute image AUROC/AP only with valid normal/anomalous image labels;
- compute pixel AUROC/AP/AUPRO only with valid defect masks and documented mask semantics;
- compute precision/recall/F1/confusion only at fixed, previously selected thresholds;
- log counts, exclusions, hashes, metrics, threshold sources, configuration, and errors locally without MLflow remote.

Expected output: immutable, versioned metrics JSON/CSV with unsupported metrics explicitly `N/A`; no access to official TEST. No command is provided for the runner until it exists and passes its test-isolation review.

### 6. Technical performance

Only after approved sample IDs are available, use the same authorized normal input records and model-specific documented preprocessing. The benchmark implementation must report initialization/load time, warm-up count, measured repetition count, per-image latency, median, P95, throughput, peak CUDA allocation, reliable CPU memory if available, parameter count, checkpoint file size, image size, batch size, device, and skipped/error counts. Keep model fit time distinct from inference time. Do not call normal-only anomaly maps detection evidence.

Current `src/industrialguard/benchmarking/performance.py` is used by the synthetic benchmark framework; there is no real-data timing command. No technical performance values are available yet.

### 7. Comparison and selection

After a valid development result exists, compare PaDiM, PatchCore, and EfficientAD on identical approved records. Prefer image AUROC as the preregistered detection metric; use image AP as a tie-breaker, then pixel AUPRO only if masks are eligible. Report deployment latency/memory separately. If only normal-only scores or one/two models are available, state insufficient evidence; do not select a “best anomaly detector.” The official dataset validation results remain development results, not an independent final test.

Expected output paths after authorization should be new and immutable, for example `reports/phase10/<unique-attempt-id>/`; never overwrite `reports/experiments/phase8/` or historical exports. This is a destination convention, not a command currently implemented.

## Colab preparation checklist

1. Select a GPU runtime and capture actual hardware/software information; stop if CUDA is unavailable.
2. Use a source package containing the reviewed development-only adapter; do not mount DVC or connect remote MLflow.
3. Mount Drive only if approved storage policy requires it, and keep the archive read-only; do not copy or unpack quarantined data.
4. Set `INDUSTRIALGUARD_MPDD_ARCHIVE` to the manually acquired archive path in the runtime process; verify only presence/path and SHA-256 in logs, not personal credential values.
5. Keep model execution and export switches disabled until the governance gate and manifest-to-data verification both pass.
6. Do not use notebook “Run all” for experiments until cells enforce the role allowlist before any archive payload read.

Colab GPU type, resource limits, and availability vary by session; Google documents this variability in its [official FAQ](https://research.google.com/colaboratory/faq.html).

## Current readiness

**Blocked; no benchmark command should be executed.** The correct next software action is a separately reviewed, metadata-only MPDD validation-scope verifier plus a TEST-isolated real-data development runner. The correct next owner action is license/use clarification and archive recovery. Neither action is performed here.
