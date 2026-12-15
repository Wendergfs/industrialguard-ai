# Phase 12.2 — Isolated PaDiM GPU Runner Design Report

**Status: `RUNNER_READY` (synthetic and structural checks only) — `TRAINING_NOT_STARTED`.**

This report describes runner implementation and local verification. It does not authorize or claim completion of a real-data run. Actual archive/GPU preflight in Colab remains outstanding.

## Architecture and scope

The isolated runner in `src/industrialguard/experiments/phase12_runner.py` uses the existing PaDiM implementation, `ArchiveReader` / `CacheManager`, project transforms, backbone factory, checkpoint writer, and reproducibility seed helper. It is not imported by the production train, evaluate, or benchmark CLIs. The runner makes no MLflow calls.

The reviewed scope is represented in `configs/experimental/phase12_mpdd_bracket_black_scope.json`: 260 normal `TRAIN` records and 29 normal `VALIDATION` records for MPDD `bracket_black`. The projection pins the previously reviewed source manifest/split fingerprints, archive SHA-256, each sample ID and image SHA-256, and its own canonical fingerprint. The public validation and loader APIs do not accept caller-supplied replacement pins/counts; the production runner uses fixed constants. Synthetic tests substitute pins only through test monkeypatching. The source governance manifest and registries were not changed. Scope content derives from the existing local draft inventory; this task did not reopen the real archive to re-establish it.

`validate_archive_scope()` checks the pinned archive SHA-256 before opening the ZIP; checks ZIP CRC and duplicate member names; validates the exact projected role/sample records; and streams hashes for only the scoped image members. It returns a runner-issued archive verification object. Loader construction requires that proof, rechecks the archive identity, materializes only the projected paths, hashes materialized files again, and binds datasets/loaders to an in-process Phase 12 permit. The production DataModule and CLI authorization route remains separate. PaDiM's existing `.fit()` authorization remains in place; `fit_phase12_exploratory()` accepts only the runner permit and verifies train membership and normal labels.

No test images or masks are selected, extracted, decoded, or used for inference. ZIP CRC validation necessarily reads archive members as bytes; it does not decode image content. Training code, when explicitly invoked in Colab, fits on TRAIN only and runs normal-only descriptive predictions on the designated VALIDATION rows. It performs no threshold calibration, test evaluation, or MLflow tracking.

## Configuration and outputs

The runner verifies the pinned effective PaDiM configuration before execution:

- `bracket_black`; 260 normal train and 29 normal validation images
- ResNet18 with `ResNet18_Weights.IMAGENET1K_V1`
- 256 × 256; batch size 16; feature dimension 50
- seed 42; covariance epsilon 0.0001; patch batch size 256
- Gaussian smoothing sigma 2.0; CUDA device
- no threshold calibration; no test access

The risk acceptance text is recorded in the run configuration only after the explicit `owner_risk_accepted=True` / CLI opt-in. It expressly disclaims legal clearance, production approval, ownership, and redistribution permission. Run creation uses a unique UUID directory and fails rather than overwriting an existing run. Run status distinguishes `RUNNING`, `COMPLETED`, and `FAILED`; outputs include effective config, archive/scope verification, runtime and weight metadata, checkpoint, logs, PaDiM diagnostics, normal validation score summaries, and runtime/memory records.

ResNet18 weights are described by the official torchvision enum, URL, expected filename, cache destination, size when available, and published hash prefix before an optional download. If download is explicitly allowed, the runner verifies the complete SHA-256 and strict state-dict loading before fitting. It does not silently substitute weights.

## Files created or modified for Phase 12.2

- Created `src/industrialguard/experiments/__init__.py`.
- Created `src/industrialguard/experiments/phase12_runner.py`.
- Created `configs/experimental/phase12_mpdd_bracket_black_scope.json` (isolated projection; no production manifest change).
- Created `notebooks/experiments/phase12_mpdd_padim_colab.ipynb`.
- Created `tests/test_phase12_runner.py`.
- Modified `src/industrialguard/data/torch_dataset.py` with a narrowly scoped experimental-permit adapter while retaining production authorization checks.
- Modified `src/industrialguard/models/padim.py` with a narrowly scoped experimental fit entry point that delegates to the existing PaDiM fitting algorithm.
- Created this report.

Pre-existing dirty files and reports were preserved. Nothing was staged or committed. No reset, clean, stash, push, dependency installation, project/historical archive creation or replacement, or historical artifact update was performed. Tests created only temporary synthetic ZIP fixtures.

## Colab setup and execution sequence

1. Open `notebooks/experiments/phase12_mpdd_padim_colab.ipynb` in Colab and select a GPU runtime. Keep `RUN_PHASE12 = False`, `OWNER_ACCEPTS_UNRESOLVED_RISKS = False`, and `ALLOW_PRETRAINED_DOWNLOAD = False` while preparing.
2. Mount Drive and place the reviewed project source tree (including this runner and the pinned scope JSON) under `MyDrive/IndustrialGuardAI/phase12-source/industrialguard-ai`. Keep the archive at `MyDrive/IndustrialGuardAI/datasets/MPDD (1).zip`, or deliberately choose the notebook's upload mode.
3. Run the cells in order: flags/paths; Drive mount and source/scope check; dependency/GPU inspection; archive path and pretrained-weight plan; pinned archive/scope verification. The preflight reports CPU/GPU software metadata, weight download metadata, archive SHA/CRC and 289 selected sample hash checks. It does not download weights, decode images, fit PaDiM, infer, calibrate, or export.
4. Stop after preflight for preparation-only use. The final execution cell is a separate gate. A future explicitly authorized run requires deliberate `RUN_PHASE12 = True` and `OWNER_ACCEPTS_UNRESOLVED_RISKS = True`; if weights are absent, their source/size/destination must be reviewed before `ALLOW_PRETRAINED_DOWNLOAD = True`.

Equivalent command-line preparation from the project root (requires a CUDA runtime because the CLI preflight checks the target hardware) is:

```powershell
& ".\.venv\Scripts\python.exe" -m industrialguard.experiments.phase12_runner preflight `
  --archive "D:\downloads\MPDD (1).zip" `
  --project-root "."
```

The isolated runner command for a separately authorized future execution is:

```powershell
& ".\.venv\Scripts\python.exe" -m industrialguard.experiments.phase12_runner run `
  --archive "D:\downloads\MPDD (1).zip" `
  --project-root "." `
  --accept-owner-risk
```

`--allow-pretrained-download` is an additional explicit option and must only be added after reviewing the printed official weight source and size. These commands were not run against the real archive in this task.

## Verification performed

- Focused synthetic runner suite: `pytest tests/test_phase12_runner.py -q` — **8 passed**, 13 third-party deprecation warnings.
- Full suite (after the fixed-pin API hardening): `python -m pytest -q` in `.venv` — **452 passed, 7 skipped**, 14 warnings, 186.95 seconds.
- Ruff on Phase 12 runner, dataset adapter, PaDiM and tests — **passed**.
- Ruff format check on affected Python files — **5 files already formatted**.
- Mypy with configured full import traversal — **tool internal error** in installed Mypy 2.4.1; no code diagnostic was emitted. Affected-file check with `--follow-imports=skip` — **3 source files passed**.
- `pip check` — **failed on pre-existing environment conflict**: `asyncssh 2.24.1` requires `cryptography>=48.0.1`, but installed version is `43.0.3`. No dependencies were changed.
- Notebook JSON/static check — **passed**, 9 cells, empty code outputs and execution counts, all run/download opt-ins false.
- `git diff --check` — **passed** (Git emitted existing LF-to-CRLF working-copy warnings).

Local environment observed: Python 3.14.4, PyTorch 2.14.0+cpu, torchvision 0.29.2+cpu, CUDA unavailable. Therefore local hardware is not capable of performing the requested GPU preflight or experiment. No remote calls were made by this task; the notebook's optional HEAD request to the official weight URL was not executed.

## Remaining prerequisites and limitations

- Run the notebook's actual archive preflight in the target Colab runtime; the local archive was not reopened or rehashed here. Colab must independently confirm the expected archive digest, ZIP CRC, 289 sample hashes, disjointness and zero selected test/quarantine records.
- Confirm Colab's NVIDIA GPU, CUDA/PyTorch/torchvision compatibility, and available storage.
- Review pretrained weight download metadata and allow download only if required. A prior Phase 12.1 report said weights were not cached locally; this task did not inspect or download them.
- Resolve the environment's `pip check` conflict through a separately reviewed environment change if that environment is to be used. This report does not recommend arbitrary version changes.
- Full Mypy traversal remains unverified because the installed checker crashed internally; the targeted import-skipped check passed.
- The experimental permit is an in-process software boundary for this isolated runner, not cryptographic/legal authorization and not a replacement for production governance.

## Final status

**`RUNNER_READY` for synthetic/structural verification; real Colab preflight pending; `TRAINING_NOT_STARTED`.** No real MPDD image or mask was opened, extracted, decoded, or cached. A single PaDiM fit-path test used generated synthetic images only. No real-data training, real-data inference, benchmark, evaluation, calibration, MLflow run, external service access, or governance-state change occurred during runner development.
