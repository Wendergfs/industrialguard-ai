# Phase 8.8C — EfficientAD Synthetic Integration and Reliability Review

## Executive decision

**CONDITIONAL PASS: the exercised synthetic lifecycle is internally consistent, with production observability gaps remaining.** The real-data experiment decision is separately **NO-GO / not authorized by this review**. This review is not evidence of real-data readiness.

## Synthetic lifecycle integration

`tests/test_efficientad_synthetic_lifecycle.py` exercises the production `EfficientAD.fit`, `predict`, `save_checkpoint`, and `load_state` paths with synthetic data and temporary files:

1. Creates a temporary Teacher state from a randomly initialized EfficientAD Teacher. No pretrained asset is downloaded.
2. Supplies two normal-only synthetic fit images, two normal-only synthetic calibration images, and synthetic ImageNet-penalty-shaped tensors.
3. Runs one optimizer step through the actual Anomalib EfficientAD forward/loss interface.
4. Confirms Anomalib returns three finite scalar terms in its documented order: Student-Teacher, Autoencoder, Student-Autoencoder. Confirms Student and Autoencoder parameters update, while Teacher parameters remain frozen and unchanged from the supplied synthetic state.
5. Confirms internal Teacher mean/std statistics are finite and std is positive.
6. Confirms both internal maps are calibrated and sample count/fingerprint/quantile metadata are produced.
7. Saves and restores the versioned checkpoint, then verifies exact prediction-map and image-score equality.
8. Writes a small synthetic-only diagnostic summary using strict JSON (`allow_nan=False`) and reads it back.

This test performs one optimization step on generated tensors only. It does not use real images or project datasets. The JSON step verifies safe serialization of this synthetic test summary; it is not a claim that production EfficientAD diagnostics are currently exported.

## Safeguard and checkpoint findings

- Training and internal calibration both use the Phase 8.8B.1 `label=0` normal contract. Preflight examines the entire re-iterable input before `_load_teacher` or optimizer updates; batches are checked again on consumption. Unit tests verify anomalous, mixed, missing, and invalid labels fail before mutation.
- Teacher parameters are frozen at initialization and after Teacher-state loading. The synthetic lifecycle confirms the frozen state.
- Phase 8.8B.2 checks the versioned payload, exact inference configuration (including smoothing), Anomalib version, architecture, state keys/shapes/dtypes, finite tensors, Teacher identity where provided, and fitted status before mutation.
- Phase 8.8B.3 separately calibrates Student-Teacher and Student-Autoencoder maps from normal-only validation inputs. It rejects empty, mis-shaped, non-finite, insufficient, constant, equal-quantile, and numerically degenerate inputs before committing either branch. The checkpoint metadata is cross-checked against both quantile tensor pairs; loading restores the recorded values and does not recalibrate.
- The synthetic prediction round trip is bitwise equal on CPU in this fixture.

## Diagnostics and observability gaps

Two production gaps prevent an unconditional integration sign-off:

1. **Loss decomposition is not retained.** Anomalib returns three scalar loss components and `fit` sums them, but the model only stores `training_losses` (the combined total) at `src/industrialguard/models/efficientad.py:970-982`. The integration test observes the tuple with a test wrapper; normal training metadata and MLflow do not record each component.
2. **EfficientAD has no model diagnostic API/export path.** It has no `diagnostics_enabled`, snapshot, or per-image diagnostic records. The training script's optional diagnostic branches cover PaDiM and PatchCore only (`scripts/train_model.py:265-285`), and its strict PatchCore serialization branch does not include EfficientAD (`:284-287`). The evaluation script enables/serializes diagnostics only for PaDiM/PatchCore (`scripts/evaluate_model.py:168-173`, `:266-270`). The evaluator's `_collect` supports per-image diagnostics only when a model exposes the corresponding interface (`src/industrialguard/evaluation/runner.py:23-58`).

The synthetic test JSON therefore contains explicitly selected scalar summaries, not automatically captured EfficientAD component-map or per-image diagnostics. EfficientAD inference currently returns the combined map and image score (`src/industrialguard/models/efficientad.py:992-1000`); it does not report separate Student-Teacher, Student-Autoencoder, combined-map statistics, or non-finite counters. Calibration rejects non-finite calibration maps, but prediction does not add a diagnostic-only finite-value report. Diagnostics-disabled/enabled equivalence cannot be tested because EfficientAD has no diagnostics toggle.

Recommended follow-up before relying on diagnostic exports: add opt-in diagnostics defaulting off; retain named loss components; report per-component and combined map summaries plus per-image score records; sanitize non-finite values to JSON `null` while preserving counters; integrate the flag with train/evaluation scripts and the benchmark runner; and add enabled/disabled prediction-equivalence and script artifact tests. This review did not implement those production changes.

## Tracking, performance, and prerequisites

- Teacher checkpoint SHA-256 is recorded in the model configuration/checkpoint after load (`efficientad.py:323-344`). The benchmark resource fingerprint helper also records the Teacher SHA and a manifest SHA/count for the ImageNet penalty directory (`scripts/run_benchmark.py:342-362`) and adds these fingerprints as MLflow tags (`:914-919`). The direct `train_model.py` summary does not separately record the penalty manifest fingerprint.
- Internal calibration sample count and map fingerprint are saved in checkpoint calibration metadata. External inference timing is available through the shared evaluation metrics path; the training script records CUDA peak memory when CUDA is used (`scripts/train_model.py:220-222`, `:258`).
- `configs/models/efficientad.yaml` currently leaves `teacher_checkpoint` and `imagenet_penalty_dir` as `null`; a real run requires explicitly configured local assets. No replacement assets were created or downloaded.
- Project constraints are `anomalib>=2.7.0,<3` and `torchvision>=0.25.0`. Installed versions are Anomalib **2.7.0**, PyTorch **2.14.0**, and Torchvision **0.29.2**. Installed Torchvision metadata requires `torch>=2.14.0`, satisfied by the active environment. The installed Anomalib implementation initializes its network modules without a pretrained-download call; the synthetic fixture supplies the Teacher state explicitly.
- `pip check` still reports the unrelated environment conflict: `asyncssh 2.24.1` requires `cryptography>=48.0.1`, but `cryptography 43.0.3` is installed. Dependencies were not modified.

Implementation readiness is adequate for synthetic lifecycle testing and checkpoint/calibration reliability. **Real experiment readiness remains unapproved**: valid Teacher and penalty assets must be configured, and the observability gaps should be addressed before claiming complete diagnostic traceability. This review does not reassess or clear any dataset quarantine.

## Files inspected and changed

Inspected: `src/industrialguard/models/efficientad.py`, `scripts/train_model.py`, `scripts/evaluate_model.py`, `scripts/run_benchmark.py`, `src/industrialguard/evaluation/runner.py`, `configs/models/efficientad.yaml`, `pyproject.toml`, and the Phase 8.8B.1/B.2/B.3 EfficientAD tests.

Changed for Phase 8.8C:

- `tests/test_efficientad_synthetic_lifecycle.py` (new synthetic lifecycle test).
- `docs/research/phase8_8c_efficientad_integration_review.md` (this report).

No production source, config, dependency, checkpoint, metric, or historical artifact was modified in this review. Existing dirty changes, including the earlier Phase 8.8B.1/B.2/B.3 changes to `efficientad.py`, were preserved.

## Verification

- `python -m pytest tests/test_efficientad_synthetic_lifecycle.py tests/test_efficientad_calibration.py tests/test_efficientad_checkpoint.py tests/test_efficientad_normal_only.py -q`: **62 passed**.
- `python -m pytest -q`: **295 passed, 7 skipped**.
- Ruff check on affected EfficientAD source/tests: **passed**.
- Ruff format check on affected EfficientAD source/tests: **passed**.
- Mypy on `src/industrialguard/models/efficientad.py`: **passed**.
- `git diff --check`: **passed** (only working-copy LF/CRLF notices).
- Repository-wide `ruff check src/ scripts/ tests/`: **13 existing findings in unrelated files**; no finding in the affected EfficientAD files.
- `pip check`: the asyncssh/cryptography conflict above; no package was installed or changed.

No DVC, Drive, DagsHub, remote MLflow, dataset archive, real image, or checkpoint asset was accessed. No real-data training, evaluation, calibration, or benchmark was run. Nothing was staged, committed, or pushed.

## Git state

The dirty worktree from prior phases remains. Phase 8.8C adds only the two files listed above; `src/industrialguard/models/efficientad.py` remains pre-existing dirty work and was not edited in this review. The staging index is empty.
