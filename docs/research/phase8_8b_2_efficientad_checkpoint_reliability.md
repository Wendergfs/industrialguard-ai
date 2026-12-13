# Phase 8.8B.2 — EfficientAD Checkpoint Reliability

## Decision

**PASS: checkpoint reliability verified synthetically.** This sign-off covers the new checkpoint contract and synthetic prediction round trip only. It does not authorize training, calibration, evaluation, or benchmark use on a real dataset.

## Root cause

EfficientAD inherited the generic `BaseAnomalyModel` checkpoint loader. Its metadata compared only a small set of optional fields, so a checkpoint could load even when the requested Gaussian smoothing differed. Missing metadata was silently ignored. The old envelope had no schema version, exact Anomalib version, architecture identifier, preprocessing identity, explicit map settings, or teacher checkpoint fingerprint.

## Schema and inference contract

EfficientAD now writes `checkpoint_format_version: 1`. The payload retains the established `metadata`, `state_dict`, and `extra` envelope and stores the canonical configuration in `metadata.config`.

Required inference fields are:

- Architecture and implementation identifier (`anomalib.EfficientAdModel`).
- Exact installed Anomalib version.
- Canonical model size (`small` or `medium`) and teacher output channel count.
- `padding=false`, `pad_maps=true`, and exact finite non-negative `smoothing_sigma`.
- Explicit `input_resolution` (a positive integer or explicit `null` if unknown at save time; loading requires an exact match).
- RGB, `[0,1]`, ImageNet mean/std preprocessing identity.
- Teacher checkpoint SHA-256 when a teacher checkpoint was loaded; otherwise explicit `null`.

The complete state dictionary is validated for exact keys, shapes and dtypes, finite floating tensors, positive teacher standard deviations, and finite ordered anomaly-map quantiles before any state mutation. A caller-supplied teacher file is SHA-256 checked against the checkpoint. Embedded teacher weights remain the inference source when no external teacher file is supplied. No local teacher path is serialized. Teacher parameters are re-frozen after loading.

Non-inference training metadata such as learning rate and weight decay remains recorded in the config but does not change inference compatibility. Constructor values are checked for finite/range validity without changing defaults.

## Compatibility policy

- Version 1 is supported. Unknown versions are rejected.
- Versionless checkpoints are accepted only if they explicitly contain the complete inference contract above and pass state validation. This is a transitional compatibility path, marked `legacy_checkpoint=true` in the loader result; no missing value is inferred from current defaults.
- The historical generic checkpoint format produced by `BaseAnomalyModel` does not contain the required architecture, exact Anomalib version, smoothing and preprocessing fields. It is rejected with an actionable migration message. Because the prior audit found no local EfficientAD checkpoint, no historical checkpoint was opened or altered for this work.
- Anomalib version matching is exact. A checkpoint produced under another version must be deliberately migrated or regenerated from a trusted source; the loader does not assume cross-version compatibility.
- Checkpoint load validation happens before applying state. An unexpected PyTorch load failure restores the prior model state and fitted flag.

The training and evaluation scripts continue to use `save_checkpoint` and `load_state`; they do not need an alternate API. Their existing `input_resolution` config is compared exactly at load time. A checkpoint saved before that field is assigned remains explicitly resolution-unknown and cannot be loaded with a concrete resolution.

## Regression tests

`tests/test_efficientad_checkpoint.py` uses synthetic tensors and temporary checkpoint files to cover versioned round-trip prediction equality, exact smoothing compatibility, missing smoothing, wrong architecture, Anomalib version mismatch, missing state tensors, invalid tensor dimensions, non-finite smoothing, unsupported schema version, complete/incomplete versionless payloads, and preservation of the Phase 8.8B.1 normal-only fitting guard after checkpoint load.

The existing `tests/test_efficientad_normal_only.py` remains intact and is run alongside these tests. Those tests confirm that rejected anomalous/mixed/missing/invalid-label batches are refused before teacher loading or parameter updates, and Teacher weights stay frozen.

## Verification

Verified results:

- `python -m pytest tests/test_efficientad_checkpoint.py tests/test_efficientad_normal_only.py -q`: **33 passed**.
- `python -m pytest -q`: **266 passed, 7 skipped**.
- Ruff on the affected EfficientAD source and tests: **passed**.
- Ruff format check on affected source/tests: **passed**.
- Mypy on `src/industrialguard/models/efficientad.py`: **passed**.
- `git diff --check`: **passed** (Git emitted only existing LF/CRLF working-copy notices).
- Repository-wide Ruff: **13 findings in unrelated existing files**; affected EfficientAD files pass.
- `pip check`: **fails on the existing environment conflict** `asyncssh 2.24.1` requiring `cryptography>=48.0.1`, while `cryptography 43.0.3` is installed. No dependency was changed.

No real dataset, remote service, DVC, training loop, benchmark, calibration, or real-image model evaluation was used. Prediction-equivalence checks use random synthetic tensors only. No files were staged or committed; all pre-existing dirty changes were preserved.

## Limitations

- There is no migration utility for an old checkpoint with missing metadata. It must be regenerated from a trusted training record or enriched only when the exact original inference configuration is independently established.
- Exact Anomalib version matching is conservative and may reject checkpoints that are technically compatible across patch versions.
- If the teacher source was unavailable when a checkpoint was created, its source fingerprint is explicitly unknown (`null`); the embedded teacher tensors are still shape- and finiteness-validated.
- Dataset/preprocessing fingerprints and category identity remain provided by the calling pipeline metadata; this schema records the inference preprocessing contract, not source dataset provenance.
