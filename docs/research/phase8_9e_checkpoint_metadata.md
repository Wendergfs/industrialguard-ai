# Phase 8.9E â€” Standardized Checkpoint Metadata

## Objective and initial audit

The three models had distinct checkpoint formats: PaDiM uses `BaseAnomalyModel` serialization, PatchCore uses model checkpoint format 2 with its memory bank, and EfficientAD uses checkpoint format 1 with Anomalib, smoothing, preprocessing, teacher identity and calibration validation. The model-specific state dictionaries and format versions are retained.

## Shared envelope

Added `src/industrialguard/models/checkpoint_metadata.py`. New checkpoints include the root key `industrialguard_checkpoint_metadata`, schema `industrialguard.checkpoint_metadata`, version `1`. The envelope records model/version/architecture, canonical backbone identity and available weight identity, input resolution, preprocessing, a strict JSON copy of the existing configuration, calibration, training/evaluation metadata, source provenance, creation time and framework versions.

Fields not available from a producer remain `null`; this phase does not invent training provenance, timestamps, input resolution or preprocessing. Runtime Python/PyTorch versions are recorded. Configuration serialization rejects non-finite values, credentials-like keys, tensor/array payloads and absolute local paths. `serialize_checkpoint_metadata()` is deterministic (`sort_keys=True`, `allow_nan=False`).

Validation checks schema name/version, required field presence/types, model identity, full configuration consistency, backbone and weights identity, resolution, preprocessing, calibration and framework metadata. Model-specific loaders continue to validate inference compatibility, calibration and state tensors before applying state. PaDiMâ€™s shared Base loader additionally checks fitted Gaussian buffer dimensions, dtypes, finiteness and projection-index bounds before mutation.

## Compatibility policy

- **New files:** retain existing model-specific checkpoint format/state keys and add the shared envelope.
- **PaDiM legacy:** envelope-less checkpoints load only with explicit complete inference configuration (`backbone`, pretrained flag, feature dimension, covariance regularization, patch batch size, smoothing and seed), matching requested settings, and valid Gaussian buffers.
- **PatchCore legacy:** existing versioned v2 and explicitly complete unversioned configurations remain supported by the existing model-specific validation. An old complete checkpoint without the new envelope is accepted; unversioned incomplete configuration is rejected. The regression fixture removes the shared envelope when simulating a true pre-envelope checkpoint.
- **EfficientAD legacy:** the existing explicit complete inference-config, calibration and state checks remain authoritative. Old complete v1/versionless files without an envelope remain supported under that policy; incomplete legacy files fail with the existing migration guidance.
- An envelope, when present, must validate. A null, contradictory, malformed, or unsupported envelope is rejected. No legacy checkpoint file was rewritten.

PatchCore and EfficientAD checkpoint-format versions were not bumped because the shared metadata is an additive root-level envelope. PaDiMâ€™s historical generic format is also retained. Model-specific weights and calibration state are unchanged.

## Files changed

- Added `src/industrialguard/models/checkpoint_metadata.py`.
- Updated `src/industrialguard/models/base.py` (PaDiM save/load path and Gaussian state validation).
- Updated `src/industrialguard/models/patchcore.py` and `src/industrialguard/models/efficientad.py` to embed and validate the envelope.
- Added `tests/test_checkpoint_metadata_contract.py`.
- Updated `tests/test_models.py`, `tests/test_patchcore_synthetic_diagnostics.py`, and `tests/test_efficientad_checkpoint.py` for envelope round-trips, malformed state and true legacy fixtures.

## Verification and limitations

All checkpoint tests use temporary synthetic files/tensors. The combined focused command was:

```powershell
$env:OMP_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m pytest tests/test_collection_snapshot_contract.py tests/test_per_image_diagnostic_contract.py tests/test_checkpoint_metadata_contract.py tests/test_models.py tests/test_patchcore_synthetic_diagnostics.py tests/test_efficientad_checkpoint.py tests/test_efficientad_synthetic_lifecycle.py tests/test_cross_model_synthetic_integration.py tests/test_evaluation_metadata_contract.py tests/test_evaluation_calibration.py -q
```

Result: **122 passed**. The full command `.\.venv\Scripts\python.exe -m pytest -q` completed with **345 passed, 7 skipped, 14 warnings**. Cross-model save/load and exact post-load prediction equivalence are additionally exercised in Phase 8.9F. The envelope does not yet capture complete training/evaluation provenance when the producer has no such values; those fields intentionally remain null. The metadata envelope does not replace model-specific validators.

Final verification: global Ruff (`ruff check src/ scripts/ tests/`) and targeted Ruff for the checkpoint/evaluation implementation and regression tests passed. Ruff format check passed (**70 files already formatted**). Mypy passed on the nine affected evaluation/model source modules. `git diff --check` passed; Git emitted only working-copy LF/CRLF conversion warnings.

No checkpoint format migration rewrote historical checkpoints. No real data, training, evaluation, calibration, benchmark or remote service was used. **PASS for shared envelope validation and synthetic save/load compatibility.**
