# Phase 8.9F â€” Cross-Model Synthetic Integration

## Objective and architecture

Validate the shared evaluation metadata (schema v1), per-image diagnostic record (schema v1), collection snapshot (`industrialguard.evaluation.collection_snapshot` v1), and shared checkpoint metadata (`industrialguard.checkpoint_metadata` v1) across PaDiM, PatchCore and EfficientAD. The shared contracts wrap existing behavior: `AnomalyOutput`, model-specific diagnostics, calibration, state dictionaries and checkpoint format versions remain model-owned.

## Synthetic lifecycle exercised

`tests/test_cross_model_synthetic_integration.py` uses the production PaDiM and PatchCore models with small injected synthetic backbones and synthetic normal tensors; EfficientAD uses a synthetic fitted-state fixture. For each model, the test predicts, writes a temporary checkpoint, validates the shared envelope, loads it into a fresh model, verifies exact image-score and anomaly-map equality, and evaluates synthetic validation/test batches through the actual `evaluate_model()` runner. It verifies common evaluation metadata, per-image records, namespaced diagnostics and collection snapshots. Runtime profiling is stubbed in this contract test to avoid benchmarking; existing EfficientAD synthetic lifecycle tests cover its one-step synthetic fit/checkpoint/prediction flow.

The runner creates per-image records from already-collected scores/maps and the frozen thresholds; it does not infer to create records. Collection snapshots use only those evaluator-owned records and are detached from model mutable state. Existing EfficientAD snapshot semantics remain separate. No test uses MPDD/MVTec, external services, GPU, DVC, Drive, DagsHub, remote MLflow or credentials.

## Regression invariants and compatibility

- `AnomalyOutput` remains `(image_score, anomaly_map)`.
- Prediction tensor shapes and exact values match across synthetic checkpoint round-trips.
- Threshold selection and metric calculation code are unchanged.
- Legacy per-category fields remain present; canonical records/snapshots are additive.
- Unknown metadata stays null; strict JSON rejects malformed/non-finite serialized input and forged raw diagnostic payloads.
- Diagnostic namespaces remain model-specific.
- Legacy checkpoint compatibility is model-specific and fail-closed as documented in the Phase 8.9E report.

## Tests and commands

Focused combined run:

```powershell
$env:OMP_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m pytest tests/test_collection_snapshot_contract.py tests/test_per_image_diagnostic_contract.py tests/test_checkpoint_metadata_contract.py tests/test_models.py tests/test_patchcore_synthetic_diagnostics.py tests/test_efficientad_checkpoint.py tests/test_efficientad_synthetic_lifecycle.py tests/test_cross_model_synthetic_integration.py tests/test_evaluation_metadata_contract.py tests/test_evaluation_calibration.py -q
```

Quality commands:

```powershell
.\.venv\Scripts\ruff.exe check src/ scripts/ tests/
.\.venv\Scripts\ruff.exe format --check src/ scripts/ tests/
.\.venv\Scripts\python.exe -m mypy src/industrialguard/evaluation/collection_snapshot.py src/industrialguard/evaluation/diagnostic_contract.py src/industrialguard/evaluation/metadata_contract.py src/industrialguard/evaluation/runner.py src/industrialguard/models/checkpoint_metadata.py src/industrialguard/models/base.py src/industrialguard/models/padim.py src/industrialguard/models/patchcore.py src/industrialguard/models/efficientad.py
git diff --check
```

The focused combined test command above completed with **122 passed**. The cross-model test was also run directly with:

```powershell
$env:OMP_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m pytest tests/test_cross_model_synthetic_integration.py -q
```

Result: **1 passed**. Full suite: `.\.venv\Scripts\python.exe -m pytest -q` ? **345 passed, 7 skipped, 14 warnings**. Final global Ruff (`ruff check src/ scripts/ tests/`) and targeted Ruff on the implementation files and regression tests passed. Ruff format check passed (**70 files already formatted**). Mypy passed on nine affected source modules. `git diff --check` passed; Git emitted only working-copy LF/CRLF conversion warnings.

## Files changed

The implementation and test files are enumerated in the Phase 8.9D/8.9E reports. The cross-model test added here is `tests/test_cross_model_synthetic_integration.py`; this report is the third required phase report. Existing Phase 8.9Aâ€“8.9C reports were not rewritten.

## Limitations and verdict

The end-to-end contract test does not benchmark latency or measure GPU memory. EfficientADâ€™s all-model integration fixture validates a synthetic fitted state; its actual one-step synthetic fitting remains covered separately. Collection snapshot creation time remains null by policy. Shared checkpoints do not yet contain actual training/evaluation provenance when the caller cannot provide it.

**PASS for synthetic cross-model lifecycle integration.** This is not authorization or evidence for real-data experiments; real-data experiment readiness was not assessed.
