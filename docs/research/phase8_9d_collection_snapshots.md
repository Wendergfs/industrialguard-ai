# Phase 8.9D â€” Collection-Scoped Diagnostic Snapshots

## Objective and initial audit

Make collection diagnostics reflect exactly one evaluation collection, independent of subsequent inference or visualization. Phase 8.9C already created a versioned per-image record. The evaluation runner also reads model-local `last_prediction_diagnostics`; EfficientAD separately exposes mutable `last_inference_call` snapshots. A model-level snapshot therefore cannot safely represent a whole evaluator collection.

## Design and schema

Added `CollectionSnapshot` in `src/industrialguard/evaluation/collection_snapshot.py`, schema `industrialguard.evaluation.collection_snapshot`, version `1`. Its storage is a canonical strict-JSON string; `to_dict()` returns a fresh deep representation and `deserialize()` validates the schema and rejects non-standard NaN/Infinity tokens.

The snapshot contains a deterministic content-derived collection ID/fingerprint, model/version, dataset/category/split, sample count, present/missing/duplicate ID counts, diagnostic namespaces, image-score/prediction aggregates, pixel-map shape and threshold aggregates, namespaced scalar diagnostic summaries, total non-finite and missing-value counts, whitelisted provenance references, explicit unknown creation time (`null`), and detached per-image canonical records. Numeric aggregation sorts values before `math.fsum`; missing observations are counted and never replaced by zero. Duplicate sample IDs are retained and counted. Empty input produces a stable zero-record snapshot.

Snapshot records are taken from the current runner callâ€™s `diagnostic_record` values only. No model mutable state is read. Input order is preserved in `records`; the fingerprint and aggregates are stable under record reordering. Model-native diagnostic values remain namespaced, so unrelated model fields are not merged into one statistic.

## Integration and compatibility

`src/industrialguard/evaluation/runner.py` attaches `diagnostic_snapshot` per category after the current evaluation records and metadata have been collected. It adds no inference calls and leaves legacy result fields and metric values in place. The per-image contract sanitizer and mapping serializer reject credentials-like diagnostic keys, absolute local paths, and raw map/image/mask payloads, including forged mappings.

EfficientADâ€™s model `diagnostics_snapshot()` remains a last-inference view. Existing EfficientAD evaluation-collection snapshot behavior remains separate; the common snapshot is evaluator-owned and does not replace that model-specific artifact.

## Files changed

- Added `src/industrialguard/evaluation/collection_snapshot.py`.
- Updated `src/industrialguard/evaluation/runner.py` to attach category snapshots.
- Updated `src/industrialguard/evaluation/diagnostic_contract.py` for input-shape and diagnostic payload safety checks.
- Added `tests/test_collection_snapshot_contract.py`.
- Updated `tests/test_per_image_diagnostic_contract.py` with later-inference isolation coverage.
- Updated `tests/test_evaluation_calibration.py` to exclude the new additive snapshot field from its metric-only equivalence comparison.

## Tests and verification

The combined focused command was:

```powershell
$env:OMP_NUM_THREADS='1'
.\.venv\Scripts\python.exe -m pytest tests/test_collection_snapshot_contract.py tests/test_per_image_diagnostic_contract.py tests/test_checkpoint_metadata_contract.py tests/test_models.py tests/test_patchcore_synthetic_diagnostics.py tests/test_efficientad_checkpoint.py tests/test_efficientad_synthetic_lifecycle.py tests/test_cross_model_synthetic_integration.py tests/test_evaluation_metadata_contract.py tests/test_evaluation_calibration.py -q
```

Result: **122 passed**. The full command `.\.venv\Scripts\python.exe -m pytest -q` completed with **345 passed, 7 skipped, 14 warnings**. Synthetic coverage includes multi-record and empty collections, missing/duplicate IDs, non-finite counters, stable order-independent aggregation/fingerprints, strict serialization round-trip, malformed schemas, and proof that caller/model diagnostic mutation after snapshot creation does not alter the snapshot.

Final verification: global Ruff (`ruff check src/ scripts/ tests/`) passed, as did targeted Ruff for the implementation and regression tests. Ruff format check passed (**70 files already formatted**). Mypy passed on the nine affected evaluation/model source modules. `git diff --check` passed; Git emitted only working-copy LF/CRLF conversion warnings.

No real dataset, model training, real evaluation, threshold calibration, benchmark, DVC, Drive, DagsHub, remote MLflow, or external service was used.

## Limitations and verdict

Creation time is intentionally `null` to avoid inventing timing metadata and to keep the snapshot content-addressable. Pixel-level aggregation covers map shape, thresholds and model-native map summaries; raw masks, maps and binary predictions remain outside JSON diagnostics. **PASS for synthetic collection-snapshot isolation and determinism.**
