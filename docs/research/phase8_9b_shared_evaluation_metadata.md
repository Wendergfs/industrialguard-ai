# Phase 8.9B — Shared Evaluation Metadata Contract

## Executive summary

**PASS for shared metadata implementation readiness.** A typed, versioned metadata envelope is now generated at the evaluation boundary for PaDiM, PatchCore, EfficientAD, and metadata-only test/future models. Existing `AnomalyOutput`, model behavior, thresholds, calibration, metric calculations, and checkpoint serialization are unchanged.

**Cross-model integration readiness: CONDITIONAL PASS.** The evaluation report includes the additive `evaluation_metadata` field and preserves the existing `model`, thresholds, per-category rows, and metric keys. The contract is descriptive metadata only; the broader canonical metrics/checkpoint envelope and downstream consumers remain future work.

**Real-data experiment readiness: not authorized or assessed.** Only synthetic fixtures and the existing test suite were used. No external services or real datasets were accessed.

## Canonical schema (version 1)

Implemented in `src/industrialguard/evaluation/metadata_contract.py` as frozen `EvaluationMetadata`:

| Field | Meaning / unavailable handling |
|---|---|
| `schema_version` | Fixed schema integer `1`. |
| `model_name` | Observed model identity from `model.model_name` or the existing `model.metadata()["model"]`; missing identity is an error. |
| `model_version` | Existing `model_config["model_version"]` string, else `null`. |
| `model_config` | Detached JSON-native copy of the existing full configuration; no config defaults are added. |
| `backbone` | Model-specific known alias, else `null`. |
| `input_shape` | Observed per-sample `C,H,W` from the first evaluation batch; batch size excluded; `null` if unavailable. |
| `preprocessing` | Known shared transform fields for PaDiM/PatchCore, native saved preprocessing for EfficientAD, or `null` if not established. |
| `internal_calibration` | EfficientAD's existing map calibration metadata; `null` for models without internal map calibration. |
| `evaluation_thresholds` | Per-category image/pixel threshold value, method, source, quantile and MAD multiplier. Validation curves are excluded. |
| `source_revision`, `source_dirty`, `package_fingerprint` | Whitelisted values from optional provenance input; malformed values become `null`. |
| `dataset_fingerprint` | Optional supplied SHA-256; there is no dataset fingerprint on the current evaluation path, so current reports leave it `null`. |

Internal calibration and external image/pixel thresholds are separate fields and are never conflated. The current input shape describes the resized model input geometry, not original archive dimensions.

## Model adapter mapping

| Model | Backbone mapping | Preprocessing mapping | Internal calibration |
|---|---|---|---|
| PaDiM | `model_config.backbone` | Known project transform: RGB, observed H/W, PIL bilinear image resize, PIL nearest mask resize, ImageNet mean/std. Only emitted for a 3-channel observed shape. | `null` (no separate map normalization state). |
| PatchCore | `model_config.backbone_name` | Same known shared project transform, with observed H/W. | `null`. |
| EfficientAD | `null` (the adapter has no backbone identifier field in its current config; no architecture alias is misreported as a backbone). | Preserves `model_config.preprocessing` as recorded by EfficientAD. | Preserves `model_config.map_calibration`, separate from external thresholds. |

Every adapter preserves the original `model_config` object semantically as a JSON copy. Unknown/future model identities can contribute identity/configuration only; no model-specific backbone, preprocessing, or calibration is inferred.

## Evaluation integration and compatibility

`src/industrialguard/evaluation/runner.py` records the observed per-sample input shape during existing `_collect` passes. After evaluation thresholds and metrics are already computed, it builds `evaluation_metadata` from the model metadata, collected shape, threshold records, and optional provenance/fingerprint arguments. This does not call `predict` or change `AnomalyOutput`.

`scripts/evaluate_model.py` passes `collect_source_provenance(project_root)` into the runner. This is local Git/package metadata collection only. It does not access MLflow, DVC, Drive, DagsHub, or any remote. No dataset fingerprint is fabricated. Existing report fields and diagnostic consumers are retained; metadata is an additional report field.

Serialization is deterministic (`sort_keys=True`) and strict (`allow_nan=False`). Values are copied to JSON-native structures; unsupported object types and non-finite numbers fail rather than being stringified. Provenance keys are explicitly whitelisted. Source revisions must be 40/64 hex characters; package and dataset fingerprints must be SHA-256 hex strings. A dirty value is accepted only as an actual boolean. Optional unknowns serialize as JSON `null`.

No checkpoint writer/reader, state dictionary, MLflow logger, model config default, metric name, threshold logic, or inference method was changed.

## Synthetic tests

Added `tests/test_evaluation_metadata_contract.py`, covering:

- Canonical construction and all three adapters.
- PaDiM/PatchCore backbone aliases and known transform semantics.
- EfficientAD internal calibration preservation.
- Separation of internal calibration from external thresholds.
- Missing optional values and malformed provenance hashes remaining null.
- Strict deterministic JSON and exclusion of unneeded threshold curves/provenance fields.
- No model inference during metadata construction and no extra inference in report integration.
- `AnomalyOutput` class and field identity unchanged.
- Synthetic evaluation report metadata and unchanged prediction call count/metrics path.

Existing evaluation calibration, EfficientAD lifecycle, and model tests also passed.

## Verification

Commands:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_evaluation_metadata_contract.py tests/test_evaluation_calibration.py tests/test_efficientad_synthetic_lifecycle.py tests/test_models.py -q
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check src/industrialguard/evaluation/metadata_contract.py src/industrialguard/evaluation/runner.py scripts/evaluate_model.py tests/test_evaluation_metadata_contract.py
.\.venv\Scripts\ruff.exe format --check src/industrialguard/evaluation/metadata_contract.py src/industrialguard/evaluation/runner.py scripts/evaluate_model.py tests/test_evaluation_metadata_contract.py
.\.venv\Scripts\python.exe -m mypy src/industrialguard/evaluation/metadata_contract.py src/industrialguard/evaluation/runner.py scripts/evaluate_model.py
git diff --check
```

- Focused tests: **24 passed**.
- Full suite: **311 passed, 7 skipped**.
- Ruff: passed on the four relevant implementation/script/test files.
- Ruff format check: passed on those four files.
- Mypy: passed, 3 source files checked.
- `git diff --check`: passed, with existing LF/CRLF worktree warnings only.
- Test output included existing third-party deprecation warnings; no new failures.

## Exact files changed

- Created `src/industrialguard/evaluation/metadata_contract.py`.
- Modified `src/industrialguard/evaluation/runner.py` to attach the additive envelope and retain observed shape.
- Modified `scripts/evaluate_model.py` to pass local source provenance when available.
- Created `tests/test_evaluation_metadata_contract.py`.
- Created `docs/research/phase8_9b_shared_evaluation_metadata.md` (this report).

The pre-existing dirty working tree was preserved; no unrelated files were intentionally edited by this phase. No changes were staged or committed.

## Remaining gaps

- Dataset fingerprints are unavailable at the evaluation runner and remain null unless explicitly supplied by a future caller.
- EfficientAD currently has no separate backbone name to map; its exact architecture and Anomalib version remain in its preserved model config.
- This phase does not define canonical metric serialization, checkpoint metadata migration, MLflow naming changes, or changes to positional `sample_id` behavior in existing reports.
- Real-data provenance and experiment gates remain external to this implementation and unchanged.

No real data, training, evaluation, calibration, benchmark, DVC, Drive, DagsHub, remote MLflow, or other remote service was accessed. The evaluation integration test uses synthetic tensors only. Nothing was staged, committed, or pushed.
