# Phase 8.9A — Cross-Model Contract Audit and Design

## Executive summary

**Verdict: CONDITIONAL PASS.** Architecture design is ready for an incremental Phase 8.9B implementation. The three models already share a minimal result type (`AnomalyOutput(image_score, anomaly_map)`) and evaluation consumes that common shape. They do not yet share a complete prediction envelope, checkpoint schema, diagnostic schema, or uniform model metadata vocabulary. A small additive adapter at the evaluation boundary can standardize metadata without changing algorithms or persisted model-specific state.

**Real-data experiment readiness: not assessed or authorized by this architecture-only phase.** No datasets, real images, training, evaluation, calibration, benchmark, DVC, Drive, DagsHub, remote MLflow, or external service were accessed.

No production code was changed. This deliverable is design documentation only.

## Source files inspected

- `src/industrialguard/models/base.py`, `registry.py`, `backbones.py`, `postprocessing.py`
- `src/industrialguard/models/padim.py`, `patchcore.py`, `efficientad.py`
- `src/industrialguard/evaluation/runner.py`, `metrics.py`
- `scripts/train_model.py`, `scripts/evaluate_model.py`, `scripts/run_benchmark.py`
- `src/industrialguard/mlops/tracking.py`, `reproducibility.py`, `provenance.py`
- `src/industrialguard/data/transforms.py`
- Existing model, calibration, checkpoint, normal-only, observability, and synthetic lifecycle tests were inspected by filename/content. No test suite was executed for this design-only task.

## Model-by-model interface comparison

| Contract area | PaDiM | PatchCore | EfficientAD |
|---|---|---|---|
| Initialization | Torchvision ResNet feature extractor (or injected backbone); `feature_dim`, covariance epsilon, patch batch size, smoothing, seed; backbone frozen. Diagnostics default off. | Torchvision ResNet (or injected backbone); reservoir/candidate limits, coreset ratio, patch stride, query chunk size, smoothing, seed; backbone frozen. Diagnostics default off. | Anomalib `EfficientAdModel`; model size and teacher output channels, optimizer values, smoothing; diagnostics default off. Teacher frozen. Fit requires explicit Teacher checkpoint and penalty loader. |
| Fit | `fit(train_loader, ..., max_train_images=...)`; computes location-wise means and regularized covariance/precision from training feature patches. It rejects labeled anomalous batches when labels are present, but unlabeled direct input is accepted. | `fit(train_loader, ...)`; seeded bounded random-key reservoir followed by projected farthest-first coreset. Rejects observed nonzero labels if labels are present; unlabeled direct input is accepted. | `fit(train_loader, validation_loader, penalty_loader, max_steps)`; requires explicit binary dict batches (`0=normal`, `1=anomalous`) and preflights all normal train/validation samples before Teacher loading/optimizer setup. Internal map normalization is calibrated from normal validation maps. |
| Prediction input | Normalized RGB `B×3×H×W` tensor. | Normalized RGB `B×3×H×W` tensor. | Normalized RGB `B×3×H×W`; adapter converts to raw `[0,1]` RGB before Anomalib network calls. |
| Image score | Maximum pixel value of the final smoothed Mahalanobis map (`image_scores`, max reduction). | Maximum pixel value of the final smoothed nearest-neighbor map. | Maximum pixel value of the final smoothed equal-weight combination of normalized Student–Teacher and Student–Autoencoder maps. |
| Pixel map | Nonnegative squared Mahalanobis distance, reshaped from feature grid, bilinearly resized to input `H×W` (`align_corners=False`), then Gaussian smoothed. | Euclidean nearest-memory-bank distance at sampled patch grid, bilinearly resized to input `H×W` (`align_corners=False`), then smoothed. | Anomalib produces two maps, normalizes them using saved internal calibration tensors when inference normalization is requested, upsamples each to input image size, combines at 0.5/0.5, then smooths. |
| Output | `AnomalyOutput` with `image_score: Tensor[B]`, `anomaly_map: Tensor[B,1,H,W]`. | Same. | Same. |
| Internal calibration | No separate fit-time normalizer; covariance model is fit on normal training data. | No separate fit-time map normalizer. | Per-component Student–Teacher and Student–Autoencoder map quantiles, fingerprinted from normal validation maps and persisted in the checkpoint. |
| Evaluation threshold | External image/pixel thresholds selected by evaluation runner from validation scores/maps. | Same. | External image/pixel thresholds remain separate from internal map-normalization quantiles. |
| Checkpoint | Inherits generic `BaseAnomalyModel` envelope: `metadata`, `state_dict`, `extra`; no explicit checkpoint format version or model-specific full validation. | Custom version 2 envelope; checks required config, fitted state, memory bank dimensions/dtype/finiteness/size, and strict state keys. Complete recognized legacy format is accepted. | Custom version 1 envelope; validates inference configuration, Anomalib version, smoothing, preprocessing, Teacher SHA identity, calibration policy/metadata/tensors and state before transactional load. Incomplete legacy payloads rejected. |
| Diagnostics | Unversioned snapshot with optional Gaussian fit/covariance diagnostics and mutable last-prediction per-image summaries. | Snapshot schema version 1 with candidate reservoir/coreset and inference distance/map distributions plus per-image summaries; strict JSON sanitizer. | Diagnostics schema version 1, loss-history schema version 1, and evaluation-snapshot schema version 1. Opt-in loss components and map summaries; strict JSON; separate last-inference and collection-snapshot semantics. |
| Provenance | Model config contains algorithm/backbone parameters; source and dataset provenance are primarily attached in training metadata, benchmark MLflow tags and export manifests. | Same; model-specific checkpoint config carries PatchCore inference configuration but no shared provenance envelope. | Checkpoint contains model/Teacher/calibration identity; source Git/package and dataset fingerprints are collected by benchmark/export metadata, not a common checkpoint envelope. |

Initialization and algorithm observations above reflect current source, not assumptions about upstream paper implementations.

### Common preprocessing and spatial semantics

`src/industrialguard/data/transforms.py` converts images to RGB, resizes with PIL bilinear interpolation to configured `(H,W)`, converts to float `[0,1]`, then applies ImageNet normalization. Masks are converted under explicit mode/alpha rules, resized with nearest-neighbor, and binarized. Evaluation transforms are deterministic and do not augment. All three model outputs are spatially returned at the model input dimensions, but internal feature/map grids differ and are model-specific. Heatmap values are anomaly-oriented: larger means more anomalous. No common score calibration across models is implied.

## Proposed shared inference contract

Keep `AnomalyOutput` as the computational payload; add an optional metadata envelope/adapter rather than changing each algorithm's return path immediately.

```python
PredictionRecord(
    model_name: str,
    model_version: str | None,
    image_score: torch.Tensor,       # float, shape [B]
    anomaly_map: torch.Tensor,       # float, shape [B, 1, H, W]
    input_shape: tuple[int, ...],    # full batch input shape [B,C,H,W]
    output_shape: tuple[int, ...],   # full anomaly_map shape
    sample_ids: tuple[str | None, ...],
    prediction_metadata: Mapping[str, JSONValue],
)
```

Conventions:

- Tensor values stay on the producing model's execution device and retain current inference return semantics. Prediction methods run with no-grad/inference mode; serialization/reporting adapters detach and move tensors to CPU. Do not silently copy large maps to CPU in the model API.
- `image_score[b]` remains exactly the maximum value of that model's final anomaly map. Model-specific map generation and smoothing remain unchanged.
- `anomaly_map[b,0,y,x]` aligns spatially with the preprocessed input image at `(y,x)`; it is not automatically mapped back to the original, unresized file geometry.
- Larger values mean more anomalous. Scores/maps are not cross-model calibrated or directly comparable absent an explicitly described calibration.
- If the caller has no stable identifier, `sample_ids[b]` is `None`. Never fabricate an ID from batch ordering for provenance or exported diagnostics. Internal array indexing can remain positional and separate from sample identity.
- Batch dimension is preserved. Validate `len(sample_ids)==B` when supplied. Metadata should be immutable/copy-on-write at collection boundaries.
- Preserve raw tensor numerical values in memory. Record non-finite counts and validity status. Do not replace tensor pixels with JSON nulls; only JSON diagnostic scalars use strict null sanitization. Evaluation policy should explicitly reject/skip invalid scores rather than silently alter them.
- `prediction_metadata` holds model identity/config version, map component descriptions, smoothing, internal calibration reference where applicable, and numerical validity. PaDiM/PatchCore need not invent component maps they do not produce.
- The JSON boundary serializes metadata plus scalar/per-image summaries only. Raw tensors/maps use explicit binary/image artifacts, never implicit JSON arrays.

Compatibility adapter: retain `BaseAnomalyModel.predict(images) -> AnomalyOutput`. An evaluation helper can receive `sample_ids`, call existing predict signatures (EfficientAD already accepts IDs; other models do not), and attach IDs outside the model. This avoids breaking external direct callers.

## Proposed shared evaluation contract

Use one canonical `EvaluationRecord` envelope with `schema_version`, `dataset`, `category`, `split`, `sample_count`, `image_shape`, `mask_shape`, `thresholds`, `threshold_sources`, `metrics`, `per_image`, and `runtime`. Preserve current metric mathematics and provide backward-compatible serializers for existing flat JSON consumers.

| Canonical metric | Meaning |
|---|---|
| `image.auroc` | AUROC of one image score per image; undefined/single-class is null. |
| `image.average_precision` | Average precision from the same image labels/scores. |
| `pixel.auroc`, `pixel.average_precision` | Ranking metrics over aligned mask/map pixels; pixel prevalence is naturally class-imbalanced. |
| `pixel.aupro` | Existing connected-component PRO area under curve, integrated only to configured `max_fpr` (default in current function 0.3); null for unsupported degenerate masks. Record `max_fpr` and implementation/schema version. |
| `image.thresholded.*` | Precision, recall, F1/Dice, IoU and TP/FP/FN/TN for image labels vs image scores at image threshold. |
| `pixel.thresholded.*` | Same confusion/overlap metrics for pixels at pixel threshold. |

The present flat report overlaps aliases (for example image confusion metrics under `image_*`, and pixel metrics under `segmentation_*`); a canonical nested representation removes ambiguity while compatibility output can continue temporarily.

Thresholds are distinct typed fields:

1. **Internal model map calibration** (EfficientAD only): per-component map normalization state learned from normal validation maps and persisted with the model. It is not an evaluator decision threshold.
2. **Image evaluation threshold**: threshold on image-level scores, selected on validation data using the recorded method.
3. **Pixel evaluation threshold**: threshold on pixel-level anomaly map values, selected on validation data using the recorded method.

Each threshold records numeric value, level, method, quantile/multiplier or supervised policy, source partition, calibration fingerprint, and gate/provenance reference if supervised F1 was used. Test labels never select thresholds. Test metrics are computed after thresholds are fixed. Per-image rows should include true label, predicted label, score, outcome, dimensions/identity, and pixel counts; masks/maps are represented by paths or artifact references, not embedded.

## Checkpoint and provenance proposal

Add a **shared metadata envelope**, not shared tensor state:

```json
{
  "checkpoint_schema": "industrialguard.model_checkpoint",
  "schema_version": 1,
  "model": {"name": "...", "model_version": "...", "architecture": "..."},
  "configuration": {},
  "preprocessing": {"color": "RGB", "resize": {}, "image_interpolation": "bilinear", "mask_interpolation": "nearest", "normalization": {}},
  "input_resolution": [H, W],
  "calibration": {"internal_map": null, "evaluation_thresholds": null},
  "provenance": {
    "source_commit_sha": null,
    "source_worktree_dirty": null,
    "runtime_git_available": null,
    "package_sha256": null,
    "dataset_fingerprint_sha256": null,
    "configuration_sha256": null
  },
  "created_at_utc": null,
  "state_dict": "model-specific payload"
}
```

Unknowns remain null/unknown; never infer clean status or invent a SHA. The existing `collect_source_provenance` already distinguishes source revision, dirty state, runtime Git availability and package SHA. Dataset/config fingerprints are collected by benchmark orchestration. Creation time should be UTC and only added by the producer. Backbone identity and pretrained-weight fingerprint belong in model metadata when actually known.

Migration: keep each model's existing state keys and validation logic. Introduce envelope readers/writers through model-specific adapters; read legacy PaDiM generic envelope, PatchCore v2 and EfficientAD v1 without rewriting historical checkpoints. New schema adoption should be versioned and tested with old fixtures before any default changes. No automatic migration should rewrite old checkpoint files.

## Diagnostics and MLflow conventions

### Diagnostic objects

- **Per-image diagnostic:** `{sample_id: string|null, score, prediction_status, numerical_validity, map_summary, model_components}`. Component maps are references only when genuinely available; EfficientAD has Student–Teacher, Student–Autoencoder and combined maps, while PaDiM/PatchCore have one map.
- **Evaluation collection snapshot:** immutable collection-level object with dataset/category/split, sample count, per-image rows, aggregate diagnostic counts and explicit scope. It must be built from evaluator-collected records, never mutable model `last_prediction` state. Preserve Phase 8.8F semantics.
- **Last-inference record:** explicitly mutable model state, scoped to the most recent predict call and optional actual ID. Never use it as a collection snapshot.
- **Loss diagnostics:** EfficientAD's existing three Anomalib-returned losses and unweighted total; retain model-specific names and formula. PaDiM/PatchCore do not get fabricated loss records.
- **Strict JSON:** `allow_nan=False`; non-finite diagnostic scalar becomes null with counters/status preserved. Large tensors/maps go to explicitly named binary/image artifacts.

### Artifact names

Keep existing filenames in the compatibility period, and add canonical namespaced artifacts, for example:

- `evaluation/summary.json`
- `evaluation/categories/{category}.json`
- `evaluation/per_image/{category}.json`
- `evaluation/snapshots/{category}.json`
- `diagnostics/{category}/model_diagnostics.json`
- `diagnostics/{category}/loss_history.json` (only when model actually provides it)
- `checkpoint/model.pt` and `checkpoint/metadata.json`
- `provenance/source_provenance.json`, `provenance/environment.json`

### MLflow

Current benchmark tracking records parent/child runs, source provenance tags, dataset/config fingerprints, model/config parameters, thresholds, metrics, resource and duration metrics, and output artifacts. `metric_scalars` currently logs defined numeric per-category fields using flat report names; `benchmark_run_parameters` records config, splits, thresholds and effective device.

Recommend stable namespaced keys while preserving aliases during migration:

- Params: `model.name`, `model.version`, `model.architecture`, `model.backbone`, `model.pretrained`, `data.dataset`, `data.category`, `data.fingerprint`, `preprocess.input_height`, `preprocess.input_width`, `split.seed`, `split.train_count`, `split.validation_count`, `threshold.image.method`, `threshold.pixel.method`, `config.sha256`.
- Metrics: `eval.image.auroc`, `eval.image.average_precision`, `eval.image.threshold`, `eval.image.f1`, `eval.pixel.auroc`, `eval.pixel.average_precision`, `eval.pixel.aupro`, `eval.pixel.threshold`, `eval.pixel.dice`, `eval.pixel.iou`, `runtime.latency_ms_per_image`, `runtime.fps`, `runtime.peak_memory_bytes`, `train.duration_seconds`.
- Tags: source commit/dirty/runtime Git/package identity; execution ID, parent run ID, dataset/config fingerprints, experiment state. Keep credentials and personal paths out of params/tags/artifacts.

Do not log null/undefined metrics as fabricated zero. Keep internal EfficientAD calibration quantiles/fingerprint separate from image/pixel evaluation thresholds.

## Compatibility and migration risks

1. Changing `AnomalyOutput` constructor or requiring IDs in `predict()` would break current model callers and tests. Prefer an optional wrapper/adaptor in the evaluator.
2. Model checkpoints are incompatible by construction today: generic unversioned PaDiM, PatchCore v2 and EfficientAD v1 have distinct validators and payload semantics. A shared envelope must wrap rather than flatten model state.
3. Renaming current flat metrics can break reports, notebooks and MLflow dashboards. Add canonical fields in parallel and deprecate only after consumer inventory.
4. Per-model diagnostics are not interchangeable. Preserve their schemas and add common metadata around them, not fake common component fields.
5. PaDiM and PatchCore accept unlabeled direct training inputs; unlike EfficientAD they cannot always prove normality at the model boundary. The common fit contract should define a future explicit normal-only batch/manifest contract, but tightening those APIs is a separate behavior change requiring regression coverage.
6. `runner._collect` currently synthesizes positional strings when sample IDs are absent for report indexing; the new identity contract must separate internal row index from actual `sample_id` and emit null for missing identity.
7. Evaluation's `measure_inference` and representative image rendering cause additional predictions. Collection snapshots must be immutable and separate from last-inference state, as implemented for EfficientAD in Phase 8.8F.
8. Current data transforms resize to model resolution; exported maps and masks are evaluated at that resized resolution. A future common contract must state this explicitly and retain original dimensions if original-pixel reporting is desired.

## Implementation sequence for Phase 8.9B onward

1. Write a schema-only typed contract and adapter around `AnomalyOutput`; add synthetic tests for shapes, device, IDs, non-finite status, and no change to model tensor values.
2. Add evaluator collection snapshots and null-preserving IDs in the shared runner. Keep legacy JSON output fields unchanged during this step.
3. Add canonical nested metric serialization as an additive representation and golden synthetic tests for thresholds, undefined metrics, counts, and dimensions.
4. Add a shared checkpoint metadata envelope helper with model-specific validators; first read old formats, then test new round-trips and compatibility without modifying historical files.
5. Adapt model diagnostics into a common per-image wrapper while preserving native model-specific JSON schemas and EfficientAD collection snapshot scope.
6. Add namespaced MLflow keys in parallel with existing keys; validate via local isolated tests/mocks only. Do not contact remote MLflow as part of this design.
7. Inventory downstream consumers and remove compatibility aliases only in a separately reviewed migration.

No step implies real-data experiment authorization. Existing dataset quarantine/provenance gates remain controlling.

## Checks and Git status

- Read-only source and configuration inspection completed.
- Tests were not run: this task requests architecture design only, and no code/test change was made. Existing regression tests were inspected.
- `git diff --check` was run after writing this Markdown deliverable and passed (Git emitted the existing LF/CRLF working-copy warnings).
- Exact Phase 8.9A change: created only `docs/research/phase8_9a_cross_model_contract_design.md`.
- The worktree had pre-existing modifications and untracked Phase 8 artifacts before this task; those were preserved. No staged changes were present, nothing was staged or committed, and no push occurred.
