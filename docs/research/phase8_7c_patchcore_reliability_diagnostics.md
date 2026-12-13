# Phase 8.7C — PatchCore Reliability and Diagnostics

## Scope and root causes

Phase 8.7B confirmed that candidate collection truncated the first batch to a
flattened prefix before applying random subsampling to later batches. This
systematically favored early spatial positions from the first batch. It also
confirmed that PatchCore recorded `backbone`, while the base checkpoint loader
looked for `backbone_name`, and did not validate several settings that affect
inference.

This phase replaces the prefix sampler, defines a PatchCore checkpoint schema,
adds opt-in diagnostics, and adds synthetic regression coverage. No model
defaults for stride, coreset, query chunking, or smoothing were changed.
Diagnostics are disabled by default.

## Files changed in this phase

- `src/industrialguard/models/patchcore.py`: bounded candidate sampling,
  coreset index handling, checkpoint schema/validation, and optional fit and
  prediction diagnostics.
- `scripts/train_model.py`: optional diagnostics flag/config handling and
  validation diagnostic serialization with stable sample IDs.
- `scripts/evaluate_model.py`: enables PatchCore diagnostics when requested
  in the effective config.
- `scripts/run_benchmark.py`: opt-in `--patchcore-diagnostics` propagation to
  training/evaluation configuration.
- `configs/models/patchcore.yaml`: explicit `collect_diagnostics: false`
  default. This file is ignored by the current Git rules, so this local change
  is not shown in ordinary `git status` output.
- `tests/test_patchcore_synthetic_diagnostics.py`: expanded synthetic-only
  coverage (the file was already untracked from Phase 8.7B).
- `docs/research/phase8_7c_patchcore_reliability_diagnostics.md`: this report.

Other pre-existing modified and untracked project files were preserved.

## Checkpoint format and compatibility

New checkpoints use top-level `checkpoint_format_version: 2`. Their model
configuration uses canonical `backbone_name`; fitted checkpoints also store
`feature_dim`. Save and load validate the memory bank's matrix shape, float32
dtype, finite values, feature dimension, configured maximum size, and
consistency with the explicit boolean fitted flag. The loader validates the model identity and
all stored PatchCore settings, including backbone, stride, smoothing, and
query chunk size, before loading state tensors. Malformed tensors, missing
fields, incompatible settings, unsupported versions, and unreadable files
produce actionable errors.

The fit-time `pretrained` flag is retained as provenance but is not required to
match the loader's constructor flag: evaluation deliberately constructs the
backbone with `pretrained=False` because the selected weights are in the
checkpoint. State tensor keys and shapes are still validated.

Legacy checkpoints with no version are treated explicitly as version 1. They
are accepted only when all legacy-required configuration fields are present;
the old `backbone` key is mapped to `backbone_name` only under that policy.
Missing legacy settings are rejected rather than filled from defaults. Legacy
feature dimension is checked against the serialized memory bank and is marked
by `legacy_checkpoint: true` in the load result. Existing checkpoint files
were not opened, rewritten, or invalidated.

## Candidate sampling and coreset

Candidate collection now assigns seeded float64 random priorities to observed
patch rows and retains the highest priorities. This is random-key reservoir
sampling without replacement. Persistent reservoir state never exceeds the
candidate limit; transient working space is bounded by that reservoir plus
the current feature batch. Sampling is uniform over observed rows, independent
of first-batch prefix position. The same ordered input stream and seed produce
the same reservoir. Reordering a stream can produce a different selected set;
the stream order and seed are therefore part of reproducibility metadata.

The coreset routine now returns unique selected candidate indices internally,
while the public `greedy_coreset` tensor-returning API remains intact. Already
selected points are excluded from subsequent farthest-first choices.

## Diagnostics

Diagnostics are enabled with `diagnostics_enabled=True`, the PatchCore config
field `collect_diagnostics: true`, or the benchmark flag
`--patchcore-diagnostics`. The default is false. The regular prediction return
type and metric calculation are unchanged.

Example shape of `diagnostics_snapshot()`:

```json
{
  "schema_version": 1,
  "fit": {
    "candidate_collection": {
      "total_observed": 0,
      "candidate_limit": 0,
      "retained": 0,
      "sampling_method": "seeded_random_key_reservoir_without_replacement",
      "seed": 42,
      "batch_count": 0,
      "retained_stream_indices": [],
      "selection_fingerprint_sha256": "..."
    },
    "coreset": {
      "memory_bank_size": 0,
      "feature_dimension": 0,
      "selected_stream_indices": [],
      "selected_indices_fingerprint_sha256": "...",
      "coverage_nearest_distance": {
        "count": 0,
        "finite_count": 0,
        "mean": 0.0,
        "median": 0.0,
        "p95": 0.0,
        "max": 0.0
      }
    }
  },
  "inference": {
    "query_count": 0,
    "memory_bank_size": 0,
    "query_chunk_size": 0,
    "nearest_neighbor_distance": {},
    "numerical_failure_count": 0,
    "map_dimensions": [],
    "smoothing_sigma": 2.0,
    "anomaly_map": {},
    "per_image": []
  }
}
```

The actual records also include min/max/mean/median/p95/std and finite-value
counts. Per-image records include query-distance and anomaly-map summaries,
map dimensions, smoothing value, and image maximum score. The common evaluation
collector associates diagnostic records with its existing stable sample IDs.
No image tensors or credential/environment values are serialized. Fit-time
coverage is measured in original feature space in query-sized chunks.

Enabling diagnostics adds distance-summary and coreset-coverage work; it can
increase fit time. Disabled mode does not compute those summaries. No
hardware-specific latency claims are made here.

## Synthetic tests

The regression suite covers:

- Same-seed/same-stream reproducibility, seed and stream-order sensitivity,
  controlled-priority batch representation, candidate limit, bounded
  persistent storage, and retention of all candidates for small inputs.
- Bank sizing bounds, coreset repeatability, normalized projection behavior,
  farthest-first order, finite nearest-distance coverage, and invalid inputs.
- Chunked nearest-neighbor equivalence to a direct Euclidean reference,
  bounded query chunk dimensions, map dimensions, chunk-invariant outputs,
  thresholding, smoothing, and small synthetic signal preservation.
- Version 2 save/load, memory bank preservation, backbone/stride/smoothing/
  chunk mismatch rejection, memory-bank dimension checks, unsupported version,
  missing fitted-state rejection, incomplete legacy config, accepted complete legacy config, corrupt and
  malformed checkpoints, and the `pretrained` constructor-policy exception.
- Diagnostics off/on parity and JSON-safe fit/inference schema.

No MPDD/MVTec image, mask, checkpoint, or historical artifact was used by
these tests.

## Verification results

Commands run:

```powershell
& '.\.venv\Scripts\python.exe' -m pytest tests\test_patchcore_synthetic_diagnostics.py tests\test_models.py -q
& '.\.venv\Scripts\python.exe' -m pytest -q
& '.\.venv\Scripts\ruff.exe' check src scripts tests
& '.\.venv\Scripts\ruff.exe' check src\industrialguard\models\patchcore.py tests\test_patchcore_synthetic_diagnostics.py
& '.\.venv\Scripts\ruff.exe' format --check src scripts tests
& '.\.venv\Scripts\python.exe' -m mypy src\industrialguard\models\patchcore.py scripts\train_model.py scripts\evaluate_model.py scripts\run_benchmark.py
git diff --check
```

Results:

- Focused PatchCore/model tests: **48 passed**.
- Full suite: **225 passed, 7 skipped**.
- Ruff check for PatchCore implementation and its synthetic tests: **passed**.
- Repository-wide Ruff check: **13 findings remain** in existing unrelated
  code: `scripts/package_colab.py` (1), `scripts/run_benchmark.py` (1),
  `scripts/train_model.py` PaDiM diagnostics branch (1),
  `src/industrialguard/mlops/artifact_export.py` (3),
  `src/industrialguard/mlops/tracking.py` (5), and
  `tests/test_evaluation_calibration.py` (2). These were not broadened into
  this PatchCore change.
- Ruff format check across `src scripts tests`: **56 files already formatted**.
- Mypy on the four affected Python modules: **passed, 4 source files**.
- `git diff --check`: **passed**. Git emitted line-ending normalization
  warnings for pre-existing modified files; no whitespace errors were found.

The full test run emitted dependency deprecation warnings. It did not access
remote MLflow, DVC, Drive, DagsHub, or any real datasets.

## Remaining limitations

- Reservoir selection is reproducible for an identical ordered feature stream,
  but not invariant to a reordered stream; this is explicit and reported.
- Random-key selection and coreset indices are device/RNG implementation
  dependent across different PyTorch/device versions. Record software versions
  and the diagnostic fingerprints when comparing environments.
- Candidate source indices identify positions in the observed patch stream,
  not standalone sample names. Evaluation diagnostics are joined to stable
  sample IDs by the existing collector; fit-time sample-level patch provenance
  is not currently expanded into patch coordinates.
- The package-level Ruff findings remain to be handled separately.
- Dataset quarantine and experiment authorization are unchanged. This work
  grants no real-data or benchmark approval.

## Operational boundary and decision

Only synthetic tensors and temporary checkpoint fixtures were used for
PatchCore testing. No real dataset, DVC, Google Drive, DagsHub, remote MLflow,
real-image training/inference, or benchmark was used. No files were staged,
committed, or pushed. Historical metrics, thresholds, checkpoints, reports,
and experiment artifacts were not modified.

**CONDITIONAL PASS:** the PatchCore changes pass synthetic regression and
affected-module type checks and are ready for a separately authorized
synthetic integration review. The repository-wide Ruff findings remain a
documented limitation. This is not approval for real-data experiments.
