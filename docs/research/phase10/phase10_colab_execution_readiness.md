# Phase 10 Colab execution readiness

**Status: PREPARATION COMPLETE — REAL-DATA BENCHMARK BLOCKED — NO MODEL SELECTED**

## Reused implementation

Phase 10 source work already present in the repository includes:

- Model adapters for PaDiM, PatchCore, and EfficientAD.
- A versioned `BenchmarkResult` schema, strict JSON serialization, and fingerprints.
- Shared synthetic benchmark metrics and anomaly-map/image-score validation.
- Synchronized performance measurement helpers for latency and CUDA peak allocation.
- Synthetic error analysis, reports, and a model-selection Pareto policy.
- Synthetic lifecycle/integration tests for all three model interfaces.
- `configs/benchmark.yaml` plus one model configuration per candidate.

`SyntheticBenchmarkRunner` explicitly accepts only synthetic samples and synthetic-test authorizations. It must not be treated as a real-data benchmark. The existing `scripts/run_benchmark.py` is a separate Phase 8 governed runner; it validates authorization but evaluates the configured official benchmark/test split. It is therefore not invoked by the Phase 10 preparation notebook under the current no-TEST restriction.

## Data and scientific gate

The current Phase 12 report records `BLOCKED_BEFORE_TRAINING`; the isolated scope is normal-only (260 TRAIN and 29 VALIDATION records). Those normal validation scores can support normal-score diagnostics only. They do not support anomaly AUROC/AP, defect localization, model selection by defect detection, or fusion claims. GrabCut/opening masks in the old notebook are generated object foreground masks, not defect ground truth.

No approved, independent labeled development collection or TEST-isolated real benchmark adapter is currently available for this task. Governance, dataset manifests, quarantines, and authorization rules remain unchanged. Consequently, real PaDiM/PatchCore/EfficientAD runs and comparative result exports are intentionally not produced.

## Notebook behavior

`notebooks/phase10_benchmark_model_selection.ipynb` is a new preparation notebook; it does not alter the Phase 12–17 notebook. All model, synthetic demo, download, Drive mount, and export switches default to `False`. Model sections fail closed if someone flips a model switch before the data runner is approved. The top-to-bottom path inspects software/hardware availability and reads only benchmark configuration; it does not read datasets, checkpoints, manifests, or governance authorization records, and does not initialize MLflow.

No `comparison.json`, selection report, metrics table, experiment metadata, checkpoint, or synthetic result is fabricated. Existing result writers remain available for the later, authorized implementation.

## Exact Colab preparation

1. Place the source tree at the desired Colab working directory or set `INDUSTRIALGUARD_PROJECT_ROOT` to that directory.
2. Open `notebooks/phase10_benchmark_model_selection.ipynb`.
3. Keep all switches false and execute the cells to confirm environment and configuration visibility.
4. Do not run any model section after changing a flag. Those cells stop with an explicit blocker until a separately reviewed TEST-isolated real-data adapter exists.
5. Do not install packages from the notebook; use the project’s documented dependency constraints in a separately approved environment setup.

The current notebook does not request Drive access, DVC, remote MLflow, datasets, or checkpoints. A future execution notebook must be prepared only after the dataset role, label/mask provenance, threshold protocol, and authorization scope are approved.

## Remaining blockers

1. An independently sourced and governance-authorized labeled development/evaluation collection with valid defect masks.
2. A real benchmark pipeline that consumes that authorized collection and never reads official TEST splits for this Phase 10 workflow.
3. Explicitly verified model resources (including EfficientAD Teacher and penalty resources) and cache-only pretrained backbone handling.
4. Only after the above: paired experiments, measured performance, comparative reporting, and a provisional engineering selection.

Until then, benchmark metrics and model selection are `N/A`; the source framework’s synthetic tests validate software contracts only.
