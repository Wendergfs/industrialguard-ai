# Phase 8 Colab GPU execution

This procedure prepares the first Phase 8 experiment from a versioned source archive in a fresh Colab GPU runtime. The only selected dataset is MPDD `bracket_black`; MVTec is not required or mounted. The MPDD archive remains on Drive. `IndustrialDataModule` materializes selected train/validation members during setup and defers official test members until the final evaluation loader is requested.

## Drive layout

```text
MyDrive/IndustrialGuardAI/
├── datasets/
│   └── MPDD (1).zip
└── artifacts/
    ├── industrialguard_colab_phase8.zip
    └── phase8/                 # execution-specific exports, created after a run
```

Upload the new `industrialguard_colab_phase8.zip` from the project root to `artifacts/`. Do not replace the older Phase 5 archive or notebook. Keep the source dataset archive under `datasets/`; the notebook never copies it to Colab storage. The mounted archive is read-only from the project pipeline's perspective. Only selected archive members are cached under `/content/industrialguard-phase8-cache`.

Build a fresh portable source package from the repository root with:

```powershell
python scripts/package_colab.py --output industrialguard_colab_phase8_portable.zip
```

The builder includes source, scripts, configs, research documentation, the Phase 8 notebook, and the MPDD/MVTec inventory CSVs used by the runner. It excludes local audit summaries, plots, datasets, caches, checkpoints, run outputs, credentials, and VCS state. Before writing the ZIP it rejects text metadata containing an absolute local path; it does not rewrite the existing historical ZIP. The output name is intentionally distinct, and existing outputs are preserved unless `--overwrite` is explicitly supplied. Inspect the new archive and upload it under the notebook's configured source-package name only after review.

## Runtime setup and preflight

1. Open `notebooks/colab/03_phase8_padim_mpdd_bracket_black.ipynb` in Colab and select a GPU runtime.
2. Run the Drive mount and source extraction cells. Extraction validates ZIP paths and excluded entries; it does not extract the dataset archive.
3. Run dependency setup. The notebook installs the project editable without dependency resolution, then installs the declared evaluation and MLflow constraints. It does not replace Colab's CUDA PyTorch/torchvision packages.
4. Run GPU, archive/inventory, deterministic split, MLflow-location, and cached ResNet18 checks. Preflight verifies the MPDD ZIP CRCs and exact image-record inventory match, computes required cache space from selected ZIP member sizes, and reserves additional free space before materialization. It caches only train and validation members; official test members are deferred until final evaluation requests them. It creates no MLflow run and performs no model fitting or evaluation.
5. The run is ready only when preflight passes, the CUDA GPU is visible, and the exact torchvision ResNet18 weight file is already cached. No weight download is started by default. The ResNet18 check exposes `ALLOW_WEIGHT_DOWNLOAD = False`; changing it to `True` is an explicit authorization to fetch the exact torchvision checkpoint with hash verification.

### Required shared DagsHub tracking (Phase 15.2)

Current notebook source uses DagsHub as the only MLflow backend. The preflight reads each user's `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN` from Colab Secrets, verifies the existing experiment and DagsHub-managed artifact URI, and creates no run or artifact. Older SQLite execution outputs retained in the notebook are historical and were not rewritten. New executions require remote credentials and do not fall back to local SQLite. See the [Phase 15.2 DagsHub guide](phase15/PHASE15_2_DAGSHUB_MLFLOW.md).

## Explicit first benchmark

The execution cell defaults to `RUN_BENCHMARK = False`. After reviewing all preflight output, set it to `True` and run that cell once:

```bash
python scripts/run_benchmark.py --dataset mpdd --model padim --category bracket_black --seed 42 --device cuda --image-size 256 --batch-size 8 --validation-fraction 0.1 --threshold-method normal_quantile --threshold-quantile 0.995 --diagnostic-policy representative --config /content/industrialguard-colab-state/padim_phase8.json --fail-fast
```

The config preserves PaDiM with pretrained ResNet18 and points cache/checkpoints to runtime storage. Thresholds use only the deterministic normal validation split derived from normal training images. The official test split is reserved for final evaluation. Phase 8 accepts only `normal_quantile` and `mad`; supervised F1 calibration is unavailable. The runner assigns an identity from the effective configuration and writes each attempt to a new immutable directory. Completed, failed, and interrupted executions remain distinguishable.

## Persistent export

The execution cell defaults to `RUN_BENCHMARK = False`; the export cell defaults to `EXPORT_TO_DRIVE = False`. A run receives an execution ID in its attempt status and MLflow tags. Export selects only attempts and parent/child MLflow runs carrying that exact ID. MLflow runs are fetched by their recorded IDs, and artifact paths are recursively enumerated without a fixed result cap.

### Diagnostic policy

The default `representative` policy saves up to five diagnostic samples per FP/FN/TP/TN outcome. It keeps the export light. To save maps, masks, overlays, and per-sample diagnostic images for every test record, explicitly select `--diagnostic-policy all` in the benchmark command/configuration. This can produce a much larger export. The effective policy is saved in the run configuration, MLflow parameters/tags, evaluation report, and export manifest. In either policy, the complete per-image scores, labels, predictions, and pixel counts are saved separately as `<category>_per_image.json` and in the main metrics JSON.

### Inventory and integrity

Each completed benchmark export is a fresh versioned directory under `artifacts/phase8/`; it never merges with an earlier export. Mandatory files are the execution controller/log; for each completed attempt: status, redacted effective config, environment metadata, train/evaluation logs, model checkpoint, training metadata, category metrics JSON, summary JSON, per-image results, and selected thresholds; exact parent/child MLflow run metadata and all artifact files for those runs; and a reproducibility metadata summary. Diagnostic files are optional under the representative policy. If any optional diagnostic file is discovered, it is still copied and hash-verified. Missing optional diagnostic output is listed in the manifest. No expected mandatory artifact is synthesized when absent.

The exporter hashes each source incrementally, copies it into a fresh staging directory, checks source/destination byte counts and SHA-256 values, then copies and verifies each file again in the new versioned destination. This requires room for staging and publication copies; Drive free capacity is not assumed to be queryable reliably through its mounted filesystem. The root `export_manifest.json` lists source-relative path, exported path, byte size, SHA-256, required/optional classification, run IDs, diagnostic policy, timestamp, schema version, and any missing optional items. The manifest covers every payload file except itself and doubles as the completion marker; it is written only after the staged and final payload inventories pass validation. A Drive-mounted filesystem is not assumed to provide an atomic directory replacement. A partial versioned directory has no valid completion manifest and must be treated as incomplete. Failures are recorded under `artifacts/phase8/export_failures/`, with a runtime-local fallback if Drive cannot accept the failure report; original benchmark attempts remain untouched.

### Verify an export

In the source project environment, validate the manifest and every listed file:

```python
from pathlib import Path
from industrialguard.mlops.artifact_export import validate_export_directory

manifest = validate_export_directory(Path("/path/to/versioned-export"))
assert manifest["status"] == "complete"
print(manifest["benchmark_run_ids"], len(manifest["files"]))
```

Only a versioned directory with a valid root `export_manifest.json` is a completed export. A directory without that marker, or one whose verification raises an error, is incomplete even if it contains some checkpoint or metrics files. The export does not include the source dataset archive or the runtime dataset cache.

Do not interpret failed, incomplete, or interrupted attempts as benchmark results. Review status files and logs before reporting metrics.


