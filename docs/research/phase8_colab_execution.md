# Phase 8 Colab GPU execution

This procedure runs the first Phase 8 experiment from a versioned source archive in a fresh Colab GPU runtime. The only selected dataset is MPDD `bracket_black`; MVTec is not required or mounted. The MPDD archive remains on Drive. `IndustrialDataModule` reads the ZIP and materializes only the selected category's train, validation, test images and masks into the runtime cache.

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

## Runtime setup and preflight

1. Open `notebooks/colab/03_phase8_padim_mpdd_bracket_black.ipynb` in Colab and select a GPU runtime.
2. Run the Drive mount and source extraction cells. Extraction validates ZIP paths and excluded entries; it does not extract the dataset archive.
3. Run dependency setup. The notebook installs the project editable without dependency resolution, then installs the declared evaluation and MLflow constraints. It does not replace Colab's CUDA PyTorch/torchvision packages.
4. Run GPU, archive/inventory, deterministic split, MLflow-location, and cached ResNet18 checks. Preflight verifies the MPDD ZIP CRCs and exact image-record inventory match, then caches only this category's selected members. It creates no MLflow run and performs no model fitting or evaluation.
5. The run is ready only when preflight passes, the CUDA GPU is visible, and the exact torchvision ResNet18 weight file is already cached. No weight download is started by default. The ResNet18 check exposes `ALLOW_WEIGHT_DOWNLOAD = False`; changing it to `True` is an explicit authorization to fetch the exact torchvision checkpoint with hash verification.

## Explicit first benchmark

The execution cell defaults to `RUN_BENCHMARK = False`. After reviewing all preflight output, set it to `True` and run that cell once:

```bash
python scripts/run_benchmark.py --dataset mpdd --model padim --category bracket_black --seed 42 --device cuda --image-size 256 --batch-size 8 --validation-fraction 0.1 --threshold-method normal_quantile --threshold-quantile 0.995 --config /content/industrialguard-colab-state/padim_phase8.json --fail-fast
```

The config preserves PaDiM with pretrained ResNet18 and points cache/checkpoints to runtime storage. Thresholds use only the deterministic normal validation split derived from normal training images. The official test split is reserved for final evaluation. Phase 8 accepts only `normal_quantile` and `mad`; supervised F1 calibration is unavailable. The runner assigns an identity from the effective configuration and writes each attempt to a new immutable directory. Completed, failed, and interrupted executions remain distinguishable.

## Persistent export

When `RUN_BENCHMARK` is explicitly enabled, the execution cell first reserves a new directory under `artifacts/phase8/<execution-id>` and writes a `running` controller record there. After the cell returns (or after interrupting it), inspect the controller and attempt statuses, then set `EXPORT_TO_DRIVE = True` in the export cell. After a runtime restart, rerun the Drive mount and source setup cells. The export cell recovers a single unexported Drive execution record; if its state remains `running`, the export labels it `interrupted`. If several unexported attempts exist, inspect Drive and set the intended execution ID explicitly. The export includes attempt status/config/environment/logs/metrics, checkpoint and training metadata when present, an SQLite-consistent MLflow database snapshot, MLflow metadata and artifacts (excluding representative test images), and the execution controller. It does not copy the source dataset archive or runtime dataset cache and refuses to reuse an existing execution directory. The SQLite snapshot records the original runtime artifact URI; the separately exported artifacts are retained beside it for provenance.

Do not interpret failed, incomplete, or interrupted attempts as benchmark results. Review status files and logs before reporting metrics.


