# Phase 2 — Reproducible synthetic DVC pipeline

## Scope and safety boundary

This pipeline is exclusively a small synthetic engineering exercise. Its generated geometric component images, labels, and masks are marked `SYNTHETIC` in both manifests and every result. They are not MPDD/MVTec examples and do not support claims about industrial performance. The pipeline does not discover dataset archives, access the governance registries, or convert synthetic execution into dataset authorization. Existing MPDD and MVTec statuses remain pending/NO-GO.

The synthetic execution scope binds the generated and prepared manifest fingerprints to exact sample IDs, roles, labels, and transformed tensor hashes. It checks train and calibration samples as normal-only and validates each test sample before the synthetic runner consumes it. This is an engineering control, not a sandbox against arbitrary code in the same Python process. Real-data operations remain behind the existing governance path.

## Pipeline

`dvc.yaml` declares these stages:

1. `generate_data`: deterministic normal component images and scratch, contamination, and missing-component examples, with image-level labels and binary masks.
2. `validate_data`: marker, hash, readability, label/mask agreement, dimensions, duplicate-image, and disjoint split checks.
3. `preprocess`: the existing paired image/mask transform (`ImageTransform` bilinear RGB resize and `MaskTransform` nearest-neighbor binary resize).
4. `train`: existing PaDiM with ResNet18 and pretrained weights disabled, using only normal synthetic train records. Synthetic calibration records are also normal-only and are not used to fit the PaDiM Gaussian model.
5. `evaluate`: the existing `SyntheticBenchmarkRunner`; normal calibration scores choose image and pixel thresholds before the separate synthetic test split is evaluated.
6. `export`: checkpoint, source and prepared manifests, effective parameters, training/environment metadata, metrics, evaluation report, and SHA-256 manifest.

Every generated path is under `.cache/phase2_synthetic/`, which is already ignored by Git. DVC tracks local stage outputs in its DVC cache and lockfile. The pipeline does not call `dvc push`, `dvc pull`, remote status, Google Drive, DagsHub, or MLflow.

## Configuration and reproducibility

`params.yaml` is the single source of generation, split-size, preprocessing, PaDiM, and evaluation parameters. Default execution is CPU, seed 42, 64×64 generated images, ResNet18 with `pretrained: false`, and a 95th percentile normal-only synthetic threshold. The model implementation is not changed. Random initialization is intentional and all output is explicitly synthetic.

The project MLflow abstraction currently allows DagsHub only and rejects local MLflow. Therefore this pipeline writes experiment metadata and metrics into local DVC outputs and does not create MLflow runs or silently fall back to SQLite. DagsHub remains unchanged and is not contacted.

## Run locally

Install the existing project extras if they are not already installed:

```powershell
python -m pip install -e ".[mlops,evaluation,models]"
```

The repository's DVC site cache may be redirected for a local-only invocation if the default user cache is not writable:

```powershell
$env:DVC_SITE_CACHE_DIR = "$PWD/.cache/phase2_dvc_site"
python -m dvc dag
python -m dvc status
python -m dvc repro
python -m dvc status
python -m dvc metrics show
python -m dvc params diff
```

`dvc params diff` compares available committed/locked parameter states; before this new pipeline has a committed baseline, it may have no prior parameter version to compare. Do not run DVC push/pull as part of this synthetic workflow.

Outputs:

- Generated and prepared data: `.cache/phase2_synthetic/raw/` and `prepared/`
- Model checkpoint and fit metadata: `.cache/phase2_synthetic/model/`
- Metrics and per-image report: `.cache/phase2_synthetic/evaluation/`
- Portable synthetic result bundle: `.cache/phase2_synthetic/export/`

`checksums.json` lists every exported file except itself. Generated image/mask content and all score values are synthetic. Runtime duration and environment fields are observed metadata and may vary across machines.

## Validation record

On 2026-12-14, DVC 3.67.1 ran all six stages successfully in the local environment. A second `dvc repro` skipped all six stages and reported the pipeline up to date. `dvc status` was clean, `dvc dag` rendered the expected stage order, and `dvc metrics show` read the explicitly `SYNTHETIC` metrics file. The reported synthetic metrics are toy-fixture diagnostics only, not estimates of industrial model quality.

`dvc params diff` listed the current parameter values with `HEAD = -`, because `params.yaml` and the new pipeline have no committed baseline in this existing working tree. The DVC stage declarations bind generation, preprocessing, model, and evaluation parameters to their relevant stages; a historical revision comparison becomes available after a future intentional commit. No parameter was changed temporarily during this validation.

The Phase 2 tests and existing synthetic benchmark tests passed: 26 passed in the focused integration run; the Phase 2 pipeline tests passed 8/8; the full suite passed 598 tests with 8 skipped. Targeted Ruff, format, Mypy, and `git diff --check` passed. `pip check` still reports three existing environment conflicts (boto3/botocore, gql/graphql-core, and pydrive2/pyOpenSSL); no dependency was changed. DVC's default site-cache location was not writable in this execution context, so these local commands set `DVC_SITE_CACHE_DIR` to the already Git-ignored `.cache/phase2_dvc_site` directory for the process only.

No DVC remote operation, MLflow run, DagsHub request, dataset access, or Git staging/commit was performed. The DagsHub-only MLflow configuration and Phase 1.1 governance decisions remain unchanged.
