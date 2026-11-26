# Phase 7: controlled optimization protocol

## Current status

The independent labeled validation protocol is approved. Its Drive/Colab folder and manifest have not yet been provided, so no Phase 7 training or benchmark run has started. The MPDD official test archive and test split remain unchanged.

The PaDiM result in [`mpdd_bracket_black_padim_tesla_t4.json`](../benchmarks/mpdd_bracket_black_padim_tesla_t4.json) is retained as an exploratory historical baseline. Its test metrics will not be used to choose Phase 7 thresholds or hyperparameters. The local checkpoint files are capped random-backbone smoke tests and are not benchmark references.

The historical AUPRO value used a 200-quantile threshold grid and 4-connected regions. The Phase 7 evaluator now uses exact distinct-score thresholds and 8-connected regions, matching the Anomalib 2.7 reference behavior. Keep the old report unchanged; recalculate its AUPRO from the exported per-sample prediction maps and masks before comparing it with new runs.

## Data roles and separation

- **Fit:** official MPDD `train/good` records only. PaDiM and PatchCore reject anomalous fit batches; EfficientAD also requires a separate ImageNet penalty loader and a verified pretrained teacher.
- **Independent calibration:** user-provided labeled normals and anomalies, including binary masks for anomalous images. This data must be separate from the official MPDD test archive and representative of the intended inspection setting.
- **Official test:** untouched, used only after configs and threshold rules are locked. Its labels and masks must not select a model, hyperparameter, calibration method, or threshold.

The validation manifest is UTF-8 CSV with these columns:

```csv
sample_id,dataset,category,label,image_path,mask_path
validation-normal-001,mpdd-validation,bracket_black,0,images/normal/001.png,masks/normal/001.png
validation-defect-001,mpdd-validation,bracket_black,1,images/defect/001.png,masks/defect/001.png
```

Paths are relative to the supplied validation root. `sample_id` is stable and unique; labels are `0` (normal) or `1` (anomalous). Each anomaly requires a binary mask. Normal masks may be blank or omitted; a provided normal mask must be empty. Absolute paths, path traversal, missing files, duplicate IDs, and image/mask size mismatches are rejected. The loader reads but does not modify this data. It records a content fingerprint without putting source paths in the benchmark report.

`dataset` must be a configured name (`mpdd` or `mvtec`) or its independent-validation alias (`mpdd-validation` or `mvtec-validation`), and each category must belong to that dataset in `configs/dataset.yaml`. Masks accept binary `0/1` or `0/255` values; anomaly masks must be non-empty. RGBA/LA masks require binary alpha; transparent pixels are background and opaque pixels use the grayscale channel. RGB masks are accepted only when all three channels agree. Unsupported modes and non-binary values are rejected.

`partition` and `split` are accepted consistently. If both are supplied their nonblank values must agree. Unknown values are rejected; `train`, `test`, and `official_test` are prohibited for calibration. A structural audit warns about missing/blank provenance fields, but structural validity does not establish experimental independence. Supervised calibration uses the `supervised` policy: it requires a nonblank partition/split for every record and the configured official MPDD/MVTec archives. It discovers official image records using the project dataset discovery rules, requires and verifies the resulting inventory against the checked-in audit inventory, streams SHA-256 over each official image, and blocks if any holdout image has identical bytes to any official image. CSV labels or a `validation` partition alone are never proof of independence. Missing archives, incomplete discovery, or inventory mismatch are blocking. The project currently contains authoritative path inventories, but they do not contain content hashes; an original official archive configured through `INDUSTRIALGUARD_MPDD_ARCHIVE` and/or `INDUSTRIALGUARD_MVTEC_ARCHIVE` is required to compute and verify those hashes. The archive discovery must match the stored audit inventory.

The benchmark runner invokes supervised validation before initializing MLflow or executing a model whenever F1 calibration is configured. Exact duplicate files are detected by resolved path, file identity where available, and streaming SHA-256. The canonical data fingerprint sorts records and fields and includes normalized paths relative to the supplied root plus image/mask hashes; paths are identity-bearing, so relocating files under different relative names changes the fingerprint. After validation, keep the manifest root immutable until consumption; the loader rechecks file identity and root containment immediately before opening each image/mask, but portable path APIs cannot eliminate every concurrent replacement race.

Run the read-only manifest audit without starting a model:

```powershell
python scripts/validate_validation_manifest.py `
  --manifest "D:\path\to\holdout\manifest.csv" `
  --root "D:\path\to\holdout" `
  --category bracket_black `
  --policy structural
```

Use `--policy supervised` before any supervised threshold calibration; the command prints a JSON report and exits non-zero on structural errors, missing provenance, or official-content overlap. Configure original official archives in the `INDUSTRIALGUARD_MPDD_ARCHIVE` / `INDUSTRIALGUARD_MVTEC_ARCHIVE` environment variables first. Structural mode is useful for file/schema checks only and is not authorization to use data for supervised calibration.

## Independent bracket_black collection and provenance checklist

The six-column evaluation manifest remains unchanged. Supervised calibration additionally requires a companion provenance CSV, supplied with `--provenance-metadata`. It repeats the six evaluation identity fields so each provenance row is bound to exactly one evaluation row, then adds:

| Field | Requirement |
|---|---|
| `collection_source` | Human-readable source identifier, such as supplier/site/study reference; do not put credentials or access tokens here. |
| `collection_evidence` | Relative path to a non-secret evidence file stored inside the holdout root. The validator verifies containment and snapshots its content; a human must inspect the referenced record and confirm the source facts. Do not put credentials or private URLs in this file. |
| `collection_date` | Actual collection date in ISO `YYYY-MM-DD`, not a filename-derived guess. |
| `original_filename` | Original camera/export filename, basename only. |
| `original_path` | Additional required field: relative path to the byte-preserved original inside the holdout root, normally under `originals/`. |
| `original_sha256` | SHA-256 of the preserved original bytes. |
| `transformation_history` | JSON array of version `"1"` structured operations. Each entry has exactly `operation`, `version`, `parameters`, `input_sha256`, `output_sha256`, and contiguous `order`. The first input digest must equal `original_sha256`, each output must link to the next input, and the final output must equal the evaluation-image SHA-256. Use `[]` only when original and evaluation bytes match. The validator checks schema, allowed operation names/parameters, and digest links; it does not replay transformations to prove that parameters generated the output. |
| `annotation_status` | `reviewed` for reviewed labels; `adjudicated` for adjudicated labels. Defective samples require `adjudicated`. |
| `evidence_review_status` | `pending`, `accepted`, or `rejected`. Only `accepted` permits calibration; this value records a human decision and is not authenticated by software. |
| `evidence_reviewed_by` | Required reviewer identity when evidence is accepted. Use an organization-approved non-secret identifier. |
| `evidence_reviewed_at` | Review date in ISO `YYYY-MM-DD`; required and nonfuture when evidence is accepted. |

Companion schema:

```csv
sample_id,dataset,category,label,image_path,mask_path,collection_source,collection_evidence,collection_date,original_filename,original_path,original_sha256,transformation_history,annotation_status,evidence_review_status,evidence_reviewed_by,evidence_reviewed_at
```

Transformation objects use this exact shape (the operation-specific parameter keys are enforced by the validator):

```json
{"operation":"resize","version":"1","parameters":{"width":512,"height":512,"resampling":"bilinear"},"input_sha256":"<64 lowercase hex>","output_sha256":"<64 lowercase hex>","order":1}
```

Supported operations are `resize`, `crop`, `rotate`, `horizontal_flip`, `vertical_flip`, `color_convert`, and `format_convert`. Record every step in execution order, using each previous output digest as the next input digest. Keep the actual acquisition/evidence records available to the designated reviewer; setting `evidence_review_status=accepted` is a human assertion, not cryptographic proof of acquisition or independent collection.

Collection checklist for `mpdd-validation` / `bracket_black`:

1. Collect genuine industrial inspection images independently from the MPDD distribution and its historical official test set. Record who/what source supplied each image, collection date, original filename, and a non-secret acquisition-log reference. Never represent synthetic or generated images as real defects.
2. Include both verified normal examples and genuine defective examples from the intended inspection setting. Have qualified annotators review image-level labels. For every defect, create a pixel mask aligned to the evaluation image; have a second reviewer adjudicate the mask and set `annotation_status=adjudicated`. A normal sample may use an empty `mask_path`.
3. Copy originals byte-for-byte into `originals/`; do not overwrite, resave, normalize, or annotate those copies. Make the originals directory read-only after intake. Keep masks, evaluation derivatives, and originals in distinct directories.
4. Compute `original_sha256` from the preserved original, not from a thumbnail or converted derivative. Record all transformations in order as a JSON array and make the same geometry changes to the image and mask. A transformed image whose original hash matches any official MPDD/MVTec image is rejected even when the derivative hash differs.
5. Keep this holdout outside training, validation, historical test, and tuning directories and access controls. Do not copy the historical MPDD test images into the collection. Preserve a collection log or source attestation that supports the metadata; CSV assertions alone do not prove who collected a sample.
6. Have a designated reviewer inspect each referenced evidence file against collection source, date, original identity, and independence from official/training/tuning data. The reviewer records their approved identity and date and sets `evidence_review_status=accepted` only after that review. Until then keep it `pending`; rejected evidence remains blocking. Validate both files before calibration. Fix errors by correcting source records or metadata; never weaken the supervised gate to make a manifest pass.

Example intake commands (run from the project root; substitute the actual sample paths):

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath "D:\holdout\originals\sample_001.png"
```

Copy the resulting 64-hex digest and actual acquisition facts into the companion CSV. Then validate the pair:

```powershell
python scripts/validate_validation_manifest.py `
  --manifest "D:\holdout\manifest.csv" `
  --provenance-metadata "D:\holdout\provenance.csv" `
  --root "D:\holdout" `
  --dataset-config "configs/dataset.yaml" `
  --category bracket_black `
  --policy supervised
```

Supervised validation requires the official archive environment variables, an exact match between archive discovery and the checked-in inventory, and a provenance row for every manifest sample. It verifies the preserved original file hash, rejects duplicate original hashes or source/filename identities, rejects official-image hashes in either evaluation images or preserved originals, and checks the structured transformation digest chain. The public evaluation API accepts `threshold_method="f1"` only with a `ValidatedCalibrationInput` created by `create_validated_calibration_input(...)`; ordinary `DataLoader` objects and caller-supplied booleans/reports cannot authorize supervised calibration. The runner verifies the full preflight snapshot before inference and the dataset rechecks evaluation image/mask identity and content on access. CLI and benchmark entry points issue the same capability only after supervised preflight and do so before model loading or MLflow run creation. Re-encoded or otherwise altered copies whose true original is unavailable cannot be identified by exact SHA-256; independent collection records and source attestations remain necessary evidence. The holdout root must remain immutable between validation and evaluation: portable file APIs cannot prevent a malicious concurrent replacement in every interval between check and use.

## Threshold protocol

Candidate strategies are fixed before final test evaluation:

- Normal-only quantiles: 99%, 99.5%, and 99.9%, for image scores and pixel maps separately.
- Normal-only robust threshold: median plus a preregistered multiple of scaled MAD.
- Independent labeled validation: F1-selected thresholds and threshold/PR operating-point curves. A per-category threshold requires both normal and anomalous calibration examples for that category.

Every candidate's TP, FP, FN, TN, precision, recall, F1/Dice, and IoU is reported on calibration data. Test metrics are computed only after threshold selection and are reported for the locked choice; the test result is never fed back into tuning. If there is no agreed industrial recall floor or false-alarm budget, report the Pareto choices and do not declare one operating point universally best.

## Controlled run order

1. Reproduce and archive the historical PaDiM baseline configuration and its verified ResNet18 weight identity without changing the official test split.
2. Establish one bracket_black baseline per model. Run EfficientAD only after its teacher checkpoint and penalty data are available and fingerprinted.
3. Tune PaDiM in separate one-factor stages: map smoothing and image-score aggregation; feature dimension/reduction; covariance regularization; then resolution/backbone if the T4 memory preflight permits.
4. Tune PatchCore separately: patch stride, coreset ratio, memory size, then map smoothing/score aggregation.
5. Compare all locked candidates once on the official test. Expand to the remaining MPDD categories only after the bracket_black pipeline and artifacts pass review; MVTec is a separate dataset report.

Each invocation is limited to three model/category combinations unless `--allow-massive` is explicitly provided. A custom model config can be supplied for one model and one category with `--config`; generate tuning configs outside the checked-in DVC-managed `configs/` tree.

## Tracking and diagnostics

Runs are tagged `smoke_test`, `baseline`, `tuning`, or `final_benchmark`, and include the code revision (or source ZIP SHA-256), configuration and resource fingerprints, seed, threshold method/values, training-fit and inference durations, training/inference peak CUDA allocation, and image/pixel metrics. Calibration curves are calculated from calibration data. Test reports retain per-image IDs, image TP/FP/FN/TN status, and pixel confusion counts so false-positive and false-negative visualizations can be selected by outcome.

Do not store dataset samples, masks, credentials, or local source paths in Git. Keep checkpoints, prediction arrays, MLflow databases, and rendered diagnostics in the private experiment artifact store.
