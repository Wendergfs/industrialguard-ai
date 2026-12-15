# Phase 8.6.5A.2 — Local and remote usage history

## Remote history

No DagsHub request was made. In the execution process, the variables
`INDUSTRIALGUARD_MLFLOW_BACKEND`, `MLFLOW_TRACKING_URI`,
`MLFLOW_TRACKING_USERNAME`, and `MLFLOW_TRACKING_PASSWORD` were all absent.
Therefore remote runs, timestamps, tags, parameters, dataset identifiers, and
test-data access remain **unverified**. No authentication was attempted and no
experiment or run was created.

## Confirmed local MVTec activity

Two local smoke evaluations for MVTec `screw` are present:

| Model | Fit normals | Validation normals | Test images evaluated | Test normal/anomalous | Threshold source | Result |
|---|---:|---:|---:|---:|---|---|
| PaDiM | 4 | 4 | 4 | 1 / 3 | normal validation, q=0.995 | `reports/model_development/results/padim/mvtec/screw.json` |
| PatchCore | 4 | 4 | 4 | 1 / 3 | normal validation, q=0.995 | `reports/model_development/results/patchcore/mvtec/screw.json` |

The test labels and masks were used to produce these historical evaluation
metrics. They were not reported as threshold inputs. For PaDiM, the recorded
image AUROC/AP are 0.0/0.63889 and pixel AUROC/AP/AUPRO are
0.36133/0.0035724/0.23961. For PatchCore they are 1.0/1.0 and
0.45880/0.0029248/0.07321. These are capped smoke results and are not valid
category benchmark estimates.

The result JSONs contain four per-category test rows but omit per-image rows
and sample IDs. Checkpoint metadata confirms the small fit/validation counts,
seed 42, random (non-pretrained) ResNet18 configuration, and validation-only
threshold source. It does not record exact membership or an immutable source
revision. No reliable evidence identifies which four `screw` test records were
scored; category counts or ordering are not used to guess them.

No local MVTec `metal_nut` checkpoint or result was found in the scoped
checkpoint, result, and run directories. The read-only local MLflow database
contains one finished run, `a7d42052de1a4013ab5c5bf95bead285`, in
`IndustrialGuard-Phase4-Benchmark`, named
`operational-verification-synthetic`; it has no MVTec dataset/model/category
metadata. Its existence does not establish remote or MVTec benchmark history.

## Quarantine decision

- Every official `screw` test record remains `quarantined_prior_evaluation`.
- Every official `metal_nut` test record remains
  `quarantined_remote_history_unverified` until remote history is inspected.
- The existing split manifest is unchanged. Its proposed development/sealed
  assignments are planning metadata only and do not authorize access or use.
- Training and normal-calibration roles remain disjoint. Historical smoke
  use of four fit and four calibration samples is documented, but those sample
  IDs are not stored in the old results. This means the exact previously used
  normal subset also cannot be recovered with reliable historical evidence.

The normal train/calibration split can be regenerated from the unchanged
inventory and the recorded deterministic seed, but that is a reconstruction
under current code, not proof of the exact historical rows.
