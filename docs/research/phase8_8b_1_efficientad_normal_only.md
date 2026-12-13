# Phase 8.8B.1 — EfficientAD Normal-Only Training Enforcement

## Decision

**PASS** for the normal-only input enforcement change and its synthetic
regression coverage. A separate approval is still required before any real-data
training or benchmark. No real-data experiment is authorized by this phase.

## Root cause

`EfficientAD.fit()` accepted any object understood by `_get_images`; mappings
without labels, raw tensors, and tuple batches could enter Teacher statistics
and Student/Autoencoder optimization. The standard IndustrialDataModule
currently emits a binary `label`, but the model API did not enforce that
contract. ImageFolder penalty-loader labels are ImageNet class indices, not
industrial anomaly labels, so a generic interpretation of tuple labels would
be unsafe.

## Boundary and label contract

The model boundary is `EfficientAD.fit()` before Teacher checkpoint loading,
Teacher statistics, optimizer construction, or parameter updates.

The supported industrial training and internal calibration batch format is:

```python
{
    "image": Tensor[N, 3, H, W],
    "label": Tensor[N],  # integer dtype; 0=normal, 1=anomalous
    # Other project metadata such as mask/category/sample_id may be present.
}
```

Only label value `0` is accepted in training and in the validation loader used
for EfficientAD's internal map quantiles. Value `1` means anomalous and is
rejected. Labels must be one-dimensional, integer typed, and match the image
batch length. Boolean, floating point, missing, malformed, non-binary, or
conflicting alternate label fields are rejected. Tuple/list batches and
unlabeled image tensors are rejected for industrial samples because their
label semantics cannot be established safely.

The ImageFolder penalty loader is a separate input role: its class indices
remain accessible to `_get_images` for the penalty branch and are never passed
through the industrial anomaly-label validator.

## Implementation

`src/industrialguard/models/efficientad.py` now:

- Validates every industrial batch against the explicit mapping and label
  contract.
- Preflights both training and internal-calibration data before loading the
  Teacher or changing model state. Anomalous/mixed samples are rejected; none
  are silently discarded.
- Uses `IndustrialAnomalyDataset.records` as the earliest check for the
  standard project DataLoader. This inspects split roles without decoding
  images or consuming stochastic transforms. Actual batches are validated
  again when consumed.
- Preflights other supported re-iterable loaders by scanning all labels before
  model state or optimizer work. One-shot iterators fail closed because their
  labels cannot be checked and then replayed safely.
- Revalidates labels during Teacher-statistics accumulation and optimization.
- Rejects anomalous validation batches instead of skipping them during internal
  quantile calibration.
- Explicitly sets Teacher parameters to `requires_grad=False` at construction
  and after loading its checkpoint. The upstream Teacher remains in eval mode
  during fitting, and it remains excluded from the optimizer.

Validation or training data which are dynamically mutated between preflight
and consumption are outside the supported contract; each batch is rechecked,
but a custom mutable loader could fail after earlier successful optimizer
steps. The standard project dataset's record roles and labels are stable during
fit. Custom loaders should likewise keep membership and labels immutable for
the duration of fitting.

## Synthetic tests

Added `tests/test_efficientad_normal_only.py` covering:

- Normal-only batches accepted under the project label convention.
- Entirely anomalous, mixed, and anomalous later batches rejected.
- Missing, ambiguous, malformed, Boolean, floating, shape-mismatched, and
  non-binary labels rejected.
- Raw tensor and tuple industrial batches rejected; ImageFolder tuple labels
  remain distinct and are not mistaken for anomaly labels.
- Empty and one-shot loaders rejected.
- The actual `IndustrialAnomalyDataset` normal record contract remains
  compatible; a synthetic anomalous record is rejected before image decoding.
- Fit rejects before Teacher loading, and every state tensor remains unchanged
  after rejection.
- Teacher parameters have gradients disabled.

The existing `tests/test_models.py::test_efficientad_upstream_architecture_maps_on_cpu`
was also run; it uses synthetic random tensors and does not train.

Focused command:

```powershell
& '.\.venv\Scripts\python.exe' -m pytest tests\test_efficientad_normal_only.py tests\test_models.py::test_efficientad_upstream_architecture_maps_on_cpu -q
```

Result: **22 passed** (13 dependency deprecation warnings).

## Verification

| Check | Result |
|---|---|
| Full suite: `& '.\.venv\Scripts\python.exe' -m pytest -q` | **254 passed, 7 skipped**, 14 dependency deprecation warnings |
| Focused Ruff: `ruff check src\industrialguard\models\efficientad.py tests\test_efficientad_normal_only.py` | Passed |
| Repository Ruff: `ruff check src scripts tests` | 13 existing findings outside this change; none in the changed EfficientAD module or new tests |
| Formatting: `ruff format --check src scripts tests` | Passed; 57 files formatted |
| Mypy: `mypy src\industrialguard\models\efficientad.py` | Passed; 1 source file |
| `git diff --check` | Passed; Git printed existing LF/CRLF normalization warnings |

The 13 repository-wide Ruff findings are in `scripts/package_colab.py`,
`scripts/run_benchmark.py`, `scripts/train_model.py`'s unrelated PaDiM branch,
`src/industrialguard/mlops/artifact_export.py`,
`src/industrialguard/mlops/tracking.py`, and
`tests/test_evaluation_calibration.py`. They were not changed.

## Files changed

- Modified `src/industrialguard/models/efficientad.py`.
- Added `tests/test_efficientad_normal_only.py`.
- Added this report.

No model architecture, default hyperparameter, `.gitignore` rule, historical
result, checkpoint, or experiment artifact was changed.

## Git status and safety confirmation

The working tree was already dirty. Existing modifications and untracked files
were preserved. The only changes from this task are the three files listed
above. The staging index is empty; nothing was staged, committed, or pushed.

All validation used synthetic tensors and a temporary synthetic image fixture.
No real dataset, DVC, Google Drive, DagsHub, remote MLflow, credential,
training run, benchmark, or real-image evaluation was accessed or executed.
