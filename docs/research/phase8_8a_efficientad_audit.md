# Phase 8.8A — EfficientAD Implementation and Experiment Readiness Audit

## Executive summary

**Overall decision: NO-GO for EfficientAD experiment readiness.** The Anomalib
adapter is wired through the project and its synthetic map-shape smoke test
passes. However, `EfficientAD.fit()` does not enforce normal-only training at
the model boundary, its inherited checkpoint loader silently permits an
inference smoothing mismatch, map-quantile edge cases are not guarded, and the
required Teacher and penalty resources are unset. There is no local EfficientAD
checkpoint or result. This audit authorizes no real-data experiment.

Readiness is split by concern below. No model, configuration, checkpoint, or
historical result was changed. The only file created in this task is this
audit report.

## Dependency versions and integration

Project declarations in `pyproject.toml`:

- Base: `torch>=2.2`.
- Optional `models`: `torchvision>=0.25.0`, `anomalib>=2.7.0,<3`.
- Optional `evaluation`: NumPy, scikit-learn, SciPy.

Installed in the active project Python environment at audit time:

- Anomalib **2.7.0**.
- PyTorch **2.14.0**.
- Torchvision **0.29.2**.

`pip check` reports an existing unrelated environment conflict:
`asyncssh 2.24.1` requires `cryptography>=48.0.1`, while `cryptography 43.0.3`
is installed. This is not an identified EfficientAD dependency conflict, but
the environment is not globally dependency-consistent.

The adapter imports `anomalib.models.image.efficient_ad.torch_model` lazily
(`src/industrialguard/models/efficientad.py:55–64`). In the inspected Anomalib
2.7.0 source, `EfficientAdModel` provides small and medium Teacher/Student
Patch Description Networks and an Autoencoder. It sets `teacher.eval()` on
construction and computes Teacher features under `torch.no_grad()`. The local
adapter also calls `teacher.eval()` before every training step and excludes
Teacher parameters from the Adam parameter list (`efficientad.py:190–197,
225–230`). Thus the current upstream loss path does not backpropagate into or
optimize Teacher parameters. It does not explicitly call
`teacher.requires_grad_(False)`, so freezing depends on continuing to use
these no-grad paths and optimizer membership.

## Architecture and data flow

1. `EfficientAD.__init__` constructs Anomalib's model with the selected size,
   configured Teacher channels, `padding=False`, and `pad_maps=True`
   (`efficientad.py:72–77`). The default small model has 384 Teacher channels;
   Student output width is twice that in Anomalib 2.7.0, with one half for
   Teacher matching and one for Student/Autoencoder consistency.
2. The project DataModule and `split_manager.create_splits` make train and
   validation records from official training normals; the splitter rejects
   non-normal train records. Train transforms are RGB, bilinear resize and
   ImageNet normalization; validation transforms are deterministic.
3. The adapter reverses ImageNet normalization to raw `[0,1]` RGB before
   feeding Anomalib. The ImageNet penalty loader uses `ImageFolder`, resizes to
   twice the requested resolution, applies random grayscale and center crop,
   then returns unnormalized tensors (`scripts/train_model.py:37–60`).
4. Teacher channel mean and population standard deviation are computed from
   train-loader Teacher activations in double precision. Variance is clamped
   to `1e-12` before square root (`efficientad.py:123–143`).
5. Anomalib's training forward returns three loss components: Student–Teacher
   hard-example discrepancy plus ImageNet penalty, Teacher–Autoencoder
   reconstruction discrepancy, and Autoencoder–Student consistency. The
   adapter sums these and optimizes Student and Autoencoder using Adam with
   configured learning rate and weight decay (`efficientad.py:192–197,
   227–239`; inspected upstream `torch_model.py`). The default maximum is
   70,000 steps and effective benchmark batch size is one.
6. The adapter calibrates internal Student–Teacher and Student–Autoencoder map
   quantiles from validation maps, then inference normalizes both maps,
   averages them equally, applies Gaussian smoothing, and takes the map maximum
   as image score (`efficientad.py:145–166, 248–258`).

The existing CPU architecture test observes both component maps at
`256x256`, with finite values. It exercises synthetic random tensors only.

## Training correctness and reproducibility

### Normal-only guarantee

**Critical gap:** the standard DataModule's split construction is normal-only,
but `EfficientAD.fit()` and `_set_teacher_statistics()` do not inspect the
`label` field of training batches. A caller can pass anomalous samples and the
model will use them both for Teacher statistics and Student/Autoencoder
optimization. The model boundary therefore does not uphold the stated normal-
only fitting contract. Require labeled batches to be all-normal, or require
an explicit trusted normal-only loader contract and validate it at the
boundary.

Internal validation-map calibration skips an entire batch when its available
labels contain any non-normal sample (`efficientad.py:148–154`). This avoids
consuming anomalous pixels from mixed labeled batches but can discard normal
members of those batches. If labels are absent, the adapter cannot establish
normality and accepts all maps. The benchmark DataModule supplies normal-only
validation, but the model API does not prove that for arbitrary callers.

External evaluator thresholds are distinct from internal map quantiles. The
project default is `normal_quantile` at q=0.995; `select_threshold` selects
from validation normals only (`evaluation/metrics.py:144–164`). Phase 8
benchmark CLI choices are `normal_quantile` and `mad`, not F1. The inspected
path does not use anomalous validation labels to select either threshold.

### Gradients, losses, and steps

- Teacher operations in upstream 2.7.0 are under `no_grad`, Teacher is in eval
  mode, and the optimizer explicitly contains only Student and Autoencoder.
- Student and Autoencoder share one Adam optimizer and learning-rate/weight-
  decay pair. Each step consumes one industrial normal batch and one penalty
  batch. Iterators restart on exhaustion; empty iterables fail.
- The adapter checks the summed loss for finiteness but stores only the total
  loss in an in-memory `training_losses` list. It does not persist or log the
  three component values or the list.
- `seed_everything` seeds Python, NumPy, CPU/CUDA PyTorch, and deterministic
  cuDNN settings. The IndustrialDataModule uses a seeded DataLoader generator
  and worker seeding. The penalty ImageFolder loader shuffles and has random
  transforms; it relies on the global seed and PyTorch worker seeding rather
  than an explicit generator/worker initializer. Reproducibility is tied to
  execution order, library versions, and device kernels; deterministic
  algorithms are not globally required.

## Calibration and inference risks

Internal map quantiles use flattened normal validation maps at q=0.90 and
q=0.995. The Anomalib normalization is affine in the range
`q_995 - q_90` and is not clamped. No check verifies that maps/quantiles are
finite or that the upper quantile exceeds the lower one. Constant or otherwise
degenerate validation maps can therefore produce a zero denominator; NaNs can
propagate through the normalized map, Gaussian smoothing, and image maximum.
Empty validation maps are rejected, but non-finite and degenerate calibration
values are not.

There is no adapter-level assertion that predictions/maps are finite or have
the expected shape. Gaussian smoothing uses the common postprocessor. The
synthetic map test verifies output size and finiteness for ordinary random
inputs, not degenerate quantiles, empty spatial inputs, or non-finite inputs.

## Checkpoint and artifact behavior

EfficientAD uses `BaseAnomalyModel.save_checkpoint/load_state` with model
metadata, `state_dict`, and `extra`; no EfficientAD-specific schema/version is
defined (`src/industrialguard/models/base.py:49–103`). The state contains
Teacher, Student, Autoencoder, `mean_std`, and quantile parameters, so it is an
inference checkpoint, not a resumable training checkpoint: optimizer state,
completed steps, RNG state, and loss history are absent.

The base loader checks model identity when present, selected configuration
fields (`model_size`, `teacher_out_channels`, resolution and dataset/category),
state tensor shapes, and then loads the state dict. It does not compare
`smoothing_sigma`, learning parameters, the `implementation` identifier, or
Anomalib version. Since `smoothing_sigma` affects predictions, a checkpoint
can load under a different smoothing setting without an error. This is a
confirmed inference-configuration mismatch risk. A changed Anomalib version
may fail by state keys/shapes, but same-shaped state is not version-gated.

Checkpoint metadata stores only a boolean indicating that a Teacher checkpoint
path was supplied; it deliberately omits the path and does not store the
source checkpoint SHA-256. The benchmark runner separately hashes the Teacher
checkpoint and sorted penalty files and attaches those fingerprints to run
metadata (`scripts/run_benchmark.py:276–362, 914–919`). It also records
Anomalib in package-version/environment metadata. Those runtime fingerprints
are not embedded in standalone training metadata/checkpoints, and the penalty
manifest hash does not document dataset license, source, acquisition, or
transformation methodology.

Missing Teacher resources fail clearly during fitting (`efficientad.py:102–105`)
and benchmark preflight checks both required resources before run creation
(`run_benchmark.py:668–682`). A malformed Teacher file or incompatible state
ultimately fails in `torch.load` or strict module loading, but the adapter does
not wrap those errors with a specific checkpoint-format explanation.

## Diagnostics and observability

There are no EfficientAD-specific diagnostics in the adapter. The following
are absent from local training metadata and model output:

- Per-component loss histories (only total loss exists transiently).
- Teacher statistics summaries and validation quantile values.
- Separate Student–Teacher, Student–Autoencoder, and combined map summaries.
- EfficientAD per-image component scores/maps.
- Anomalib version in checkpoint metadata and standalone train metadata.
- Teacher checkpoint SHA in the model checkpoint/standalone train metadata.
- Penalty image source/provenance and transformation fingerprint in the model
  checkpoint/train metadata.

The benchmark runner records environment package versions, source/config
fingerprints, Teacher SHA and penalty file-manifest SHA when paths are supplied.
The shared evaluator can record combined per-image scores/outcomes and
diagnostic visualizations; it does not expose EfficientAD's two component
maps. Evaluation records latency/FPS and CUDA peak allocation when available;
CPU peak memory is not measured. Training records peak CUDA allocation when
available and duration, but no CPU memory metric.

## Tests and local artifacts

Existing EfficientAD test coverage is limited to
`tests/test_models.py::test_efficientad_upstream_architecture_maps_on_cpu`.
It passed (**1 passed**) against installed Anomalib 2.7.0. It checks finite
256x256 component maps and that fitting without a penalty loader is rejected
before training. It does not train, load real data, or validate checkpoint
round-trip, gradients, normal-only enforcement, three loss components,
quantile edge cases, or prediction numerical failures. The generic model
checkpoint round-trip test is parameterized for PaDiM and PatchCore only.

Local inventory (filenames and small training metadata only; no checkpoint
tensor contents or data archives opened):

- Checkpoint and `training_metadata.json` exist for PaDiM and PatchCore on MPDD
  `bracket_black` and MVTec `screw`.
- No local EfficientAD checkpoint, training metadata, or result was found in
  the scoped `checkpoints/` and `reports/experiments/` paths.
- The four local PaDiM/PatchCore metadata files each record 4 training and 4
  validation samples and threshold source `normal validation quantile`; these
  files do not identify an EfficientAD run.
- Existing Phase 8.6.5A.2 local history report confirms previous PaDiM and
  PatchCore MVTec `screw` smoke evaluations each scored four official test
  images, but sample identities were not preserved. The same report says
  remote MVTec history was not queried and remains unknown. These are local
  records only; no remote query was made for this audit.

## Readiness matrix

| Area | Status | Basis |
|---|---|---|
| Implementation correctness | **NO-GO** | Training boundary does not reject anomalous batches; map quantile degeneracy/non-finite values are not guarded. |
| Synthetic test coverage | **LIMITED** | One Anomalib architecture/map smoke test passes; no loss/gradient/checkpoint/quantile edge regression coverage. |
| Teacher checkpoint readiness | **BLOCKED** | Config sets `teacher_checkpoint: null`; no local EfficientAD checkpoint/source file was found. |
| Penalty dataset readiness | **BLOCKED** | Config sets `imagenet_penalty_dir: null`; no local source/provenance or authorized directory is configured. |
| Reproducibility readiness | **CONDITIONAL** | Global/DataLoader seeding exists; checkpoint omits Anomalib version, Teacher identity, optimizer/RNG state and training steps. Benchmark records some resource fingerprints separately. |
| Diagnostics readiness | **NO-GO** | Component losses, calibration stats/maps and model-specific per-image diagnostics are not persisted. |
| MPDD experiment readiness | **NO-GO** | Required resources are unset; training normal-only boundary and calibration/checkpoint safeguards need closure. No MPDD data were accessed. |
| MVTec experiment readiness | **NO-GO** | Same implementation/resource blockers; MVTec `screw` test membership is quarantined after prior smoke evaluation, and `metal_nut` remote history remains unverified. |

## Prioritized remediation plan

1. Enforce labeled normal-only input at the EfficientAD fit boundary before
   Teacher statistics or optimization; define behavior for unlabeled loaders.
2. Validate finite/non-empty component maps and finite ordered quantiles
   (`q_upper > q_lower`) before committing calibration buffers; add tests for
   constant, empty, NaN and infinite fixtures.
3. Add EfficientAD-specific checkpoint validation/version metadata, including
   Anomalib version, inference-affecting settings (especially smoothing),
   Teacher weight fingerprint, and fitted calibration state. Keep optimizer
   resumability explicitly separate from inference-checkpoint support.
4. Add synthetic tests for individual loss components/gradient routing,
   Teacher immutability, fit-boundary labels, calibration isolation, and
   checkpoint round-trip/mismatch behavior.
5. Persist compact training observability: total and component losses,
   Teacher statistics and map quantiles, resource fingerprints, step count,
   effective preprocessing, and dependency versions. Add opt-in per-image
   component map summaries without serializing tensors by default.
6. Before any MVTec use, resolve prior-history gates without remote access
   assumptions and preserve the established screw quarantine. Before any
   dataset experiment, supply approved Teacher and penalty resources with
   source/license/provenance metadata and validate their fingerprints.

## Files inspected

- `src/industrialguard/models/efficientad.py`
- `src/industrialguard/models/base.py`
- `src/industrialguard/models/postprocessing.py`
- `src/industrialguard/data/data_module.py`
- `src/industrialguard/data/split_manager.py`
- `src/industrialguard/data/transforms.py`
- `src/industrialguard/evaluation/metrics.py`
- `src/industrialguard/evaluation/runner.py`
- `src/industrialguard/mlops/reproducibility.py`
- `src/industrialguard/mlops/tracking.py`
- `scripts/train_model.py`
- `scripts/evaluate_model.py`
- `scripts/run_benchmark.py`
- `configs/models/efficientad.yaml`
- `configs/benchmark.yaml`
- `configs/experiment.yaml`
- `pyproject.toml`
- `tests/test_models.py`
- `reports/research/phase8_6_5a2/local_remote_history_report.md`
- `reports/research/phase8_6_5a2/final_gate_report.md`
- Local checkpoint/result filename inventory and the four PaDiM/PatchCore
  `training_metadata.json` files.
- Installed Anomalib 2.7.0 EfficientAD `torch_model.py` source for API and
  gradient-path review.

## Git state and safety boundary

The repository was already dirty before this audit. Existing modified and
untracked work was preserved. No source/config/test/history file was changed;
this report is the only new file. The staging index remained empty; no commit
or push occurred.

No MPDD/MVTec archive, image, mask, DVC, Google Drive, DagsHub, remote MLflow,
or credential was accessed. No checkpoint tensor contents were opened. No
training, evaluation, benchmark, or calibration was run. The one existing
EfficientAD test used synthetic random CPU tensors only.
