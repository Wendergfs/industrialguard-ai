# Phase 8.6.4D — Independent development data readiness

## Status and scope

This document defines a preparation and acceptance process for a future
independent industrial anomaly-detection development set. No external data has
been acquired, registered, inspected, or evaluated. This is not approval to use
any candidate data. The historical MPDD benchmark and its checkpoint, metrics,
thresholds, and artifacts remain immutable.

The repository currently contains official MPDD and MVTec audit inventories.
They describe official `train` and `test` records; they are not an independent
development inventory. For `bracket_black`, the checked-in inventory contains
normal `train` records and normal/anomalous `test` records with masks for test
anomalies. The deterministic validation subset is sampled from normal training
records. No separately supplied independent labeled development manifest or
accepted collection evidence is present in the checked-in audit inventory.

The Phase 7 validation implementation already supports a six-column evaluation
CSV, companion provenance CSV, content hashing, image/mask checks, official
archive overlap checks, and a blocking supervised-calibration policy. It does
not currently define a versioned development-set registry format containing
all of the fields below. Keep the new registry format separate from that
existing API until an adapter is reviewed.

## Proposed layout

Keep data outside Git and outside the historical experiment export. A future
private intake root may use this layout:

```text
independent-dev-v1/
  dataset.json                 # dataset-level provenance and schema version
  manifest.csv                 # one record per sample
  evidence/                    # non-secret collection/review evidence
  originals/                   # immutable byte-preserved source images
  evaluation/                  # optional explicitly transformed images
  masks/                       # reviewed masks aligned to evaluation images
```

The root should be read-only after intake. The actual location must be supplied
by the data owner; it is not to be inferred from a machine-local path.

## Manifest schema v1

`dataset.json` declares `schema_name: "industrialguard.external-development"`
and `schema_version: "1.0"`. `manifest.csv` is UTF-8, has one header row, uses
comma-separated fields with RFC 4180 quoting, and has exactly one row per
unique `sample_id`. Empty values are represented as empty CSV cells; the
literal strings `null`, `unknown`, or `N/A` are not silently interpreted as
empty.

Required columns:

| Column | Meaning and validation |
|---|---|
| `sample_id` | Stable opaque identifier, unique within this manifest. No personal information. |
| `original_image_path` | Relative path to byte-preserved original. Must remain within the intake root. |
| `image_path` | Relative path consumed for development evaluation; equals the original path when no file transformation was made. |
| `mask_path` | Relative path to the binary mask, or empty for a normal record with no mask. |
| `image_sha256` | Lowercase SHA-256 of bytes at `image_path`. |
| `original_image_sha256` | Lowercase SHA-256 of the preserved original bytes. |
| `mask_sha256` | Lowercase SHA-256 of the mask, or empty only when no mask is supplied. |
| `category` | Category from the project taxonomy or an explicitly approved external taxonomy mapping. |
| `defect_class` | Reviewed defect type for anomalous samples; empty for normal samples. |
| `label` | `0` normal or `1` anomalous. No other values. |
| `original_width`, `original_height` | Decoded dimensions of the preserved original. Positive integers. |
| `mask_width`, `mask_height` | Decoded dimensions of source mask; empty only when mask is absent. |
| `evaluation_width`, `evaluation_height` | Decoded dimensions of `image_path`; must equal mask dimensions where a mask exists. |
| `source_dataset` | Source/study identifier matching dataset-level metadata; not an unverified claim of independence. |
| `collection_date` | ISO `YYYY-MM-DD`, or empty only if not known with reason recorded in `dataset.json`. |
| `annotation_status` | Controlled enum: `not_applicable`, `reviewed`, `adjudicated`, `rejected`. |
| `reviewer_id` | Organization-approved non-secret reviewer identifier, or empty while pending. |
| `provenance_status` | Controlled enum: `pending`, `accepted`, `rejected`. Only `accepted` records may enter a reviewed development set. |
| `transformation_history` | JSON array serialized in one CSV cell; `[]` only when evaluation image bytes equal original bytes. |
| `evidence_refs` | JSON array of relative, non-secret evidence paths with SHA-256 values; each reference stays inside the intake root. |

The dataset-level metadata must also contain `manifest_sha256`, computed over
the exact manifest bytes after it is finalized. Do not put credentials,
private URLs, personal filesystem paths, or sensitive supplier details in the
manifest or metadata. Restricted acquisition records can be held in the
controlled evidence store and referenced by non-secret IDs and hashes.

### Record rules

- Normal (`label=0`): `defect_class` is empty. `mask_path`, `mask_sha256`,
  `mask_width`, and `mask_height` may all be empty. If a normal mask is
  supplied, it must be readable and have zero positive pixels.
- Anomalous (`label=1`): `defect_class`, mask path/hash/dimensions, reviewed
  annotation status, and evidence are mandatory. The mask must be non-empty.
- Rejected or pending annotations/provenance are retained for audit but block
  acceptance and use. A status value is an assertion; it does not authenticate
  the reviewer or establish independence by itself.
- Originals are never overwritten by resizing, format conversion, annotation,
  or normalization. An evaluation derivative has a distinct path and a
  complete ordered transformation history linking original and output hashes.
- Image and mask geometry transformations must use the same crop, rotation,
  and spatial scale. Photometric image transformations do not apply to masks.

## Dataset-level provenance metadata

`dataset.json` v1 must record the following fields. Unknown facts remain
explicitly unknown and prevent acceptance wherever marked required.

| Field | Acceptance requirement |
|---|---|
| `dataset_id`, `schema_name`, `schema_version` | Stable ID and supported schema version. |
| `owner` / `source` | Organization or source identifier and accountable data owner. Required. |
| `collection_methodology` | How samples were selected and collected, including inclusion/exclusion criteria. Required. |
| `collection_period` | Actual dates or explicit unknown with a reason; never inferred from filenames. |
| `source_archive` | Archive identifier, format, byte size, and SHA-256 when intake came from an archive. If no archive exists, record the actual acquisition method. |
| `license` | License/permission reference and restrictions for storage, research, derivative creation, and publication. Required. |
| `acquisition_conditions` | Relevant camera/sensor, lighting, viewpoint, production context, and known domain limits; unknown values are marked as such. |
| `transformation_policy` | Allowed operations and software/version details; actual per-sample operations are in `transformation_history`. |
| `annotation_process` | Masking instructions, tool/version, annotator role, adjudication procedure, and mask value convention. Required for anomalies. |
| `human_review` | Evidence references, evidence hashes, reviewer IDs, review dates, decision, and reason. Required for acceptance. |
| `independence_assessment` | Evidence and result for non-overlap with MPDD/MVTec official data and project train/validation/tuning data. Required; may not be inferred from labels or directory names. |
| `manifest_sha256` | SHA-256 of finalized `manifest.csv`. Required. |

Do not store confidential acquisition records in the Git repository. Evidence
must be available to an authorized reviewer and immutable or versioned so the
recorded hash can be checked.

## Integrity, consistency, and overlap validation

The future validator must produce a structured report and return non-zero on
any blocking issue. It must fail closed: absent provenance, unverifiable
permissions, missing evidence, incomplete official inventories, or incomplete
overlap checks cannot produce an accepted status.

1. Parse strict UTF-8 CSV/JSON; reject malformed quoting, duplicate headers or
keys, extra/missing columns, malformed rows, unsupported versions, and empty
manifests.
2. Require relative paths. Resolve them under the intake root; reject traversal,
   absolute paths, symlink escapes, missing files, and non-files. Require the
   root and files to remain immutable throughout validation and use.
3. Stream SHA-256 for each original image, evaluation image, mask, evidence
   file, manifest, and source archive where available. Compare against every
   recorded digest; snapshot identity before/after hashing and revalidate before
   consumption.
4. Reject duplicate canonical paths, filesystem identities/hard links where
   supported, byte-identical image hashes, duplicate mask hashes when masks
   are expected to be unique, duplicate sample IDs, and repeated
   source-dataset/original-filename identities. Shared masks require an
   explicit reviewed exception; default policy rejects them.
5. Decode each image/mask and verify actual dimensions against manifest values.
   Verify original/evaluation dimensions and mask/evaluation geometry. Use
   streaming hashes; do not load entire file bytes merely to compare identity.
6. Compare image and original hashes with authoritative hashes from all
   available official MPDD and MVTec records, including train and test, and
   with project development/tuning inventories. Exact overlap is blocking.
   Inventory path equality alone is insufficient. Missing archive/hash
   coverage is blocking. Perceptual hashes may flag possible re-encodes for
   human review but cannot prove identity or independence.
7. Compare manifests to the dataset-level metadata, verify evidence hashes,
   sample references, category/source consistency, and the finalized manifest
   digest. Any unexplained mismatch blocks acceptance.
8. Report counts by category, label and annotation state; duplicate/overlap
   findings; hash coverage; and a canonical fingerprint. The fingerprint must
   sort records and fields, include content hashes and schema version, and
   document whether normalized relative paths are identity-bearing.

### Overlap limits

SHA-256 detects byte-identical copies regardless of path/name. It does not
detect crops, resizing, recompression, screenshots, or other derivatives when
the true original is missing. Transformation chains and preserved originals
help detect documented derivatives; source attestations and human review are
still required. Perceptual matching is only a review signal and must never
silently mark a record independent or duplicate.

## Annotation and spatial-resolution validation

- Accept only documented binary mask encodings (0/1 or 0/255). For RGB masks,
  channels must agree. For RGBA/LA, alpha semantics must be explicit and
  binary; transparent pixels are background. Reject intermediate values,
  unsupported modes, corrupt files, and mismatched dimensions.
- Normal samples with no mask are valid. A provided normal mask must be empty.
  An anomalous sample without a mask, with an empty mask, or with unreviewed
  annotation is blocking.
- Record positive-pixel count and area fraction at original and evaluation
  dimensions. Flag tiny regions under a predeclared area rule for review; do
  not silently drop them or relabel them.
- Measure mask retention after the exact benchmark image/mask preprocessing
  sizes using a non-model utility. If an anomalous mask becomes empty at a
  proposed evaluation resolution, block pixel-localization use at that
  resolution or require an explicitly approved handling plan. Do not alter
  production preprocessing as part of data registration.
- Store annotator/adjudicator status and evidence. Require independent second
  review for every anomalous mask before the dataset can be accepted.

## Smallest safe integration with current architecture

Keep the official MPDD/MVTec path unchanged: `IndustrialDataModule` reads the
checked-in audit inventory, creates train/normal-validation/official-test
splits, and delays official-test materialization until requested. Do not add an
external dataset to `configs/dataset.yaml` or to the Phase 8 benchmark
category defaults as part of registration.

After this specification is reviewed, the smallest implementation should be
an isolated `ExternalDevelopmentManifest` validator/loader in a new module and
CLI. It should produce a read-only dataset object for explicit development
evaluation, with no train loader and no threshold-calibration capability. Keep
the existing `ValidationManifestDataset` supervised-calibration capability
separate; do not reuse its `ValidatedCalibrationInput` as an authorization to
select model settings. Integration into benchmark orchestration should be a
later, separately reviewed change that requires an explicit development
manifest and cannot replace or mutate the official test split.

## GO / NO-GO acceptance gate

**GO for controlled development experiments only after all are true:**

- Dataset owner confirms authority, license, and permitted use.
- Provenance metadata and evidence are complete and independently reviewed.
- Every row and file passes strict schema, path, hash, image, mask, and
  annotation checks.
- Original/evaluation/mask overlap checks against authoritative official and
  project inventories complete with full hash coverage and no unexplained
  overlap.
- Labels and masks are adjudicated; defect masks remain non-empty and aligned
  under the preregistered evaluation preprocessing.
- Dataset fingerprint, split roles, candidate settings, metrics, and selection
  rules are preregistered. Fit, normal-only calibration, development selection,
  and official test are separate roles.
- A reviewer confirms the historical baseline/checkpoint/metrics/thresholds
  remain untouched and the official test remains sealed.

**NO-GO** if any provenance is absent or unreviewed, permissions are unclear,
hash coverage is incomplete, any unexplained duplicate/overlap exists, masks
are invalid, or roles cannot be separated. A GO permits development-set
experiments only; it does not authorize a final official-test evaluation.

## Current decision

**NO-GO.** No external dataset was acquired or registered in this phase. The
existing official audit inventories and normal-only split are not a substitute
for the independent labeled development set and evidence required above. Wait
for review of this design and for actual owner-supplied provenance before
implementing the registry adapter or accepting data.
