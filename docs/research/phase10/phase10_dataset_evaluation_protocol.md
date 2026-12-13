# Phase 10.2 — Dataset Evaluation Protocol and Readiness

**Decision: NO-GO for real-data model selection or evaluation.** The repository contains normal-only training/validation scope and official dataset inventories, but no authorized, labeled development/evaluation split that can be used under the current governance and test-quarantine restrictions.

This report is based on repository metadata, configuration, source conventions, and existing reports only. No image or mask contents, checkpoints, or official TEST records were opened. No experiment was run.

## 1. Dataset candidates and categories

`configs/dataset.yaml` declares two datasets:

| Dataset | Configured categories | Configured source |
|---|---|---|
| MPDD | `bracket_black`, `bracket_brown`, `bracket_white`, `connector`, `metal_plate`, `tubes` | Archive path supplied by `INDUSTRIALGUARD_MPDD_ARCHIVE` |
| MVTec AD | `bottle`, `cable`, `capsule`, `carpet`, `grid`, `hazelnut`, `leather`, `metal_nut`, `pill`, `screw`, `tile`, `toothbrush`, `transistor`, `wood`, `zipper` | Archive path supplied by `INDUSTRIALGUARD_MVTEC_ARCHIVE` |

`configs/benchmark.yaml` prioritizes MPDD's six categories and MVTec `screw` and `metal_nut` for the earlier benchmark plan. These are configured candidates, not evidence that the data are approved for this Phase 10 evaluation.

Dataset audit inventory files are present as `reports/dataset_audit/mpdd_inventory.csv` and `reports/dataset_audit/mvtec_inventory.csv`, with corresponding audit summaries. Their existence establishes that inventory artifacts were produced; it does not establish that any split is authorized for model selection. This task did not inspect TEST rows or derive TEST membership from those files.

## 2. Split, label, mask, and inventory status

### MPDD

The Phase 12 scope projection and the Phase 11.4 governance report document one exact `bracket_black` normal-only scope:

| Role | Count | Declared source/label | Masks | Use established by the artifacts |
|---|---:|---|---|---|
| TRAIN | 260 | `bracket_black/train/good`, normal (`label=0`) | None | Proposed normal fitting scope; not currently authorized by governance |
| VALIDATION | 29 | `bracket_black/train/good`, normal (`label=0`) | None | Proposed normal-only fit/diagnostic validation scope; not an anomaly development set |
| CALIBRATION | 0 in the current manifest, per Phase 11.4 | No records assigned | None | No threshold calibration scope is established |
| Official test / quarantined | Not accessed in this audit | Not eligible for this task | Not inspected | Excluded; remains quarantined |

The 260/29 role assignments are disjoint in the draft scope. The Phase 12 report says their identities and hashes are declared by the draft manifest, but the archive was unavailable in that preflight and the archive-to-record binding was not verified there. The MPDD governance configuration currently reports `AUDIT_PENDING`, `license_status=UNVERIFIED`, and an empty `authorized_usages` list. The registry and quarantine configuration state that historical test exposure is unresolved and quarantined. Therefore the draft scope is not an authorization and cannot be used as a real-data benchmark input.

The existing normal validation records can, if separately authorized and archive-bound, support descriptive normal-score or normal-only threshold-stability analysis. They contain no defective examples or defect masks, so they cannot support image-level anomaly detection metrics, pixel-level localization metrics, or supervised model selection.

### MVTec AD

The project configuration and dataset discovery code follow the conventional category/train/test/ground-truth organization. The discovery implementation classifies normal training images and test anomalies and pairs anomaly masks by the dataset's path conventions (`src/industrialguard/data/discovery.py`). This describes implemented discovery behavior; it is not evidence that a particular record is approved or that an annotation is valid.

No MVTec TRAIN/VALIDATION development scope with authorization for this task was identified. The governance configuration reports `AUDIT_PENDING` and an empty `authorized_usages` list. The quarantine registry records confirmed exposure of four official test samples in prior local smoke evaluations, with exact IDs unavailable, and unresolved remote-history exposure. It quarantines the MVTec test split. This report did not inspect those samples or test records. Consequently, neither `screw` nor `metal_nut` has an eligible evaluation scope here. The presence of conventional anomaly labels and `ground_truth` mask pairing in the loader does not override quarantine or supply independent development data.

## 3. Image-level and pixel-level evaluation availability

| Evaluation level | Authorized labeled development data found? | Decision |
|---|---|---|
| Image-level (normal and defective examples with reliable labels) | No. The documented MPDD scope is normal-only. MVTec official test data are quarantined, and no separately approved labeled dev split was found. | **Unavailable** |
| Pixel-level localization (defective examples with valid defect masks) | No eligible anomalous development records and masks were established. Normal-only MPDD records have no defect masks. | **Unavailable** |
| Normal-only score diagnostics | A draft MPDD `bracket_black` set of 29 normal VALIDATION records is documented, but archive binding and governance authorization are not established. | **Not currently executable as real-data work** |

Generated foreground masks or visualizations are not defect ground truth. They must not be substituted for human/dataset defect masks in pixel metrics.

## 4. Data access and governance restrictions

- MPDD remains pending audit/licence review with no authorized usage recorded.
- MVTec remains pending governance review with no authorized usage recorded; its test split is quarantined due to known and unresolved exposure history.
- The historical MPDD test split is also quarantined. No MPDD or MVTec TEST content was accessed for this report.
- The Phase 10 benchmark configuration's `test_split: official and unchanged` and the existing Phase 8 benchmark runner are not an authorization to read TEST. This Phase 10 dataset protocol must not invoke a runner that materializes an official test loader.
- No archive integrity or current archive-to-inventory binding is established by this audit. Inventory files and manifest declarations alone do not prove the bytes currently available at a configured archive path.

## 5. Recommended protocol when eligible data become available

1. **Authorize and bind the source first.** Resolve dataset-specific license/use status and approve the exact source, archive fingerprint, inventory fingerprint, and sample manifest. Verify file hashes against the source before any image decode. Fail closed on unknown, quarantined, or mismatched records.
2. **Keep roles disjoint and explicit.** Assign exact sample IDs and content hashes to TRAIN, normal-only CALIBRATION, labeled DEVELOPMENT, and sealed FINAL_EVALUATION. Reject any ID, canonical path, or content hash crossing roles. A CSV partition label alone is not proof of role.
3. **Fit only on authorized normal TRAIN samples.** Do not include defective examples in the normal-only fit path. Keep model-specific training and preprocessing fixed and recorded.
4. **Select thresholds only from a designated normal-only CALIBRATION scope.** Freeze the threshold method and quantile before development-label analysis. Do not optimize thresholds against anomalous development labels or final evaluation labels.
5. **Use labeled DEVELOPMENT for model/configuration selection only after authorization.** Compare the same samples, categories, preprocessing, and metric definitions across PaDiM, PatchCore, and EfficientAD. Use image metrics only when trustworthy image labels exist; compute pixel metrics only for samples with validated defect masks. Record unavailable metrics as unavailable rather than synthesizing masks.
6. **Lock the protocol before final evaluation.** Freeze model configuration, threshold rule, selected model, and analysis plan before opening a separately authorized sealed evaluation collection. No official quarantined TEST split is implicitly eligible.
7. **Report each evidence class separately.** Distinguish normal-score diagnostics, image-level anomaly detection, pixel-level localization, and qualitative visualization. Do not present normal-only scores or synthetic benchmark results as defect-detection performance.

## 6. Missing requirements and decision gate

The following are all required before a real-data Phase 10 comparison can proceed:

- A dataset/category with explicit governance/use approval for the stated research purpose.
- Verified archive and inventory fingerprints bound to the exact consumed sample bytes.
- A non-quarantined, labeled development set containing normal and defective samples for image-level metrics.
- Valid, provenance-backed defect masks for any pixel-level claims.
- Disjoint, explicit TRAIN, normal-only CALIBRATION, DEVELOPMENT, and sealed evaluation membership, with overlap checks by IDs and content hashes.
- A real-data runner that consumes only the authorized roles and cannot materialize official TEST data as part of this workflow.
- Resolved historical exposure for any candidate development/evaluation records.

**GO/NO-GO: NO-GO.** No candidate currently meets the authorization, label, provenance, and test-isolation requirements for a real-data PaDiM/PatchCore/EfficientAD benchmark. The available MPDD normal-only draft scope is not a labeled anomaly development set, and MVTec's conventional labeled test data remain quarantined. Do not substitute either official TEST split or infer authorization from configuration, loader support, or inventory presence.

## 7. Evidence inspected

- `configs/dataset.yaml`
- `configs/benchmark.yaml`
- `configs/governance/dataset_governance.json` (status/authorization fields only)
- `configs/governance/quarantine_registry.json` (status/reason fields only)
- `configs/experimental/phase12_mpdd_bracket_black_scope.json` (normal TRAIN/VALIDATION scope projection; no test membership opened)
- `configs/models/padim.yaml`, `configs/models/patchcore.yaml`, `configs/models/efficientad.yaml`
- `src/industrialguard/data/discovery.py` (path and label/mask discovery conventions)
- `docs/research/phase10/phase10_final_report.md`
- `docs/research/phase10/phase10_colab_execution_readiness.md`
- `reports/experiments/phase11/phase11_4_governance_readiness_report.md`
- `reports/experiments/phase12/phase12_first_real_experiment_report.md`
- Inventory artifact filenames under `reports/dataset_audit/`; no TEST inventory rows were inspected.

No source code, model configuration, notebook, manifest, governance status, inventory, checkpoint, or dataset was modified.
