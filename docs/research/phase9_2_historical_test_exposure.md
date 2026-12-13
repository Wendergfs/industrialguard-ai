# Phase 9.2 — Historical Test Exposure

## Evidence inspected

This report uses only existing local audit reports, evaluation metadata and the prior Phase 8.6.5A.2 history report. No archive, raw data, remote MLflow, DagsHub, DVC, Drive, or other external service was accessed.

## Exposure classification

The machine-readable source of current decisions is `configs/governance/quarantine_registry.json`. Classification is sample-scoped when identities are known; otherwise it applies at the smallest defensible category/split scope. Unknown exposure is blocking and is never treated as unseen.

| Dataset/category/split | Classification | Quarantine | Evidence and reason |
|---|---|---|---|
| MPDD `bracket_black` / test | `EXPOSURE_UNKNOWN` | Entire category test split | Historical PaDiM test evaluation exists; available evidence does not establish exact member IDs. |
| MVTec `screw` / test | `EXPOSED_CONFIRMED` | Entire category test split | Prior local PaDiM and PatchCore smoke evaluations each accessed four test images (1 normal, 3 anomalous); IDs were not persisted. |
| MVTec `metal_nut` / test | `EXPOSURE_UNKNOWN` | Entire category test split | No local result in the scoped prior audit, but remote run history was unavailable and not queried. |
| Other official test records | `EXPOSURE_UNKNOWN` by default | Blocked until sample-level clearance | Absence of a record in the local report is not evidence of non-use. |

The Phase 8.6.5A.1 MVTec split CSV and its fingerprint remain planning evidence. The previously reported fingerprint is `9783e4f5e1bf8a2431ee4e65558e71ba8b6c842dafdfdd1d1275f0e7981f2636`; it is not an exposure release or independent-test approval.

## Registry fields and release policy

Each quarantine entry stores dataset/category/split, optional sample ID, scope, exposure state, reason, relative evidence references, unknown exposure time, resolution status, and a null release justification. Unknown sample IDs remain null. No attempt is made to infer them from ordering, counts, filenames, or category distribution.

Release requires reliable sample-level historical records or an independently reviewed resolution that establishes exact membership, plus a reviewer, date, evidence reference, and justification. A confirmed exposed record cannot be relabeled unseen. If identities cannot be localized, the category/split quarantine remains.

Remote run history is unresolved. Resolving it requires a future explicitly authorized, read-only remote-history review; credentials must never be pasted into project artifacts. No remote request was made in Phase 9.

**Decision:** all listed quarantine decisions remain active. The registry is machine-readable, but it does not itself establish historical facts beyond the referenced local reports.
