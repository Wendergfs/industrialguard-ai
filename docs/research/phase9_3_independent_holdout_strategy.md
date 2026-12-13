# Phase 9.3 — Independent Holdout Strategy and Readiness

## Current readiness

Status: **`NO_HOLDOUT`**. Repository evidence does not establish an independently collected, labeled, locally registered industrial holdout. The official MPDD/MVTec test splits are not substitutes: relevant splits are exposed or unresolved and quarantined. MVTec being a different dataset from MPDD does not prove independence from prior project use.

## Collection and governance plan

Collect a future external set only under a documented owner/source, permitted-use decision, collection methodology, sampling frame, acquisition period, and immutable intake process. Preserve byte-identical originals read-only. Keep controlled acquisition documents outside Git; record non-sensitive evidence IDs and hashes in the manifest. Never label synthetic or staged images as real production defects.

Record grouping variables that can induce correlation: physical part, lot/batch, production line, acquisition session, camera, supplier/source and time window. The split unit is the highest-level grouping that prevents correlated capture conditions or repeated views from crossing roles. Select the grouping unit from documented acquisition practice before splitting; image-level random splits are not acceptable where group identity is available.

Assign distinct roles:

- `TRAIN`: normal-only fit data.
- `VALIDATION`: development diagnostics/model selection under a predeclared protocol.
- `CALIBRATION`: normal-only threshold selection, isolated from development-test and sealed holdout.
- `DEVELOPMENT_TEST`: labeled development outcomes for model selection only.
- `SEALED_HOLDOUT`: single final evaluation after model/configuration/threshold policy is frozen.
- `QUARANTINED`: unavailable for any experiment until evidence-backed release.

Role assignment is group-disjoint, fingerprinted and immutable after review. Any role change creates a new manifest version and decision record; old evidence is retained.

## Annotation and quality assurance

For anomalous images, store a binary pixel mask aligned to the evaluation image, defect class, annotation procedure/tool version, annotator role, review status and evidence reference. Require independent review/adjudication for accepted holdout masks. Normal samples have no defect mask or, if a mask is retained, it must be empty and explicitly documented. Preserve source resolution/dimensions and every transformation as an ordered hash-linked history. Review small-defect visibility after resizing, but do not alter masks to improve model metrics.

## Sealing and access control

An accountable data steward controls the sealed data and sample-key mapping. Model developers receive only approved development roles. A separate evaluator receives a frozen model/configuration/checkpoint digest, protocol version, threshold source and evaluation command. Evaluation access is logged with requester, reviewer, timestamp, manifest/split fingerprints and output digest. Do not return per-sample test labels for iterative tuning. After a final evaluation, mark the holdout consumed; repeated evaluation requires a documented reason and is disclosed as repeated access.

## State transitions and release criteria

`NO_HOLDOUT` → `HOLDOUT_PLANNED` → `HOLDOUT_COLLECTED_UNVERIFIED` → `HOLDOUT_VERIFIED` → `HOLDOUT_SEALED` → `HOLDOUT_RELEASED_FOR_FINAL_EVALUATION`.

Each transition requires evidence: actual collection and rights for COLLECTED; hashes, provenance, annotation QA, exact overlap checks and group split verification for VERIFIED; independent custodian/access controls and frozen membership for SEALED; a locked protocol, frozen model artifacts and explicit reviewer approval for RELEASED. Planning is not collection; collection is not verification; verification is not sealing.

**Decision:** NO-GO for real-data benchmarking. No holdout was created or collected in this phase.
