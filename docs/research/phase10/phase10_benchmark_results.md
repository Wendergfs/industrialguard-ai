# Phase 10.3 — Benchmark Execution Record

## Outcome

**Outcome E — Execution blocked.** This is a structured blocker record, not a benchmark result. No real or synthetic model experiment was run to stand in for MPDD performance.

## Execution decision

The requested real-data tracks require an authorized sample scope. None is available:

- MPDD governance is `AUDIT_PENDING`, its license status is `UNVERIFIED`, and `authorized_usages` is empty.
- The MPDD archive environment variable is absent. The only local extracted cache is incomplete and unverified (eight `bracket_black/train/good` files only).
- The project VALIDATION role contains normal-only records derived from `train/good`; it has no defective labeled validation records or defect masks. The official README describes a mixed validation subset, but the local eligible inventory cannot identify it. The discrepancy is unresolved.
- Historical MPDD test records remain quarantined. They were not accessed.
- The current runtime is CPU-only. ResNet18 pretrained weights are not cached. EfficientAD's config has no Teacher checkpoint or ImageNet penalty directory. No weights were downloaded.

Because no image samples are both locally verified and authorized, the real image-level, localization, technical-performance, and normal-only exploratory tracks cannot be executed without bypassing governance or using an unverified cache. No training, model initialization, inference, calibration, evaluation, benchmark run, MLflow run, or artifact export occurred.

## Model comparison

| Model | Execution status | Dataset scope | Image metrics | Localization metrics | Median / P95 latency | Memory | Checkpoint size | Limitation |
|---|---|---|---|---|---|---|---|---|
| PaDiM | Not executed | None consumed | N/A | N/A | N/A | N/A | N/A | No authorized/verified data; configured pretrained ResNet18 weights are not cached |
| PatchCore | Not executed | None consumed | N/A | N/A | N/A | N/A | N/A | No authorized/verified data; configured pretrained ResNet18 weights are not cached |
| EfficientAD | Not executed | None consumed | N/A | N/A | N/A | N/A | N/A | No authorized/verified data; Teacher checkpoint and ImageNet penalty directory are unset |

N/A means not measured. No anomaly-detection or localization metric is claimed. Existing Phase 10 synthetic framework reports are software-contract tests, not evidence of MPDD performance.

## Available evidence and exact next action

The public MPDD README says its validation subset contains normal and anomalous samples and requests citation of the ICUMT 2021 MPDD paper. The repository root LICENSE is CC BY-NC-SA 4.0, but the README does not explicitly establish that the license applies to the external SharePoint archive. See `phase10_mpdd_validation_recovery.md` for the evidence and split-count reconciliation.

Before any run:

1. Obtain owner-reviewed clarification of license scope and academic non-commercial use.
2. Make the original archive available locally through the approved process; independently verify its SHA-256 and integrity. Do not substitute the current partial cache.
3. Resolve the official validation-versus-project `test`/quarantine naming discrepancy without reading quarantined records. If the official validation anomalies are classified as quarantined TEST locally, keep them excluded.
4. Bind a reviewed, disjoint manifest to the exact TRAIN and eligible validation bytes. Obtain explicit governance authorization for the precise operation and roles.
5. Make required pretrained resources available locally and verify their identities; do not permit automatic downloads. For EfficientAD, provide and verify the required Teacher/penalty resources under its documented contract.
6. Only after the above gates pass, run a separately approved, TEST-isolated benchmark and record actual sample counts, failures, hardware, configuration and metrics.

**Model selection: insufficient evidence.** No preferred anomaly detector is selected.
