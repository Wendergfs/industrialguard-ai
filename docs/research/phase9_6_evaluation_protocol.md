# Phase 9.6 — Evaluation Protocol Lock

## Protocol identity and state

- Protocol ID/version: `industrialguard-phase10-evaluation`, `1.0`.
- Protocol status: **LOCKED as a design; BLOCKED for real-data execution**.
- Benchmark scope: PaDiM, PatchCore, EfficientAD; image anomaly detection, pixel localization where supported, and operational resource reporting.
- A locked protocol is not an execution authorization. The Phase 9 readiness gate must return GO for the exact dataset/category/roles and all independent approvals must be present before the state can become EXECUTABLE.

## Dataset eligibility

Current MPDD and MVTec dataset registry entries are AUDIT_PENDING. MVTec is reported under CC BY-NC-SA 4.0 and commercial use is restricted absent separate permission. MPDD project-specific license evidence is unresolved. MVTec `screw/test`, `metal_nut/test`, and MPDD `bracket_black/test` remain quarantined; all other test identities are unknown unless explicitly cleared. No real dataset/category is currently eligible. The external independent holdout status is `NO_HOLDOUT`.

## Split and threshold policy

Training uses only normal TRAIN records. Validation and internal model choice use their explicitly assigned development roles. Threshold calibration uses only a separate normal-only CALIBRATION role; threshold source, method, scope, quantile/parameters and resulting values are recorded separately for image and pixel levels. DEVELOPMENT_TEST labels may inform predeclared development model selection, never threshold selection. SEALED_HOLDOUT is unavailable to developers and used only once after model, checkpoint, configuration and thresholds are frozen. Any overlap in identity/hash/group across roles blocks the run.

## Metrics and semantics

Positive means anomalous image or defective pixel. AUROC and Average Precision consume continuous scores/maps and binary labels; higher is better. Image precision/recall/F1 and confusion matrix use the frozen image threshold. Pixel precision/recall/F1/Dice/IoU use the frozen pixel threshold and masks aligned to anomaly maps. AUPRO is reported only when the implementation supports it and valid region masks are available. Undefined class-dependent metrics are null with a reason, never zero-filled. Missing masks exclude pixel metrics only when the protocol explicitly permits that sample/role; anomalous evaluation records without valid masks block pixel evaluation. Report per-category metrics and dataset-specific macro means; do not pool incompatible categories or datasets.

Operational metrics include latency protocol (warm-up count, timed iterations, synchronization), throughput, peak device memory when available, checkpoint size, device/hardware, and preprocessing inclusion. CPU memory unsupported by the measurement API is null. Lower latency/memory is generally preferable subject to detection/localization requirements.

## Model selection

Do not select a model from one scalar. Report detection AUROC/AP, localization AUROC/AP/AUPRO and overlap at a predeclared normal-only operating point, small-defect sensitivity on authorized development labels, false-positive behavior, stability across seeds/groups, latency, throughput, memory and model size. Apply a pre-registered minimum-operational constraint first; among eligible candidates use a declared primary development metric and deterministic tie-break order, with all trade-offs reported. No historical quarantined test metric can select a winner. Numerical acceptance limits must be reviewed and filled before data access; none are invented here.

## Reproducibility and report record

Each run records source commit and dirty state, dataset/version/license decision, canonical manifest and split fingerprints, model/checkpoint metadata, evaluation contract version, threshold source and values, random seeds, framework versions, hardware/device, exact command, timestamp and experiment identity. Missing values remain null. Secrets, credentials and private acquisition paths are excluded. Export report includes sample counts by role, excluded/quarantined counts, errors/warnings, metrics with undefined reasons, and reviewer/evaluation authorization references.

## State transitions

`DRAFT` → `REVIEWED` → `LOCKED` → `EXECUTABLE`; any blocker yields `BLOCKED`, and superseded protocol versions become `SUPERSEDED`. Executable requires a GO from the governance gate, licensed use approval, verified data binding, no quarantine, a sealed eligible holdout when final testing is requested, and explicit protocol-owner approval.

**Status:** version 1.0 is locked for future design use and blocked for real-data execution. No training, calibration, evaluation or benchmark is authorized by this document.
