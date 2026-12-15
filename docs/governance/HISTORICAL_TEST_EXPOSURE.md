# Historical TEST exposure and evaluation policy

## Confirmed project history

This document preserves the existing record; it does not alter metrics, predictions, thresholds, checkpoints, or run outputs.

| Record | Evidence | Consequence |
|---|---|---|
| Phase 8 PaDiM `bracket_black` | Historical export/report contains 79 official test images (32 normal, 47 anomalous) and test metrics; the Phase 8.6.1/8.6.3 diagnostics were derived from that completed evaluation. | Metrics are historical test results. The 18 representative cases are diagnostic, not a new evaluation set. Do not retune from them. |
| Phase 10.8 MPDD | `docs/research/phase10/phase10_full_benchmark_report.md` records the 13 Dec 2026 run `phase10-8-20261213T150230Z-707415a8`, PaDiM and PatchCore across all six MPDD categories, and official TEST use for comparison and requested model selection. It explicitly says this is not an independent post-selection estimate. | All six MPDD official test category splits are historically exposed for model comparison. Preserve the reported metrics as exploratory/test-coupled; do not describe them as independent validation. |
| Phase 11 exploratory comparison | `reports/experiments/phase11/phase11_final_report.md` records run `phase11-exploratory-20261213T170312Z`, 458 official MPDD TEST samples across six categories, including model/fusion analyses. | Preserve outputs; do not reuse the same test data for model selection or claim final unbiased performance. |
| MVTec screw smoke tests | `reports/research/phase8_6_5a2/local_remote_history_report.md` and `quarantine_decisions.json` record PaDiM and PatchCore each evaluated four official test samples, but exact IDs cannot be established. | Quarantine the entire `screw/test` split; never infer identities from order/count. |
| MVTec metal_nut | Same audit found no local usage but remote MLflow history was unavailable. | Exposure remains unknown; keep all `metal_nut/test` quarantined. |

Earlier status documents may say no experiment had yet run; those were accurate at their respective dates but are superseded by later Phase 10.8/Phase 11 records. Preserve both documents and interpret them chronologically.

## Future evaluation policy

1. Official test records remain excluded from train, model/threshold selection, calibration, and development diagnostics.
2. Do not recover identities through guessed ordering or category totals. Use only reliable sample-level logs and hashes.
3. Historical TEST metrics remain fixed historical results. Do not overwrite or relabel them as validation metrics.
4. A future final evaluation requires a genuinely sealed, authorized holdout with provenance and sample-level hashes, a locked model/configuration, and a scope-specific authorization decision.
5. Until an independent holdout exists, no claim of an unbiased post-selection test performance is made.

