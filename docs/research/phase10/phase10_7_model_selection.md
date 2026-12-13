# Phase 10.7 — Governance-aware selection

`ModelSelectionPolicy` configures minimization/maximization objectives and hard minimum constraints. `select_models` verifies that compared rows share dataset ID/split/fingerprint/designation and the same image/pixel calibration protocol, quantile and sample identity fingerprint. It rejects incomparable rows rather than silently ranking them. Missing objective metrics make a candidate ineligible. Pareto domination is deterministic; optional weighted scores require declared objective weights.

All current Phase 10 rows are synthetic, so the decision is always `NO_REAL_DATA_SELECTION`. The output may label `BEST_ON_SYNTHETIC_VALIDATION`, but that is not a real-world winner, production candidate, or production approval. No synthetic result can satisfy Phase 9 authorization or quarantine requirements.
