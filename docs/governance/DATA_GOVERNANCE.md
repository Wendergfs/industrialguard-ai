# IndustrialGuard AI data governance

**Review date:** 2026-12-14  
**Decision:** `NO-GO` for new real-data training, calibration, benchmark, or evaluation.

## Purpose and authority

This documentation records rights evidence, provenance, exposure, and the project decision process. The enforcement source remains `configs/governance/dataset_governance.json`, its adjacent `quarantine_registry.json`, the dataset manifest, and the signed runtime gate in `industrialguard.data.governance` / `industrialguard.data.governance_enforcement`. The new `authorization_evidence_registry.json` is an owner-review ledger only; it is not consumed by runtime authorization and cannot grant access.

Do not infer permission from a status string, project-owner declaration, checksum, signature, or successful software gate alone. A checksum binds bytes; a valid Ed25519 signature authenticates the signer and signed bytes. Neither proves that a claim is true, that the signer owns the data, or that a license covers all archive contents.

## Current dataset state

| Dataset | Owner-review status | Runtime status | Authorized uses | Restricted scopes |
|---|---|---|---|---|
| MPDD | `PENDING` | `AUDIT_PENDING`; license `UNVERIFIED`; research `AUDIT_PENDING` | None | All official TEST is not cleared; `bracket_black/test` is explicitly quarantined with exposure unknown. Other MPDD test exposure was used historically across categories; preserve all those results as TEST-coupled. |
| MVTec AD | `PENDING` | `AUDIT_PENDING`; license `CC-BY-NC-SA-4.0-reported`; research `AUDIT_PENDING` | None | `screw/test` is quarantined with confirmed exposure but unknown sample IDs; `metal_nut/test` is quarantined with exposure unknown. |

The current production registry has no `authorized_usages` for either dataset. Do not change it to approved to make a test or experiment pass. The Phase 11 owner Trust Root candidate is inactive and unapproved; the separate status snapshot claiming that no candidate exists is stale but preserved. No independent trust-registry pin is recorded. Never inspect or publish private-key material.

The repository currently has gated production CLI paths and separate historical experiment-specific scopes. `train_model.py`, `evaluate_model.py`, `run_benchmark.py`, and `Phase10Runner` call the signed readiness/authorization gate before model or data work. `BaseAnomalyModel` rejects ordinary real-data fitting without an issued capability. However, Phase 10.8/Phase 11 exploratory runners and Phase 12 use owner-acceptance or scope-only paths, and `scripts/calibrate_phase11_models.py` reads the historical normal calibration scope without invoking the production authorization gate. These are not legal dataset authorization. They remain a software enforcement gap: do not invoke them for new real-data operations while this NO-GO is in force. A separately reviewed code change is needed to route them through `authorize_targets()` or block their real-data execution. The software gate is an application boundary, not a sandbox against arbitrary code in the same Python process.

## Controlled status vocabulary

The owner-review ledger uses `PENDING`, `UNDER_REVIEW`, `PERMISSION_REQUESTED`, `AUTHORIZED`, `REJECTED`, `EXPIRED`, and `QUARANTINED`. `AUTHORIZED` is permitted only after the specific intended uses are evidenced and reviewed. Runtime states use the existing Phase 9/9.7 vocabulary and are not silently translated from this ledger. A dataset may have a license-level noncommercial grant documented while project authorization remains `PENDING`.

## Decision procedure

For each exact dataset, category, sample role, and operation:

1. Identify the source, archive bytes, inventory, owner, license scope, acquisition chain, and any third-party content.
2. Record source evidence separately from owner declarations. Record uncertainty instead of filling unknown fields.
3. Bind local evidence files by relative path and SHA-256; independently review authorship and substance. A remote URL is not fetched by the runtime evidence verifier.
4. Obtain a named reviewer decision and any necessary rights-holder response. Do not sign until the trust root and its pin are approved through the existing process.
5. Keep official TEST and historically exposed records quarantined unless sample-level release evidence is reviewed.
6. Lock an operation-specific protocol and exact sample IDs. Training, validation, calibration, benchmark/development evaluation, final evaluation, and commercial use require separate scopes.
7. Run the existing readiness and capability gate for precisely that scope. A decision other than `GO` blocks execution.

## Non-commercial boundary

The project owner previously declared academic/noncommercial intent. That statement is owner-declared, unsigned, and not a legal opinion or dataset-owner permission. Reassess if the project is sponsored, compensated, commercially directed, deployed, or distributed. Do not redistribute raw images or archives. Model weights, transformed data, visualizations, and publication sharing require the license-specific review documented in `MVTEC_LICENSE_REVIEW.md` and `MPDD_PERMISSION_REQUEST.md`.

## Source records

- Existing production gate: `src/industrialguard/data/governance.py`, `src/industrialguard/data/governance_enforcement.py`, `src/industrialguard/data/governance_signatures.py`.
- Production registries: `configs/governance/dataset_governance.json`, `configs/governance/quarantine_registry.json`.
- Dataset evidence and historical decisions: `reports/experiments/phase11/` and `reports/research/phase8_6_5a1/`, `reports/research/phase8_6_5a2/`.
- This phase's non-authoritative ledger: `docs/governance/authorization_evidence_registry.json`.

