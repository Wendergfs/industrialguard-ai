# Data authorization matrix

**As of 2026-12-14.** This matrix is for decision tracking; the runtime registries remain authoritative for execution.

| Dataset / scope | Recorded license evidence | Project use decision | Runtime status / uses | Exposure and quarantine | Required owner action | External input |
|---|---|---|---|---|---|---|
| MPDD archive and all categories | Official public repository has a root CC BY-NC-SA 4.0 `LICENSE`; README points to a VUT SharePoint download. Applicability to every file in the SharePoint ZIP and rights in third-party items are not conclusively bound to the local archive. | `PENDING`; owner academic/noncommercial statement is unsigned, identity-unverified, and not permission. | `AUDIT_PENDING`, license `UNVERIFIED`, `authorized_usages=[]`; current gate is NO-GO. | `bracket_black/test`: exposure unknown, quarantined. The Phase 10.8 / Phase 11 reports show historical official-test use across all six categories; test-coupled metrics/model choices are not independent final validation. Keep test scopes quarantined. | Owner reviews public-source and acquisition facts, project purpose, citation, outputs, and whether to request a scope clarification. Rights-holder request draft prepared; not sent. | Ask MPDD authors to confirm dataset-level license scope for the linked SharePoint archive, rights in all included items, and intended academic research/training/evaluation and sharing of results/weights/visualizations. |
| MVTec AD dataset | MVTec's official dataset page explicitly says the data are released under CC BY-NC-SA 4.0 and rules out commercial use. | `PENDING`; project context/use-output review outstanding. No claim that academic status alone clears every intended activity. | `AUDIT_PENDING`, `CC-BY-NC-SA-4.0-reported`, `authorized_usages=[]`; current gate is NO-GO. | `screw/test`: exposed, sample identities unavailable, whole split quarantined. `metal_nut/test`: exposure unknown and quarantined. | Owner/research lead documents institutional context, attribution, noncommercial purpose, data handling, and exact outputs planned. | Contact MVTec for clarification if model checkpoint/adaptation, transformed sample retention, or publication/portfolio visualization scope is uncertain. |
| Synthetic test fixtures | Generated in tests; no MPDD/MVTec content. | Not a dataset authorization path. | Existing synthetic-only authorization can be used for in-memory fixtures according to tests. | No official dataset records. | Keep test fixtures isolated and clearly synthetic. | None. |

## Operation matrix

| Operation | Required independent approval | Current state |
|---|---|---|
| MPDD/MVTec training | Dataset rights/use review; signed evidence; pinned Trust Root; exact TRAIN scope; gate `GO` | **Blocked** |
| Validation | Separate `validation` permission and exact normal sample scope | **Blocked** |
| Threshold calibration | Separate `calibration` permission; normal-only authorized samples; no TEST | **Blocked** |
| Development/benchmark evaluation | Separate `benchmark`/development role; known exposure; compatible rights | **Blocked** |
| Final evaluation | Separate sealed-holdout evidence and `final_evaluation` permission | **Blocked** |
| Commercial deployment or distribution | Explicit commercial rights beyond noncommercial licenses | **Blocked / not granted** |
| Raw archive/image redistribution | Separate rights-holder permission or clear applicable license rights, plus attribution/share-alike review | **Not approved** |

