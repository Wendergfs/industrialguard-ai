# Phase 9.1 — Dataset and License Audit

## Scope and evidence policy

This is a repository-evidence audit only. No MPDD/MVTec archive, raw image or mask was opened in Phase 9. Inventory numbers below are historical values from the checked-in Phase 1 audit report and summaries; they were not reverified. The Phase 8.6.5A.2 licensing report is used as prior evidence, not as a new legal review.

## Previously reported inventory

| Dataset | Images | Normal | Anomalous | Masks | Categories | Evidence |
|---|---:|---:|---:|---:|---:|---|
| MPDD | 1,346 | 1,064 | 282 | 282 | 6 | `reports/dataset_audit/dataset_audit_report.md`, `mpdd_summary.json` |
| MVTec AD | 5,354 | 4,096 | 1,258 | 1,258 | 15 | `reports/dataset_audit/dataset_audit_report.md`, `mvtec_summary.json` |

These counts do not establish sample independence, license suitability, or present-day archive integrity.

## MPDD

The project identifies the upstream project as `https://github.com/stepanje/MPDD`. Prior audit records describe six categories, normal/anomalous labels, and 282 masks. The repository evidence inspected for this phase contains no authoritative license grant or project-specific permitted-use assessment. Copyright ownership, redistribution rights, derivative-data rights, commercial rights, and the upstream license version therefore remain unresolved. No permission is inferred from public availability or academic use.

The historical `bracket_black` test split was used in the PaDiM benchmark. Sample-level identity is unresolved in the available evidence. Test use for every other MPDD category is not cleared by this review; absent sample-level exposure records mean `EXPOSURE_UNKNOWN` is the default.

## MVTec AD

Prior repository evidence identifies the upstream page as `https://www.mvtec.com/research-teaching/datasets/mvtec-ad` and reports a distributed archive notice of CC BY-NC-SA 4.0, with separate permission needed for commercial use. This is a report of existing documentation, not a fresh inspection of the archive or a legal opinion.

- **Research/education:** the reported notice is non-commercial. Project-specific compatibility and attribution obligations require review before approval.
- **Internal non-commercial experiments:** not automatically approved; dataset governance, exposure, and project-use review still apply.
- **Commercial deployment:** restricted under the reported notice unless the rights holder grants separate permission.
- **Redistribution/derivatives:** do not redistribute images, masks, or derived collections without an explicit rights review. Share-alike and attribution terms require review for any contemplated derivative/public distribution.

Prior project records state that local PaDiM and PatchCore smoke evaluations each accessed four MVTec `screw` test samples, but did not record their IDs. The entire `screw/test` split is quarantined. `metal_nut/test` remains quarantined because remote experiment history was unavailable and was not queried. This Phase 9 task made no remote query.

## Governance statuses and transitions

The registry uses `DISCOVERED`, `DOCUMENTED`, `AUDIT_PENDING`, `QUARANTINED`, `RESEARCH_APPROVED`, `BENCHMARK_APPROVED`, `COMMERCIAL_RESTRICTED`, and `REJECTED`. Evidence-backed transitions are monotone and reviewable:

1. `DISCOVERED` → `DOCUMENTED` requires source, version and license references.
2. `DOCUMENTED` → `AUDIT_PENDING` records the remaining integrity, provenance, usage-history and rights checks.
3. `AUDIT_PENDING` → `RESEARCH_APPROVED` requires a reviewed research-use decision, exact provenance, exposure clearance for the proposed roles, and a valid manifest.
4. `RESEARCH_APPROVED` → `BENCHMARK_APPROVED` additionally requires a locked protocol, split/fingerprint verification, and no active quarantine for selected records.
5. Any active state → `QUARANTINED` or `REJECTED` is permitted when evidence requires it. Release requires a separate evidence-linked review; a manifest or hash alone cannot release data.
6. Commercial rights are a separate legal decision. `COMMERCIAL_RESTRICTED` can only be lifted by explicit documented rights; none are inferred from `BENCHMARK_APPROVED`.

The current registry at `configs/governance/dataset_governance.json` records both datasets as `AUDIT_PENDING`. MVTec is additionally marked `COMMERCIAL_RESTRICTED`. Neither dataset is benchmark-approved.

## Recommended actions and limitations

- Obtain authoritative MPDD license/rights evidence and document intended uses.
- Have an authorized reviewer assess MVTec license compatibility for the intended research/publication and keep commercial use blocked absent separate permission.
- Resolve local and remote history only through a separately authorized review; this phase did not access remote services.
- Establish sample-level provenance and an independent holdout before any model selection.
- Do not interpret historical inventory checks as current file integrity evidence.

**Decision:** no dataset is approved for Phase 10 real-data benchmarking or commercial use on the evidence available here.
