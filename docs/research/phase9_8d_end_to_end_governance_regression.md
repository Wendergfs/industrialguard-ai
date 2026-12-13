# Phase 9.8D — End-to-End Governance Regression

## Objective

Check that local and Colab-oriented execution share the same validator, evidence signature verification, scoped authorization issuer, DataModule binding, and execution guards.

## Canonical flow

1. Load manifest, governance registry, quarantine registry, and evidence records.
2. Validate schema, fingerprints, category/role membership, exposure, quarantine, license/use and protocol state.
3. Verify local evidence bytes; where policy requires it, verify signed evidence against an out-of-band-pinned trust-root registry.
4. Issue category- and operation-scoped `ExecutionAuthorization`.
5. Revalidate manifest/policy/quarantine/evidence/trust-registry snapshots before use.
6. Compare archive discovery and inventory to authorized manifest membership; materialize only authorized splits.
7. Hash exact image/mask bytes consumed by the dataset.
8. Require the same authorization and train/validation split binding at model fit; require authorization in evaluation and calibration boundaries.
9. Record a deterministic decision trace and evaluation/provenance metadata.

## Tested paths

- Synthetic ZIP and TAR.XZ discovery, inventory, signed evidence authorization, protected `IndustrialDataModule` setup, train loader consumption, deferred test loader, exact-byte tamper rejection, stale manifest/quarantine/evidence rejection.
- Missing/tampered evidence signatures rejected through the actual authorization issuer.
- Direct model fit/evaluation without a capability rejected before model execution.
- PaDiM/PatchCore/EfficientAD synthetic fit/predict/checkpoint/evaluation compatibility tests remain in the project suite.
- Notebook structural regression confirms the same `authorize_targets()` issuer precedes DataModule and GPU initialization and that the resulting capability is passed to the module.

The notebook itself was not executed because its Colab services and approved data are intentionally unavailable. No test claims a remote execution result.

## Exact commands and results

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_governance_signatures.py tests/test_governance_enforcement.py tests/test_torch_data_pipeline.py tests/test_governance_colab_notebook.py tests/test_cross_model_synthetic_integration.py
.\.venv\Scripts\python.exe -m pytest -q
```

Final focused governance/package/cross-model synthetic checks: **62 passed, 15 warnings**. Final full suite: **408 passed, 7 skipped, 14 warnings**. Mypy succeeded on 48 source files. Whole-tree Ruff and format checks retain the pre-existing issues itemized in `phase9_8_governance_final_report.md`.

## Limitations and verdict

An end-to-end synthetic local data path exists and checks that signed evidence is required when registry policy says so. The checked-in datasets remain NO-GO, so no production workflow can be authorized. The full attack cross-product, runtime Colab execution, distributed revocation propagation, and multi-process authorization transport remain unverified. No model algorithm, prediction, threshold, or historical result was altered intentionally.

**Verdict: CONDITIONAL PASS for local synthetic integration; no real-data readiness implied.**
