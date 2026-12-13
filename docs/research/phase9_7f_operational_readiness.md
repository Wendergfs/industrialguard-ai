# Phase 9.7F — Operational Readiness and Adapter Guide

## Architecture and failure handling

Protected flow: manifest and registry files → structural/fingerprint/readiness validation → local evidence integrity verification → category-scoped `ExecutionAuthorization` → archive-name/inventory membership equality → manifest role assignment → cached file hash checks → same-byte hash check and decode → model/evaluation boundary.

Governance file or archive signature changes invalidate the capability. Missing data, malformed evidence, unknown status, quarantine, unapproved purpose, role drift, or hash mismatch fail closed with a `PermissionError` or structured `NO_GO` report. The private test capability is for synthetic in-memory fixtures only; it is not a production dataset approval.

## Adding a dataset adapter

An adapter must accept `ExecutionAuthorization`, match dataset/version/category and exact manifest sample membership, resolve only logical relative references within its declared root, bind every consumed image/mask byte to manifest SHA-256, compare pairing/label/split/role, verify current policy/quarantine/evidence snapshots, and reject unlisted/missing/changed files. It must not construct authorization from a boolean, environment variable, or manifest alone. Add tests at the adapter's real production boundary before registration.

## Local commands

```powershell
python scripts/validate_dataset_governance.py validate --manifest <manifest.json>
python scripts/validate_dataset_governance.py gate --manifest <manifest.json> --registry <dataset_governance.json> --category <category> --usage training
python -m pytest tests/test_dataset_governance.py tests/test_governance_enforcement.py tests/test_torch_data_pipeline.py tests/test_validation_manifest.py -q
```

The `gate` command includes evidence-aware runtime authorization and returns nonzero for a non-GO result. It performs no network access. Inspect `execution_authorization` decision trace for an authorized synthetic fixture; do not add secrets or personal local paths to evidence metadata. The quarantine registry is loaded beside the governance registry. Remote evidence references remain unverified.

## Compatibility

Phase 7 validation remains an additional calibration gate; Phase 8.9 evaluation metadata and diagnostics are unchanged; model checkpoint state dictionaries and inference formulas are unchanged. Existing direct Colab notebook DataModule construction must be migrated to explicit manifest/evidence authorization before it can run. Current dataset approval decisions remain none/NO-GO.

## Remaining operational requirements

An owner-managed trusted evidence signing/review model, approved governance records, adapter support for any independent external holdout root, complete adversarial end-to-end coverage, and a separate authorization-aware Colab setup are required before real-data workflows are ready.
