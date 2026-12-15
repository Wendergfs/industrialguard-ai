# Phase 9.8C — Colab Governance Migration

## Objective and audit

The existing notebook previously constructed `IndustrialDataModule` directly after an archive inventory check, without a Phase 9 runtime authorization. Its CUDA compatibility probe also preceded actual manifest-to-archive binding. The notebook's benchmark and Drive-export switches were already opt-in; the pretrained-weight preflight had downloads enabled by default.

## Migration

`notebooks/colab/03_phase8_padim_mpdd_bracket_black.ipynb` now points to `industrialguard_colab_phase98.zip`. After package install and before dataset materialization, the notebook reads the governance manifest and public trust-root registry from the Drive governance layout, reads the owner-provisioned registry SHA-256 pin from Colab Secrets, and obtains its scope only through `authorize_targets()` from `industrialguard.data.governance_enforcement`. It calls `verify_current()` and passes the returned capability to `IndustrialDataModule`. The normal benchmark CLI receives the same manifest, trust-root path, and pin. The archive/inventory/data binding cell runs before the GPU compatibility probe.

Expected external operator layout (not created or accessed in this phase):

```text
MyDrive/IndustrialGuardAI/
  artifacts/industrialguard_colab_phase98.zip
  governance/manifests/mpdd.json
  governance/trust_roots.json
  governance/evidence/<reviewed-evidence-files>
```

The public canonical trust registry SHA-256 is provisioned as the Colab Secret `INDUSTRIALGUARD_TRUST_ROOT_REGISTRY_SHA256`; it is a trust pin, not a private credential. The private signing key is never placed in Colab or Drive. A separate authorized signing service or owner-controlled offline signing process is required.

The Colab pip cell now installs the optional `cryptography>=41.0` governance dependency. `RUN_BENCHMARK`, `EXPORT_TO_DRIVE`, `USE_DAGSHUB_MLFLOW`, and `ALLOW_WEIGHT_DOWNLOAD` remain `False`. No test-only fixture import, manual capability constructor, or approval bypass was added.

## Validation and operational behavior

Static notebook tests parse JSON, compile code-cell source without executing it, assert authorization precedes both DataModule setup and GPU allocation, verify the capability is passed, reject test-fixture imports, and check disabled defaults. The checked-in registry currently says both MPDD and MVTec are unapproved, lacks signed evidence, and keeps usage authorization empty. Therefore the gate is expected to stop; this is the intended fail-closed behavior, not a notebook defect.

No Colab runtime, Drive, DVC, DagsHub, dataset, training, evaluation, or benchmark was accessed. Before operator use, rebuild/upload the versioned package and provision a reviewed manifest, signed evidence set, trust-root registry, out-of-band pin, approved license/use record, and dataset policy. The existing Colab Secret mechanism is only read; no secret values are printed.

## Files and command

Modified the Colab notebook, `scripts/train_model.py`, `scripts/evaluate_model.py`, `scripts/run_benchmark.py`, `scripts/inspect_data_batch.py`, `scripts/validate_dataset_governance.py`, and `governance_enforcement.py` to pass trust-root pins consistently.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_governance_colab_notebook.py tests/test_colab_package.py
```

**Verdict: CONDITIONAL PASS for static/synthetic migration.** Remote Colab has not been executed and no production data approval exists.
