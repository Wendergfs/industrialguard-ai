# Phase 9.8B — Adversarial Coverage Matrix

## Objective and method

This matrix maps attacks named in the Phase 9.8 prompt to actual synthetic tests and the production boundary they exercise. `COVERED` means a deterministic regression test reaches that boundary. Similar helper coverage is not treated as end-to-end coverage. All test inputs are temporary or in-memory synthetic fixtures.

## Coverage matrix

| Attack group / scenario | Production boundary and test evidence | Status |
|---|---|---|
| Manifest fingerprint/schema mutation, duplicate identities, split/role/category mismatch | `validate_governance_manifest`; `tests/test_dataset_governance.py`, `tests/test_validation_manifest.py` | COVERED |
| Dataset version substitution in signed payload | Signature verifier binding tests; DataModule manifest version scope | PARTIALLY_COVERED |
| Sample ID/provenance spoofing and row mismatch | `authorize_execution`, `ValidationManifestDataset`; manifest/provenance tests | COVERED |
| Changed manifest after authorization | `ExecutionAuthorization.verify_current`; DataModule integration test | COVERED |
| Extra/missing archive member and wrong inventory membership | `IndustrialDataModule.setup`; synthetic ZIP/TAR tests | COVERED |
| Archive path traversal | `ArchiveReader` and cache path validation; archive safety tests | COVERED |
| Symlink escape at every dataset adapter boundary | Validation evidence symlink tests exist; dataset adapter TOCTOU replacement coverage incomplete | PARTIALLY_COVERED |
| Content replacement before consumption; image/mask mismatch | Exact consumed bytes checked against manifest hashes; synthetic cache tamper and mask tests | COVERED |
| Archive mutation during member extraction/read | Archive signature rediscovery and source identity checks exist; concurrent replacement is not forced deterministically in every reader path | PARTIALLY_COVERED |
| Quarantine, unknown exposure, role leakage, missing license/use approval | Readiness gate and registry tests in `test_dataset_governance.py` | COVERED |
| Protocol superseded after authorization | Registry snapshot invalidation tested; standalone explicit protocol-version mutation attack is not separately enumerated | PARTIALLY_COVERED |
| Evidence status spoof, tampered document, remote unverified reference | Evidence verifier and governance authorization tests | COVERED |
| Invalid signature, payload tamper, unknown/revoked/expired key, wrong purpose, trust-root pin change | `tests/test_governance_signatures.py`; signed evidence used by synthetic DataModule fixture | COVERED |
| Trust-root replacement without approved update | Out-of-band canonical digest pin enforced; pin mismatch regression | COVERED |
| Direct DataModule/dataset/model fit/evaluation without authorization | Actual Python boundary tests in data, model, runner suites | COVERED |
| Direct benchmark invocation without governance authorization | CLI rejection tests cover benchmark preflight; signed CLI trust parameters added | PARTIALLY_COVERED |
| Direct calibration without validated input/context | Calibration runner and manifest tests | COVERED |
| Boolean/environment bypass | APIs accept a typed validator capability, not a boolean; no bypass variable exists. Full adversarial environment matrix not implemented | PARTIALLY_COVERED |
| Authorization reused for another dataset/category/operation | Manifest/category/usage checks and signed payload bindings; exhaustive cross-product matrix absent | PARTIALLY_COVERED |
| Trust key revoked after authorization | Trust registry path and canonical pin are revalidated on capability use; test covers registry signature rejection, not a running multi-worker revocation race | PARTIALLY_COVERED |
| Duplicate JSON keys, malformed JSON, non-finite serialization, wrong signature schema | Strict signature JSON parser and schema checks | COVERED |
| Cross-platform canonicalization | UTF-8/sorted compact JSON deterministic tests; not run on multiple operating systems | PARTIALLY_COVERED |
| Test-only synthetic authorization imported by production/Colab | Fixture now lives under `tests/`; notebook structural test asserts no fixture import | COVERED |

## Remaining gaps

The broad 9.8 matrix is not fully closed. Concurrency/race attacks around archive replacement, symlink replacement at every adapter, every direct benchmark/calibration call permutation, actual Colab execution, cross-platform test execution, and signed-registry lifecycle operations in a deployment environment remain open. The project cannot claim a complete production security boundary against hostile Python code in-process.

## Exact focused commands and results

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_governance_signatures.py tests/test_governance_enforcement.py tests/test_torch_data_pipeline.py tests/test_governance_colab_notebook.py
```

At final verification, the expanded governance, package, and cross-model synthetic command passed **62 tests with 15 warnings**. The full suite passed **408 tests, 7 skipped, 14 warnings**. This does not close the matrix's explicitly partial race, symlink-adapter, CLI permutation, and cross-platform cases; see the gaps above.

**Verdict: CONDITIONAL PASS.** Critical core checks have meaningful tests, while several named race, platform, and end-to-end combinations remain partially covered.
