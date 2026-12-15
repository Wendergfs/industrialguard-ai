# Data Authorization Gate

## Existing enforcement

The project already has a fail-closed governance implementation:

- `src/industrialguard/data/governance.py`: strict manifest validation, canonical fingerprints, role/split and leakage checks, current registry/status/quarantine policy, exact target/sample-scope readiness.
- `src/industrialguard/data/governance_enforcement.py`: local evidence byte-integrity checks, signature/trust-root verification, issued `ExecutionAuthorization` capabilities, expiry/current-state checks and sample/batch verification.
- `src/industrialguard/data/governance_signatures.py`: Ed25519 signed-envelope and trust-root validation.
- `scripts/validate_dataset_governance.py`: metadata validation and explicit gate CLI.
- `scripts/train_model.py`, `scripts/evaluate_model.py`, `scripts/run_benchmark.py`: fail before model/data or MLflow operations if the relevant gate rejects.
- `BaseAnomalyModel._require_training_authorization`: refuses ordinary file-backed model fitting absent an issued training capability; synthetic in-memory fixtures have a separate test-only path.
- `src/industrialguard/benchmarking/phase10_runner.py`: creates separate role-scoped authorization capabilities before dataset discovery.

Tests already cover signed synthetic success, pending/unapproved use, missing license/evidence, invalid evidence hashes, expired signatures/trust roots, prohibited usage, quarantine/exposure, TEST-role restrictions, direct model fit without authorization, CLI preflight ordering, and synthetic-only use.

## Important boundary/remaining caveat

Legacy exploratory code contains additional owner-scoped mechanisms: `src/industrialguard/experiments/phase12_runner.py` requires an explicit owner risk-acceptance flag and validates an archive/scope permit; `src/industrialguard/benchmarking/phase10_execution.py` and `scripts/run_phase11_exploratory_comparison.py` require owner-exploratory-use flags and issue their own scopes; `scripts/calibrate_phase11_models.py` reuses historical Phase 10 artifacts and normal calibration samples. These paths bind some archive/sample identities, but owner acceptance is not license permission and these permits/paths are not equivalent to the signed Phase 9 `ExecutionAuthorization`. **They are not centrally blocked by the production registry today. Do not invoke them for new real-data operations under the current NO-GO decision.** Before future use, either bind them to existing `authorize_targets()` capabilities at the data/model boundary or disable their real-data path; do not delete historical outputs or weaken the gate. This is a remaining software enforcement gap, not a documentation-only authorization.

The gate is an application-layer boundary. Arbitrary code executing in the same Python process can monkeypatch or bypass Python controls; this is not a process sandbox. Operational isolation, access control and audit logs remain necessary.

## Required preflight sequence for any future operation

1. Choose one dataset, category, usage, and exact sample-ID set. Confirm the intended use is within the reviewed rights scope.
2. Validate manifest schema, fingerprints, role membership and disjointness. Validate local evidence byte hashes and signed envelopes under the reviewed trust root and independent registry pin.
3. Load both production dataset and quarantine registries; missing/malformed registry or evidence blocks.
4. Call the existing pure readiness check for each required operation scope; only `GO` is acceptable.
5. Call `authorize_targets()` for the same manifest, category, usage and sample IDs; do not pass a caller-created boolean or reuse a capability across roles.
6. Only then create DataModules/loaders, materialize data, initialize MLflow, load model/checkpoint, or execute training/evaluation.
7. Revalidate capabilities and per-sample file identity at consumption. Record the decision ID, policy version, manifest/split fingerprints, evidence references, operation and sample count.

## Current result

The checked-in registry has no authorized uses for MPDD or MVTec; both return `NO_GO`. No Trust Root is approved or pinned; no evidence is registered and signed for these dataset decisions. The Phase 11.2/11.3 owner candidate remains inactive/unapproved. No capability should be issued for real data until the blockers in the matrix are closed. The existing gate must not be called with synthetic approval fixtures for real data.

## Failure behavior

Missing or malformed manifest/registry/quarantine/evidence, fingerprint mismatch, unsigned/invalid/expired evidence, wrong dataset/category/role, non-authorized usage, quarantined or unknown-exposure sample, or incomplete sample scope must fail before data payload access and before MLflow/model initialization. Synthetic tests must use in-memory synthetic fixtures and never claim production dataset authorization.

