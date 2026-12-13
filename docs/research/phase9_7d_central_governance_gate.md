# Phase 9.7D — Central Governance Gate

## Decision composition

The existing Phase 9 `evaluate_readiness()` remains the decision composer; it was not replaced. It validates the full manifest, dataset registry, quarantine registry, license/use status, exposure/quarantine, role/split, group separation, and protocol. The protected execution layer adds physical file binding and evidence integrity before issuing a capability. Usage checks select only the roles that may be consumed for that operation. For final evaluation, train/validation are permitted only for normal-only calibration; test consumption requires `SEALED_HOLDOUT`.

Decision vocabulary remains `GO`, `CONDITIONAL_GO`, and `NO_GO`. Only `GO` can issue a capability; a warning or unresolved requirement does not authorize execution. The existing project registry continues to reflect Phase 9's no-approval / NO-GO state.

## Decision trace

`schemas/governance_decision.schema.json` describes a trace with deterministic decision ID, policy version, dataset/version, manifest and split fingerprints, operation/scope, boolean check outcomes, safe evidence verification summaries, warnings, blocking reasons, remediation, and issuance time. The decision ID hashes the trace inputs excluding its issuance timestamp. Registry and manifest edits invalidate existing authorization snapshots.

## Conflict behavior

The gate rejects manifest hash or role mismatch; quarantined, exposed, or unauthorized samples; unavailable or malformed evidence; unsupported license purpose; protocol mismatch; missing approval; and changed policy inputs. It does not treat a valid sample hash as proof of unseen status, a license URL as commercial permission, or a caller boolean as an override. Quarantine entries remain active and block even when a manifest claims otherwise.

## Limitation

Evidence bytes are locally integrity checked but not signer-authenticated because no trusted signing infrastructure exists. The decision traces describe that limitation instead of converting it into a verified source claim. Protected project datasets remain NO-GO until approved registry entries and independently verifiable evidence are supplied.
