# Authorization evidence register

The machine-readable ledger is `authorization_evidence_registry.json`, governed by `../../schemas/authorization_evidence_registry.schema.json`. It is **not** the Phase 9 runtime registry, is not imported by model/data code, and does not authorize any action.

## Evidence interpretation

`evidence_sha256` is the hash of a local evidence-document's exact bytes where available. `integrity_status=INTEGRITY_VERIFIED` means only that these bytes matched the recorded digest when this ledger was prepared. It does not authenticate a remote source or establish substantive truth. External URLs are references only; they were not downloaded into an evidence package or content-hashed here.

## Status meanings

- `PENDING`: one or more required facts/evidence/reviews are incomplete.
- `UNDER_REVIEW`: evidence gathered; substantive decision not complete.
- `PERMISSION_REQUESTED`: an actual request has been sent and its date/source recorded.
- `AUTHORIZED`: verified evidence supports the exact permitted operation scope, reviewed and approved under the existing signed runtime policy.
- `REJECTED`: a rights holder or competent reviewer explicitly rejected the intended use.
- `EXPIRED`: a time-bounded authorization has expired.
- `QUARANTINED`: the dataset/scope is separately blocked due to provenance/exposure risk.

No dataset currently has `AUTHORIZED` status. No permission request is recorded as sent. Rights acquired manually: none documented.

## Evidence records required before status change

1. `dataset_origin`: public source and acquisition chain; distinguish official link from owner download declaration.
2. `license`: exact license text, scope, version, attribution/NC/SA conditions, and reviewer decision.
3. `ownership` or rights-holder permission where license authority/scope is not sufficiently established.
4. `manifest_integrity` / `sample_identity`: exact archive and inventory/member hashes bound to the reviewed records.
5. `historical_exposure` and `quarantine_release`: sample-level evidence; no identity inference.
6. `split_membership`: exact operation-role and sample IDs, disjointness and hashes.
7. Signed evidence under an approved/pinned Trust Root, then exact-scope runtime readiness `GO`.

## Reviewer workflow

For each update, preserve the previous ledger in version control/history, record a dated change note, calculate hashes for new local evidence, identify the reviewer and role, note owner-declared versus corroborated claims, and retain unresolved limitations. Never update a field from a proposed email or unsigned owner note as if a response were received.

