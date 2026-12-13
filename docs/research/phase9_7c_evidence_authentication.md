# Phase 9.7C — Evidence Verification

## Versioned record

`schemas/governance_evidence.schema.json` defines `industrialguard.governance_evidence` version `1.0`. Records bind an evidence ID/type, dataset and optional sample subject, source type/reference, optional content SHA-256, verification method/status/time/verifier, and related decision. Supported evidence types cover origin, license, ownership, collection, sample identity, exposure, quarantine release, holdout independence, annotation review, split membership, manifest integrity, and commercial authorization.

## Local verification behavior

`verify_evidence_record()` validates the exact schema fields, type, subject binding, relative source path, and local SHA-256. It rejects symlink components and traversal, reads local files incrementally, and checks file identity before/after hashing. Remote references are never fetched and remain `UNVERIFIED`. `authorize_execution()` requires referenced evidence records to resolve, be locally integrity verified, and match each manifest row's `provenance_ref` (`evidence:<id>` or `<id>`). Evidence bound to a specific sample cannot be referenced by another sample.

The verifier reports four separate concepts: existence, structural validity, content integrity, and source authentication/substantive support. Local SHA-256 yields only integrity verification. It never sets `source_authenticated` or `substantively_reviewed` to true. URLs, local source references, credentials, and personal paths are not emitted in decision traces; traces carry a digest of the source reference.

## Trust limitation

No trusted public-key/signature or independent reviewer identity/key-management system existed in the repository. No signature algorithm or trust root was invented. Therefore a local hash cannot prove who authored a document or that its claims are true. Current Phase 9 dataset approvals remain unchanged; actual registry entries without evidence records or approved status do not obtain execution capabilities. A future evidence-signing design requires an owner-approved trust root, key rotation/revocation, reviewer identity policy, and evidence-type-specific substantive review criteria.

## Tests

Synthetic tests cover local integrity, content modification, malformed/unknown types, invalid hashes, dataset mismatch, unsupported methods, remote unverified status, traversal, and strict JSON output. All use temporary text files only.
