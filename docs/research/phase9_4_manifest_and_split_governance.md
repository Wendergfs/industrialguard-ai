# Phase 9.4 — Manifest, Fingerprints and Split Governance

## Existing implementation and reuse

The project already has a Phase 7 CSV validation API in `src/industrialguard/data/validation_manifest.py`. It validates strict CSV parsing, IDs, relative paths, image/mask readability and dimensions, masks, duplicate path/content identities, partitions, provenance, archive overlap, file snapshots and the supervised-calibration capability. It remains the authority for physical image/mask and official archive-provenance checks. Phase 9 adds a versioned governance envelope rather than changing that specialized API.

## Canonical manifest v1.0

JSON Schema: `schemas/dataset_manifest.schema.json`. Runtime metadata validation and canonical fingerprints: `src/industrialguard/data/governance.py`. Each execution manifest is scoped to the exact samples and roles a command intends to consume; do not include unrelated sealed records in a development execution manifest.

Top-level fields: `schema_name`, `schema_version`, `dataset_id`, `dataset_version`, `dataset_source`, `license_ref`, `governance_status`, `dataset_fingerprint`, `split_fingerprint`, `manifest_fingerprint`, `protocol {version,status}`, and `records`. Optional `generated_at` and `generation_metadata` are excluded from the content fingerprint.

Each record requires: dataset/category, opaque stable `sample_id`, relative logical `image_ref`, image SHA-256, `mask_ref`/mask SHA-256 (both null only when no mask is supplied), split, role, binary label, acquisition group (nullable only when genuinely unavailable and resolved by policy), provenance reference, exposure status, explicit quarantine boolean, and record governance status. `perceptual_fingerprint` is optional and must include algorithm/version/parameters/value. No raw image/mask data, secrets, credentials, or absolute machine paths belong in the manifest.

Training, validation and calibration roles are normal-only. Anomalous records require mask references and hashes. File readability, mask non-emptiness, binary semantics and image/mask dimensions are physical integrity checks delegated to the existing Phase 7 validator; a metadata-only gate does not claim to verify file bytes.

## Fingerprints

- **SHA-256:** exact byte identity/integrity. The v1 `dataset_fingerprint` hashes canonical sorted sample identity plus image/mask hashes. It cannot establish unseen status or source authenticity by itself.
- **Split fingerprint:** hashes canonical sorted sample identity, category, split, role and acquisition group.
- **Manifest fingerprint:** canonical UTF-8 JSON with sorted keys and records ordered by dataset/category/sample ID; excludes its own fingerprint and generation-only metadata. Null is explicit. NaN/Infinity and unsupported values are rejected. Content and split fingerprints are distinct.
- **Perceptual hash:** optional candidate detector only. Store algorithm/version/parameters. Similarity produces a review candidate, never an automatic duplicate decision; a reviewer records comparison and evidence.

## Role governance

Allowed roles: TRAIN, VALIDATION, CALIBRATION, DEVELOPMENT_TEST, SEALED_HOLDOUT, QUARANTINED. Role/split pairs are canonical and checked. A sample ID cannot repeat; exact image/mask hashes cannot repeat; acquisition groups cannot cross protected roles. Exposure unknown, quarantine, invalid provenance, invalid fingerprint, unauthorized use or incompatible license blocks the readiness gate. Hashes do not release a quarantined record.

Existing planning evidence reports 815 MVTec target records and 1,027 hashed image/mask files, with historical fingerprint `9783e4f5e1bf8a2431ee4e65558e71ba8b6c842dafdfdd1d1275f0e7981f2636`. That manifest was not opened or regenerated in Phase 9. Its historical validation does not approve independence or current use.

## Commands

Validate metadata and declared fingerprints (no image payloads are opened):

```powershell
python scripts/validate_dataset_governance.py validate --manifest path/to/execution-manifest.json
```

Evaluate a governed usage decision:

```powershell
python scripts/validate_dataset_governance.py gate --manifest path/to/execution-manifest.json --category CATEGORY --usage benchmark
```

CLI training, benchmark and final-evaluation entry points also require a scoped manifest and the registry. A GO from this metadata gate does not replace physical file, archive binding, license-evidence review, or human authorization. Current checked-in dataset states intentionally return NO-GO.

## Limitations

No canonical execution manifest is generated for MPDD/MVTec here because archive access was prohibited. The current gate validates governance metadata and hashes but does not open referenced images/masks or bind each record byte-for-byte to the `IndustrialDataModule` archive stream. Therefore software governance is conditional until an archive/inventory binding adapter and physical file validation are exercised on an authorized future dataset intake. Do not treat this v1 metadata as an approval token.
