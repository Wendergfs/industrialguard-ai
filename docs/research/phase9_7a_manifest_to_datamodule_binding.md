# Phase 9.7A — Manifest-to-DataModule Binding

## Result

The archive-backed PyTorch path now binds inventory membership, split roles, image/mask references, and file bytes to the authorized Phase 9 manifest. This report covers software behavior only; no MPDD or MVTec archive was opened in this phase.

## Trusted data flow

`authorize_execution` validates the complete manifest, the selected category decision, evidence records, registry, and quarantine registry. `IndustrialDataModule` then discovers archive members by names only and requires exact archive/inventory membership. It replaces runtime split generation with the manifest's `TRAIN`, `VALIDATION`, `DEVELOPMENT_TEST`, or `SEALED_HOLDOUT` assignments. Inventory rows absent from the manifest are rejected; archive records absent from inventory are rejected. Only external `CALIBRATION` records may be outside the configured archive.

For train/validation, `setup()` materializes only selected members. It compares cached image and mask SHA-256 values to the exact manifest row. Test members remain deferred until `test_dataloader()` and are authorized and hashed at that boundary. `IndustrialAnomalyDataset.__getitem__()` reads each image/mask into bytes, verifies those same bytes against the manifest, then decodes those exact bytes using Pillow `BytesIO`; this closes the path-check/decode TOCTOU gap. Record identity, label, category, role-derived split, and image/mask pairing are rechecked before decoding.

## Stable identity

`canonical_sample_identity()` hashes canonical UTF-8 JSON with sorted keys and compact separators. Its inputs are dataset ID/version, category, sample ID, split, role, logical image/mask references, acquisition group, image/mask SHA-256, and provenance reference. Absolute machine paths are prohibited by manifest validation and are not identity inputs. The DataModule returns the manifest `sample_id` for bound records.

## Errors and caching

Missing/extra inventory members, archive membership drift, duplicate logical references, role/split mismatch, label mismatch, image or mask hash mismatch, altered records, and stale governance inputs are fatal `PermissionError`s. A cache is not authorization: the existing content hash is checked during cache materialization and again against the authorized manifest; the consumed bytes are verified again at decode. Manifest, registry, quarantine, and local evidence file signatures (device, inode, size, mtime, ctime) are bound to the capability. A signature change invalidates it.

## Tests

Synthetic archive fixtures exercise MPDD ZIP and MVTec TAR.XZ discovery, positive bound DataModule loading, unlisted archive additions, post-preflight cache-byte tampering, manifest/policy/quarantine/evidence invalidation, mask pairing, and direct DataModule rejection without authorization. Targeted result at implementation checkpoint: `100 passed, 4 skipped` across the focused governance/data/calibration set; later complete results are recorded in the final report.

## Limits

Portable Python cannot defend against hostile code already executing in-process, a privileged actor replacing files while restoring all filesystem metadata, or a malicious archive reader implementation. Governance inputs and archives must remain immutable during execution. File bytes consumed by the model remain cryptographically checked. Existing `validation_fraction` and `seed` no longer manufacture a split inside a protected run; manifest membership is authoritative. External holdout files require an explicit manifest-backed calibration adapter rather than archive inference.
