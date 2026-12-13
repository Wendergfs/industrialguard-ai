# Phase 9.7E — Adversarial Validation

## Synthetic integration exercised

Temporary ZIP and TAR.XZ archives, inventory CSVs, PNG images/masks, versioned manifests, local evidence, registry and quarantine files exercise the real DataModule, dataset decoder, authorization factory, model-fit guard, and evaluation runner. No MPDD/MVTec archives or content were accessed.

| Attack / change | Expected and implemented behavior | Evidence |
|---|---|---|
| No authorization at DataModule, dataset, model-fit, or evaluation-runner API | Reject before data/model work | Focused direct-call tests |
| Unlisted archive image or inventory/sample membership mismatch | Reject before split/data loading | Synthetic archive membership test |
| Modified cached image after setup | Hash consumed bytes and reject before decode | Synthetic TOCTOU test |
| Changed manifest, policy registry, quarantine registry, or evidence document | Capability stat snapshot becomes stale and rejects | Parameterized synthetic freshness test |
| Image/mask path, hash, category, label, or role mismatch | Reject at manifest validation, binding, or sample decode | Phase 9 manifest tests plus DataModule binding checks |
| Duplicate sample/image/mask hashes, group/split leakage, quarantine, unknown exposure | Reject under existing manifest/readiness validators | Existing Phase 9 governance suite |
| Malformed, unsupported, changed, or remote-unverified evidence | Return invalid/unverified; cannot issue capability | New evidence verification tests |
| Attempt to use synthetic authorization with archive DataModule | Reject | DataModule constructor policy |
| Attempt to use synthetic authorization with file-backed model batches | Reject path fields/non in-memory loaders | Model fit guard |
| Environment variable/caller boolean bypass | No bypass input exists; constructor/API contracts reject missing capability | Source/API contract and no-auth tests |

## Not established

The full requested 24-case matrix was not exhaustively implemented as a single end-to-end test. In particular, a valid, authenticated real evidence package does not exist; sealed-holdout approval was not demonstrated; direct raw-tensor `predict()` cannot identify source provenance; and no adversarial test can secure against arbitrary hostile code already executing inside the Python process. These are explicit readiness gaps, not passing assertions.

## Outcome

The synthetic production boundaries tested here pass; overall Phase 9.7 is not a PASS because source authentication/key management and the complete adversarial matrix remain unresolved. No real-data training, inference, evaluation, calibration, benchmark, or remote call occurred.
