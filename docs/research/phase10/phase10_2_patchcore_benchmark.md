# Phase 10.2 — PatchCore adapter

`PatchCoreAdapter` delegates `predict(images)` and does not alter reservoir sampling, memory-bank construction, coreset selection, nearest-neighbor distance, or checkpoint schema v2. The shared runner fingerprints a supplied checkpoint incrementally; if a path is supplied but missing, it fails clearly. It snapshots native diagnostics per prediction and applies the strict shared JSON contract.

The synthetic integration path fits PatchCore on normal tensors using the existing model API, then validates common image/map outputs and threshold provenance. Existing synthetic PatchCore regression tests cover candidate determinism, coreset, checkpoint reload and finite diagnostics.

**Result: PASS for synthetic adapter contract; memory-bank/performance behavior remains model-specific.**
