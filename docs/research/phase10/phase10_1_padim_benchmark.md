# Phase 10.1 — PaDiM adapter

The shared `PaDiMAdapter` delegates the existing `predict(images)` contract unchanged. The shared synthetic fit helper passes through the validator-issued synthetic capability and rejects anomalous training or validation batches before native fitting. PaDiM's model-native fit, Gaussian state, checkpoint metadata, thresholds, and diagnostics are not changed.

Synthetic integration test creates PaDiM with a tiny injected feature backbone, fits normal synthetic tensors, and evaluates the existing `AnomalyOutput` via `SyntheticBenchmarkRunner`. It asserts model identity, result schema, sample identity, and diagnostic-record compatibility. Existing Phase 8 tests continue to cover checkpoint round-trip and model prediction behavior.

**Result: PASS for synthetic adapter contract; no real-data readiness implied.**
