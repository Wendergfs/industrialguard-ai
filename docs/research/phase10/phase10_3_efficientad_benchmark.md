# Phase 10.3 — EfficientAD adapter

`EfficientADAdapter` passes the sample ID through the existing keyword-only `sample_ids` argument. It copies per-image native diagnostics immediately and does not use mutable `last_inference_call` as a collection record. The shared fit helper forwards a separate penalty loader and rejects non-normal train/validation labels. EfficientAD's Teacher/Student/Autoencoder architecture, three loss terms, native map calibration, and checkpoint schema are unchanged.

The Phase 10 adapter integration reuses the fitted synthetic fixture from the existing Phase 8.9 cross-model lifecycle test. Existing Phase 8.8 synthetic lifecycle tests cover native fit, normal-only enforcement, checkpoint behavior and calibration. No production Teacher checkpoint is read or downloaded here. EfficientAD's normal map quantiles and the external image/pixel thresholds remain separate.

**Result: PASS for synthetic lifecycle and adapter contract; a production pretrained checkpoint and approved data are not established here.**
