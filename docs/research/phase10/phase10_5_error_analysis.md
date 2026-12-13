# Phase 10.5 — Error analysis

Error summaries derive only from immutable output rows created during the unified evaluation call. Per-image records include sample ID, label, score, image prediction/outcome, input/map shape, pixel confusion when a mask exists, predicted/ground-truth defect area, area ratio, non-finite count and common diagnostic contract record. Model-native diagnostics remain namespaced.

JSON, CSV and Markdown writers are synthetic-labelled, strict, and refuse overwrite. No synthetic causal narrative is produced. Missing masks remain explicit and remove that sample from pixel metrics; image metrics remain available. The tests validate confusion aggregates and output refusal behavior.
