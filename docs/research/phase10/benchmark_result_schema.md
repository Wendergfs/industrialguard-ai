# Benchmark result schema v1

Machine-readable definition: `schemas/benchmark_result.schema.json`. Runtime dataclass and strict validator: `src/industrialguard/benchmarking/contracts.py`.

The envelope records `schema_version`, unique `run_id`, UTC timestamp, model name/version, safe effective model configuration and its fingerprint, optional checkpoint SHA-256, dataset ID/split/authorization/designation, sample count, image and pixel metrics, independent threshold provenance for image and pixel scopes, performance, environment, random seeds, source provenance, dataset and result fingerprints, diagnostics and warnings.

`data_designation` cannot imply governance approval: synthetic runs are marked `synthetic`; a future authorized-real producer must independently use Phase 9 enforcement and is not implemented by the synthetic runner. A benchmark result's model config fingerprint and checkpoint hash are distinct from its dataset fingerprint and package/source revision. Null means unknown or unavailable, never clean/zero by inference.

Serialization is UTF-8 JSON, sorted keys, strict `allow_nan=False`; non-finite scalar diagnostics map to `null`, with counts kept in diagnostic fields. Credential-like mapping keys and absolute local paths are omitted/null. Raw images, masks, anomaly maps, tokens, and local resource paths are excluded. New result and selection artifacts are not overwritten.
