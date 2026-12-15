# Phase 3 synthetic model registry

Phase 3 uses a registry namespace separate from historical models:

| Architecture | Registered model |
| --- | --- |
| PaDiM | `industrialguard-padim-synthetic-phase3` |
| PatchCore | `industrialguard-patchcore-synthetic-phase3` |

The source is `runs:/<run-id>/model`, linked to the exact synthetic run. Tags
identify synthetic scope, experimental lifecycle, the checkpoint SHA-256 and
`production_candidate=false`. These are exploratory synthetic model versions;
they must never be promoted to production. Existing `padim`, `patchcore`, and
Phase 12 registry records are not migrated or overwritten.

Before loading, download the checkpoint through the MLflow client into a
temporary or caller-selected directory, verify the SHA-256 recorded by the run,
then instantiate the matching architecture from the recorded configuration
and call its existing `load_state` API. Do not use pickle-based generic Python
object deserialization or load an artifact before hash verification. Phase 3
synthetic checkpoints are not interchangeable with historical checkpoints
unless that model's own checkpoint validator confirms compatibility.

The registry workflow could not be exercised against DagsHub while credentials
were absent. Mocked tests prove API argument and integrity behavior only; they
do not prove remote permissions or DagsHub Registry feature availability.
