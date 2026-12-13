# Phase 13 validation report

## Validation performed

All request fixtures used generated in-memory PNGs. The non-synthetic provider test uses temporary synthetic checkpoint/calibration bytes and a temporary Phase 12 registry manifest; it does not load a model checkpoint or contact a remote service.

The API tests exercise:

- Single inspection, persisted history, original image retrieval, map retrieval and report generation.
- Synthetic-result labeling and score semantics.
- Unsupported category/model and unsafe metadata rejection.
- Corrupt image failure record and request error response.
- Batch partial success, per-item failure persistence, batch filtering and configured size bound.
- A registered non-synthetic provider through `RegisteredInferenceProvider`, verifying synthetic fixture hashes and returning the registry version/fingerprints.
- Existing Phase 11 prediction, batch, health, model-list, metrics and database behavior.
- Existing Phase 12 lifecycle endpoint and integrity-guard behavior.
- Alembic migration against temporary SQLite.

## Results

Focused command: `python -m pytest tests/test_api_inspections.py tests/test_api_backend.py tests/test_api_model_lifecycle.py -q` — **25 passed**.

Full command: `python -m pytest -q` — **572 passed, 8 skipped**.

Targeted static checks: Ruff check and format check for `src/industrialguard/api/` and `tests/test_api_inspections.py tests/test_api_backend.py` passed; Mypy `src scripts` passed on 119 source files. Project-wide Ruff reports 23 findings in existing files; project-wide format check identifies the pre-existing formatting differences in `tests/test_efficientad_checkpoint.py` and `tests/test_padim_diagnostics.py`. `pip check` reports the pre-existing `asyncssh 2.24.1` / `cryptography 43.0.3` constraint mismatch.

No training, actual model checkpoint inference, benchmark, dataset, DVC, Drive, DagsHub, external MLflow, or Docker run is part of this validation. The registry integration test uses synthetic checkpoint/calibration files and a fixture provider. Production deployment has not been validated. Authentication remains absent.
