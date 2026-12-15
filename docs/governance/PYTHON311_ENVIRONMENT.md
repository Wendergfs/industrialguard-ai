# Isolated Python 3.11 environment specification

## Audit result

The active project `.venv` is Python 3.14.4 and exposes system-site packages. `pip check` reports three conflicts: `boto3 1.44.23` requires `botocore >=1.44.23,<1.45.0` but `1.43.117` is installed; `gql 4.4.0` requires `graphql-core >=3.3.0a3,<3.4` but `3.2.7` is installed; `pydrive2 1.21.2` requires `pyOpenSSL <=24.2.1` but `26.4.0` is installed. This phase did not change or repair `.venv`.

The project declares Python `>=3.11`; CI targets Python 3.11. For the next controlled development cycle, use a clean Python 3.11 virtual environment with no system packages. `docs/governance/requirements-governance-py311.in` selects the project development, evaluation, models and governance extras; it intentionally excludes DVC/MLflow/API extras unless a task needs them.

## Create and check a clean environment

PowerShell, from the repository root (choose a new path; do not replace `.venv`):

```powershell
py -3.11 -m venv .venv-py311
..venv-py311Scriptspython.exe -m pip install --upgrade pip
..venv-py311Scriptspython.exe -m pip install -r docsgovernanceequirements-governance-py311.in
..venv-py311Scriptspython.exe -m pip check
..venv-py311Scriptspython.exe -m pytest tests	est_dataset_governance.py tests	est_governance_enforcement.py tests	est_governance_signatures.py tests	est_cli_governance_gate.py
```

Do not install globally. Do not enable `include-system-site-packages`. Use the project's documented CUDA-specific PyTorch index/command only after checking the current official PyTorch install selector for the chosen Colab/Windows runtime; CPU and CUDA dependency resolutions should have separate locks.

## Lock strategy

The `.in` file is not a lock and broad project constraints are not byte-for-byte reproducible. In an approved Python 3.11 environment, resolve and commit a platform-specific lock with exact versions and hashes using a reviewed lock tool (e.g. `pip-compile --generate-hashes --python-version 3.11`). Maintain distinct lock outputs for Windows CPU, Colab CUDA, and CI where dependency markers/wheels differ. Test lock refreshes in a new environment before adoption. Do not modify the existing dependency set or current environment as part of this phase.

