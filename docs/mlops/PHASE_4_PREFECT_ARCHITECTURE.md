# Phase 4 — Prefect orchestration architecture

## Purpose and boundary

Prefect coordinates existing Phase 2/3 behavior; it does not replace DVC,
`SyntheticExperimentScope`, the benchmark runner, or the Phase 3 MLflow helper.
The `industrialguard_training_flow` supports `phase2`, `phase3`, and `full`.
It validates the synthetic configuration before running DVC, verifies the
generated manifests and scope afterward, verifies outputs and checksums, checks
the Phase 3 MLflow outcome when explicitly enabled in `params.yaml`, runs local
`dvc status`, and writes an append-only workflow report.

## Flow and task inventory

| Task | Responsibility | Retry/timeout policy |
| --- | --- | --- |
| `validate_synthetic_configuration` | Allow-list mode and targets, require synthetic designation, reject real dataset IDs and legacy bypass switches | 0 retries, 60 s |
| `validate_synthetic_dataset_scope` | Bind source/prepared manifests through `SyntheticExperimentScope`, verify current fingerprints and split membership | 0 retries, 60 s |
| `run_dvc_pipeline` | Run only allow-listed `dvc repro` targets, capture output/status/runtime | 0 retries, 7,200 s task / 7,100 s subprocess |
| `verify_local_dvc_state` | Run local `dvc status`, never `status -c` | 0 retries, 120 s |
| `verify_workflow_artifacts` | Verify synthetic designation, SHA-256 manifests, model checkpoints and Phase 3 tracking status | 0 retries, 300 s |
| `verify_mlflow_outcome` | Consume Phase 3's status artifact; never creates another run | 0 retries, 60 s |
| `write_workflow_report` | Write unique JSON report; refuse to overwrite an existing report | 0 retries, 60 s |

The flow itself has no retries and a three-hour timeout. Authorization,
configuration, DVC, integrity and remote tracking failures are permanent for
that invocation; retrying them blindly could duplicate work or remote runs.

## Governance

The workflow is strictly synthetic. Before DVC, it requires the explicit
`SYNTHETIC` designation and the project-owned generated dataset identity. It
rejects MPDD/MVTec IDs, bypass-style keys, and mismatched configured IDs. After
DVC, it uses the existing `SyntheticExperimentScope` implementation to validate
source and prepared fingerprints, sample roles, labels, IDs, and tensor hashes.
Prefect is an orchestrator, not a process sandbox. No signed real-data
authorization is created, substituted, or changed here.

## DVC and MLflow

DVC targets are fixed in code: `export` for Phase 2 and
`phase3_synthetic_baselines` for Phase 3. Full mode requests both. The flow
invokes the DVC CLI through the active Python environment and does not issue
remote commands. MLflow remains disabled in `params.yaml` by default. When
enabled, DVC invokes the existing Phase 3 DagsHub-only implementation, which
validates credentials and the artifact URI. Prefect reads the resulting status;
it does not duplicate experiment or registry logic or fall back to local MLflow.

## Reports and deployment

Each flow execution writes a unique JSON file under
`reports/experiments/phase4/`, including Prefect flow-run ID, mode, DVC stdout,
stderr, exit code, duration, scope fingerprints, artifact checks, MLflow status,
and final state. Existing reports are never overwritten. `prefect.yaml` prepares
a Docker-pool deployment template for later use. Direct local flow execution
does not require a persistent Prefect server or cloud account; Prefect may start
its temporary local API/server for the flow run. Docker image build, worker
deployment, and server operations are not performed in this phase.
