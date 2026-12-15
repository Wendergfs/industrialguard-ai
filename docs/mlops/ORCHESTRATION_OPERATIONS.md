# Orchestration operations

## Run states

The flow report has `completed` or `failed` state. A DVC nonzero exit, timeout,
missing/invalid synthetic manifests, absent artifacts, hash mismatch, or
requested-but-incomplete MLflow status fails the flow. The original DVC
stdout/stderr and exit code are retained in the report for DVC failures. Reports
are uniquely named using the Prefect flow-run ID and are never overwritten.

## Retry policy

No task retries are configured. DVC or authorization failures are not assumed
transient, and retrying after a partial MLflow action could create duplicate
runs or registry versions. Correct the cause, inspect the report and DVC state,
then start a new flow run. Task and flow timeouts are finite and are recorded.

## Security and scope operations

Only generated synthetic Phase 2 manifests are accepted. The flow rejects
MPDD/MVTec identities and common legacy bypass switches, and validates the
existing synthetic scope before and after DVC. It does not alter governance,
Trust Root, license, or dataset statuses. Prefect task boundaries do not protect
against arbitrary code inside the same process.

## DVC operations

Allowed commands are local `dvc repro export`,
`dvc repro phase3_synthetic_baselines`, or `dvc repro export
phase3_synthetic_baselines`, followed by local `dvc status`. DVC remote access
commands are not used. Do not interpret local status as remote synchronization.

## Tracking operations

The Phase 3 DVC stage is the only run/registry writer. Prefect's tracking task
checks the stage's status artifact and never creates a duplicate run. Tracking
is off by default. If it is explicitly enabled and DagsHub authentication or
permissions fail, the DVC task and Prefect flow fail; there is no local fallback.
Remote run, artifact, and registry behavior must be validated separately in an
authorized environment.

## Docker and workers

`prefect.yaml` prepares a future Docker-pool deployment. No Docker image or
Compose service is changed by Phase 4. Before deploying a worker in Docker,
include the `orchestration` extra, DVC and model dependencies, mount only the
required synthetic project files, and inject credentials through the approved
runtime secret mechanism only when remote tracking is deliberately enabled.
