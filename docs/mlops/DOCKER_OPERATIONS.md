# Docker pipeline operations

## Configuration

The one-shot service is configured by:

- INDUSTRIALGUARD_MODE: phase2, phase3, or full (Compose default full).
- INDUSTRIALGUARD_REPORT_DIR: report directory inside the project; confined
  to the project root by the orchestration code.
- INDUSTRIALGUARD_LOG_FILE: append-only combined CLI output file.
- PREFECT_HOME and PREFECT_LOGGING_LEVEL: local Prefect state and verbosity.
- DVC_SITE_CACHE_DIR: DVC site cache. The DVC object cache is set to the
  separate local path in the image-generated .dvc/config.
- phase3.tracking.enabled in params.yaml: explicit MLflow tracking switch.
  It remains false by default.

The compose definition contains no credentials and does not forward host
tracking credentials. Dataset designation and split scope are still checked
by Phase 4; Docker is not a governance bypass or a security sandbox.

## Diagnose a failure

1. Check docker compose ps -a and the service exit code.
2. Read terminal output or the persistent pipeline_logs volume.
3. Read the uniquely named JSON report in phase4_reports.
4. Check local DVC state only after the container has exited.
5. Correct the reported cause and start a new one-shot run.

The DVC task has no automatic retries. DVC or authorization failures are not
assumed transient. Do not manually delete DVC cache, synthetic outputs,
lockfiles or reports to force a rerun. DVC stdout/stderr, exit code and
duration are captured by the Prefect report. Avoid copying credentials into
issue reports or terminal transcripts.

## Persistence and cleanup

Named volumes preserve the DVC object cache, DVC site cache, synthetic
Phase 2/3 outputs, Prefect home, reports and process logs. The host dvc.lock
mount preserves DVC's new stage fingerprints. docker compose down removes
containers/networks but leaves these volumes. docker compose down -v deletes
them and is not part of normal cleanup.

## Future worker deployment

prefect.yaml is only a template. A future Docker worker requires a built
image, Docker work pool, worker process, deployment registration, and reviewed
volume/secret policy. None is created here. A production deployment must
continue to reject non-synthetic data until the independent governance gate
authorizes a scope. Remote tracking behavior requires separate authorization
and validation.
