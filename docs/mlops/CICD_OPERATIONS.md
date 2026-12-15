# CI/CD operations and release controls

## Normal development

1. Open a pull request to `master`, `main`, or `develop`.
2. Require the CI test, Ruff, Mypy, dependency, governance, frontend and API deployment smoke jobs.
3. Review the notebook lint result as advisory; it is intentionally non-blocking.
4. Review Docker image build/smoke results. The full synthetic Prefect run is not part of routine PR validation.
5. Resolve failures in a focused change. Never add real dataset files, checkpoint binaries, local credentials or private DVC configuration to a workflow artifact.

## Manually exercising the synthetic pipeline

From GitHub Actions, start **Pipeline Docker CI** and explicitly set `run_full_pipeline=true`. The runner creates an isolated Compose project, builds the current pipeline image, executes one `full` synthetic flow, validates the report and SHA-256 manifests, and uploads the report/manifest/reproducibility/log bundle. Cleanup removes the job's containers and network with `docker compose down`; named volumes are not deleted by that command. The GitHub runner itself is ephemeral.

The equivalent local validation, when Docker Engine is available, is:

```powershell
docker compose -f docker-compose.pipeline.yml config --quiet
docker compose -f docker-compose.pipeline.yml build
$env:INDUSTRIALGUARD_MODE = "full"
docker compose -f docker-compose.pipeline.yml run --no-deps pipeline --mode full
```

That command is a synthetic engineering test and does not perform a real-data benchmark. Inspect the resulting workflow report and checksum manifests under `.cache/` and `reports/experiments/phase4/` before treating the run as successful.

## Image publication

The publication workflow is limited to the repository's default branch. It re-runs the CI workflow and full synthetic Docker validation before logging in with the scoped Actions token and publishing to GHCR. It creates no external deployment and does not use DagsHub or DVC credentials. Review the workflow run, image digest, tags and OCI labels in GitHub before sharing the image.

If registry permissions or branch protection are not configured, publication should fail closed. Do not grant `packages: write` to reusable test workflows as a workaround.

## Rollback

To roll back a published image consumer, pin the previous image by immutable SHA tag or digest. Do not overwrite or delete historical experiment artifacts. Reverting the source change requires the normal reviewed Git process; this document does not authorize a commit or push.

## What this repository change does not claim

The workflows have not been triggered on GitHub as part of this local task. No hosted Docker build, synthetic pipeline run, GHCR login or image publication is claimed. Those statuses must be read from actual Actions runs after authorized publication.
