# GitHub Actions guide

## Expected pull-request checks

The pull-request workflow runs:

1. Python 3.11 CPU tests and `pip check`, with JUnit XML uploaded even when tests fail.
2. Ruff lint and formatting checks.
3. Mypy.
4. Dependency consistency.
5. Governance fail-closed tests using only synthetic, non-approved configuration fixtures.
6. Frontend tests and a production build.
7. The existing API/PostgreSQL/migration/Nginx Compose smoke test, using the mock provider.
8. Notebook Ruff as **informational** (`continue-on-error`); it reports findings but does not block the overall workflow.

The CI test fixture helper creates only minimal synthetic files in an isolated clean GitHub checkout. It refuses to overwrite conflicting files. It does not fetch DVC objects or change a dataset authorization status to approved. The existing API Compose file requires non-empty DagsHub variables during interpolation; only the API deployment-smoke job receives clearly fake `ci-placeholder-*` sentinels. Its probe uses health/readiness and mock prediction only and never calls MLflow. These sentinels are not usable credentials and are not supplied to Python test jobs or image builds.

## Pipeline Docker workflow

Every PR builds the Phase 5 pipeline image and checks its imports, Prefect/DVC installation, non-root identity, synthetic designation, disabled MLflow setting and absence of credentials. This is a smoke check; it does not execute DVC stages.

The full synthetic workflow is opt-in from **Actions → Pipeline Docker CI → Run workflow**, with `run_full_pipeline` enabled. It can also be invoked by the protected publication workflow. It executes one Phase 2/3 synthetic Prefect flow using local DVC only, verifies report state and checksums, and uploads a bounded evidence bundle. It never accesses a DVC remote or uses real datasets.

## GHCR publication

`publish-image.yml` starts on pushes to `master`/`main`, then checks that the ref is the repository's configured default branch. It publishes only after reusable CI and the full synthetic Docker validation pass. The image is named `ghcr.io/<lowercase-owner>/<lowercase-repository>-pipeline` and receives:

- `sha-<full-commit-sha>`;
- `latest` on the default branch;
- the package version from `pyproject.toml`;
- OCI labels from the commit and repository metadata.

Only the publish job receives `packages: write`. There is no publication for pull requests and no deployment step. A maintainer should set branch protection to require the quality and Docker checks before merging to the default branch.

## Troubleshooting

- **Dependency job fails:** inspect the resolver output and `pip check`; change dependency pins only through a separately reviewed dependency change.
- **Governance job fails:** the synthetic fixtures intentionally remain pending/unapproved. Never “fix” this job by approving real datasets or weakening the governance gate.
- **Docker image smoke fails:** inspect the image build logs and the non-root / configuration assertions; do not pass local `.env`, DVC credentials, or model directories into the build.
- **Full pipeline fails:** download the `phase6-synthetic-pipeline-*` artifact and inspect the flow JSON, checksum manifests and log. The CI run is isolated by Compose project name. A subsequent run gets new named volumes.
- **GHCR permission failure:** verify the repository's Actions package permissions and that the default branch is protected. Do not broaden permissions on test jobs.

GitHub-hosted execution and GHCR access must be verified in the repository UI. Local success is not evidence that the hosted workflow or registry publication succeeded.
