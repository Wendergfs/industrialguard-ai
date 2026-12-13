# IndustrialGuard AI — Release validation report

## Repository baseline

- Branch: `master`
- Baseline HEAD: `90bf34f77346ed0616abd8c9d67edf656f493b87`
- Initial index: empty
- Initial working tree: 25 modified tracked paths and 130 untracked status entries
  (543 recursive untracked files)
- Remote: `origin` points to the existing IndustrialGuard AI GitHub repository.

## Verification performed

| Check | Result |
|---|---|
| Full Python suite in `.venv` | 575 passed, 8 skipped (latest local run) |
| Ruff check (`src scripts tests`) | Pass with Ruff 0.17.5 after CI-compatible lint corrections |
| Ruff format check (`src scripts tests`) | Pass; 168 files already formatted |
| Mypy (`src scripts`) | Pass with Mypy 2.4.1, 119 source files |
| `git diff --check` | Pass; Git reports existing LF-to-CRLF working-copy warnings |
| Frontend tests | 19 passed, 2 test files |
| Frontend TypeScript/Vite production build | Pass |
| `pip check` in `.venv` | Fail: installed `asyncssh 2.24.1` requires `cryptography>=48.0.1`, installed version is `43.0.3`. The checked-in DVC requirements pin `asyncssh==2.23.1` and `cryptography==43.0.3`; no package was changed. |
| Local model runtime packages | PyTorch `2.14.0`, Torchvision `0.29.2`; CPU-only (`torch.cuda.is_available() == False`, CUDA build is absent). ResNet18 `IMAGENET1K_V1` checkpoint filename is present in the local Torch cache (46,830,571 bytes); the file contents were not read or hash-verified. |
| Docker Compose static validation | Pass for base and model-overlay configurations using `.env.example`; no `.env` was created. |
| Docker Engine | Blocked: `docker info` cannot access `npipe:////./pipe/docker_engine`; Docker Desktop processes exist, but `com.docker.service` is stopped. |
| Docker image build and runtime on this Windows host | Not run; requires a working Docker Engine. The GitHub Compose smoke job for follow-up commit `cfa8f5e` was still running when GitHub API access became unavailable. |
| Secret scan | No Gitleaks/TruffleHog/detect-secrets executable is installed. A local pattern scan found no private-key headers or common cloud/Git-provider token signatures. |

The complete test run used the project virtual environment, with no archive
environment variables configured. Tests were synthetic/unit tests and did not
read MPDD or MVTec archives.

## CI follow-up

The initial GitHub Actions run for `229c74b` failed because the clean checkout
does not contain DVC-managed `configs/` files, and because of Ruff/Mypy rule and
typing differences plus an unavailable frontend Node image tag. Commit
`cfa8f5e00962a7e1e1ac5e50d0d62e7309ae7fb0` adds synthetic CI-only configuration
fixtures, changes the Phase 12 membership test to synthetic records, fixes the
CI lint/type findings, and updates the frontend image tag. On workflow run
`49174808067`, Ruff, Mypy, and frontend tests/build completed successfully;
Notebook lint reported findings in its explicitly informational,
`continue-on-error` job. The run's CPU tests, dependency check, and Compose smoke
job had not returned final status before GitHub CLI API rate limiting and the
configured `gh` token became unavailable. Their result is therefore unknown,
not assumed successful.

## Exclusions

The source Colab notebook contains 167 saved outputs and 11 execution counts.
Generated PNG diagnostic images, phase execution JSON/CSV outputs, local MLflow
data, DVC local configuration/cache, model checkpoints, and all dataset files
were excluded from source staging. They remain untouched in the working tree.

`.env` is absent. `.env.example` contains placeholders. `.dvc/config.local` is
ignored by Git and was not read or staged.

## Deployment limitations

- `requirements-api-docker.txt` does not include PyTorch/Torchvision. The
  optional Compose model-artifact mounts provide files only; they do not create
  a real inference runtime. Real inference is unverified and must use a
  separately pinned CPU model image/dependency set.
- The API has an authentication boundary for a principal supplied by trusted
  upstream middleware, but no authenticator is bundled. Nginx serves plain
  HTTP on the frontend port and does not terminate TLS. Public deployment needs
  an authenticated upstream and TLS termination.
- Image tags are pinned by version, not immutable registry digest.

## Publication state

The phase/prerequisite commits are listed in
[`GIT_COMMIT_HISTORY.md`](GIT_COMMIT_HISTORY.md). Normal pushes succeeded. The
release branch advanced from
`90bf34f77346ed0616abd8c9d67edf656f493b87`; a post-push `git fetch` and
`git ls-remote origin refs/heads/master` confirmed that local and remote HEAD
matched at `cfa8f5e00962a7e1e1ac5e50d0d62e7309ae7fb0` after the CI follow-up push.
The release-record refresh adding this follow-up is a separate normal-push
documentation commit; its SHA is recorded in the resulting Git history.
