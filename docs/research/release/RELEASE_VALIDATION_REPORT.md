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
| Full Python suite in `.venv` | 573 passed, 8 skipped |
| Ruff check (`src scripts tests`) | Pass after three targeted lint corrections |
| Ruff format check (`src scripts tests`) | Pass after formatting four targeted files |
| Mypy (`src scripts`) | Pass, 119 source files |
| `git diff --check` | Pass; Git reports existing LF-to-CRLF working-copy warnings |
| Frontend tests | 19 passed, 2 test files |
| Frontend TypeScript/Vite production build | Pass |
| `pip check` in `.venv` | Fail: installed `asyncssh 2.24.1` requires `cryptography>=48.0.1`, installed version is `43.0.3`. The checked-in DVC requirements pin `asyncssh==2.23.1` and `cryptography==43.0.3`; no package was changed. |
| Docker Compose static validation | Pass for base and model-overlay configurations using `.env.example`; no `.env` was created. |
| Docker Engine | Blocked: `docker info` cannot access `npipe:////./pipe/docker_engine`; Docker Desktop processes exist, but `com.docker.service` is stopped. |
| Docker image build and runtime | Not run; requires a working Docker Engine. |
| Secret scan | No Gitleaks/TruffleHog/detect-secrets executable is installed. A local pattern scan found no private-key headers or common cloud/Git-provider token signatures. |

The complete test run used the project virtual environment, with no archive
environment variables configured. Tests were synthetic/unit tests and did not
read MPDD or MVTec archives.

## Exclusions

The source Colab notebook contains 167 saved outputs and 11 execution counts.
Generated PNG diagnostic images, phase execution JSON/CSV outputs, local MLflow
data, DVC local configuration/cache, model checkpoints, and all dataset files
were excluded from source staging. They remain untouched in the working tree.

`.env` is absent. `.env.example` contains placeholders. `.dvc/config.local` is
ignored by Git and was not read or staged.

## Publication state

The phase/prerequisite commits are listed in
[`GIT_COMMIT_HISTORY.md`](GIT_COMMIT_HISTORY.md). After `git fetch origin`,
`origin/master` remained at `90bf34f77346ed0616abd8c9d67edf656f493b87`; at
that check the local branch was nine commits ahead with no divergence. The
normal push and final remote-HEAD verification are performed after this release
record update is committed. The final release report must be updated if that
push does not complete successfully.
