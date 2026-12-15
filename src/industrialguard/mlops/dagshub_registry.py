"""DagsHub-backed MLflow Model Registry adapter.

The remote MLflow registry is authoritative. Local checkpoint/calibration paths
in imported manifests are verified as mounted deployment artifacts; this class
never falls back to the filesystem registry when remote access fails.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from industrialguard.mlops.model_lifecycle import (
    FilesystemModelRegistry,
    ModelVersion,
    RegistryError,
)
from industrialguard.mlops.tracking import (
    configure_dagshub_client,
)

MANIFEST_PATH_TAG = "industrialguard.manifest_artifact_path"


class DagsHubModelRegistry:
    """Read and verify model-version manifests stored in MLflow run artifacts."""

    def __init__(
        self,
        project_root: Path,
        *,
        mlflow_module: Any | None = None,
        client: Any | None = None,
    ) -> None:
        self.project_root = project_root.resolve()
        if mlflow_module is None and client is None:
            try:
                import mlflow as mlflow_module
            except ImportError as exc:
                raise RegistryError("MLflow runtime dependency is unavailable") from exc
        if mlflow_module is not None:
            try:
                configure_dagshub_client(mlflow_module)
                client = client or mlflow_module.tracking.MlflowClient()
            except Exception:  # noqa: BLE001 - remote SDKs use varying errors.
                raise RegistryError(
                    "DagsHub Model Registry is unavailable; credentials were omitted"
                ) from None
        if client is None:
            raise RegistryError("DagsHub Model Registry client is unavailable")
        self.client = client
        self._local_artifact_verifier = FilesystemModelRegistry(
            self.project_root,
            self.project_root / "reports" / "phase12" / "model_registry",
        )

    @staticmethod
    def _validate_manifest_path(value: Any) -> str:
        if not isinstance(value, str):
            raise RegistryError("Remote model version has no manifest artifact tag")
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise RegistryError("Remote model manifest artifact path is unsafe")
        return path.as_posix()

    def _manifest_for(self, remote_version: Any, *, verify: bool) -> ModelVersion:
        run_id = getattr(remote_version, "run_id", None)
        tags = getattr(remote_version, "tags", {}) or {}
        artifact_path = self._validate_manifest_path(tags.get(MANIFEST_PATH_TAG))
        if not isinstance(run_id, str) or not run_id:
            raise RegistryError("Remote model version has no source MLflow run")
        try:
            with tempfile.TemporaryDirectory(
                prefix="industrialguard-model-manifest-"
            ) as tmp:
                local_path = Path(
                    self.client.download_artifacts(run_id, artifact_path, dst_path=tmp)
                )
                if not local_path.resolve().is_relative_to(Path(tmp).resolve()):
                    raise RegistryError(
                        "Downloaded model manifest escaped temporary storage"
                    )
                manifest = json.loads(local_path.read_text(encoding="utf-8"))
        except RegistryError:
            raise
        except Exception:  # noqa: BLE001 - do not leak SDK/auth details.
            raise RegistryError(
                "Unable to retrieve a DagsHub model-version manifest; credentials were omitted"
            ) from None
        if not isinstance(manifest, dict):
            raise RegistryError("Remote model-version manifest is malformed")
        if manifest.get("model_name") != getattr(remote_version, "name", None) or str(
            manifest.get("model_version")
        ) != str(getattr(remote_version, "version", None)):
            raise RegistryError("Remote registry identity differs from its manifest")
        try:
            from industrialguard.mlops.model_lifecycle import validate_manifest

            validate_manifest(manifest)
            if verify:
                self._local_artifact_verifier.verify_artifacts(manifest)
        except RegistryError:
            raise
        except Exception:  # noqa: BLE001 - SDK versions expose different errors.
            raise RegistryError(
                "Remote model-version manifest failed validation"
            ) from None
        return ModelVersion(manifest)

    def list_versions(
        self, model_name: str, *, verify: bool = True
    ) -> list[ModelVersion]:
        if model_name not in {"padim", "patchcore", "ensemble"}:
            raise RegistryError("Unknown model registry name")
        try:
            remote = self.client.search_model_versions(f"name='{model_name}'")
            entries = [self._manifest_for(item, verify=verify) for item in remote]
        except RegistryError:
            raise
        except Exception:  # noqa: BLE001 - SDK versions expose different errors.
            raise RegistryError(
                "DagsHub Model Registry query failed; credentials were omitted"
            ) from None
        return sorted(entries, key=lambda item: int(item.version))

    def resolve(
        self, model_name: str, version: str, *, verify: bool = True
    ) -> ModelVersion:
        try:
            remote = self.client.get_model_version(model_name, version)
        except Exception:  # noqa: BLE001 - SDK versions expose different errors.
            raise RegistryError("Remote model version is unavailable") from None
        return self._manifest_for(remote, verify=verify)

    def download_model_artifact(
        self, model_name: str, version: str, artifact_path: str, destination: Path
    ) -> Path:
        """Download a registered artifact to a caller-selected local directory."""
        manifest = self.resolve(model_name, version, verify=False).manifest
        relative = self._validate_manifest_path(artifact_path)
        expected = {
            item["path"]: item["sha256"]
            for item in [
                *manifest["checkpoint_artifacts"],
                manifest["calibration_artifact"],
            ]
        }
        if relative not in expected:
            raise RegistryError("Requested path is not a registered model artifact")
        remote = self.client.get_model_version(model_name, version)
        run_id = getattr(remote, "run_id", None)
        if not isinstance(run_id, str) or not run_id:
            raise RegistryError("Remote model version has no artifact source")
        destination.mkdir(parents=True, exist_ok=True)
        try:
            downloaded = Path(
                self.client.download_artifacts(
                    run_id, relative, dst_path=str(destination)
                )
            )
        except Exception:  # noqa: BLE001 - SDK versions expose different errors.
            raise RegistryError("DagsHub model artifact download failed") from None
        if (
            not downloaded.resolve().is_relative_to(destination.resolve())
            or not downloaded.is_file()
        ):
            raise RegistryError(
                "Downloaded artifact is outside destination or not a file"
            )
        from industrialguard.mlops.model_lifecycle import sha256_file

        if sha256_file(downloaded) != expected[relative]:
            raise RegistryError("Downloaded model artifact SHA-256 mismatch")
        return downloaded
