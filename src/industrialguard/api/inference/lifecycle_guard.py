"""Require an integrity-verified registry pair before real inference."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from industrialguard.api.inference.base import (
    InferenceInput,
    InferenceProvider,
    InferenceResult,
    ModelInfo,
)
from industrialguard.mlops.dagshub_registry import DagsHubModelRegistry
from industrialguard.mlops.model_lifecycle import FilesystemModelRegistry, RegistryError


class RegisteredInferenceProvider:
    """Thin guard binding Phase 11 provider paths to Phase 12 manifests."""

    def __init__(
        self,
        provider: InferenceProvider,
        project_root: Path,
        *,
        registry: DagsHubModelRegistry | FilesystemModelRegistry | None = None,
    ):
        self.provider = provider
        self.project_root = project_root.resolve()
        # Runtime default is remote. Tests may inject an explicit synthetic registry;
        # no registry directory or implicit filesystem fallback is accepted here.
        self.registry = registry or DagsHubModelRegistry(self.project_root)
        self.provider_name = provider.provider_name

    def is_available(self) -> bool:
        model_kind = getattr(self.provider, "model_kind", None)
        if model_kind not in {"padim", "patchcore", "ensemble"}:
            return False
        scales = list(getattr(self.provider, "_scales", ()))
        profile = "single" if scales == [1.0] else "multiscale"
        registered_categories = {
            item.manifest["category"]
            for item in self.registry.list_versions(model_kind, verify=False)
            if item.manifest["profile"] == profile
        }
        available_categories = {
            item.model_id.rsplit(":", 1)[-1]
            for item in self.provider.list_models()
            if item.available
        }
        return self.provider.is_available() and bool(
            registered_categories & available_categories
        )

    def list_models(self) -> list[ModelInfo]:
        scales = list(getattr(self.provider, "_scales", ()))
        profile = "single" if scales == [1.0] else "multiscale"
        model_kind = getattr(self.provider, "model_kind", None)
        if model_kind not in {"padim", "patchcore", "ensemble"}:
            return []
        manifests = {
            entry.manifest["category"]: entry.manifest
            for entry in self.registry.list_versions(model_kind, verify=False)
            if entry.manifest["profile"] == profile
        }
        output = []
        for item in self.provider.list_models():
            category = item.model_id.rsplit(":", 1)[-1]
            manifest = manifests.get(category)
            metadata = dict(item.metadata)
            if manifest is None:
                output.append(replace(item, available=False, metadata=metadata))
                continue
            metadata.update(
                {
                    "registry_profile": profile,
                    "checkpoint_sha256": ",".join(
                        artifact["sha256"]
                        for artifact in manifest["checkpoint_artifacts"]
                    ),
                    "calibration_sha256": manifest["calibration_artifact"]["sha256"],
                    "configuration_fingerprint": manifest["configuration_fingerprint"],
                }
            )
            output.append(
                replace(
                    item,
                    version=f"phase12:{manifest['model_version']}",
                    available=item.available,
                    metadata=metadata,
                )
            )
        return output

    def predict(self, image: InferenceInput) -> InferenceResult:
        category = image.metadata.get("category")
        model_kind = getattr(self.provider, "model_kind", None)
        scales = list(getattr(self.provider, "_scales", ()))
        if not isinstance(category, str) or model_kind not in {
            "padim",
            "patchcore",
            "ensemble",
        }:
            raise RegistryError(
                "Real inference requires a registered model and explicit category"
            )
        profile = "single" if scales == [1.0] else "multiscale"
        matches = [
            item.manifest
            for item in self.registry.list_versions(model_kind, verify=False)
            if item.manifest["category"] == category
            and item.manifest["profile"] == profile
        ]
        match = (
            max(matches, key=lambda item: int(item["model_version"]))
            if matches
            else None
        )
        if match is None:
            raise RegistryError(
                "No registered model version matches category and inference profile"
            )
        verified = self.registry.resolve(
            model_kind, match["model_version"], verify=True
        ).manifest
        expected = {
            item["component_model"]: (self.project_root / item["path"]).resolve()
            for item in verified["checkpoint_artifacts"]
        }
        settings = getattr(self.provider, "settings", None)
        calibration_path_method = getattr(self.provider, "_calibration_path", None)
        if settings is None or not callable(calibration_path_method):
            raise RegistryError(
                "Configured real provider does not expose verifiable artifact identities"
            )
        actual_root = settings.phase11_artifact_root.resolve()
        for component, registered_path in expected.items():
            if (
                actual_root / component / category / "model.pt"
            ).resolve() != registered_path:
                raise RegistryError(
                    "Configured inference checkpoint differs from registered version"
                )
        actual_calibration = calibration_path_method(model_kind, category).resolve()
        registered_calibration = (
            self.project_root / verified["calibration_artifact"]["path"]
        ).resolve()
        if actual_calibration != registered_calibration:
            raise RegistryError(
                "Configured inference calibration differs from registered version"
            )
        result = self.provider.predict(image)
        metadata = dict(result.anomaly_map_metadata or {})
        metadata["model_registry_version"] = verified["model_version"]
        metadata["model_configuration_fingerprint"] = verified[
            "configuration_fingerprint"
        ]
        return replace(
            result,
            model_version=verified["model_version"],
            anomaly_map_metadata=metadata,
        )
