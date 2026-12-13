"""Local artifact-store boundary with root-confined paths and atomic writes."""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Protocol


class ArtifactStore(Protocol):
    def save(self, inspection_id: str, name: str, payload: bytes) -> str: ...

    def resolve(self, relative: str | None) -> Path | None: ...

    def delete(self, relative: str | None) -> None: ...


class LocalArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def save(self, inspection_id: str, name: str, payload: bytes) -> str:
        try:
            canonical_id = str(uuid.UUID(inspection_id))
        except ValueError as exc:
            raise ValueError("Inspection artifact identity must be a UUID") from exc
        if name not in {
            "original.jpg",
            "original.png",
            "original.bmp",
            "original.tiff",
            "original.webp",
            "anomaly-map.json",
        }:
            raise ValueError("Unsupported inspection artifact name")
        collection = self.root / "inspections"
        collection.mkdir(parents=True, exist_ok=True)
        resolved_collection = collection.resolve()
        if resolved_collection.parent != self.root:
            raise ValueError("Artifact path escapes the configured storage root")
        directory = collection / canonical_id
        directory.mkdir(exist_ok=True)
        resolved_directory = directory.resolve()
        if resolved_directory.parent != resolved_collection:
            raise ValueError("Artifact path escapes the configured storage root")
        relative = f"inspections/{canonical_id}/{name}"
        destination = directory / name
        temporary = destination.with_name(destination.name + ".tmp")
        try:
            with temporary.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        return relative

    def resolve(self, relative: str | None) -> Path | None:
        if not relative:
            return None
        candidate = (self.root / relative).resolve()
        if self.root not in candidate.parents or not candidate.is_file():
            return None
        return candidate

    def delete(self, relative: str | None) -> None:
        path = self.resolve(relative)
        if path is not None:
            path.unlink(missing_ok=True)
