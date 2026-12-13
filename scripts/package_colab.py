"""Build a deterministic, path-safe source package for the Phase 8 Colab notebook."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path

PORTABLE_FILES = (
    Path("README.md"),
    Path("pyproject.toml"),
    Path("notebooks/colab/03_phase8_padim_mpdd_bracket_black.ipynb"),
    Path("reports/dataset_audit/mpdd_inventory.csv"),
    Path("reports/dataset_audit/mvtec_inventory.csv"),
)
PORTABLE_TREES = (Path("src"), Path("scripts"), Path("configs"), Path("docs/research"))
EXCLUDED_PARTS = {
    ".git",
    ".dvc",
    ".venv",
    "venv",
    ".cache",
    "cache",
    "checkpoints",
    "runs",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ipynb_checkpoints",
}
ABSOLUTE_PATH_PATTERNS = (
    re.compile(
        r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/](?:Users|Documents and Settings)[\\/][^\s\"']+",
        re.IGNORECASE,
    ),
    re.compile(r"(?<!\w)/(?:home|Users)/[^\s\"']+"),
)
PACKAGE_PROVENANCE_PATH = ".industrialguard/source_provenance.json"


def _is_excluded(relative_path: Path) -> bool:
    return any(part in EXCLUDED_PARTS for part in relative_path.parts) or any(
        part.endswith((".egg-info",)) for part in relative_path.parts
    )


def _portable_files(root: Path) -> list[Path]:
    candidates = [root / item for item in PORTABLE_FILES]
    for tree in PORTABLE_TREES:
        directory = root / tree
        if directory.is_dir():
            candidates.extend(path for path in directory.rglob("*") if path.is_file())
    missing = [
        path.relative_to(root).as_posix() for path in candidates if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required package inputs are missing: " + ", ".join(missing)
        )
    result: list[Path] = []
    seen: set[str] = set()
    for path in candidates:
        relative = path.relative_to(root)
        if _is_excluded(relative):
            continue
        if path.is_symlink():
            raise ValueError(f"Refusing symlink package input: {relative.as_posix()}")
        name = relative.as_posix()
        if name not in seen:
            seen.add(name)
            result.append(path)
    return sorted(result, key=lambda path: path.relative_to(root).as_posix())


def _payload(path: Path) -> bytes:
    """Return package bytes, clearing transient outputs from code cells."""
    contents = path.read_bytes()
    if path.suffix.lower() == ".ipynb":
        notebook = json.loads(contents.decode("utf-8"))
        for cell in notebook.get("cells", []):
            if cell.get("cell_type") == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
        contents = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode(
            "utf-8"
        )
    return contents


def _package_provenance_payload(project_root: Path) -> bytes:
    source_root = Path(__file__).resolve().parents[1] / "src"
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    from industrialguard.mlops.provenance import package_source_provenance

    value = package_source_provenance(project_root)
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def _validate_portable_text(contents: bytes, suffix: str, relative: str) -> None:
    if suffix.lower() not in {
        ".py",
        ".toml",
        ".yaml",
        ".yml",
        ".md",
        ".json",
        ".ipynb",
        ".txt",
        ".csv",
    }:
        return
    try:
        text = contents.decode("utf-8")
    except UnicodeDecodeError:
        return
    if any(pattern.search(text) for pattern in ABSOLUTE_PATH_PATTERNS):
        raise ValueError(f"Personal local path found in package input: {relative}")


def build_package(
    project_root: Path, destination: Path, *, overwrite: bool = False
) -> tuple[int, int]:
    """Create a reproducible ZIP; return (file count, byte size)."""
    root = project_root.resolve()
    target = destination.resolve()
    if not target.parent.is_dir():
        raise FileNotFoundError("Output directory does not exist")
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError("Output must be inside the project root") from exc
    if target == root or target.suffix.lower() != ".zip":
        raise ValueError("Output must be a .zip file inside the project root")
    if target.exists() and not overwrite:
        raise FileExistsError(
            "Output already exists; choose another path or pass --overwrite"
        )

    files = _portable_files(root)
    payloads: dict[str, bytes] = {}
    for path in files:
        relative = path.relative_to(root).as_posix()
        payload = _payload(path)
        _validate_portable_text(payload, path.suffix, relative)
        payloads[relative] = payload
    if PACKAGE_PROVENANCE_PATH in payloads:
        raise ValueError("Package provenance path is reserved")
    provenance_payload = _package_provenance_payload(root)
    _validate_portable_text(provenance_payload, ".json", PACKAGE_PROVENANCE_PATH)
    payloads[PACKAGE_PROVENANCE_PATH] = provenance_payload

    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, suffix=".tmp", delete=False
        ) as temporary:
            temporary_name = temporary.name
        with zipfile.ZipFile(
            temporary_name, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
        ) as archive:
            for relative in sorted(payloads):
                info = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, payloads[relative])
        with zipfile.ZipFile(temporary_name) as archive:
            bad_member = archive.testzip()
            if bad_member:
                raise zipfile.BadZipFile(f"ZIP CRC validation failed: {bad_member}")
        if target.exists() and not overwrite:
            raise FileExistsError("Output appeared during package creation")
        os.replace(temporary_name, target)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)
    return len(payloads), target.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("industrialguard_colab_phase8_portable.zip")
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the explicitly named output ZIP",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = args.output if args.output.is_absolute() else root / args.output
    count, size = build_package(root, destination, overwrite=args.overwrite)
    print(f"Created {destination} ({count} files, {size} bytes)")


if __name__ == "__main__":
    main()
