"""Install synthetic, non-sensitive configuration fixtures for clean CI jobs.

Project configuration is intentionally versioned through DVC and is absent from
ordinary source checkouts. These fixtures let unit and CLI tests run without
fetching DVC objects or publishing private configuration. Existing files are
never overwritten: an existing target must already match the fixture exactly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def fixture_files() -> dict[str, Any]:
    """Return minimal synthetic configuration required by the test suite."""
    mpdd_categories = [
        "bracket_black",
        "bracket_brown",
        "bracket_white",
        "connector",
        "metal_plate",
        "tubes",
    ]
    mvtec_categories = [
        "carpet",
        "grid",
        "leather",
        "tile",
        "wood",
        "bottle",
        "cable",
        "capsule",
        "hazelnut",
        "metal_nut",
        "pill",
        "screw",
        "toothbrush",
        "transistor",
        "zipper",
    ]
    return {
        "configs/dataset.yaml": {
            "datasets": {
                "mpdd": {"categories": mpdd_categories},
                "mvtec": {"categories": mvtec_categories},
            }
        },
        "configs/benchmark.yaml": {
            "categories": {"mpdd": mpdd_categories, "mvtec": ["screw", "metal_nut"]},
            "threshold_method": "normal_quantile",
            "diagnostic_policy": "representative",
            "device": "cpu",
            "batch_size": 8,
            "image_size": 256,
            "seed": 42,
            "validation_fraction": 0.1,
        },
        "configs/models/padim.yaml": {
            "model": "padim",
            "backbone": "resnet18",
            "pretrained": False,
            "image_size": 256,
            "batch_size": 8,
            "threshold_method": "normal_quantile",
        },
        "configs/models/patchcore.yaml": {
            "model": "patchcore",
            "backbone": "resnet18",
            "pretrained": False,
            "image_size": 256,
            "batch_size": 8,
            "threshold_method": "normal_quantile",
            "collect_diagnostics": False,
        },
        "configs/models/efficientad.yaml": {
            "model": "efficientad",
            "pretrained": False,
            "image_size": 256,
            "batch_size": 8,
            "threshold_method": "normal_quantile",
        },
        "configs/experiment.yaml": {"augmentation": {}},
        "configs/governance/dataset_governance.json": {
            "schema_name": "industrialguard.dataset_governance_registry",
            "schema_version": "1.0",
            "evaluation_protocol": {"version": "phase10-v1.0", "status": "LOCKED"},
            "datasets": {
                dataset: {
                    "governance_status": "AUDIT_PENDING",
                    "license_status": "UNRESOLVED",
                    "authorized_usages": [],
                    "evidence_refs": [],
                }
                for dataset in ("mpdd", "mvtec")
            },
        },
        "configs/governance/quarantine_registry.json": {
            "schema_name": "industrialguard.quarantine_registry",
            "schema_version": "1.0",
            "entries": [],
        },
        "configs/inference/phase11_ensemble.json": {
            "default_weights": {"padim": 1.0, "patchcore": 1.0},
            "category_weights": {},
        },
    }


def prepare(root: Path) -> list[Path]:
    """Write fixture JSON files under ``root``, refusing all content conflicts."""
    written: list[Path] = []
    for relative, value in fixture_files().items():
        path = root / relative
        expected = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()
        if path.exists():
            if path.read_bytes() != expected:
                raise FileExistsError(
                    f"Refusing to replace non-fixture configuration: {relative}"
                )
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(expected)
        written.append(path)
    return written


def main() -> None:
    """Prepare the clean checkout rooted at the current working directory."""
    root = Path.cwd()
    written = prepare(root)
    print(f"Prepared {len(written)} synthetic CI configuration fixtures.")


if __name__ == "__main__":
    main()
