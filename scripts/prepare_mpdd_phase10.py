"""Inspect a locally acquired MPDD archive and validate an extracted layout.

The default archive lookup is local-only. Inventory mode reads ZIP metadata,
checks the archive digest/CRC, and never decodes pixels or extracts files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from industrialguard.benchmarking.phase10_dataset import (
    MPDD_CATEGORIES,
    discover_mpdd,
    inventory_mpdd_archive,
)

OFFICIAL_REPOSITORY = "https://github.com/stepanje/MPDD"
EXPECTED_ARCHIVE_SHA256 = (
    "6aaf816af1044fea7d19908d939bc5bfffd74fb48122c243dbdf744df67b36e7"
)
EXPECTED_LAYOUT = """\
DATASET_ROOT/
`-- MPDD/
    `-- bracket_black/
        |-- train/good/<normal images>
        |-- validation/
        |   |-- good/<normal images>
        |   `-- <defect-class>/<anomalous images>
        `-- ground_truth/<defect-class>/<matching-stem>[_mask].<image extension>
        ... other categories: bracket_brown, bracket_white, connector, metal_plate, tubes
"""


def _archive_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path(os.environ["INDUSTRIALGUARD_MPDD_ARCHIVE"])
        if os.environ.get("INDUSTRIALGUARD_MPDD_ARCHIVE")
        else None,
        help="Optional archive path; defaults to the configured variable or sole local archive.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            os.environ.get("INDUSTRIALGUARD_MPDD_ROOT", "data/MPDD-extracted")
        ),
    )
    parser.add_argument("--category", choices=MPDD_CATEGORIES, default="bracket_black")
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="Write an archive-layout inventory without extracting or decoding pixels.",
    )
    parser.add_argument(
        "--inventory-output",
        type=Path,
        default=Path("reports/phase10/dataset_inventory.json"),
    )
    args = parser.parse_args()

    archive_path = args.archive
    if archive_path is None:
        candidates = sorted(
            path
            for path in Path("data/raw/mpdd").glob("*")
            if path.is_file()
            and path.suffix.casefold() in {".zip", ".7z", ".tar", ".gz"}
        )
        if len(candidates) != 1:
            print(
                json.dumps(
                    {
                        "archive_status": "ambiguous_or_missing",
                        "candidates": [path.name for path in candidates],
                        "expected_directory": "data/raw/mpdd",
                    },
                    indent=2,
                )
            )
            return 2
        archive_path = candidates[0]

    print(f"Official project source: {OFFICIAL_REPOSITORY}")
    print("Open its README and use the linked VUT SharePoint resource manually.")
    print("No stable direct archive URL is published; this helper will not download.")
    print(f"Expected historical archive SHA-256: {EXPECTED_ARCHIVE_SHA256}")
    if archive_path is not None:
        if not archive_path.is_file():
            print(json.dumps({"archive_status": "missing", "test_data_read": False}))
            return 2
        actual = _archive_digest(archive_path)
        print(
            json.dumps(
                {
                    "archive_status": "sha256_match"
                    if actual == EXPECTED_ARCHIVE_SHA256
                    else "sha256_mismatch",
                    "sha256": actual,
                    "matches_historical_reference": actual == EXPECTED_ARCHIVE_SHA256,
                    "archive_path": str(archive_path),
                    "zip_members_extracted": False,
                },
                indent=2,
            )
        )
        if actual != EXPECTED_ARCHIVE_SHA256:
            return 3
        if args.inventory_only:
            try:
                archive_inventory = inventory_mpdd_archive(
                    archive_path, verify_crc=True
                )
                target = args.inventory_output
                if target.exists():
                    raise FileExistsError(
                        f"Refusing to overwrite existing inventory: {target}"
                    )
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("x", encoding="utf-8", newline="\n") as stream:
                    json.dump(
                        archive_inventory,
                        stream,
                        sort_keys=True,
                        indent=2,
                        allow_nan=False,
                    )
                    stream.write("\n")
            except (OSError, ValueError) as exc:
                print(
                    json.dumps(
                        {
                            "archive_inventory_status": "blocked",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "inventory_output": str(args.inventory_output),
                        },
                        indent=2,
                    )
                )
                return 2
            print(
                json.dumps(
                    {
                        "archive_inventory_status": "validated",
                        "inventory_output": str(target),
                        "inventory_fingerprint": archive_inventory[
                            "inventory_fingerprint"
                        ],
                        "counts": archive_inventory["counts"],
                        "layout": archive_inventory["layout"],
                        "pixel_payloads_decoded": False,
                    },
                    indent=2,
                )
            )
            return 0
    print(
        "Required extracted layout (TEST and quarantined data must remain outside this root):"
    )
    print(EXPECTED_LAYOUT)
    try:
        inventory = discover_mpdd(args.dataset_root, categories=[args.category])
    except (OSError, ValueError, PermissionError) as exc:
        print(
            json.dumps(
                {
                    "layout_status": "not_ready",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "automatic_download": False,
                    "automatic_extraction": False,
                },
                indent=2,
            )
        )
        return 2
    print(
        json.dumps(
            {
                "layout_status": "validated",
                "category": args.category,
                "counts": inventory.counts[args.category],
                "inventory_fingerprint": inventory.fingerprint,
                "source_archive_verified": archive_path is not None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
