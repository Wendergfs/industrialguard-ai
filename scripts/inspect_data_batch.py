"""Build a small cache and print one CPU batch from a configured dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from industrialguard.data.data_module import IndustrialDataModule
from industrialguard.data.dataset_audit import read_config
from industrialguard.data.governance_enforcement import (
    authorize_targets,
    sample_ids_for_targets,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("mpdd", "mvtec"), default=None)
    parser.add_argument("--category", action="append", dest="categories")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--experiment-config", default="configs/experiment.yaml")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-per-split", type=int, default=4)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--governance-manifest", action="append", required=True)
    parser.add_argument(
        "--governance-registry",
        default="configs/governance/dataset_governance.json",
    )
    parser.add_argument("--trust-root-registry")
    parser.add_argument("--trust-root-registry-sha256")
    args = parser.parse_args()
    experiment = (
        read_config(args.experiment_config)
        if Path(args.experiment_config).is_file()
        else {}
    )
    dataset = args.dataset or experiment.get("dataset", "mpdd")
    categories = args.categories or experiment.get("categories", [])
    if len(categories) != 1:
        parser.error(
            "Select exactly one --category so authorization remains category-scoped"
        )
    authorizations = authorize_targets(
        args.governance_manifest,
        args.governance_registry,
        targets={dataset: categories},
        usage="training",
        sample_ids_by_target=sample_ids_for_targets(
            args.governance_manifest,
            targets={dataset: categories},
            usage="training",
        ),
        trust_root_registry_path=args.trust_root_registry,
        expected_trust_root_registry_sha256=args.trust_root_registry_sha256,
    )
    module = IndustrialDataModule(
        dataset,
        categories,
        dataset_config=args.dataset_config,
        experiment_config=args.experiment_config,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        limit_per_split=args.limit_per_split,
        cache_dir=args.cache_dir,
        authorization=authorizations[(dataset, categories[0])],
    )
    module.setup()
    batch = next(iter(module.train_dataloader()))
    print(f"dataset={module.dataset_name} categories={module.categories}")
    print(
        f"split_sizes={ {name: len(items) for name, items in module.split_records.items()} }"
    )
    print(
        f"image_shape={tuple(batch['image'].shape)} mask_shape={tuple(batch['mask'].shape)}"
    )
    print(f"labels={batch['label'].tolist()} device={batch['image'].device.type}")
    print(f"sample_ids={batch['sample_id']}")


if __name__ == "__main__":
    main()
