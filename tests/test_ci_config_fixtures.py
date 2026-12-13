"""Safety tests for generated, non-sensitive clean-checkout CI configuration."""

from __future__ import annotations

import json

import pytest

from tests.ci_config_fixtures import prepare


def test_ci_configuration_fixtures_are_synthetic_and_idempotent(tmp_path):
    written = prepare(tmp_path)
    assert len(written) == 8

    dataset = json.loads((tmp_path / "configs/dataset.yaml").read_text())
    assert dataset["datasets"]["mpdd"]["categories"]
    assert dataset["datasets"]["mvtec"]["categories"]

    benchmark = json.loads((tmp_path / "configs/benchmark.yaml").read_text())
    assert benchmark["threshold_method"] == "normal_quantile"
    assert benchmark["categories"]["mvtec"] == ["screw", "metal_nut"]

    registry = json.loads(
        (tmp_path / "configs/governance/dataset_governance.json").read_text()
    )
    assert all(
        record["governance_status"] == "AUDIT_PENDING"
        and not record["authorized_usages"]
        for record in registry["datasets"].values()
    )
    assert prepare(tmp_path) == []


def test_ci_configuration_fixtures_refuse_to_overwrite_other_content(tmp_path):
    target = tmp_path / "configs/dataset.yaml"
    target.parent.mkdir(parents=True)
    target.write_text("private local configuration", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to replace"):
        prepare(tmp_path)

    assert target.read_text(encoding="utf-8") == "private local configuration"
