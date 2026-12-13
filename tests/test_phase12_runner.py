"""Synthetic-only safeguards for the isolated Phase 12 runner."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from industrialguard.experiments import phase12_runner as runner
from industrialguard.models.padim import PaDiM


def _png(color: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (20, 20), color=color)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _row(role: str, number: int, payload: bytes) -> dict[str, object]:
    stem = f"{number:03d}"
    return {
        "sample_id": f"mpdd-bracket_black-train-good-{stem}",
        "dataset_id": "mpdd",
        "category": "bracket_black",
        "role": role,
        "split": "train" if role == "TRAIN" else "validation",
        "label": 0,
        "image_ref": f"MPDD/bracket_black/train/good/{stem}.png",
        "image_sha256": hashlib.sha256(payload).hexdigest(),
        "mask_ref": None,
        "mask_sha256": None,
        "quarantined": False,
        "exposure_status": "UNEXPOSED_VERIFIED",
    }


def _projection(
    train_payloads: tuple[bytes, ...], validation_payloads: tuple[bytes, ...]
) -> dict[str, object]:
    rows = [
        *[
            _row("TRAIN", index, payload)
            for index, payload in enumerate(train_payloads)
        ],
        *[
            _row("VALIDATION", index + len(train_payloads), payload)
            for index, payload in enumerate(validation_payloads)
        ],
    ]
    body = {
        "schema_name": "industrialguard.phase12_scope_projection",
        "schema_version": 1,
        "experiment_id": runner.EXPERIMENT_ID,
        "dataset_id": "mpdd",
        "category": "bracket_black",
        "archive_sha256": runner.EXPECTED_ARCHIVE_SHA256,
        "source_manifest": {
            "manifest_fingerprint": runner.SOURCE_MANIFEST_FINGERPRINT,
            "split_fingerprint": runner.SOURCE_SPLIT_FINGERPRINT,
        },
        "scope_policy": {
            "training_role": "TRAIN",
            "validation_role": "VALIDATION",
            "train_count": len(train_payloads),
            "validation_count": len(validation_payloads),
            "label": 0,
            "test_or_quarantine_included": False,
        },
        "records": rows,
    }
    return runner.seal_scope_projection(body)


def _synthetic_archive(
    path: Path,
    train_payloads: tuple[bytes, ...],
    validation_payloads: tuple[bytes, ...],
) -> tuple[dict[str, object], str]:
    document = _projection(train_payloads, validation_payloads)
    test_payload = _png((255, 0, 0))
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for row, payload in zip(
            document["records"], (*train_payloads, *validation_payloads), strict=True
        ):
            archive.writestr(str(row["image_ref"]), payload)
        # This member is deliberately outside the scope; the loader must never select it.
        archive.writestr("MPDD/bracket_black/test/hole/999.png", test_payload)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    document["archive_sha256"] = digest
    document = runner.seal_scope_projection(runner._scope_body(document))
    return document, digest


def _install_synthetic_pins(
    monkeypatch: pytest.MonkeyPatch,
    document: dict[str, object],
    digest: str,
    train_count: int,
    validation_count: int,
) -> None:
    monkeypatch.setattr(runner, "EXPECTED_ARCHIVE_SHA256", digest)
    monkeypatch.setattr(
        runner, "EXPECTED_SCOPE_FINGERPRINT", str(document["scope_fingerprint"])
    )
    monkeypatch.setattr(runner, "EXPECTED_TRAIN_COUNT", train_count)
    monkeypatch.setattr(runner, "EXPECTED_VALIDATION_COUNT", validation_count)


def test_synthetic_scope_projection_has_expected_membership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _projection(
        (_png((0, 0, 0)), _png((10, 10, 10))),
        (_png((20, 20, 20)),),
    )
    _install_synthetic_pins(monkeypatch, document, runner.EXPECTED_ARCHIVE_SHA256, 2, 1)
    train, validation = runner.validate_scope_projection(document)
    assert len(train) == 2
    assert len(validation) == 1
    assert not (
        {row["sample_id"] for row in train} & {row["sample_id"] for row in validation}
    )
    assert all(
        row["label"] == 0 and row["quarantined"] is False for row in train + validation
    )


def test_archive_digest_mismatch_fails_before_zip_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_path = tmp_path / "not-a-zip.bin"
    archive_path.write_bytes(b"synthetic-mismatch")
    document = _projection((_png((0, 0, 0)),), (_png((1, 1, 1)),))

    def should_not_open(*args: object, **kwargs: object) -> None:
        pytest.fail("ZIP was opened before archive SHA validation")

    monkeypatch.setattr(runner.zipfile, "ZipFile", should_not_open)
    monkeypatch.setattr(runner, "EXPECTED_ARCHIVE_SHA256", "0" * 64)
    with pytest.raises(runner.Phase12PreflightError, match="refusing to open"):
        runner.validate_archive_scope(archive_path, document)


@pytest.mark.parametrize(
    ("field", "value"),
    [("role", "QUARANTINED"), ("quarantined", True), ("label", 1)],
)
def test_quarantined_or_anomalous_rows_are_rejected(
    field: str, value: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    document = _projection((_png((0, 0, 0)),), (_png((1, 1, 1)),))
    document["records"][0][field] = value
    resealed = runner.seal_scope_projection(runner._scope_body(document))
    monkeypatch.setattr(
        runner, "EXPECTED_SCOPE_FINGERPRINT", str(resealed["scope_fingerprint"])
    )
    monkeypatch.setattr(runner, "EXPECTED_TRAIN_COUNT", 1)
    monkeypatch.setattr(runner, "EXPECTED_VALIDATION_COUNT", 1)
    with pytest.raises(runner.Phase12PreflightError):
        runner.validate_scope_projection(resealed)


def test_scope_loader_never_selects_test_archive_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_payloads = (_png((10, 20, 30)), _png((40, 50, 60)))
    validation_payloads = (_png((70, 80, 90)),)
    archive_path = tmp_path / "synthetic_mpdd.zip"
    document, digest = _synthetic_archive(
        archive_path, train_payloads, validation_payloads
    )
    _install_synthetic_pins(monkeypatch, document, digest, 2, 1)
    verification = runner.validate_archive_scope(archive_path, document)
    assert verification.to_dict()["sample_hashes_verified"] == 3
    assert verification.to_dict()["test_or_quarantine_rows_selected"] == 0

    train_loader, validation_loader, permit, materialized = (
        runner.build_phase12_loaders(
            archive_path,
            document,
            archive_verification=verification,
            cache_root=tmp_path / "cache",
            image_size=16,
            batch_size=1,
        )
    )
    permit.verify_loader(train_loader, role="TRAIN")
    permit.verify_loader(validation_loader, role="VALIDATION")
    selected_paths = {
        record.image_path
        for loader in (train_loader, validation_loader)
        for record in loader.dataset.records
    }
    assert len(train_loader.dataset) == 2
    assert len(validation_loader.dataset) == 1
    assert all("/test/" not in f"/{path}" for path in selected_paths)
    assert materialized["materialized_images"] == 3
    assert materialized["materialized_masks"] == 0
    seen = {
        sample_id
        for loader in (train_loader, validation_loader)
        for batch in loader
        for sample_id in batch["sample_id"]
    }
    assert seen == {row["sample_id"] for row in document["records"]}
    assert all("999" not in sample_id for sample_id in seen)


class _TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(torch.eye(3).reshape(3, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.nn.functional.avg_pool2d(images, kernel_size=2))


def test_synthetic_phase12_fit_uses_existing_padim_algorithm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_payloads = (_png((10, 30, 50)), _png((20, 40, 60)))
    validation_payloads = (_png((70, 90, 110)),)
    archive_path = tmp_path / "synthetic_fit.zip"
    document, digest = _synthetic_archive(
        archive_path, train_payloads, validation_payloads
    )
    _install_synthetic_pins(monkeypatch, document, digest, 2, 1)
    proof = runner.validate_archive_scope(archive_path, document)
    train_loader, _, permit, _ = runner.build_phase12_loaders(
        archive_path,
        document,
        archive_verification=proof,
        cache_root=tmp_path / "fit-cache",
        image_size=16,
        batch_size=1,
    )
    model = PaDiM(
        backbone=_TinyBackbone(),
        backbone_name="resnet18",
        pretrained=False,
        feature_dim=2,
        covariance_epsilon=1e-4,
        patch_batch_size=32,
        smoothing_sigma=0.0,
        seed=42,
        device="cpu",
    )
    model.fit_phase12_exploratory(train_loader, scope=permit)
    assert model.fitted
    with pytest.raises(PermissionError, match="validator-issued"):
        model.fit([{"image": torch.zeros((1, 3, 16, 16))}])


def test_production_clis_do_not_import_phase12_override() -> None:
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "scripts/train_model.py",
        "scripts/evaluate_model.py",
        "scripts/run_benchmark.py",
    ):
        content = (root / relative).read_text(encoding="utf-8")
        assert "industrialguard.experiments.phase12_runner" not in content
    assert "--governance-manifest" in (root / "scripts/train_model.py").read_text(
        encoding="utf-8"
    )
