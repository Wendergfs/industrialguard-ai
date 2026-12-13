"""Synthetic tests for EfficientAD's explicit normal-only batch contract."""

from __future__ import annotations

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from industrialguard.data.discovery import ImageRecord
from industrialguard.data.torch_dataset import IndustrialAnomalyDataset
from tests.governance_fixtures import issue_synthetic_test_authorization
from industrialguard.data.transforms import evaluation_transform
from industrialguard.models.efficientad import (
    EfficientAD,
    _get_images,
    _normal_training_images,
    _preflight_normal_loader,
)


def _batch(labels: list[int], *, label_dtype=torch.int64) -> dict[str, torch.Tensor]:
    return {
        "image": torch.zeros(len(labels), 3, 16, 16),
        "label": torch.tensor(labels, dtype=label_dtype),
    }


def test_entirely_normal_project_batch_is_accepted():
    batch = _batch([0, 0])

    images = _normal_training_images(batch, split_name="training")

    assert images is batch["image"]
    assert _preflight_normal_loader([batch], split_name="training") == 2


@pytest.mark.parametrize("labels", [[1], [0, 1], [1, 0, 1]])
def test_anomalous_and_mixed_training_batches_are_rejected(labels):
    with pytest.raises(ValueError, match="normal-only training"):
        _normal_training_images(_batch(labels), split_name="training")


@pytest.mark.parametrize(
    ("batch", "error", "message"),
    [
        ({"image": torch.zeros(1, 3, 16, 16)}, ValueError, "missing required field"),
        (
            {"image": torch.zeros(1, 3, 16, 16), "label": torch.tensor([0.0])},
            TypeError,
            "integer tensor",
        ),
        (
            {"image": torch.zeros(1, 3, 16, 16), "label": torch.tensor([True])},
            TypeError,
            "integer tensor",
        ),
        (
            {"image": torch.zeros(1, 3, 16, 16), "label": torch.tensor([2])},
            ValueError,
            "labels must be binary",
        ),
        (
            {"image": torch.zeros(2, 3, 16, 16), "label": torch.tensor([0])},
            ValueError,
            "shape",
        ),
        ((torch.zeros(1, 3, 16, 16), torch.tensor([0])), TypeError, "mappings"),
        (torch.zeros(1, 3, 16, 16), TypeError, "mappings"),
    ],
)
def test_missing_ambiguous_or_invalid_batch_labels_fail_closed(batch, error, message):
    with pytest.raises(error, match=message):
        _normal_training_images(batch, split_name="training")


def test_conflicting_label_conventions_are_rejected_as_ambiguous():
    batch = _batch([0])
    batch["is_anomalous"] = torch.tensor([True])

    with pytest.raises(ValueError, match="ambiguous label fields"):
        _normal_training_images(batch, split_name="training")


def test_preflight_checks_all_batches_before_fit_can_start():
    batches = [_batch([0]), _batch([0]), _batch([1])]

    with pytest.raises(ValueError, match="normal-only training"):
        _preflight_normal_loader(batches, split_name="training")


def test_one_shot_iterators_and_empty_loaders_are_rejected():
    with pytest.raises(TypeError, match="re-iterable"):
        _preflight_normal_loader(iter([_batch([0])]), split_name="training")
    with pytest.raises(ValueError, match="loader is empty"):
        _preflight_normal_loader([], split_name="training")


def test_project_normal_only_batch_schema_remains_compatible():
    # IndustrialAnomalyDataset batches use dict fields and int64 0/1 labels.
    batch = {
        **_batch([0, 0]),
        "mask": torch.zeros(2, 1, 16, 16),
        "category": ["synthetic", "synthetic"],
        "sample_id": ["fixture:normal-0", "fixture:normal-1"],
    }

    assert _preflight_normal_loader([batch], split_name="training") == 2


def test_actual_project_dataset_normal_batch_remains_compatible(tmp_path):
    image_path = tmp_path / "normal.png"
    Image.new("RGB", (16, 16), color=(80, 90, 100)).save(image_path)
    record = ImageRecord(
        "synthetic", "fixture", "fixture/train/good/normal.png", "normal", "train", ""
    )
    dataset = IndustrialAnomalyDataset(
        [record],
        {record.image_path: image_path},
        evaluation_transform(16),
        authorization=issue_synthetic_test_authorization(),
    )
    loader = DataLoader(dataset, batch_size=1)

    assert _preflight_normal_loader(loader, split_name="training") == 1


def test_project_dataset_anomaly_is_rejected_before_image_decoding():
    record = ImageRecord(
        "synthetic",
        "fixture",
        "fixture/train/defect/anomalous.png",
        "anomalous",
        "train",
        "defect",
    )
    dataset = IndustrialAnomalyDataset(
        [record],
        {},
        evaluation_transform(16),
        authorization=issue_synthetic_test_authorization(),
    )
    loader = DataLoader(dataset, batch_size=1)

    with pytest.raises(ValueError, match="dataset records contain non-normal"):
        _preflight_normal_loader(loader, split_name="training")


def test_imagenet_class_labels_are_not_misread_as_anomaly_labels():
    images = torch.rand(2, 3, 16, 16)
    class_indices = torch.tensor([4, 9])

    assert _get_images((images, class_indices)) is images
    with pytest.raises(ValueError, match="labels must be binary"):
        _normal_training_images(
            {"image": images, "label": class_indices}, split_name="training"
        )


def test_fit_rejection_precedes_teacher_loading_and_preserves_parameters(
    monkeypatch,
):
    pytest.importorskip("anomalib.models.image.efficient_ad.torch_model")
    model = EfficientAD(model_size="s", teacher_out_channels=8)
    before = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }

    def teacher_load_must_not_run():
        pytest.fail("rejected labels must be detected before loading the Teacher")

    monkeypatch.setattr(model, "_load_teacher", teacher_load_must_not_run)
    with pytest.raises(ValueError, match="normal-only training"):
        model.fit(
            [_batch([0]), _batch([1])],
            [_batch([0])],
            penalty_loader=[],
            max_steps=1,
            authorization=issue_synthetic_test_authorization(),
        )

    after = model.state_dict()
    assert before.keys() == after.keys()
    assert all(torch.equal(before[name], after[name]) for name in before)


def test_anomalous_validation_is_rejected_instead_of_silently_discarded():
    with pytest.raises(ValueError, match="normal-only validation"):
        _preflight_normal_loader([_batch([0]), _batch([1])], split_name="validation")


def test_teacher_parameters_are_frozen():
    pytest.importorskip("anomalib.models.image.efficient_ad.torch_model")
    model = EfficientAD(model_size="s", teacher_out_channels=8)

    assert model.network.teacher.training is False
    assert all(
        not parameter.requires_grad for parameter in model.network.teacher.parameters()
    )
