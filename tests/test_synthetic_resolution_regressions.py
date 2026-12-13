"""Synthetic-only regression checks for resize and anomaly-map semantics."""

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from industrialguard.data.transforms import (
    ImageTransform,
    MaskTransform,
    PairedTransform,
)
from industrialguard.evaluation.metrics import segmentation_metrics
from industrialguard.models.postprocessing import gaussian_smooth


def _square_fixture(box: tuple[int, int, int, int] = (30, 30, 34, 34)):
    image = Image.new("RGB", (64, 64), (0, 0, 0))
    mask = Image.new("L", (64, 64), 0)
    for y in range(box[1], box[3]):
        for x in range(box[0], box[2]):
            image.putpixel((x, y), (255, 255, 255))
            mask.putpixel((x, y), 255)
    return image, mask


def test_image_resize_uses_bilinear_interpolation():
    image = Image.new("RGB", (2, 2), (0, 0, 0))
    image.putpixel((0, 0), (255, 255, 255))

    resized = ImageTransform(3, normalize=False)(image)

    assert resized.shape == (3, 3, 3)
    assert 0 < resized[0, 1, 1] < 1
    assert torch.equal(resized[0], resized[1])


@pytest.mark.parametrize(
    ("size", "expected_area"), [(64, 16), (32, 4), (16, 1), (8, 0)]
)
def test_tiny_synthetic_defect_retention_and_alignment(size, expected_area):
    image, mask = _square_fixture()
    image_tensor, mask_tensor = PairedTransform(size, normalize=False)(image, mask)

    assert image_tensor.shape == (3, size, size)
    assert mask_tensor.shape == (1, size, size)
    assert set(torch.unique(mask_tensor).tolist()) <= {0.0, 1.0}
    actual_area = int(mask_tensor.sum().item())
    assert actual_area == expected_area

    original_fraction = 16 / (64 * 64)
    resized_fraction = actual_area / (size * size)
    assert resized_fraction / original_fraction == pytest.approx(
        1.0 if actual_area else 0.0
    )

    # At 16x16 bilinear image evidence is subpixel and nearest-neighbor masks
    # retain one pixel; at 8x8 the mask drops the defect entirely.
    if size == 16:
        assert 0 < image_tensor.max().item() < 0.5
        assert actual_area == 1
    if size == 8:
        assert image_tensor.max().item() > 0
        assert actual_area == 0


def test_mask_resize_is_nearest_neighbor_binary_and_preserves_geometry():
    image, mask = _square_fixture()
    resized_image = ImageTransform(32, normalize=False)(image)
    resized_mask = MaskTransform(32)(mask)

    assert resized_image.shape[-2:] == resized_mask.shape[-2:]
    assert int(resized_mask.sum().item()) == 4
    assert set(torch.unique(resized_mask).tolist()) == {0.0, 1.0}
    # The solid synthetic marker remains centered after paired resizing.
    coordinates = torch.arange(32, dtype=torch.float32)
    yy, xx = torch.meshgrid(coordinates, coordinates, indexing="ij")
    center_x = (xx * resized_mask[0]).sum() / resized_mask.sum()
    center_y = (yy * resized_mask[0]).sum() / resized_mask.sum()
    assert center_x.item() == pytest.approx(15.5)
    assert center_y.item() == pytest.approx(15.5)


def test_synthetic_anomaly_map_interpolation_threshold_and_smoothing_are_stable():
    coarse = torch.tensor([[[[0.0, 1.0], [2.0, 3.0]]]])
    interpolated = F.interpolate(
        coarse, size=(4, 4), mode="bilinear", align_corners=False
    )
    repeated = F.interpolate(coarse, size=(4, 4), mode="bilinear", align_corners=False)
    assert interpolated.shape == (1, 1, 4, 4)
    assert torch.equal(interpolated, repeated)

    threshold = 1.5
    prediction = interpolated[0, 0] >= threshold
    expected = torch.tensor(
        [
            [False, False, False, False],
            [False, False, False, True],
            [True, True, True, True],
            [True, True, True, True],
        ]
    )
    assert torch.equal(prediction, expected)
    scores = segmentation_metrics(expected, interpolated[0, 0], threshold)
    assert scores["tp"] == int(expected.sum())
    assert scores["fp"] == scores["fn"] == 0

    smoothed = gaussian_smooth(interpolated, sigma=1.0)
    repeated_smoothing = gaussian_smooth(interpolated, sigma=1.0)
    assert smoothed.shape == interpolated.shape
    assert torch.equal(smoothed, repeated_smoothing)
    assert torch.isfinite(smoothed).all()
    assert gaussian_smooth(interpolated, sigma=0) is interpolated
