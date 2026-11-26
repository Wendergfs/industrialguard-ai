"""Paired image/mask resizing, normalization, and safe geometric augmentation."""

from __future__ import annotations

import random

import torch
from PIL import Image, ImageChops, ImageOps


def _to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an 8-bit PIL image to a channel-first float tensor."""
    image = image.copy()
    channels = len(image.getbands())
    raw = bytearray(image.tobytes())
    tensor = torch.frombuffer(raw, dtype=torch.uint8)
    if channels == 1:
        tensor = tensor.reshape(image.height, image.width).unsqueeze(0)
    else:
        tensor = tensor.reshape(image.height, image.width, channels).permute(2, 0, 1)
    return tensor.to(dtype=torch.float32).div_(255.0)


class ImageTransform:
    """Resize RGB images and apply ImageNet channel normalization."""

    def __init__(self, image_size: int | tuple[int, int], *, normalize: bool = True):
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        if len(image_size) != 2 or min(image_size) < 1:
            raise ValueError("image_size must contain two positive dimensions")
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.normalize = normalize

    def __call__(self, image: Image.Image) -> torch.Tensor:
        width, height = self.image_size[1], self.image_size[0]
        image = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        image_tensor = _to_tensor(image)
        if self.normalize:
            mean = image_tensor.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
            std = image_tensor.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
            image_tensor = (image_tensor - mean) / std
        return image_tensor


class MaskTransform:
    """Resize ground-truth masks with nearest-neighbor sampling and binarize."""

    def __init__(self, image_size: int | tuple[int, int]):
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        if len(image_size) != 2 or min(image_size) < 1:
            raise ValueError("image_size must contain two positive dimensions")
        self.image_size = (int(image_size[0]), int(image_size[1]))

    def __call__(self, mask: Image.Image) -> torch.Tensor:
        width, height = self.image_size[1], self.image_size[0]
        mask = mask_to_l(mask).resize((width, height), Image.Resampling.NEAREST)
        return (_to_tensor(mask) > 0).to(dtype=torch.float32)


def mask_to_l(mask: Image.Image) -> Image.Image:
    """Convert supported binary mask modes to L with explicit alpha semantics.

    Supported input modes are 1, L, P, I;16, RGB, RGBA, and LA. RGB masks
    must be grayscale replicated across all channels. RGBA/LA alpha must be
    binary; transparent pixels are background and opaque pixels use luminance.
    """
    if mask.mode in {"RGBA", "LA"}:
        alpha = mask.getchannel("A")
        if sum(alpha.histogram()[1:255]):
            raise ValueError("Mask alpha must use binary 0/255 values")
        luminance = mask.convert("L")
        return Image.composite(luminance, Image.new("L", mask.size, 0), alpha)
    if mask.mode == "RGB":
        red, green, blue = mask.split()
        if (
            ImageChops.difference(red, green).getbbox()
            or ImageChops.difference(red, blue).getbbox()
        ):
            raise ValueError("RGB masks must have identical color channels")
        return red
    if mask.mode == "P" and "transparency" in mask.info:
        return mask_to_l(mask.convert("RGBA"))
    if mask.mode in {"1", "L", "P"}:
        return mask.convert("L")
    if mask.mode.startswith("I;16"):
        values = mask.getcolors(maxcolors=4)
        if values is None or {value for _, value in values} - {0, 1, 255}:
            raise ValueError("16-bit masks must use binary 0/1 or 0/255 values")
        return mask.convert("L")
    raise ValueError(f"Unsupported mask image mode: {mask.mode}")


class PairedTransform:
    """Resize image and mask together; only training instances may augment."""

    def __init__(
        self,
        image_size: int | tuple[int, int],
        *,
        training: bool = False,
        horizontal_flip: bool = False,
        vertical_flip: bool = False,
        normalize: bool = True,
    ):
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        if len(image_size) != 2 or min(image_size) < 1:
            raise ValueError("image_size must contain two positive dimensions")
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.training = training
        self.horizontal_flip = horizontal_flip and training
        self.vertical_flip = vertical_flip and training
        self.normalize = normalize
        self.image_transform = ImageTransform(self.image_size, normalize=normalize)
        self.mask_transform = MaskTransform(self.image_size)

    def __call__(
        self, image: Image.Image, mask: Image.Image
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.horizontal_flip and random.random() < 0.5:
            image = ImageOps.mirror(image)
            mask = ImageOps.mirror(mask)
        if self.vertical_flip and random.random() < 0.5:
            image = ImageOps.flip(image)
            mask = ImageOps.flip(mask)
        return self.image_transform(image), self.mask_transform(mask)


def training_transform(
    image_size: int | tuple[int, int],
    *,
    horizontal_flip: bool = False,
    vertical_flip: bool = False,
) -> PairedTransform:
    """Create the train-only transform with opt-in flips (disabled by default)."""
    return PairedTransform(
        image_size,
        training=True,
        horizontal_flip=horizontal_flip,
        vertical_flip=vertical_flip,
    )


def evaluation_transform(image_size: int | tuple[int, int]) -> PairedTransform:
    """Create a deterministic evaluation transform with no augmentation."""
    return PairedTransform(image_size, training=False)
