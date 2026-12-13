"""Bounded, in-memory image validation and deterministic preprocessing."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

from industrialguard.api.config import APISettings
from industrialguard.api.inference.base import InferenceInput


class ImageValidationError(ValueError):
    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class PreparedImage:
    safe_filename: str
    content_format: str
    original_width: int
    original_height: int
    inference_input: InferenceInput
    source_bytes: bytes


_FORMATS: dict[str, tuple[str, ...]] = {
    ".jpg": ("JPEG", "image/jpeg"),
    ".jpeg": ("JPEG", "image/jpeg"),
    ".png": ("PNG", "image/png"),
    ".bmp": ("BMP", "image/bmp"),
    ".tif": ("TIFF", "image/tiff"),
    ".tiff": ("TIFF", "image/tiff"),
    ".webp": ("WEBP", "image/webp"),
}


class ImageService:
    def __init__(self, settings: APISettings) -> None:
        self.settings = settings
        self.max_bytes = settings.max_image_size_mb * 1024 * 1024

    async def prepare(
        self, upload: UploadFile, *, category: str | None = None
    ) -> PreparedImage:
        filename = (upload.filename or "upload").replace("\\", "/").split("/")[-1]
        extension = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        expected = _FORMATS.get(extension)
        if expected is None:
            raise ImageValidationError(
                "unsupported_extension", "Unsupported image extension"
            )
        if upload.content_type != expected[1]:
            raise ImageValidationError(
                "mime_mismatch", "Image MIME type does not match its extension"
            )

        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await upload.read(min(64 * 1024, self.max_bytes + 1 - total))
            if not chunk:
                break
            total += len(chunk)
            if total > self.max_bytes:
                raise ImageValidationError(
                    "image_too_large", "Image exceeds the configured size limit", 413
                )
            chunks.append(chunk)
        payload = b"".join(chunks)
        if not payload:
            raise ImageValidationError("empty_image", "Uploaded image is empty")

        try:
            with Image.open(io.BytesIO(payload)) as image:
                actual_format = image.format
                width, height = image.size
                if actual_format != expected[0]:
                    raise ImageValidationError(
                        "format_mismatch",
                        "Image contents do not match the declared format",
                    )
                if (
                    width < 1
                    or height < 1
                    or max(width, height) > self.settings.max_image_dimension
                ):
                    raise ImageValidationError(
                        "invalid_dimensions",
                        "Image dimensions are outside the allowed range",
                    )
                if width * height > self.settings.max_image_dimension**2:
                    raise ImageValidationError(
                        "invalid_dimensions",
                        "Image pixel count exceeds the configured limit",
                    )
                image.verify()
            with Image.open(io.BytesIO(payload)) as decoded:
                decoded.load()
                rgb = decoded.convert("RGB")
                resized = rgb.resize(
                    (self.settings.image_size, self.settings.image_size),
                    resample=Image.Resampling.BILINEAR,
                )
                pixels = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
        except ImageValidationError:
            raise
        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError,
        ) as exc:
            raise ImageValidationError(
                "corrupt_image", "Uploaded image cannot be decoded"
            ) from exc

        if not np.isfinite(pixels).all():
            raise ImageValidationError(
                "invalid_image_values", "Preprocessed image contains invalid values"
            )
        input_metadata: dict[str, str | int | float] = {
            "input_format": actual_format,
            "original_width": width,
            "original_height": height,
            "resize": "bilinear_square",
            "color_mode": "RGB",
            "value_range": "0..1",
        }
        if category is not None:
            input_metadata["category"] = category
        inference_input = InferenceInput(
            pixels=np.ascontiguousarray(pixels, dtype=np.float32),
            width=self.settings.image_size,
            height=self.settings.image_size,
            metadata=input_metadata,
        )
        return PreparedImage(
            filename, actual_format, width, height, inference_input, payload
        )
