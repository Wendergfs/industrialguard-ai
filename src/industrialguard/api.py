"""Local HTTP API for the first IndustrialGuard inference workflow."""

from __future__ import annotations

import base64
import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

from industrialguard.data.transforms import ImageTransform
from industrialguard.models.registry import create_model

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
BASELINE_DATASET = "mpdd"
BASELINE_CATEGORY = "bracket_black"
BENCHMARK_PATH = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "benchmarks"
    / "mpdd_bracket_black_padim_tesla_t4.json"
)


def _image_data_url(image: Image.Image, *, format: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/{format.lower()};base64,{encoded}"


class InferenceService:
    """Load one configured PaDiM checkpoint and serve predictions from it."""

    def __init__(self) -> None:
        self.model: Any | None = None
        self.transform: ImageTransform | None = None
        self.dataset = BASELINE_DATASET
        self.category = BASELINE_CATEGORY
        self.image_threshold: float | None = None
        self.pixel_threshold: float | None = None
        self.checkpoint_error: str | None = None
        self.device = torch.device(
            os.environ.get("INDUSTRIALGUARD_DEVICE", "cpu")
        )

    @property
    def checkpoint_path(self) -> Path | None:
        value = os.environ.get("INDUSTRIALGUARD_CHECKPOINT")
        return Path(value).expanduser() if value else None

    @property
    def ready(self) -> bool:
        return self.model is not None and self.transform is not None

    def load(self) -> None:
        """Load the checkpoint once at startup; keep the API available if absent."""
        path = self.checkpoint_path
        if path is None:
            self.checkpoint_error = (
                "Set INDUSTRIALGUARD_CHECKPOINT to a trained PaDiM checkpoint."
            )
            return
        if not path.is_file():
            self.checkpoint_error = (
                "The configured PaDiM checkpoint file was not found."
            )
            return

        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
            metadata = checkpoint.get("metadata", {})
            model_name = metadata.get("model")
            if model_name != "padim":
                raise ValueError("The configured checkpoint is not a PaDiM checkpoint.")
            model_config = metadata.get("config", {})
            self.dataset = str(model_config.get("dataset", BASELINE_DATASET)).lower()
            self.category = str(model_config.get("category", BASELINE_CATEGORY))
            if (self.dataset, self.category) != (BASELINE_DATASET, BASELINE_CATEGORY):
                raise ValueError(
                    "The first API workflow supports only PaDiM on MPDD bracket_black."
                )

            resolution = int(model_config.get("input_resolution", 256))
            model = create_model(
                "padim",
                backbone_name=str(model_config.get("backbone", "resnet18")),
                pretrained=False,
                feature_dim=int(model_config.get("feature_dim", 50)),
                covariance_epsilon=float(model_config.get("covariance_epsilon", 1e-4)),
                patch_batch_size=int(model_config.get("patch_batch_size", 256)),
                smoothing_sigma=float(model_config.get("smoothing_sigma", 2.0)),
                seed=int(model_config.get("seed", 42)),
                device=self.device,
            )
            loaded = model.load_state(path, map_location=self.device)
            extras = loaded.get("extra", {})
            self.image_threshold = extras.get("image_threshold")
            self.pixel_threshold = extras.get("pixel_threshold")
            if self.image_threshold is None or self.pixel_threshold is None:
                raise ValueError(
                    "Checkpoint is missing its validation-calibrated image and "
                    "pixel thresholds."
                )
            model.eval()
            self.model = model
            self.transform = ImageTransform(resolution)
            self.checkpoint_error = None
        except Exception as error:
            self.model = None
            self.transform = None
            self.checkpoint_error = str(error)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        if not self.ready or self.model is None or self.transform is None:
            raise RuntimeError("The inference model is not ready.")

        original = image.convert("RGB")
        tensor = self.transform(original).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            prediction = self.model.predict(tensor)
        score = float(prediction.image_score[0].detach().cpu())
        heat = prediction.anomaly_map[0, 0].detach().float().cpu()
        heat_min = float(heat.min())
        heat_max = float(heat.max())
        heat_range = heat_max - heat_min
        normalized = (
            torch.zeros_like(heat)
            if heat_range <= 0
            else ((heat - heat_min) / heat_range).clamp(0, 1)
        )
        gray_bytes = normalized.mul(255).round().to(torch.uint8).reshape(-1).tolist()
        heat_image = Image.frombytes(
            "L", (heat.shape[1], heat.shape[0]), bytes(gray_bytes)
        )
        resized = original.resize(heat_image.size, Image.Resampling.BILINEAR)
        colored_heat = ImageOps.colorize(
            heat_image, black="#17313a", white="#ff684f", mid="#f4ba56"
        )
        overlay = Image.blend(resized, colored_heat, 0.45)
        mask = heat >= float(self.pixel_threshold)
        mask_image = Image.frombytes(
            "L",
            (heat.shape[1], heat.shape[0]),
            bytes(mask.to(torch.uint8).mul(255).reshape(-1).tolist()),
        )
        return {
            "model": "padim",
            "dataset": self.dataset,
            "category": self.category,
            "prediction": (
                "anomaly"
                if score >= float(self.image_threshold)
                else "normal"
            ),
            "image_score": score,
            "image_threshold": float(self.image_threshold),
            "pixel_threshold": float(self.pixel_threshold),
            "map_image": _image_data_url(heat_image),
            "overlay_image": _image_data_url(overlay),
            "predicted_mask": _image_data_url(mask_image),
            "map_width": heat_image.width,
            "map_height": heat_image.height,
        }


service = InferenceService()


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(service.load)
    yield


app = FastAPI(
    title="IndustrialGuard AI API",
    version="0.1.0",
    description="Local PaDiM inference for MPDD bracket_black.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready" if service.ready else "not_ready",
        "model": "padim",
        "dataset": service.dataset,
        "category": service.category,
        "message": service.checkpoint_error,
    }


@app.get("/api/models")
def models() -> dict[str, Any]:
    return {
        "models": [
            {
                "id": "padim",
                "name": "PaDiM",
                "dataset": service.dataset,
                "category": service.category,
                "ready": service.ready,
            }
        ]
    }


@app.get("/api/benchmark")
def benchmark() -> dict[str, Any]:
    """Return the checked-in historical PaDiM benchmark record."""
    if not BENCHMARK_PATH.is_file():
        raise HTTPException(status_code=404, detail="Benchmark record is unavailable.")
    try:
        return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500, detail="Benchmark record could not be read."
        ) from error


@app.post("/api/predict")
async def predict(
    file: Annotated[UploadFile, File()],
    model: Annotated[str, Form()],
    dataset: Annotated[str, Form()],
    category: Annotated[str, Form()],
) -> dict[str, Any]:
    if model != "padim":
        raise HTTPException(
            status_code=422,
            detail="Only PaDiM is available in this workflow.",
        )
    if (dataset.lower(), category) != (BASELINE_DATASET, BASELINE_CATEGORY):
        raise HTTPException(
            status_code=422,
            detail="Choose MPDD and bracket_black for this checkpoint.",
        )
    if not service.ready:
        raise HTTPException(
            status_code=503,
            detail=service.checkpoint_error or "Model is not ready.",
        )

    contents = await file.read(MAX_IMAGE_BYTES + 1)
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 20 MB limit.")
    try:
        with Image.open(io.BytesIO(contents)) as image:
            if image.format not in SUPPORTED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Use a JPG, PNG, or WebP image.",
                )
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions exceed the 40 megapixel processing limit.",
                )
            image.load()
            prepared = ImageOps.exif_transpose(image).convert("RGB")
    except UnidentifiedImageError as error:
        raise HTTPException(
            status_code=415,
            detail="The uploaded file is not a supported image.",
        ) from error
    except OSError as error:
        raise HTTPException(
            status_code=400,
            detail="The image file could not be decoded.",
        ) from error

    try:
        return await run_in_threadpool(service.predict, prepared)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
