"""FastAPI dependency providers."""

from collections.abc import Generator

from fastapi import Request
from sqlalchemy.orm import Session

from industrialguard.api.inference.base import InferenceProvider
from industrialguard.api.services.image_service import ImageService


def get_session(request: Request) -> Generator[Session, None, None]:
    session = request.app.state.session_factory()
    try:
        yield session
    finally:
        session.close()


def get_provider(request: Request) -> InferenceProvider:
    return request.app.state.inference_provider


def get_image_service(request: Request) -> ImageService:
    return request.app.state.image_service
