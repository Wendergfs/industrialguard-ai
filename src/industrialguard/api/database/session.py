"""Database engine/session lifecycle and explicit environment policy."""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from industrialguard.api.config import APISettings

from . import models as _models  # noqa: F401
from .base import Base

logger = logging.getLogger(__name__)


def create_database_engine(settings: APISettings) -> Engine:
    url = settings.effective_database_url
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    options: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        options["connect_args"] = {"check_same_thread": False}
        if ":memory:" in url or url == "sqlite://":
            options["poolclass"] = StaticPool
    return create_engine(url, **options)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def initialize_development_schema(engine: Engine, settings: APISettings) -> None:
    """Create tables only in development/test; production uses Alembic."""
    if settings.app_env not in {"development", "test"}:
        return
    try:
        if engine.url.drivername.startswith("sqlite") and engine.url.database not in {
            None,
            "",
            ":memory:",
        }:
            Path(engine.url.database).parent.mkdir(parents=True, exist_ok=True)
        Base.metadata.create_all(engine)
    except SQLAlchemyError as exc:
        logger.error(
            "development_database_schema_initialization_failed error_type=%s",
            type(exc).__name__,
        )


def check_database(engine: Engine) -> bool:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError as exc:
        logger.warning(
            "database_readiness_check_failed error_type=%s", type(exc).__name__
        )
        return False
