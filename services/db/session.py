from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import os
import threading

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from db.config import get_database_url, normalize_database_url

_LOCK = threading.Lock()
_ENGINE: Engine | None = None
_SESSION_FACTORY: sessionmaker[Session] | None = None


def build_engine(database_url: str | None = None) -> Engine:
    url = normalize_database_url(database_url) if database_url else get_database_url()
    echo = os.getenv("AIFORGE_DB_ECHO", "").lower() in {"1", "true", "yes"}

    if url.startswith("sqlite"):
        return create_engine(
            url,
            echo=echo,
            connect_args={"check_same_thread": False},
        )

    return create_engine(
        url,
        echo=echo,
        pool_pre_ping=True,
        pool_size=int(os.getenv("AIFORGE_DB_POOL_SIZE", "5")),
        max_overflow=int(os.getenv("AIFORGE_DB_MAX_OVERFLOW", "10")),
    )


def get_engine() -> Engine:
    global _ENGINE, _SESSION_FACTORY
    if _ENGINE is None:
        with _LOCK:
            if _ENGINE is None:
                _ENGINE = build_engine()
                _SESSION_FACTORY = sessionmaker(
                    bind=_ENGINE,
                    autoflush=False,
                    autocommit=False,
                    expire_on_commit=False,
                )
    return _ENGINE


def get_session_factory() -> sessionmaker[Session]:
    get_engine()
    assert _SESSION_FACTORY is not None
    return _SESSION_FACTORY


def reset_engine() -> None:
    """Dispose the cached engine (primarily for tests and config changes)."""
    global _ENGINE, _SESSION_FACTORY
    with _LOCK:
        if _ENGINE is not None:
            _ENGINE.dispose()
        _ENGINE = None
        _SESSION_FACTORY = None


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Transactional session helper for background jobs and scripts."""
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_database_connection() -> bool:
    """Verify database connectivity with a lightweight query."""
    engine = get_engine()
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    return True
