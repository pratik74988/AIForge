from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]


def normalize_database_url(raw_url: str) -> str:
    """Normalize PostgreSQL URLs to use SQLAlchemy's psycopg3 driver."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    return url


def get_database_url() -> str:
    """Resolve the application database URL from environment configuration."""
    load_dotenv(_REPO_ROOT / ".env")

    configured = os.getenv("AIFORGE_DATABASE_URL") or os.getenv("DATABASE_URL")
    if configured and configured.strip():
        return normalize_database_url(configured)

    if os.getenv("AIFORGE_REQUIRE_POSTGRES", "").lower() in {"1", "true", "yes"}:
        raise RuntimeError(
            "AIFORGE_DATABASE_URL or DATABASE_URL must be configured for PostgreSQL."
        )

    fallback_path = (_REPO_ROOT / "services" / "aiforge.db").as_posix()
    return f"sqlite:///{fallback_path}"
