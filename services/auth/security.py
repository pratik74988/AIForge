from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import secrets
import threading
import uuid

from dotenv import load_dotenv
import jwt
from jwt import InvalidTokenError
from pwdlib import PasswordHash

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PASSWORD_HASHER = PasswordHash.recommended()
_EPHEMERAL_DEV_SECRET: str | None = None
_SECRET_LOCK = threading.Lock()
_REVOKED_LOCK = threading.Lock()
_REVOKED_TOKENS: dict[str, float] = {}


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2."""
    return _PASSWORD_HASHER.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored Argon2 hash."""
    try:
        return _PASSWORD_HASHER.verify(plain_password, password_hash)
    except Exception:
        return False


def get_jwt_secret() -> str:
    """Return the JWT signing secret from environment or generate an ephemeral dev key."""
    global _EPHEMERAL_DEV_SECRET
    load_dotenv(_REPO_ROOT / ".env")

    configured = os.getenv("AIFORGE_JWT_SECRET") or os.getenv("JWT_SECRET")
    if configured and configured.strip():
        return configured.strip()

    env = os.getenv("AIFORGE_ENV", "development").strip().lower()
    if env == "production":
        raise RuntimeError(
            "AIFORGE_JWT_SECRET must be configured in production."
        )

    with _SECRET_LOCK:
        if _EPHEMERAL_DEV_SECRET is None:
            _EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(48)
        return _EPHEMERAL_DEV_SECRET


def get_jwt_algorithm() -> str:
    return os.getenv("AIFORGE_JWT_ALGORITHM", "HS256")


def get_access_token_expire_minutes() -> int:
    raw = os.getenv("AIFORGE_ACCESS_TOKEN_EXPIRE_MINUTES", "60")
    try:
        minutes = int(raw)
    except ValueError:
        minutes = 60
    return max(1, minutes)


def create_access_token(
    *,
    user_id: str,
    email: str,
    expires_delta: timedelta | None = None,
) -> tuple[str, int]:
    """Create a signed JWT access token and return (token, expires_in_seconds)."""
    expire_minutes = get_access_token_expire_minutes()
    delta = expires_delta or timedelta(minutes=expire_minutes)
    now = datetime.now(timezone.utc)
    exp = now + delta

    payload = {
        "sub": user_id,
        "email": email,
        "jti": str(uuid.uuid4()),
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, get_jwt_secret(), algorithm=get_jwt_algorithm())
    return token, int(delta.total_seconds())


def revoke_token(token: str) -> None:
    """Revoke a JWT by its JTI until its natural expiration."""
    try:
        payload = jwt.decode(
            token,
            get_jwt_secret(),
            algorithms=[get_jwt_algorithm()],
        )
    except InvalidTokenError:
        return

    jti = payload.get("jti")
    exp = float(payload.get("exp") or 0)
    if not jti:
        return

    now_ts = datetime.now(timezone.utc).timestamp()
    with _REVOKED_LOCK:
        expired = [k for k, v in _REVOKED_TOKENS.items() if v <= now_ts]
        for key in expired:
            _REVOKED_TOKENS.pop(key, None)
        _REVOKED_TOKENS[str(jti)] = exp


def is_token_revoked(jti: str | None) -> bool:
    if not jti:
        return False
    now_ts = datetime.now(timezone.utc).timestamp()
    with _REVOKED_LOCK:
        exp = _REVOKED_TOKENS.get(jti)
        if exp is None:
            return False
        if exp <= now_ts:
            _REVOKED_TOKENS.pop(jti, None)
            return False
        return True


def decode_access_token(token: str) -> dict:
    """Decode and validate a JWT access token."""
    payload = jwt.decode(
        token,
        get_jwt_secret(),
        algorithms=[get_jwt_algorithm()],
        options={"require": ["sub", "exp", "iat"]},
    )
    if is_token_revoked(payload.get("jti")):
        raise InvalidTokenError("Token has been revoked.")
    return payload
