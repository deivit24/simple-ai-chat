"""Password hashing and JWT helpers.

Token kinds (the `type` claim):
- access:  short-lived bearer token for API calls
- refresh: long-lived, tracked in the database by its `jti` so it can be revoked
- verify:  email verification link
- reset:   password reset link; bound to the current password hash, so it is
           single-use (it stops working as soon as the password changes)
"""

import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import jwt
from pwdlib import PasswordHash

from app.core.config import settings

ALGORITHM = "HS256"
TokenType = Literal["access", "refresh", "verify", "reset"]

_password_hash = PasswordHash.recommended()
# Verifying against a dummy hash for unknown users keeps login timing uniform.
_DUMMY_HASH = _password_hash.hash("dummy-password-for-timing")


def hash_password(password: str) -> str:
    return _password_hash.hash(password)


def verify_password(password: str, hashed: str | None) -> bool:
    if hashed is None:
        _password_hash.verify(password, _DUMMY_HASH)
        return False
    return _password_hash.verify(password, hashed)


def password_fingerprint(hashed_password: str) -> str:
    return hashlib.sha256(hashed_password.encode()).hexdigest()[:16]


def create_token(
    subject: uuid.UUID, token_type: TokenType, expires_in: timedelta, **claims: Any
) -> tuple[str, str, datetime]:
    """Return (encoded token, jti, expiry)."""
    now = datetime.now(UTC)
    expires_at = now + expires_in
    jti = uuid.uuid4().hex
    payload = {
        "sub": str(subject),
        "type": token_type,
        "jti": jti,
        "iat": now,
        "exp": expires_at,
        **claims,
    }
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=ALGORITHM), jti, expires_at


def decode_token(token: str, expected_type: TokenType) -> dict[str, Any] | None:
    """Return the claims, or None if the token is invalid, expired or the wrong type."""
    try:
        payload: dict[str, Any] = jwt.decode(token, settings.SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        return None
    if payload.get("type") != expected_type:
        return None
    return payload


def create_access_token(user_id: uuid.UUID) -> str:
    token, _, _ = create_token(
        user_id, "access", timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    return token


def create_verify_token(user_id: uuid.UUID) -> str:
    token, _, _ = create_token(
        user_id, "verify", timedelta(hours=settings.EMAIL_VERIFY_TOKEN_EXPIRE_HOURS)
    )
    return token


def create_reset_token(user_id: uuid.UUID, hashed_password: str) -> str:
    token, _, _ = create_token(
        user_id,
        "reset",
        timedelta(minutes=settings.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES),
        pwd=password_fingerprint(hashed_password),
    )
    return token
