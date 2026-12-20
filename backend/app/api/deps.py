import uuid
from typing import Annotated

from fastapi import Depends
from fastapi.security import OAuth2PasswordBearer

from app.core.config import settings
from app.core.db import SessionDep
from app.core.exceptions import PermissionDenied, Unauthorized
from app.core.rate_limit import RateLimit
from app.core.security import decode_token
from app.models.user import User
from app.repositories.user import UserRepository

oauth2_scheme = OAuth2PasswordBearer(tokenUrl=f"{settings.API_V1_PREFIX}/auth/login")


async def get_current_user(
    session: SessionDep, token: Annotated[str, Depends(oauth2_scheme)]
) -> User:
    payload = decode_token(token, "access")
    user = await UserRepository(session).get(uuid.UUID(payload["sub"])) if payload else None
    if user is None or not user.is_active:
        raise Unauthorized("Could not validate credentials")
    return user


async def get_current_superuser(user: Annotated[User, Depends(get_current_user)]) -> User:
    if not user.is_superuser:
        raise PermissionDenied("Superuser privileges required")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
SuperUser = Annotated[User, Depends(get_current_superuser)]


class UserRateLimit:
    """`RateLimit` counted per signed-in user instead of per client IP.

    Usage: `dependencies=[Depends(UserRateLimit("chat", limit=20, window=60))]`.
    """

    def __init__(self, scope: str, limit: int, window: int) -> None:
        self._limit = RateLimit(scope, limit, window)

    async def __call__(self, user: CurrentUser) -> None:
        await self._limit.check(f"user:{user.id}")
