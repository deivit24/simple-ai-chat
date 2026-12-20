import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy.exc import IntegrityError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.config import settings
from app.core.exceptions import BadRequest, Conflict, PermissionDenied, Unauthorized
from app.core.security import (
    create_access_token,
    create_reset_token,
    create_token,
    create_verify_token,
    decode_token,
    hash_password,
    password_fingerprint,
    verify_password,
)
from app.models.auth import RefreshToken
from app.models.user import User
from app.repositories.refresh_token import RefreshTokenRepository
from app.repositories.user import UserRepository
from app.schemas.auth import TokenPair
from app.schemas.user import UserCreate
from app.services.workspace import WorkspaceService
from app.tasks.auth import send_password_reset_email, send_verification_email


class AuthService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.users = UserRepository(session)
        self.refresh_tokens = RefreshTokenRepository(session)

    # Registration & verification -------------------------------------------------

    async def register(self, data: UserCreate) -> User:
        if await self.users.get_by_username(data.username):
            raise Conflict("Username is already taken")
        if await self.users.get_by_email(data.email):
            raise Conflict("Email is already registered")
        user = self.users.add(
            User(
                username=data.username,
                email=data.email,
                full_name=data.full_name,
                hashed_password=hash_password(data.password),
                is_verified=not settings.REQUIRE_EMAIL_VERIFICATION,
            )
        )
        try:
            # Every account starts with a workspace to upload to.
            await WorkspaceService(self.session).add_personal(user)
            await self.session.commit()
        except IntegrityError as exc:  # lost a race with a concurrent signup
            await self.session.rollback()
            raise Conflict("Username or email is already registered") from exc
        if not user.is_verified:
            self._send_verification(user)
        return user

    async def verify_email(self, token: str) -> User:
        payload = decode_token(token, "verify")
        user = await self.users.get(uuid.UUID(payload["sub"])) if payload else None
        if user is None:
            raise BadRequest("Invalid or expired verification link")
        if not user.is_verified:
            user.is_verified = True
            await self.session.commit()
        return user

    async def resend_verification(self, email: str) -> None:
        user = await self.users.get_by_email(email)
        if user and user.is_active and not user.is_verified:
            self._send_verification(user)

    def _send_verification(self, user: User) -> None:
        send_verification_email.delay(user.email, user.username, create_verify_token(user.id))

    # Login & tokens ----------------------------------------------------------------

    async def login(self, login: str, password: str) -> TokenPair:
        user = await self.users.get_by_login(login)
        if not verify_password(password, user.hashed_password if user else None) or user is None:
            raise Unauthorized("Incorrect username or password")
        if not user.is_active:
            raise PermissionDenied("This account is disabled")
        if settings.REQUIRE_EMAIL_VERIFICATION and not user.is_verified:
            raise PermissionDenied("Please verify your email address first")
        return await self._issue_tokens(user)

    async def refresh(self, refresh_token: str) -> TokenPair:
        payload = decode_token(refresh_token, "refresh")
        stored = await self.refresh_tokens.get(payload["jti"]) if payload else None
        if stored is None:
            raise Unauthorized("Invalid refresh token")
        if stored.revoked_at is not None:
            # A rotated token was used again: assume it was stolen, log out everywhere.
            await self.refresh_tokens.revoke_all_for_user(stored.user_id)
            await self.session.commit()
            raise Unauthorized("Refresh token reuse detected")
        user = await self.users.get(stored.user_id)
        if user is None or not user.is_active:
            raise Unauthorized("Invalid refresh token")
        stored.revoked_at = datetime.now(UTC)
        return await self._issue_tokens(user)

    async def logout(self, refresh_token: str) -> None:
        payload = decode_token(refresh_token, "refresh")
        stored = await self.refresh_tokens.get(payload["jti"]) if payload else None
        if stored is not None and stored.revoked_at is None:
            stored.revoked_at = datetime.now(UTC)
            await self.session.commit()

    async def _issue_tokens(self, user: User) -> TokenPair:
        refresh, jti, expires_at = create_token(
            user.id, "refresh", timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)
        )
        self.refresh_tokens.add(RefreshToken(jti=jti, user_id=user.id, expires_at=expires_at))
        await self.session.commit()
        return TokenPair(access_token=create_access_token(user.id), refresh_token=refresh)

    # Password reset ----------------------------------------------------------------

    async def forgot_password(self, email: str) -> None:
        # Same response whether or not the account exists (no user enumeration).
        user = await self.users.get_by_email(email)
        if user and user.is_active:
            token = create_reset_token(user.id, user.hashed_password)
            send_password_reset_email.delay(user.email, user.username, token)

    async def reset_password(self, token: str, new_password: str) -> None:
        payload = decode_token(token, "reset")
        user = await self.users.get(uuid.UUID(payload["sub"])) if payload else None
        if (
            payload is None
            or user is None
            or payload.get("pwd") != password_fingerprint(user.hashed_password)
        ):
            raise BadRequest("Invalid or expired reset link")
        user.hashed_password = hash_password(new_password)
        user.is_verified = True  # they proved they own the inbox
        await self.refresh_tokens.revoke_all_for_user(user.id)
        await self.session.commit()
