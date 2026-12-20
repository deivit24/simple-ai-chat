import asyncio
import logging

from app.core.celery_app import celery_app
from app.core.config import settings
from app.core.db import standalone_session
from app.core.email import build_message, deliver
from app.repositories.refresh_token import RefreshTokenRepository

logger = logging.getLogger(__name__)


@celery_app.task(name="auth.send_verification_email", autoretry_for=(OSError,), max_retries=5)
def send_verification_email(email: str, username: str, token: str) -> None:
    link = f"{settings.FRONTEND_URL}/verify-email?token={token}"
    body = (
        f"Hi {username},\n\n"
        f"Please confirm your email address for {settings.PROJECT_NAME}:\n\n{link}\n\n"
        f"This link expires in {settings.EMAIL_VERIFY_TOKEN_EXPIRE_HOURS} hours."
    )
    deliver(build_message(email, f"Confirm your email for {settings.PROJECT_NAME}", body))


@celery_app.task(name="auth.send_password_reset_email", autoretry_for=(OSError,), max_retries=5)
def send_password_reset_email(email: str, username: str, token: str) -> None:
    link = f"{settings.FRONTEND_URL}/reset-password?token={token}"
    body = (
        f"Hi {username},\n\n"
        f"Someone asked to reset your {settings.PROJECT_NAME} password. "
        f"If it was you, open this link:\n\n{link}\n\n"
        f"It expires in {settings.PASSWORD_RESET_TOKEN_EXPIRE_MINUTES} minutes and works once. "
        "If you didn't ask for this, ignore this email."
    )
    deliver(build_message(email, f"Reset your {settings.PROJECT_NAME} password", body))


async def _purge_expired_refresh_tokens() -> int:
    async with standalone_session() as session:
        deleted = await RefreshTokenRepository(session).purge_expired()
        await session.commit()
        return deleted


@celery_app.task(name="auth.purge_expired_refresh_tokens")
def purge_expired_refresh_tokens() -> int:
    deleted = asyncio.run(_purge_expired_refresh_tokens())
    logger.info("Purged %s expired/revoked refresh tokens", deleted)
    return deleted
