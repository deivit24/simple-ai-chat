import uuid
from datetime import UTC, datetime

from sqlmodel import col, delete, or_, update
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.auth import RefreshToken


class RefreshTokenRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, jti: str) -> RefreshToken | None:
        return await self.session.get(RefreshToken, jti)

    def add(self, token: RefreshToken) -> RefreshToken:
        self.session.add(token)
        return token

    async def revoke_all_for_user(self, user_id: uuid.UUID) -> None:
        await self.session.exec(
            update(RefreshToken)
            .where(col(RefreshToken.user_id) == user_id, col(RefreshToken.revoked_at).is_(None))
            .values(revoked_at=datetime.now(UTC))
        )

    async def purge_expired(self) -> int:
        now = datetime.now(UTC)
        result = await self.session.exec(
            delete(RefreshToken).where(
                or_(col(RefreshToken.expires_at) < now, col(RefreshToken.revoked_at).is_not(None))
            )
        )
        return result.rowcount
