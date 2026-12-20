import uuid

from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.conversation import MessageFeedback


class FeedbackRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, message_id: uuid.UUID, user_id: uuid.UUID) -> MessageFeedback | None:
        return await self.session.get(MessageFeedback, (message_id, user_id))

    async def for_messages(
        self, message_ids: list[uuid.UUID], user_id: uuid.UUID
    ) -> dict[uuid.UUID, MessageFeedback]:
        """`user_id`'s feedback on any of `message_ids`, by message id."""
        if not message_ids:
            return {}
        result = await self.session.exec(
            select(MessageFeedback).where(
                col(MessageFeedback.message_id).in_(message_ids),
                MessageFeedback.user_id == user_id,
            )
        )
        return {f.message_id: f for f in result.all()}

    def add(self, feedback: MessageFeedback) -> MessageFeedback:
        self.session.add(feedback)
        return feedback

    async def delete(self, feedback: MessageFeedback) -> None:
        await self.session.delete(feedback)
