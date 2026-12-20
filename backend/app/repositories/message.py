import uuid
from datetime import datetime

import sqlalchemy as sa
from sqlmodel import col, select, update
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.conversation import Message, MessageStatus


class MessageRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, message_id: uuid.UUID) -> Message | None:
        return await self.session.get(Message, message_id)

    async def get_in_conversation(
        self, conversation_id: uuid.UUID, message_id: uuid.UUID
    ) -> Message | None:
        result = await self.session.exec(
            select(Message).where(
                Message.id == message_id, Message.conversation_id == conversation_id
            )
        )
        return result.first()

    async def list_for_conversation(self, conversation_id: uuid.UUID) -> list[Message]:
        """Every message, oldest first."""
        result = await self.session.exec(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(col(Message.created_at))
        )
        return list(result.all())

    async def latest(self, conversation_id: uuid.UUID) -> Message | None:
        """The newest message: the leaf of the branch a new message continues by default."""
        result = await self.session.exec(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(col(Message.created_at).desc())
            .limit(1)
        )
        return result.first()

    async def branch(
        self,
        conversation_id: uuid.UUID,
        leaf_id: uuid.UUID,
        *,
        limit: int,
        stop_at: uuid.UUID | None = None,
    ) -> list[Message]:
        """`leaf_id` and its ancestors, newest first: at most `limit` of them.

        The walk ends at the root, or at `stop_at` (which is included) when it is on the way.
        """
        start = (
            sa.select(
                col(Message.id).label("id"),
                col(Message.parent_id).label("parent_id"),
                sa.literal(0).label("depth"),
            )
            .where(col(Message.id) == leaf_id, col(Message.conversation_id) == conversation_id)
            .cte("branch", recursive=True)
        )
        step = sa.select(
            col(Message.id), col(Message.parent_id), (start.c.depth + 1).label("depth")
        ).where(col(Message.id) == start.c.parent_id, start.c.depth < limit - 1)
        if stop_at is not None:
            step = step.where(start.c.id != stop_at)
        walk = start.union_all(step)
        result = await self.session.exec(
            select(Message).join(walk, col(Message.id) == walk.c.id).order_by(walk.c.depth)
        )
        return list(result.all())

    async def first_messages(self, conversation_id: uuid.UUID, limit: int) -> list[Message]:
        """The opening complete messages, oldest first (what a title is written from)."""
        result = await self.session.exec(
            select(Message)
            .where(
                Message.conversation_id == conversation_id,
                Message.status == MessageStatus.COMPLETE,
            )
            .order_by(col(Message.created_at))
            .limit(limit)
        )
        return list(result.all())

    def add(self, message: Message) -> Message:
        self.session.add(message)
        return message

    async def fail_streaming_before(self, cutoff: datetime, error: str) -> int:
        """Mark replies still `streaming` that started before `cutoff` as failed."""
        result = await self.session.exec(
            update(Message)
            .where(col(Message.status) == MessageStatus.STREAMING, col(Message.created_at) < cutoff)
            .values(status=MessageStatus.ERROR, error=error)
        )
        return result.rowcount
