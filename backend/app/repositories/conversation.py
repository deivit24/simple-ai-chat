import uuid

from sqlalchemy import ColumnElement
from sqlmodel import col, func, select, update
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.conversation import Conversation


class ConversationRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, conversation_id: uuid.UUID) -> Conversation | None:
        return await self.session.get(Conversation, conversation_id)

    async def get_for_user(
        self, conversation_id: uuid.UUID, user_id: uuid.UUID
    ) -> Conversation | None:
        """The conversation, only if `user_id` owns it."""
        result = await self.session.exec(
            select(Conversation).where(
                Conversation.id == conversation_id, Conversation.user_id == user_id
            )
        )
        return result.first()

    async def list_page(
        self,
        user_id: uuid.UUID,
        *,
        archived: bool,
        query: str | None,
        workspace_id: uuid.UUID | None = None,
        limit: int,
        offset: int,
    ) -> tuple[list[Conversation], int]:
        """A user's conversations: pinned first, then the most recently active."""
        archived_at = col(Conversation.archived_at)
        conditions: list[ColumnElement[bool]] = [
            col(Conversation.user_id) == user_id,
            archived_at.is_not(None) if archived else archived_at.is_(None),
        ]
        if query:
            conditions.append(col(Conversation.title).icontains(query, autoescape=True))
        if workspace_id:
            conditions.append(col(Conversation.workspace_id) == workspace_id)
        total = (
            await self.session.exec(
                select(func.count()).select_from(Conversation).where(*conditions)
            )
        ).one()
        rows = await self.session.exec(
            select(Conversation)
            .where(*conditions)
            .order_by(col(Conversation.pinned).desc(), col(Conversation.last_message_at).desc())
            .limit(limit)
            .offset(offset)
        )
        return list(rows.all()), total

    def add(self, conversation: Conversation) -> Conversation:
        self.session.add(conversation)
        return conversation

    async def delete(self, conversation: Conversation) -> None:
        await self.session.delete(conversation)

    async def detach_workspace(self, workspace_id: uuid.UUID) -> None:
        """Turn a deleted workspace's conversations into plain chats."""
        await self.session.exec(
            update(Conversation)
            .where(col(Conversation.workspace_id) == workspace_id)
            .values(workspace_id=None)
        )
