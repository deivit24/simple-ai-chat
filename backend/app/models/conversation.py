import uuid
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Index,
    Numeric,
    SmallInteger,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field

from app.core.models import Timestamps, UUIDPrimaryKey, utcnow


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class MessageStatus(StrEnum):
    STREAMING = "streaming"
    COMPLETE = "complete"
    ERROR = "error"
    CANCELLED = "cancelled"


class Conversation(UUIDPrimaryKey, Timestamps, table=True):
    """One chat thread, owned by one user. With a workspace, the user must stay a member."""

    __tablename__ = "conversations"
    __table_args__ = (
        Index(
            "ix_conversations_user_id_last_message_at",
            "user_id",
            text("last_message_at DESC"),
        ),
    )

    user_id: uuid.UUID = Field(foreign_key="users.id", ondelete="CASCADE")
    # None: a plain chat. With a workspace, replies may draw on its documents.
    workspace_id: uuid.UUID | None = Field(
        default=None, foreign_key="workspaces.id", index=True, ondelete="SET NULL"
    )
    title: str | None = Field(default=None, max_length=255)
    model: str = Field(max_length=255)
    system_prompt: str | None = Field(default=None, sa_type=Text)
    temperature: float | None = None
    pinned: bool = False
    archived_at: datetime | None = Field(default=None, sa_type=DateTime(timezone=True))
    last_message_at: datetime = Field(
        default_factory=utcnow, sa_type=DateTime(timezone=True), nullable=False
    )
    # Rolling summary of the oldest messages of a branch, written by chat.summarize_conversation
    # when the history stops fitting. It covers every message up to and including
    # `summary_upto_message_id` (no foreign key: messages already reference conversations),
    # and is only used while that message is on the branch being answered.
    summary: str | None = Field(default=None, sa_type=Text)
    summary_upto_message_id: uuid.UUID | None = None


class Message(UUIDPrimaryKey, table=True):
    """A user prompt or an assistant reply. Replies are inserted as `streaming`, then finished.

    Messages form a tree through `parent_id`: a reply's parent is its question, a question's
    parent is the reply it follows (None for the first one). Editing a question or
    regenerating a reply adds a sibling, and a branch is read by walking up from its leaf.
    """

    __tablename__ = "messages"
    __table_args__ = (
        Index("ix_messages_conversation_id_created_at", "conversation_id", "created_at"),
    )

    conversation_id: uuid.UUID = Field(foreign_key="conversations.id", ondelete="CASCADE")
    parent_id: uuid.UUID | None = Field(
        default=None, foreign_key="messages.id", index=True, ondelete="CASCADE"
    )
    # Plain strings (not database enums), so adding a value needs no migration.
    role: str = Field(sa_type=String(16))
    content: str = Field(default="", sa_type=Text)
    status: str = Field(default=MessageStatus.COMPLETE, sa_type=String(16))
    model: str | None = Field(default=None, max_length=255)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: Decimal | None = Field(default=None, sa_type=Numeric(12, 6))
    latency_ms: int | None = None
    error: str | None = Field(default=None, sa_type=Text)
    # The passages a reply was given, numbered as cited in it: [{n, chunk_id, document_id,
    # filename, page, score}]. None: no retrieval ran; []: it ran and found nothing.
    citations: list[dict[str, Any]] | None = Field(
        default=None, sa_column=Column(JSONB, nullable=True)
    )
    # Why the knowledge base couldn't be searched for this reply (it was answered without it).
    retrieval_error: str | None = Field(default=None, sa_type=Text)
    created_at: datetime = Field(
        default_factory=utcnow, sa_type=DateTime(timezone=True), nullable=False
    )

    @property
    def in_history(self) -> bool:
        """Whether the model sees this message again: failed and empty replies are left out,
        a stopped reply keeps the text it got to."""
        return (
            self.role in (MessageRole.USER, MessageRole.ASSISTANT)
            and self.status in (MessageStatus.COMPLETE, MessageStatus.CANCELLED)
            and self.content != ""
        )


class MessageFeedback(Timestamps, table=True):
    """A thumbs up (+1) or down (-1) on a reply, with an optional comment. One per user."""

    __tablename__ = "message_feedback"
    __table_args__ = (CheckConstraint("rating IN (-1, 1)", name="ck_message_feedback_rating"),)

    message_id: uuid.UUID = Field(foreign_key="messages.id", primary_key=True, ondelete="CASCADE")
    user_id: uuid.UUID = Field(
        foreign_key="users.id", primary_key=True, index=True, ondelete="CASCADE"
    )
    rating: int = Field(sa_type=SmallInteger)
    comment: str | None = Field(default=None, sa_type=Text)
