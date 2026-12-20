import uuid
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Temperature = Annotated[float, Field(ge=0, le=2)]


class ConversationCreate(BaseModel):
    workspace_id: uuid.UUID | None = None  # you must be a member; None = a plain chat
    model: str | None = Field(default=None, max_length=255)  # None = LLM_CHAT_MODEL
    system_prompt: str | None = Field(default=None, max_length=20_000)
    temperature: Temperature | None = None


class ConversationUpdate(BaseModel):
    """Only the fields that are sent change."""

    title: str | None = Field(default=None, max_length=255)
    workspace_id: uuid.UUID | None = None  # null detaches the conversation
    pinned: bool | None = None
    archived: bool | None = None
    model: str | None = Field(default=None, max_length=255)
    system_prompt: str | None = Field(default=None, max_length=20_000)
    temperature: Temperature | None = None


class ConversationRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    workspace_id: uuid.UUID | None
    title: str | None
    model: str
    system_prompt: str | None
    temperature: float | None
    pinned: bool
    archived_at: datetime | None
    created_at: datetime
    updated_at: datetime
    last_message_at: datetime


class Citation(BaseModel):
    """A passage a reply was given; `n` is the number it is cited by, as in [1]."""

    n: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page: int | None
    score: float


class FeedbackCreate(BaseModel):
    rating: Literal[-1, 1]  # thumbs down, thumbs up
    comment: str | None = Field(default=None, max_length=2000)


class FeedbackRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    message_id: uuid.UUID
    rating: int
    comment: str | None
    updated_at: datetime


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    # The message it follows: a reply's question, or the reply a question answers to. Siblings
    # (same parent) are edits or regenerations; None is the start of the conversation.
    parent_id: uuid.UUID | None
    role: str
    content: str
    status: str
    model: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    latency_ms: int | None
    error: str | None
    citations: list[Citation] | None  # None: no retrieval ran for this reply
    # Set when the knowledge base couldn't be searched, so the reply was written without it.
    retrieval_error: str | None
    created_at: datetime
    feedback: FeedbackRead | None = None  # yours


class ConversationDetail(ConversationRead):
    # Every branch, oldest first. The current branch ends at the newest message: walk
    # `parent_id` up from it (the UI keeps its own choice when you switch branches).
    messages: list[MessageRead]


class ExportFormat(StrEnum):
    MARKDOWN = "md"
    JSON = "json"


class ConversationExport(BaseModel):
    """`GET /conversations/{id}/export?format=json`: one branch, oldest first."""

    conversation: ConversationRead
    messages: list[MessageRead]
    exported_at: datetime
