import uuid

from pydantic import BaseModel, Field


class MessageCreate(BaseModel):
    content: str = Field(min_length=1, max_length=100_000)
    # The reply this message follows. Leave it out to continue from the newest message; send
    # an older reply to branch from it (editing a question), or null to start a new root.
    parent_id: uuid.UUID | None = None
    model: str | None = Field(default=None, max_length=255)  # None = the conversation's model
    # Search the conversation's workspace for context. Ignored without a workspace.
    use_kb: bool = True


class RegenerateRequest(BaseModel):
    model: str | None = Field(default=None, max_length=255)  # None = the conversation's model
    use_kb: bool = True
