import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import DateTime, Index, String, Text, text
from sqlmodel import Field, SQLModel

from app.core.models import Timestamps, UUIDPrimaryKey, utcnow


class WorkspaceRole(StrEnum):
    """Viewers read and chat, editors also upload and delete, admins and owners manage members."""

    VIEWER = "viewer"
    EDITOR = "editor"
    ADMIN = "admin"
    OWNER = "owner"

    @property
    def rank(self) -> int:
        return list(WorkspaceRole).index(self)


class Workspace(UUIDPrimaryKey, Timestamps, table=True):
    """A shared space with its own knowledge base. Every user also gets a personal one."""

    __tablename__ = "workspaces"
    __table_args__ = (
        Index(
            "uq_workspaces_personal_owner_id",
            "owner_id",
            unique=True,
            postgresql_where=text("is_personal"),
        ),
    )

    name: str = Field(max_length=100)
    slug: str = Field(max_length=120, unique=True)
    description: str | None = Field(default=None, max_length=1000)
    owner_id: uuid.UUID = Field(foreign_key="users.id", index=True, ondelete="CASCADE")
    # Created with the account; it can't be deleted. Its slug is "personal-<user id hex>".
    is_personal: bool = False
    default_model: str | None = Field(default=None, max_length=255)
    system_prompt: str | None = Field(default=None, sa_type=Text)
    deleted_at: datetime | None = Field(default=None, sa_type=DateTime(timezone=True))


class WorkspaceMember(SQLModel, table=True):
    __tablename__ = "workspace_members"

    workspace_id: uuid.UUID = Field(
        foreign_key="workspaces.id", primary_key=True, ondelete="CASCADE"
    )
    user_id: uuid.UUID = Field(
        foreign_key="users.id", primary_key=True, index=True, ondelete="CASCADE"
    )
    # A plain string (not a database enum), so adding a role needs no migration.
    role: str = Field(sa_type=String(16))
    created_at: datetime = Field(
        default_factory=utcnow, sa_type=DateTime(timezone=True), nullable=False
    )


class WorkspaceInvite(UUIDPrimaryKey, table=True):
    """An emailed invitation. Only a hash of its token is stored, like a password."""

    __tablename__ = "workspace_invites"

    workspace_id: uuid.UUID = Field(foreign_key="workspaces.id", index=True, ondelete="CASCADE")
    email: str = Field(max_length=255)
    role: str = Field(sa_type=String(16))
    token_hash: str = Field(max_length=64, unique=True)
    invited_by: uuid.UUID | None = Field(default=None, foreign_key="users.id", ondelete="SET NULL")
    expires_at: datetime = Field(sa_type=DateTime(timezone=True))
    accepted_at: datetime | None = Field(default=None, sa_type=DateTime(timezone=True))
    created_at: datetime = Field(
        default_factory=utcnow, sa_type=DateTime(timezone=True), nullable=False
    )
