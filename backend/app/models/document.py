import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import BigInteger, Column, Computed, DateTime, Index, String, Text, text
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlmodel import Field

from app.core.config import settings
from app.core.models import Timestamps, UUIDPrimaryKey, utcnow
from app.core.vectors import embedding_ops, embedding_type

STORAGE_PREFIX = "documents/"

# The column type, and the index's operator class for it. Queries cast the query vector to the
# same type, so `<=>` matches the index (see app/core/vectors.py for `halfvec` past 2000).
EMBEDDING_TYPE = embedding_type(settings.EMBEDDING_DIMENSIONS)
EMBEDDING_OPS = embedding_ops(settings.EMBEDDING_DIMENSIONS)


class DocumentStatus(StrEnum):
    PENDING_UPLOAD = "pending_upload"  # row created, waiting for the browser's upload
    QUEUED = "queued"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class Document(UUIDPrimaryKey, Timestamps, table=True):
    """An uploaded file in a workspace's knowledge base."""

    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_workspace_id_status", "workspace_id", "status"),
        # The same file once per workspace (deleted ones don't count).
        Index(
            "uq_documents_workspace_id_sha256",
            "workspace_id",
            "sha256",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
        ),
    )

    workspace_id: uuid.UUID = Field(foreign_key="workspaces.id", ondelete="CASCADE")
    uploaded_by: uuid.UUID | None = Field(default=None, foreign_key="users.id", ondelete="SET NULL")
    filename: str = Field(max_length=255)
    content_type: str = Field(max_length=255)
    size_bytes: int = Field(sa_type=BigInteger)
    sha256: str = Field(max_length=64)
    storage_key: str = Field(max_length=512)  # the original; extracted text sits next to it
    status: str = Field(default=DocumentStatus.PENDING_UPLOAD, sa_type=String(16))
    error: str | None = Field(default=None, sa_type=Text)
    page_count: int | None = None
    token_count: int | None = None
    chunk_count: int = 0
    # What the chunks were embedded with, so a model change can find what to re-embed.
    embedding_model: str | None = Field(default=None, max_length=255)
    embedding_dimensions: int | None = None
    deleted_at: datetime | None = Field(default=None, sa_type=DateTime(timezone=True))


def original_key(workspace_id: uuid.UUID, document_id: uuid.UUID) -> str:
    """Where an upload is stored: documents/<workspace>/<document>/original."""
    return f"{STORAGE_PREFIX}{workspace_id}/{document_id}/original"


def extracted_key(document: Document) -> str:
    """The extracted Markdown, next to the original, so re-chunking needs no parsing."""
    return document.storage_key.rsplit("/", 1)[0] + "/extracted.md"


def document_id_from_key(key: str) -> uuid.UUID | None:
    """The document an object under STORAGE_PREFIX belongs to (for the orphan cleanup)."""
    parts = key.removeprefix(STORAGE_PREFIX).split("/")
    try:
        return uuid.UUID(parts[1]) if len(parts) >= 3 else None
    except ValueError:
        return None


class DocumentChunk(UUIDPrimaryKey, table=True):
    """One embedded piece of a document. Retrieval always filters on `workspace_id`."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        Index(
            "ix_document_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": EMBEDDING_OPS},
        ),
    )

    document_id: uuid.UUID = Field(foreign_key="documents.id", index=True, ondelete="CASCADE")
    workspace_id: uuid.UUID = Field(foreign_key="workspaces.id", index=True, ondelete="CASCADE")
    ordinal: int
    content: str = Field(sa_type=Text)
    token_count: int
    # Page numbers and heading path. The column is "metadata", a reserved name in SQLModel.
    meta: dict[str, Any] = Field(
        default_factory=dict, sa_column=Column("metadata", JSONB, nullable=False)
    )
    embedding: Any = Field(sa_type=EMBEDDING_TYPE, nullable=False)
    created_at: datetime = Field(
        default_factory=utcnow, sa_type=DateTime(timezone=True), nullable=False
    )


# Full-text search column for hybrid retrieval, filled by Postgres. It is not an ORM field, so
# inserts never send it; queries use `document_chunks_tsv`. Always present, so turning
# RAG_HYBRID_SEARCH on needs no migration.
document_chunks_tsv = Column(
    "content_tsv", TSVECTOR, Computed("to_tsvector('english', content)", persisted=True)
)
DocumentChunk.__table__.append_column(document_chunks_tsv)  # type: ignore[attr-defined]
Index("ix_document_chunks_content_tsv", document_chunks_tsv, postgresql_using="gin")
