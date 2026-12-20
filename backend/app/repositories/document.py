import uuid
from collections.abc import Iterable
from datetime import datetime

from sqlalchemy import ColumnElement
from sqlmodel import col, or_, select, update
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.document import Document, DocumentStatus

# Statuses an ingest task may (re)start from: a retry finds its own `processing`.
INGESTIBLE = (DocumentStatus.QUEUED, DocumentStatus.PROCESSING)
# Statuses a reindex of a whole workspace starts again from.
REQUEUEABLE = (DocumentStatus.READY, DocumentStatus.FAILED)


def _embedded_differently(model: str, dimensions: int) -> ColumnElement[bool]:
    return or_(
        col(Document.embedding_model).is_distinct_from(model),
        col(Document.embedding_dimensions).is_distinct_from(dimensions),
    )


class DocumentRepository:
    """Every query here skips soft-deleted documents unless its name says otherwise."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get(self, document_id: uuid.UUID) -> Document | None:
        result = await self.session.exec(
            select(Document).where(Document.id == document_id, col(Document.deleted_at).is_(None))
        )
        return result.first()

    async def get_including_deleted(self, document_id: uuid.UUID) -> Document | None:
        return await self.session.get(Document, document_id)

    async def get_by_sha256(self, workspace_id: uuid.UUID, sha256: str) -> Document | None:
        result = await self.session.exec(
            select(Document).where(
                Document.workspace_id == workspace_id,
                Document.sha256 == sha256,
                col(Document.deleted_at).is_(None),
            )
        )
        return result.first()

    async def list_for_workspace(
        self, workspace_id: uuid.UUID, status: str | None = None
    ) -> list[Document]:
        """Newest first."""
        query = select(Document).where(
            Document.workspace_id == workspace_id, col(Document.deleted_at).is_(None)
        )
        if status:
            query = query.where(Document.status == status)
        result = await self.session.exec(query.order_by(col(Document.created_at).desc()))
        return list(result.all())

    async def lock(self, document_id: uuid.UUID) -> Document | None:
        """The document, row-locked until the transaction ends (None if gone or deleted)."""
        result = await self.session.exec(
            select(Document)
            .where(Document.id == document_id, col(Document.deleted_at).is_(None))
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.first()

    async def claim(self, document_id: uuid.UUID) -> bool:
        """Mark a queued document `processing`. False if it isn't waiting to be ingested."""
        result = await self.session.exec(
            update(Document)
            .where(
                col(Document.id) == document_id,
                col(Document.status).in_(INGESTIBLE),
                col(Document.deleted_at).is_(None),
            )
            .values(status=DocumentStatus.PROCESSING, error=None)
        )
        return result.rowcount == 1

    async def fail(self, document_id: uuid.UUID, error: str) -> None:
        await self.session.exec(
            update(Document)
            .where(col(Document.id) == document_id, col(Document.deleted_at).is_(None))
            .values(status=DocumentStatus.FAILED, error=error)
        )

    async def soft_delete_in_workspace(self, workspace_id: uuid.UUID, now: datetime) -> None:
        await self.session.exec(
            update(Document)
            .where(col(Document.workspace_id) == workspace_id, col(Document.deleted_at).is_(None))
            .values(deleted_at=now)
        )

    async def fail_processing_before(self, cutoff: datetime, error: str) -> int:
        result = await self.session.exec(
            update(Document)
            .where(
                col(Document.status) == DocumentStatus.PROCESSING,
                col(Document.updated_at) < cutoff,
                col(Document.deleted_at).is_(None),
            )
            .values(status=DocumentStatus.FAILED, error=error)
        )
        return result.rowcount

    async def queued_before(self, cutoff: datetime) -> list[uuid.UUID]:
        result = await self.session.exec(
            select(Document.id).where(
                Document.status == DocumentStatus.QUEUED,
                col(Document.updated_at) < cutoff,
                col(Document.deleted_at).is_(None),
            )
        )
        return list(result.all())

    async def purgeable_including_deleted(
        self, deleted_before: datetime, abandoned_before: datetime
    ) -> list[Document]:
        """Deleted documents, and uploads that were started but never completed."""
        result = await self.session.exec(
            select(Document).where(
                or_(
                    col(Document.deleted_at) < deleted_before,
                    (col(Document.status) == DocumentStatus.PENDING_UPLOAD)
                    & (col(Document.created_at) < abandoned_before),
                )
            )
        )
        return list(result.all())

    async def existing_ids_including_deleted(self, ids: Iterable[uuid.UUID]) -> set[uuid.UUID]:
        wanted = list(ids)
        if not wanted:
            return set()
        result = await self.session.exec(select(Document.id).where(col(Document.id).in_(wanted)))
        return set(result.all())

    async def any_in_workspace_including_deleted(self, workspace_id: uuid.UUID) -> bool:
        result = await self.session.exec(
            select(Document.id).where(Document.workspace_id == workspace_id).limit(1)
        )
        return result.first() is not None

    async def any_ready(self, workspace_id: uuid.UUID) -> bool:
        """Whether the workspace has a document retrieval can search (uses the status index)."""
        result = await self.session.exec(
            select(Document.id)
            .where(
                Document.workspace_id == workspace_id,
                Document.status == DocumentStatus.READY,
                col(Document.deleted_at).is_(None),
            )
            .limit(1)
        )
        return result.first() is not None

    async def stale_workspace_ids(self, model: str, dimensions: int) -> list[uuid.UUID]:
        """Workspaces with a ready document embedded with another model or size."""
        result = await self.session.exec(
            select(Document.workspace_id)
            .where(
                Document.status == DocumentStatus.READY,
                col(Document.deleted_at).is_(None),
                _embedded_differently(model, dimensions),
            )
            .distinct()
        )
        return list(result.all())

    async def requeue_in_workspace(
        self, workspace_id: uuid.UUID, *, stale_for: tuple[str, int] | None
    ) -> list[tuple[uuid.UUID, bool]]:
        """Queue a workspace's documents to be embedded again: [(id, was ready)].

        With `stale_for=(model, dimensions)`, only the ready documents embedded with another
        model or size. Without it, every ready and failed document. Documents that are
        already queued or processing are left alone.
        """
        query = select(Document.id, Document.status).where(
            Document.workspace_id == workspace_id, col(Document.deleted_at).is_(None)
        )
        if stale_for is None:
            query = query.where(col(Document.status).in_(REQUEUEABLE))
        else:
            query = query.where(
                Document.status == DocumentStatus.READY, _embedded_differently(*stale_for)
            )
        rows = (await self.session.exec(query.with_for_update())).all()
        if rows:
            await self.session.exec(
                update(Document)
                .where(col(Document.id).in_([row[0] for row in rows]))
                .values(status=DocumentStatus.QUEUED, error=None)
            )
        return [(document_id, status == DocumentStatus.READY) for document_id, status in rows]

    def add(self, document: Document) -> Document:
        self.session.add(document)
        return document

    async def delete(self, document: Document) -> None:
        """Hard delete. Its chunks go with it (ON DELETE CASCADE)."""
        await self.session.delete(document)
