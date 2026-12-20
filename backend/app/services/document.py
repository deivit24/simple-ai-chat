import hashlib
import json
import logging
import uuid
from pathlib import PurePosixPath
from typing import BinaryIO

from sqlalchemy.exc import IntegrityError
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core import storage
from app.core.config import settings
from app.core.exceptions import (
    BadRequest,
    Conflict,
    NotFound,
    PayloadTooLarge,
    UnsupportedMediaType,
)
from app.core.extraction import FILE_TYPES, normalize_content_type
from app.core.models import utcnow
from app.core.redis import redis_client
from app.core.schemas import Page
from app.models.document import Document, DocumentStatus, original_key
from app.models.user import User
from app.models.workspace import WorkspaceRole
from app.repositories.chunk import ChunkRepository
from app.repositories.document import DocumentRepository
from app.schemas.document import (
    ChunkRead,
    DocumentDetail,
    DocumentRead,
    DocumentUpload,
    DocumentUploadInit,
    Progress,
    UploadTarget,
)
from app.services.workspace import WorkspaceService
from app.tasks.documents import delete_document, ingest_document, progress_key

logger = logging.getLogger(__name__)

UPLOAD_URL_SECONDS = 3600
DOWNLOAD_URL_SECONDS = 3600
_HASH_BLOCK = 1024 * 1024
ALLOWED_TYPES_TEXT = ", ".join(sorted({t.label for t in FILE_TYPES.values()}))


def max_upload_bytes() -> int:
    return settings.MAX_UPLOAD_MB * 1024 * 1024


def clean_filename(filename: str) -> str:
    """The name without any path a client sent along (C:\\Users\\..., ../../)."""
    name = PurePosixPath(filename.replace("\\", "/")).name.strip()
    return name[:255] or "document"


def check_upload(filename: str, size_bytes: int, content_type: str | None) -> str:
    """Enforce MAX_UPLOAD_MB and the allow-list. Returns the content type to store."""
    if size_bytes > max_upload_bytes():
        raise PayloadTooLarge(f"Files can be at most {settings.MAX_UPLOAD_MB} MB")
    if size_bytes == 0:
        raise BadRequest("The file is empty")
    allowed = normalize_content_type(content_type, filename)
    if allowed is None:
        raise UnsupportedMediaType(f"Unsupported file type. Upload one of: {ALLOWED_TYPES_TEXT}")
    return allowed


def _digest(file: BinaryIO) -> tuple[str, int]:
    """SHA-256 and size of a file object, read in blocks, then rewound."""
    file.seek(0)
    sha, size = hashlib.sha256(), 0
    while block := file.read(_HASH_BLOCK):
        sha.update(block)
        size += len(block)
    file.seek(0)
    return sha.hexdigest(), size


class DocumentService:
    """A workspace's documents. Viewers read, editors upload, reindex and delete."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.documents = DocumentRepository(session)
        self.workspaces = WorkspaceService(session)

    async def list_documents(
        self, user: User, workspace_id: uuid.UUID, status: DocumentStatus | None = None
    ) -> list[DocumentRead]:
        await self.workspaces.require_role(user, workspace_id, WorkspaceRole.VIEWER)
        documents = await self.documents.list_for_workspace(workspace_id, status)
        return await _with_progress([DocumentRead.model_validate(d) for d in documents])

    async def detail(self, user: User, document_id: uuid.UUID) -> DocumentDetail:
        document = await self._get(user, document_id, WorkspaceRole.VIEWER)
        uploaded = document.status != DocumentStatus.PENDING_UPLOAD
        [read] = await _with_progress([DocumentRead.model_validate(document)])
        return DocumentDetail(
            **read.model_dump(),
            download_url=storage.presigned_url(
                document.storage_key, DOWNLOAD_URL_SECONDS, filename=document.filename
            )
            if uploaded
            else None,
        )

    async def list_chunks(
        self, user: User, document_id: uuid.UUID, *, limit: int, offset: int
    ) -> Page[ChunkRead]:
        document = await self._get(user, document_id, WorkspaceRole.VIEWER)
        rows, total = await ChunkRepository(self.session).list_page(
            document.id, limit=limit, offset=offset
        )
        items = [ChunkRead.model_validate(c) for c in rows]
        return Page(items=items, total=total, limit=limit, offset=offset)

    # Direct browser upload: init, PUT to storage, complete --------------------------------

    async def init_upload(
        self, user: User, workspace_id: uuid.UUID, data: DocumentUploadInit
    ) -> DocumentUpload:
        """Create the document as `pending_upload` and sign a POST straight to storage."""
        await self.workspaces.require_role(user, workspace_id, WorkspaceRole.EDITOR)
        filename = clean_filename(data.filename)
        content_type = check_upload(filename, data.size_bytes, data.content_type)
        document = await self._new_or_retried(workspace_id, data.sha256)
        if document is None:
            document = Document(
                workspace_id=workspace_id,
                uploaded_by=user.id,
                filename=filename,
                content_type=content_type,
                size_bytes=data.size_bytes,
                sha256=data.sha256,
                storage_key="",
            )
            document.storage_key = original_key(workspace_id, document.id)
            self.documents.add(document)
        else:  # the same file again after an upload that never completed
            document.filename, document.content_type = filename, content_type
            document.size_bytes, document.uploaded_by = data.size_bytes, user.id
        await self._commit_new()
        post = storage.presigned_post(
            document.storage_key, max_upload_bytes(), content_type, UPLOAD_URL_SECONDS
        )
        return DocumentUpload(
            document=DocumentRead.model_validate(document),
            upload=UploadTarget(url=post.url, fields=post.fields),
        )

    async def complete(self, user: User, document_id: uuid.UUID) -> DocumentRead:
        """Check the object really arrived (HEAD), then queue it. Calling it twice is fine."""
        document = await self._get(user, document_id, WorkspaceRole.EDITOR)
        if document.status != DocumentStatus.PENDING_UPLOAD:
            return DocumentRead.model_validate(document)
        try:
            stored = await storage.head(document.storage_key)
        except NotFound as exc:
            raise BadRequest("The file hasn't been uploaded yet") from exc
        if stored.size != document.size_bytes:
            await storage.delete(document.storage_key)
            raise BadRequest(
                f"The upload is {stored.size} bytes but {document.size_bytes} were announced. "
                "Upload it again."
            )
        document.status = DocumentStatus.QUEUED
        await self.session.commit()
        _queue_ingest(document.id)
        return DocumentRead.model_validate(document)

    # Multipart upload through the API (API clients, tests, the seed) -----------------------

    async def upload_file(
        self,
        user: User,
        workspace_id: uuid.UUID,
        *,
        filename: str,
        content_type: str | None,
        file: BinaryIO,
    ) -> DocumentRead:
        await self.workspaces.require_role(user, workspace_id, WorkspaceRole.EDITOR)
        filename = clean_filename(filename)
        sha256, size = await run_in_threadpool(_digest, file)
        content_type = check_upload(filename, size, content_type)
        document = await self._new_or_retried(workspace_id, sha256)
        if document is None:
            document = Document(
                workspace_id=workspace_id,
                uploaded_by=user.id,
                filename=filename,
                content_type=content_type,
                size_bytes=size,
                sha256=sha256,
                storage_key="",
            )
            document.storage_key = original_key(workspace_id, document.id)
            self.documents.add(document)
        # Stored before the commit: a failed commit leaves an orphan the nightly purge removes.
        await storage.upload(document.storage_key, file, content_type)
        document.filename, document.content_type, document.size_bytes = filename, content_type, size
        document.status = DocumentStatus.QUEUED
        await self._commit_new()
        _queue_ingest(document.id)
        return DocumentRead.model_validate(document)

    # Reindex and delete --------------------------------------------------------------------

    async def reindex(
        self, user: User, document_id: uuid.UUID, *, reparse: bool = False
    ) -> DocumentRead:
        """Chunk and embed again, from the stored text unless `reparse` (or it never parsed)."""
        document = await self._get(user, document_id, WorkspaceRole.EDITOR)
        if document.status == DocumentStatus.PENDING_UPLOAD:
            raise BadRequest("The file hasn't been uploaded yet")
        if document.status in (DocumentStatus.QUEUED, DocumentStatus.PROCESSING):
            raise Conflict("The document is already being processed")
        reuse = document.status == DocumentStatus.READY and not reparse
        document.status, document.error = DocumentStatus.QUEUED, None
        await self.session.commit()
        _queue_ingest(document.id, reuse_extracted=reuse)
        return DocumentRead.model_validate(document)

    async def delete(self, user: User, document_id: uuid.UUID) -> None:
        """Soft delete now (it leaves every list and search); files and chunks go in a task."""
        document = await self._get(user, document_id, WorkspaceRole.EDITOR)
        document.deleted_at = utcnow()
        await self.session.commit()
        try:
            delete_document.delay(str(document.id))
        except Exception:  # documents.purge_deleted catches up later
            logger.exception("Could not queue the deletion of document %s", document.id)

    # Helpers -------------------------------------------------------------------------------

    async def _get(self, user: User, document_id: uuid.UUID, min_role: WorkspaceRole) -> Document:
        """The document, if the user's role in its workspace allows. Strangers get a 404."""
        document = await self.documents.get(document_id)
        if document is None:
            raise NotFound("Document not found")
        try:
            await self.workspaces.require_role(user, document.workspace_id, min_role)
        except NotFound as exc:
            raise NotFound("Document not found") from exc
        return document

    async def _new_or_retried(self, workspace_id: uuid.UUID, sha256: str) -> Document | None:
        """Dedup on the file's SHA-256: None for a new file, the earlier row for a retried
        upload. A file already uploaded to this workspace is a 409."""
        existing = await self.documents.get_by_sha256(workspace_id, sha256)
        if existing is None or existing.status == DocumentStatus.PENDING_UPLOAD:
            return existing
        raise Conflict(f'This file is already in the workspace, as "{existing.filename}"')

    async def _commit_new(self) -> None:
        try:
            await self.session.commit()
        except IntegrityError as exc:  # the same file, uploaded at the same moment
            await self.session.rollback()
            raise Conflict("This file is already in the workspace") from exc


def _queue_ingest(document_id: uuid.UUID, *, reuse_extracted: bool = False) -> None:
    try:
        ingest_document.delay(str(document_id), reuse_extracted)
    except Exception:  # left `queued`: documents.reap_stuck queues it again
        logger.exception("Could not queue the ingestion of document %s", document_id)


async def _with_progress(documents: list[DocumentRead]) -> list[DocumentRead]:
    """Fill `progress` for documents being processed, from the keys the ingest task writes."""
    processing = [d for d in documents if d.status == DocumentStatus.PROCESSING]
    if not processing:
        return documents
    try:
        values = await redis_client.mget([progress_key(d.id) for d in processing])
    except Exception:
        logger.warning("Could not read document progress", exc_info=True)
        return documents
    for document, value in zip(processing, values, strict=True):
        if value:
            document.progress = Progress.model_validate(json.loads(value))
    return documents
