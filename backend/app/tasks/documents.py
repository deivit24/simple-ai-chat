import asyncio
import hashlib
import json
import logging
import tempfile
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from celery import Task
from celery.exceptions import SoftTimeLimitExceeded
from redis.asyncio import Redis

from app.core import llm, storage
from app.core.celery_app import celery_app
from app.core.chunking import Chunk, chunk_markdown
from app.core.config import settings
from app.core.db import standalone_session
from app.core.exceptions import AppError, NotFound, ServiceUnavailable, TooManyRequests
from app.core.extraction import Extracted, ExtractionError, extract
from app.models.document import (
    STORAGE_PREFIX,
    Document,
    DocumentChunk,
    DocumentStatus,
    document_id_from_key,
    extracted_key,
)
from app.repositories.chunk import ChunkRepository
from app.repositories.document import DocumentRepository
from app.repositories.workspace import WorkspaceRepository

logger = logging.getLogger(__name__)

# Worth retrying: the LLM or storage is busy or unreachable, or a network error.
INGEST_RETRYABLE = (TooManyRequests, ServiceUnavailable, OSError)
INGEST_MAX_RETRIES = 5
PROGRESS_TTL_SECONDS = 3600
STUCK_AFTER = timedelta(minutes=30)  # longer than the ingest worker's --time-limit
PURGE_DELETED_AFTER = timedelta(hours=1)  # leaves time for documents.delete_document itself
PURGE_ABANDONED_AFTER = timedelta(days=1)  # uploads started but never completed

type Report = Callable[[str, int, int], Awaitable[None]]


class IngestError(Exception):
    """A failure that retrying won't fix. Its message is shown on the document."""


def progress_key(document_id: uuid.UUID) -> str:
    """Redis key holding {stage, done, total} while a document is processed."""
    return f"doc:{document_id}:progress"


# documents.ingest_document ---------------------------------------------------------------


@celery_app.task(
    name="documents.ingest_document",
    bind=True,
    autoretry_for=INGEST_RETRYABLE,
    retry_backoff=True,
    max_retries=INGEST_MAX_RETRIES,
)
def ingest_document(self: Task, document_id: str, reuse_extracted: bool = False) -> str:
    """Extract, chunk and embed a document, then swap its chunks in one transaction.

    Safe to run twice: the chunks are always deleted and inserted again. A retry reuses the
    text it already extracted. Unreadable files fail at once, with a readable `error`.
    """
    doc_id = uuid.UUID(document_id)
    retries = self.request.retries or 0
    try:
        return asyncio.run(
            _ingest(
                doc_id,
                reuse_extracted=reuse_extracted or retries > 0,
                final_attempt=retries >= (self.max_retries or 0),
            )
        )
    except SoftTimeLimitExceeded:
        asyncio.run(_fail(doc_id, "Processing took too long. Try a smaller file."))
        return DocumentStatus.FAILED


async def _ingest(document_id: uuid.UUID, *, reuse_extracted: bool, final_attempt: bool) -> str:
    async with standalone_session() as session:
        documents = DocumentRepository(session)
        claimed = await documents.claim(document_id)
        document = await documents.get(document_id) if claimed else None
        # No transaction stays open during the slow part: _save opens the next one.
        await session.commit()
        if document is None:
            return "skipped"  # deleted, or already ingested by a duplicate message
        async with _progress(document_id) as report:
            try:
                extracted = await _extracted_text(document, reuse_extracted, report)
                chunks = _chunks(extracted.markdown)
                vectors = await _embed(
                    [c.embedding_text(document.filename) for c in chunks], report
                )
                await report("saving", len(chunks), len(chunks))
                saved = await _save(
                    documents, ChunkRepository(session), document, extracted, chunks, vectors
                )
            except (ExtractionError, IngestError) as exc:
                return await _fail(document_id, str(exc))
            except INGEST_RETRYABLE as exc:
                if final_attempt:
                    return await _fail(document_id, _retry_message(exc))
                await report("retrying", 0, 0)
                raise
            except AppError as exc:  # rejected by the LLM (bad request, credentials...)
                return await _fail(document_id, f"Embedding failed: {exc.detail}")
    return DocumentStatus.READY if saved else "skipped"


async def _extracted_text(document: Document, reuse: bool, report: Report) -> Extracted:
    """The document as Markdown: the stored extraction when reusing, else parse the original."""
    if reuse:
        try:
            markdown = await storage.get_text(extracted_key(document))
            return Extracted(markdown, document.content_type, document.page_count)
        except NotFound:
            pass
    await report("extracting", 0, 1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "original"
        try:
            with path.open("wb") as file:
                await storage.download(document.storage_key, file)
        except NotFound as exc:
            raise IngestError("The uploaded file is missing from storage") from exc
        if _sha256(path) != document.sha256:  # dedup relies on the hash the client sent
            raise IngestError("The uploaded file doesn't match the SHA-256 sent with it")
        extracted = extract(path, document.content_type)  # CPU-bound: why it has its own worker
    await storage.put_text(extracted_key(document), extracted.markdown)
    return extracted


def _sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1024 * 1024):
            sha.update(block)
    return sha.hexdigest()


def _chunks(markdown: str) -> list[Chunk]:
    chunks = chunk_markdown(
        markdown,
        count_tokens=llm.count_text_tokens,
        max_tokens=settings.CHUNK_TOKENS,
        overlap_tokens=settings.CHUNK_OVERLAP_TOKENS,
    )
    if not chunks:
        raise IngestError("No text found in the file")
    return chunks


async def _embed(texts: list[str], report: Report) -> list[list[float]]:
    """Embed in batches of EMBEDDING_BATCH_SIZE, only through `llm.embed`."""
    vectors: list[list[float]] = []
    size = max(settings.EMBEDDING_BATCH_SIZE, 1)
    await report("embedding", 0, len(texts))
    for start in range(0, len(texts), size):
        batch = texts[start : start + size]
        result = await llm.embed(batch)
        if len(result) != len(batch):
            raise IngestError(
                f"The embedding model returned {len(result)} vectors for {len(batch)} texts"
            )
        for vector in result:
            if len(vector) != settings.EMBEDDING_DIMENSIONS:
                raise IngestError(
                    f"The embedding model returns {len(vector)} dimensions, but "
                    f"EMBEDDING_DIMENSIONS is {settings.EMBEDDING_DIMENSIONS}"
                )
        vectors.extend(result)
        await report("embedding", len(vectors), len(texts))
    return vectors


async def _save(
    documents: DocumentRepository,
    chunk_rows: ChunkRepository,
    document: Document,
    extracted: Extracted,
    chunks: list[Chunk],
    vectors: list[list[float]],
) -> bool:
    """One transaction: lock the document, replace its chunks, mark it ready."""
    locked = await documents.lock(document.id)
    if locked is None:  # deleted while it was being processed
        await documents.session.rollback()
        return False
    await chunk_rows.replace_for_document(
        locked.id,
        [
            DocumentChunk(
                document_id=locked.id,
                workspace_id=locked.workspace_id,
                ordinal=chunk.ordinal,
                content=chunk.content,
                token_count=chunk.token_count,
                meta=chunk.metadata(),
                embedding=vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ],
    )
    locked.status = DocumentStatus.READY
    locked.error = None
    locked.content_type = extracted.content_type
    locked.page_count = extracted.page_count
    locked.chunk_count = len(chunks)
    locked.token_count = sum(c.token_count for c in chunks)
    locked.embedding_model = settings.LLM_EMBEDDING_MODEL
    locked.embedding_dimensions = settings.EMBEDDING_DIMENSIONS
    await documents.session.commit()
    return True


async def _fail(document_id: uuid.UUID, error: str) -> str:
    async with standalone_session() as session:
        await DocumentRepository(session).fail(document_id, error)
        await session.commit()
    logger.info("Document %s failed: %s", document_id, error)
    return DocumentStatus.FAILED


def _retry_message(exc: Exception) -> str:
    if isinstance(exc, TooManyRequests):
        return "The embedding model kept rate limiting us. Reindex to try again."
    if isinstance(exc, ServiceUnavailable):
        return f"{exc.detail}. Check the LLM settings, then reindex to try again."
    return "A network error kept interrupting processing. Reindex to try again."


@asynccontextmanager
async def _progress(document_id: uuid.UUID) -> AsyncIterator[Report]:
    """A `report(stage, done, total)` that the API shows on the document.

    Cleared at the end, unless a retry is pending: "retrying" stays visible until it runs.
    The worker gets a Redis client of its own: each task runs in a new event loop.
    """
    key = progress_key(document_id)
    last_stage = ""
    async with Redis.from_url(settings.REDIS_URL, decode_responses=True) as redis:

        async def report(stage: str, done: int, total: int) -> None:
            nonlocal last_stage
            last_stage = stage
            payload = json.dumps({"stage": stage, "done": done, "total": total})
            try:
                await redis.set(key, payload, ex=PROGRESS_TTL_SECONDS)
            except Exception:  # progress is nice to have, never a reason to fail
                logger.warning("Could not publish progress for document %s", document_id)

        try:
            yield report
        finally:
            if last_stage != "retrying":
                try:
                    await redis.delete(key)
                except Exception:
                    logger.warning("Could not clear progress for document %s", document_id)


# documents.delete_document ---------------------------------------------------------------


async def _remove_files(document: Document) -> None:
    await storage.delete_many([document.storage_key, extracted_key(document)])


async def _delete_document(document_id: uuid.UUID) -> bool:
    async with standalone_session() as session:
        documents = DocumentRepository(session)
        document = await documents.get_including_deleted(document_id)
        if document is None or document.deleted_at is None:
            return False
        await _remove_files(document)
        await documents.delete(document)
        await session.commit()
        return True


@celery_app.task(
    name="documents.delete_document",
    autoretry_for=(ServiceUnavailable, OSError),
    retry_backoff=True,
    max_retries=5,
)
def delete_document(document_id: str) -> bool:
    """Remove a soft-deleted document's files, then its row (and so its chunks)."""
    return asyncio.run(_delete_document(uuid.UUID(document_id)))


# documents.reembed_workspace and documents.reembed_stale ---------------------------------


async def _requeue_workspace(
    workspace_id: uuid.UUID, everything: bool
) -> list[tuple[uuid.UUID, bool]]:
    current = (settings.LLM_EMBEDDING_MODEL, settings.EMBEDDING_DIMENSIONS)
    stale_for = None if everything else current
    async with standalone_session() as session:
        queued = await DocumentRepository(session).requeue_in_workspace(
            workspace_id, stale_for=stale_for
        )
        await session.commit()
    return queued


@celery_app.task(name="documents.reembed_workspace")
def reembed_workspace(workspace_id: str, everything: bool = False) -> int:
    """Queue a workspace's documents for ingestion again; returns how many.

    By default only the stale ones: ready documents embedded with another model or size than
    LLM_EMBEDDING_MODEL and EMBEDDING_DIMENSIONS (`make reembed`). With `everything`, every
    ready and failed document (`make reindex`). Ready documents reuse their extracted text,
    failed ones are parsed again. They leave retrieval while queued, so stale vectors are
    never compared with the new model's. If a message is lost, `reap_stuck` queues it again.
    """
    queued = asyncio.run(_requeue_workspace(uuid.UUID(workspace_id), everything))
    for document_id, was_ready in queued:
        ingest_document.delay(str(document_id), was_ready)
    logger.info("Queued %s documents of workspace %s for embedding", len(queued), workspace_id)
    return len(queued)


async def _stale_workspaces() -> list[uuid.UUID]:
    async with standalone_session() as session:
        return await DocumentRepository(session).stale_workspace_ids(
            settings.LLM_EMBEDDING_MODEL, settings.EMBEDDING_DIMENSIONS
        )


@celery_app.task(name="documents.reembed_stale")
def reembed_stale() -> int:
    """One `reembed_workspace` per workspace with stale documents; returns how many."""
    workspace_ids = asyncio.run(_stale_workspaces())
    for workspace_id in workspace_ids:
        reembed_workspace.delay(str(workspace_id))
    return len(workspace_ids)


# beat: documents.reap_stuck --------------------------------------------------------------


async def _reap_stuck() -> tuple[int, list[uuid.UUID]]:
    cutoff = datetime.now(UTC) - STUCK_AFTER
    async with standalone_session() as session:
        documents = DocumentRepository(session)
        failed = await documents.fail_processing_before(
            cutoff, "Processing stopped unexpectedly (the worker may have restarted). Reindex it."
        )
        queued = await documents.queued_before(cutoff)
        await session.commit()
    return failed, queued


@celery_app.task(name="documents.reap_stuck")
def reap_stuck() -> dict[str, int]:
    """Fail documents stuck in `processing`; queue again those whose message got lost."""
    failed, queued = asyncio.run(_reap_stuck())
    for document_id in queued:  # ingest is idempotent: a duplicate message is harmless
        ingest_document.delay(str(document_id))
    if failed or queued:
        logger.info("Reaped documents: %s failed, %s queued again", failed, len(queued))
    return {"failed": failed, "requeued": len(queued)}


# beat: documents.purge_deleted -----------------------------------------------------------


async def _purge_deleted() -> dict[str, int]:
    now = datetime.now(UTC)
    async with standalone_session() as session:
        documents = DocumentRepository(session)
        purgeable = await documents.purgeable_including_deleted(
            deleted_before=now - PURGE_DELETED_AFTER,
            abandoned_before=now - PURGE_ABANDONED_AFTER,
        )
        for document in purgeable:
            await _remove_files(document)
            await documents.delete(document)
        await session.commit()

        workspaces = WorkspaceRepository(session)
        purged_workspaces = 0
        for workspace in await workspaces.deleted_before(now - PURGE_DELETED_AFTER):
            if not await documents.any_in_workspace_including_deleted(workspace.id):
                await workspaces.delete(workspace)
                purged_workspaces += 1
        await session.commit()

        orphans = await _orphaned_keys(documents, older_than=now - PURGE_ABANDONED_AFTER)
        await storage.delete_many(orphans)
    return {"documents": len(purgeable), "workspaces": purged_workspaces, "orphans": len(orphans)}


async def _orphaned_keys(documents: DocumentRepository, older_than: datetime) -> list[str]:
    """Stored files whose document row is gone (a user deleted with their workspace...)."""
    objects = [
        o for o in await storage.list_objects(STORAGE_PREFIX) if o.last_modified < older_than
    ]
    owners = {o.key: document_id_from_key(o.key) for o in objects}
    existing = await documents.existing_ids_including_deleted(
        {owner for owner in owners.values() if owner is not None}
    )
    return [key for key, owner in owners.items() if owner is not None and owner not in existing]


@celery_app.task(name="documents.purge_deleted")
def purge_deleted() -> dict[str, int]:
    """Daily: hard-delete soft-deleted documents and workspaces, and orphaned files."""
    purged = asyncio.run(_purge_deleted())
    logger.info("Purged %s", purged)
    return purged
