import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query, UploadFile, status

from app.api.deps import CurrentUser, UserRateLimit
from app.core.db import SessionDep
from app.core.pagination import PaginationDep
from app.core.schemas import Page
from app.models.document import DocumentStatus
from app.schemas.document import (
    ChunkRead,
    DocumentDetail,
    DocumentRead,
    DocumentUpload,
    DocumentUploadInit,
    SearchHit,
    SearchRequest,
)
from app.services.document import DocumentService
from app.services.retrieval import RetrievalService

documents_router = APIRouter(tags=["documents"])
upload_limit = UserRateLimit("document-uploads", limit=120, window=3600)


def get_document_service(session: SessionDep) -> DocumentService:
    return DocumentService(session)


def get_retrieval_service(session: SessionDep) -> RetrievalService:
    return RetrievalService(session)


DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
RetrievalServiceDep = Annotated[RetrievalService, Depends(get_retrieval_service)]


@documents_router.get("/workspaces/{workspace_id}/documents", response_model=list[DocumentRead])
async def list_documents(
    workspace_id: uuid.UUID,
    user: CurrentUser,
    service: DocumentServiceDep,
    status: DocumentStatus | None = None,
) -> list[DocumentRead]:
    """The knowledge base, newest first. Poll it: `progress` shows where processing is."""
    return await service.list_documents(user, workspace_id, status)


@documents_router.post(
    "/workspaces/{workspace_id}/documents",
    response_model=DocumentUpload,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(upload_limit)],
)
async def init_upload(
    workspace_id: uuid.UUID,
    data: DocumentUploadInit,
    user: CurrentUser,
    service: DocumentServiceDep,
) -> DocumentUpload:
    """Start a direct upload. POST the file to `upload.url` with `upload.fields`, then call
    `/documents/{id}/complete`. The same file twice in a workspace is a 409."""
    return await service.init_upload(user, workspace_id, data)


@documents_router.post(
    "/workspaces/{workspace_id}/documents/upload",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(upload_limit)],
)
async def upload_document(
    workspace_id: uuid.UUID, file: UploadFile, user: CurrentUser, service: DocumentServiceDep
) -> DocumentRead:
    """Upload through the API in one multipart request (for API clients and scripts).

    Browsers should prefer the direct upload: this one passes the whole file through the API.
    """
    return await service.upload_file(
        user,
        workspace_id,
        filename=file.filename or "document",
        content_type=file.content_type,
        file=file.file,
    )


@documents_router.post("/documents/{document_id}/complete", response_model=DocumentRead)
async def complete_upload(
    document_id: uuid.UUID, user: CurrentUser, service: DocumentServiceDep
) -> DocumentRead:
    """The direct upload finished: check the file is in storage and queue its processing."""
    return await service.complete(user, document_id)


@documents_router.get("/documents/{document_id}", response_model=DocumentDetail)
async def get_document(
    document_id: uuid.UUID, user: CurrentUser, service: DocumentServiceDep
) -> DocumentDetail:
    """The document and a short-lived download link."""
    return await service.detail(user, document_id)


@documents_router.get("/documents/{document_id}/chunks", response_model=Page[ChunkRead])
async def list_chunks(
    document_id: uuid.UUID, user: CurrentUser, page: PaginationDep, service: DocumentServiceDep
) -> Page[ChunkRead]:
    """How the document was split, in order (for debugging retrieval)."""
    return await service.list_chunks(user, document_id, limit=page.limit, offset=page.offset)


@documents_router.post("/documents/{document_id}/reindex", response_model=DocumentRead)
async def reindex_document(
    document_id: uuid.UUID,
    user: CurrentUser,
    service: DocumentServiceDep,
    reparse: Annotated[bool, Query(description="Parse the original file again")] = False,
) -> DocumentRead:
    """Chunk and embed again (e.g. after changing CHUNK_TOKENS, or after a failure)."""
    return await service.reindex(user, document_id, reparse=reparse)


@documents_router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID, user: CurrentUser, service: DocumentServiceDep
) -> None:
    await service.delete(user, document_id)


@documents_router.post(
    "/workspaces/{workspace_id}/search",
    response_model=list[SearchHit],
    dependencies=[Depends(UserRateLimit("workspace-search", limit=60, window=60))],
)
async def search_workspace(
    workspace_id: uuid.UUID, data: SearchRequest, user: CurrentUser, service: RetrievalServiceDep
) -> list[SearchHit]:
    """Retrieval only, best first: what a chat question would be given (for debugging).

    Uses RAG_HYBRID_SEARCH and RAG_MIN_SCORE like the chat; `k` defaults to RAG_TOP_K.
    A 503 means the embedding model could not be reached.
    """
    return await service.search(user, workspace_id, data)
