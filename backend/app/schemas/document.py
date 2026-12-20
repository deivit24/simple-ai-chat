import uuid
from datetime import datetime
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-fA-F]{64}$"), AfterValidator(str.lower)]


class DocumentUploadInit(BaseModel):
    """What the browser knows about a file before it uploads it straight to storage."""

    filename: str = Field(min_length=1, max_length=255)
    size_bytes: int = Field(gt=0)
    content_type: str = Field(default="", max_length=255)  # browsers often send ""
    sha256: Sha256  # of the whole file, hex: the same file is kept once per workspace


class Progress(BaseModel):
    """Where ingestion is, while a document is `processing`."""

    stage: str  # extracting, embedding, saving, retrying
    done: int
    total: int


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    workspace_id: uuid.UUID
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    status: str
    error: str | None
    page_count: int | None
    token_count: int | None
    chunk_count: int
    embedding_model: str | None
    created_at: datetime
    updated_at: datetime
    progress: Progress | None = None


class DocumentDetail(DocumentRead):
    download_url: str | None  # presigned GET, None until the file is uploaded


class UploadTarget(BaseModel):
    """POST multipart/form-data to `url`: every one of `fields`, then the file as `file`."""

    url: str
    fields: dict[str, str]


class DocumentUpload(BaseModel):
    document: DocumentRead
    upload: UploadTarget


class ChunkRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ordinal: int
    content: str
    token_count: int
    metadata: dict[str, Any] = Field(validation_alias="meta")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=50)  # None = RAG_TOP_K


class SearchHit(BaseModel):
    """A retrieved passage. `score` is the cosine similarity, or the RRF score when hybrid."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page: int | None
    page_end: int | None
    headings: list[str]
    content: str
    score: float
