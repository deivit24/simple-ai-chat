import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import ColumnElement, Float, Text, bindparam, cast, literal_column, text
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlmodel import col, delete, func, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.models.document import (
    EMBEDDING_TYPE,
    Document,
    DocumentChunk,
    DocumentStatus,
    document_chunks_tsv,
)

# Candidates the HNSW scan looks at. It must be at least the LIMIT, or fewer rows come back.
HNSW_EF_SEARCH = 100
RRF_K = 60  # reciprocal rank fusion: score = sum of 1 / (RRF_K + rank) over both lists


@dataclass(frozen=True)
class ChunkMatch:
    chunk: DocumentChunk
    filename: str
    # Vector search: cosine similarity (1 = same direction). Hybrid: the fused RRF score.
    score: float


def _searchable(workspace_id: uuid.UUID) -> tuple[ColumnElement[bool], ...]:
    """Chunks retrieval may return: this workspace only, of ready, undeleted documents."""
    return (
        col(DocumentChunk.workspace_id) == workspace_id,
        col(Document.status) == DocumentStatus.READY,
        col(Document.deleted_at).is_(None),
    )


def _cosine_distance(embedding: list[float]) -> ColumnElement[float]:
    """`embedding <=> query`, with the query cast to the column's type (vector or halfvec),
    so the operator is the one the HNSW index was built for and the planner can use it."""
    query = bindparam("query_embedding", embedding, type_=EMBEDDING_TYPE)
    return col(DocumentChunk.embedding).op("<=>", return_type=Float)(cast(query, EMBEDDING_TYPE))


def _any_word_query(query_text: str) -> ColumnElement[Any]:
    """websearch_to_tsquery('english', ...) with its terms OR-ed instead of AND-ed.

    It still parses, stems and drops stop words (and keeps "quoted phrases" and -exclusions),
    but a question must not need every one of its words in one chunk to match: ts_rank_cd
    ranks the chunks that cover more of them higher.
    """
    parsed = func.websearch_to_tsquery(
        literal_column("'english'::regconfig"), bindparam("query_text", query_text)
    )
    return cast(func.replace(cast(parsed, Text), " & ", " | "), TSQUERY)


def _nearest_conditions(
    workspace_id: uuid.UUID, distance: ColumnElement[float], min_similarity: float
) -> list[ColumnElement[bool]]:
    conditions = list(_searchable(workspace_id))
    if min_similarity > 0:
        conditions.append(distance <= 1 - min_similarity)
    return conditions


class ChunkRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def replace_for_document(
        self, document_id: uuid.UUID, chunks: list[DocumentChunk]
    ) -> None:
        """Swap a document's chunks. Run it in the transaction that marks the document ready."""
        await self.session.exec(
            delete(DocumentChunk).where(col(DocumentChunk.document_id) == document_id)
        )
        self.session.add_all(chunks)

    async def list_page(
        self, document_id: uuid.UUID, *, limit: int, offset: int
    ) -> tuple[list[DocumentChunk], int]:
        condition = col(DocumentChunk.document_id) == document_id
        total = (
            await self.session.exec(
                select(func.count()).select_from(DocumentChunk).where(condition)
            )
        ).one()
        rows = await self.session.exec(
            select(DocumentChunk)
            .where(condition)
            .order_by(col(DocumentChunk.ordinal))
            .limit(limit)
            .offset(offset)
        )
        return list(rows.all()), total

    # Retrieval. Every query filters on workspace_id here, never in the caller. ------------

    async def search_vector(
        self,
        workspace_id: uuid.UUID,
        embedding: list[float],
        *,
        limit: int,
        min_similarity: float = 0.0,
    ) -> list[ChunkMatch]:
        """The `limit` chunks nearest to `embedding`, most similar first."""
        await self._tune_hnsw(limit)
        distance = _cosine_distance(embedding)
        query = (
            select(DocumentChunk, Document.filename, distance.label("distance"))
            .join(Document, col(Document.id) == col(DocumentChunk.document_id))
            .where(*_nearest_conditions(workspace_id, distance, min_similarity))
            .order_by(distance)
            .limit(limit)
        )
        rows = (await self.session.exec(query)).all()
        matches = [ChunkMatch(chunk, filename, 1 - d) for chunk, filename, d in rows]
        # An iterative scan in relaxed order can return neighbours slightly out of order.
        return sorted(matches, key=lambda m: m.score, reverse=True)

    async def search_hybrid(
        self,
        workspace_id: uuid.UUID,
        embedding: list[float],
        query_text: str,
        *,
        limit: int,
        candidates: int,
        min_similarity: float = 0.0,
    ) -> list[ChunkMatch]:
        """Vector and full-text candidates fused with reciprocal rank fusion, best first.

        Each list contributes its top `candidates`. `min_similarity` filters the vector list
        only: a keyword match is evidence on its own, even when the embedding disagrees.
        """
        await self._tune_hnsw(candidates)
        distance = _cosine_distance(embedding)
        nearest = (
            select(col(DocumentChunk.id).label("id"), distance.label("distance"))
            .join(Document, col(Document.id) == col(DocumentChunk.document_id))
            .where(*_nearest_conditions(workspace_id, distance, min_similarity))
            .order_by(distance)
            .limit(candidates)
            .subquery("nearest")
        )
        vec = select(
            nearest.c.id, func.row_number().over(order_by=nearest.c.distance).label("r")
        ).cte("vec")

        tsquery = _any_word_query(query_text)
        rank = func.ts_rank_cd(document_chunks_tsv, tsquery)
        matched = (
            select(col(DocumentChunk.id).label("id"), rank.label("rank"))
            .join(Document, col(Document.id) == col(DocumentChunk.document_id))
            .where(*_searchable(workspace_id), document_chunks_tsv.op("@@")(tsquery))
            .order_by(rank.desc())
            .limit(candidates)
            .subquery("matched")
        )
        kw = select(
            matched.c.id, func.row_number().over(order_by=matched.c.rank.desc()).label("r")
        ).cte("kw")

        fused_score: ColumnElement[Any] = func.coalesce(1.0 / (RRF_K + vec.c.r), 0.0) + (
            func.coalesce(1.0 / (RRF_K + kw.c.r), 0.0)
        )
        fused = (
            select(func.coalesce(vec.c.id, kw.c.id).label("id"), fused_score.label("score"))
            .select_from(vec.join(kw, vec.c.id == kw.c.id, full=True))
            .subquery("fused")
        )
        query = (
            select(DocumentChunk, Document.filename, fused.c.score)
            .join(fused, fused.c.id == col(DocumentChunk.id))
            .join(Document, col(Document.id) == col(DocumentChunk.document_id))
            .order_by(fused.c.score.desc(), col(DocumentChunk.id))
            .limit(limit)
        )
        rows = (await self.session.exec(query)).all()
        return [ChunkMatch(chunk, filename, float(score)) for chunk, filename, score in rows]

    async def _tune_hnsw(self, limit: int) -> None:
        """Settings for this transaction's HNSW scans.

        `iterative_scan` (pgvector 0.8+) keeps scanning when the workspace filter removes
        most of the nearest neighbours, so a small workspace in a big table still gets
        `limit` rows. Older pgvector ignores it (with a warning in the server log).
        """
        ef_search = max(HNSW_EF_SEARCH, limit)
        await self.session.exec(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))  # type: ignore[call-overload]
        await self.session.exec(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))  # type: ignore[call-overload]
