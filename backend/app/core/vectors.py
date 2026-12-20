"""The pgvector column type for embeddings, chosen from their dimension.

Shared by the document models, the retrieval queries and `python -m app.cli reembed`, which
writes the migration that changes the column when the embedding model changes size.
"""

from pgvector.sqlalchemy import HALFVEC, Vector

# pgvector's HNSW index takes `vector` up to 2000 dimensions, and half precision up to 4000.
VECTOR_INDEX_LIMIT = 2000
HALFVEC_INDEX_LIMIT = 4000


def use_halfvec(dimensions: int) -> bool:
    return dimensions > VECTOR_INDEX_LIMIT


def embedding_type(dimensions: int) -> Vector | HALFVEC:
    """The SQLAlchemy column type; queries cast the query vector to it as well."""
    return HALFVEC(dimensions) if use_halfvec(dimensions) else Vector(dimensions)


def embedding_sql_type(dimensions: int) -> str:
    """The same type as SQL, e.g. `vector(1536)`."""
    return f"{'halfvec' if use_halfvec(dimensions) else 'vector'}({dimensions})"


def embedding_ops(dimensions: int) -> str:
    """The HNSW index's operator class, matching `<=>` (cosine distance) on that type."""
    return "halfvec_cosine_ops" if use_halfvec(dimensions) else "vector_cosine_ops"


def check_indexable(dimensions: int) -> None:
    """Raise ValueError for a size pgvector cannot index."""
    if not 0 < dimensions <= HALFVEC_INDEX_LIMIT:
        raise ValueError(
            f"pgvector can index 1 to {HALFVEC_INDEX_LIMIT} dimensions, not {dimensions}. "
            "Ask the model for fewer (many accept a `dimensions` parameter)."
        )
