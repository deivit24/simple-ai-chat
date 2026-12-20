"""Switching the embedding model: `python -m app.cli reembed` (`make reembed` locally).

The vector column has a fixed size, so a model of another size needs a migration, and every
document needs embedding again, whatever the size. Three steps:

1. `reembed --prepare --model M --dimensions N` writes that migration when the column's size
   isn't N (nothing to write when only the model changes).
2. Set LLM_EMBEDDING_MODEL=M and EMBEDDING_DIMENSIONS=N, and restart: the migration runs.
   It deletes the old chunks, because vectors of one size can't be converted to another.
3. `reembed --model M --dimensions N` checks that the settings, the column and the model
   agree, then queues `documents.reembed_stale`, which re-embeds every document whose
   `embedding_model` or `embedding_dimensions` differ.

Structure-independent: it talks to the database with plain SQL and to the tasks by name.
"""

import re
import string
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from app.core import llm
from app.core.celery_app import celery_app
from app.core.config import settings
from app.core.db import standalone_session
from app.core.exceptions import AppError
from app.core.vectors import check_indexable, embedding_ops, embedding_sql_type

BACKEND_DIR = Path(__file__).resolve().parents[1]
REEMBED_TASK = "documents.reembed_stale"
REINDEX_TASK = "documents.reembed_workspace"

# string.Template ($name), not str.format: the migration's own code has braces in it.
MIGRATION = string.Template('''"""switch embeddings to $title

Revision ID: $revision
Revises: $down_revision
Create Date: $created

Written by `python -m app.cli reembed --prepare`. Vectors of one size can't be converted to
another, so the chunks are deleted. `python -m app.cli reembed` then embeds every document
again (until it has, documents keep their status but retrieval finds nothing in them).
"""

from collections.abc import Sequence

from alembic import op

revision: str = "$revision"
down_revision: str | None = "$down_revision"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _switch(column_type: str, ops: str) -> None:
    op.drop_index("ix_document_chunks_embedding", table_name="document_chunks")
    op.execute("DELETE FROM document_chunks")
    op.execute(f"ALTER TABLE document_chunks ALTER COLUMN embedding TYPE {column_type}")
    op.execute(
        "CREATE INDEX ix_document_chunks_embedding ON document_chunks "
        f"USING hnsw (embedding {ops}) WITH (m = 16, ef_construction = 64)"
    )


def upgrade() -> None:
    _switch("$new_type", "$new_ops")


def downgrade() -> None:
    _switch("$old_type", "$old_ops")
''')


class ReembedError(Exception):
    """Why the switch can't go on, worded for the person running the command."""


@dataclass(frozen=True)
class Column:
    """The embedding column as it is in the database."""

    sql_type: str  # e.g. "vector(1536)"
    dimensions: int


def alembic_config() -> Config:
    config = Config(str(BACKEND_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    return config


async def embedding_column(connection: AsyncConnection) -> Column:
    result = await connection.execute(
        text(
            "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
            "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
        )
    )
    sql_type = result.scalar_one()
    match = re.fullmatch(r"(?:vector|halfvec)\((\d+)\)", sql_type)
    if match is None:
        raise ReembedError(f"Unexpected type for document_chunks.embedding: {sql_type}")
    return Column(sql_type, int(match.group(1)))


async def _require_migrated(connection: AsyncConnection, config: Config) -> str:
    """The current revision, which must be the newest: a pending migration comes first."""
    head = ScriptDirectory.from_config(config).get_current_head()
    exists = (await connection.execute(text("SELECT to_regclass('alembic_version')"))).scalar()
    current = None
    if exists is not None:
        result = await connection.execute(text("SELECT version_num FROM alembic_version"))
        current = result.scalar()
    if current is None or head is None or current != head:
        raise ReembedError(
            f"The database is at migration {current or '(none)'}, not {head}. "
            "Apply the migrations first (make migrate)."
        )
    return current


def next_revision(head: str) -> str:
    """0005 -> 0006, like the template's own migrations; a random id after other schemes."""
    return f"{int(head) + 1:0{len(head)}d}" if head.isdigit() else uuid.uuid4().hex[:12]


def render_migration(
    *, revision: str, down_revision: str, model: str, old: Column, dimensions: int
) -> str:
    title = re.sub(r"[^\w./:@ -]", "", model)  # it goes into a docstring
    return MIGRATION.substitute(
        title=f"{title} ({dimensions} dimensions)",
        revision=revision,
        down_revision=down_revision,
        created=date.today().isoformat(),
        new_type=embedding_sql_type(dimensions),
        new_ops=embedding_ops(dimensions),
        old_type=old.sql_type,
        old_ops=embedding_ops(old.dimensions),
    )


async def prepare(model: str, dimensions: int, config: Config | None = None) -> Path | None:
    """Write the migration that resizes the column to `dimensions`; None if it already is."""
    check_indexable(dimensions)
    config = config or alembic_config()
    async with standalone_session() as session:
        connection = await session.connection()
        current = await _require_migrated(connection, config)
        column = await embedding_column(connection)
    if column.dimensions == dimensions:
        return None
    revision = next_revision(current)
    slug = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")[:40] or "model"
    versions = Path(ScriptDirectory.from_config(config).versions)
    path = versions / f"{revision}_embeddings_{slug}_{dimensions}.py"
    path.write_text(
        render_migration(
            revision=revision,
            down_revision=current,
            model=model,
            old=column,
            dimensions=dimensions,
        )
    )
    return path


async def start(model: str, dimensions: int, config: Config | None = None) -> str:
    """Check that everything agrees on the new model, then queue the re-embedding.

    Returns the Celery task id.
    """
    check_indexable(dimensions)
    configured = (settings.LLM_EMBEDDING_MODEL, settings.EMBEDDING_DIMENSIONS)
    if configured != (model, dimensions):
        raise ReembedError(
            f"The app runs with {configured[0]} ({configured[1]} dimensions). Set "
            f"LLM_EMBEDDING_MODEL={model} and EMBEDDING_DIMENSIONS={dimensions} in "
            ".envs/<environment>/.backend and restart first (make reembed does it locally)."
        )
    config = config or alembic_config()
    async with standalone_session() as session:
        connection = await session.connection()
        await _require_migrated(connection, config)
        column = await embedding_column(connection)
    if column.dimensions != dimensions:
        raise ReembedError(
            f"The embedding column is {column.sql_type}. Write its migration with "
            f"`python -m app.cli reembed --prepare --model {model} --dimensions {dimensions}`, "
            "then apply it."
        )
    try:
        [vector] = await llm.embed(["ping"])
    except AppError as exc:
        raise ReembedError(f"The embedding model didn't answer: {exc.detail}") from exc
    if len(vector) != dimensions:
        raise ReembedError(
            f"{model} returns {len(vector)} dimensions, not {dimensions}. Nothing was queued."
        )
    return str(celery_app.send_task(REEMBED_TASK).id)


def reindex(workspace_id: uuid.UUID) -> str:
    """Queue every ready and failed document of a workspace again. Returns the task id."""
    task = celery_app.send_task(REINDEX_TASK, args=[str(workspace_id)], kwargs={"everything": True})
    return str(task.id)
