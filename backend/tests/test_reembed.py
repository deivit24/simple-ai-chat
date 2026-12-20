"""Switching the embedding model: stale documents, the re-embed tasks, the migration that
resizes the vector column, and the `reembed` / `reindex` commands.

Like test_documents.py, `.delay()` is recorded and the tasks run in a thread with `apply()`.
The new model's vectors are a hash of the model name and the text, so a document's chunks
only match a query embedded by the new model once they have really been embedded again.
"""

import shutil
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from httpx import AsyncClient
from sqlalchemy import text

from alembic import command
from app import cli, reembed
from app.core import llm
from app.core.celery_app import celery_app
from app.core.config import settings
from app.core.db import engine
from tests.conftest import fake_vector
from tests.test_documents import get_document, personal_workspace, run_task
from tests.test_retrieval import add_ready, search

pytestmark = pytest.mark.anyio

NEW_MODEL = "test-embed-2"


@pytest.fixture(autouse=True)
def queued(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[tuple]]:
    """Record .delay() of the document tasks instead of running them inline."""
    recorded: dict[str, list[tuple]] = {}
    for name in (
        "documents.ingest_document",
        "documents.delete_document",
        "documents.reembed_workspace",
    ):
        calls = recorded.setdefault(name, [])
        monkeypatch.setattr(celery_app.tasks[name], "delay", lambda *a, _c=calls: _c.append(a))
    return recorded


@pytest.fixture(autouse=True)
def vector_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "RAG_HYBRID_SEARCH", False)
    monkeypatch.setattr(settings, "RAG_MIN_SCORE", 0.0)


def new_vector(text_: str) -> list[float]:
    return fake_vector(f"{NEW_MODEL}|{text_}")


@pytest.fixture
def switch_model(monkeypatch: pytest.MonkeyPatch) -> Callable[[], list[str]]:
    """A function that configures NEW_MODEL (same size) and answers for it. It returns the
    models the embedding requests named, as they are made."""
    models: list[str] = []

    async def aembedding(*, model: str, input: list[str], **kwargs: Any) -> Any:
        models.append(model)
        return SimpleNamespace(data=[{"embedding": new_vector(t)} for t in input])

    def switch() -> list[str]:
        monkeypatch.setattr(settings, "LLM_EMBEDDING_MODEL", NEW_MODEL)
        monkeypatch.setattr(llm.litellm, "aembedding", aembedding)
        return models

    return switch


async def run_queued(queued: dict[str, list[tuple]], name: str) -> list[Any]:
    """Run the recorded calls of one task (and clear them)."""
    calls = list(queued[name])
    queued[name].clear()
    return [await run_task(name, *args) for args in calls]


async def set_status(document_id: str, status: str) -> None:
    async with engine.begin() as connection:
        await connection.execute(
            text("UPDATE documents SET status = :s WHERE id = :id"),
            {"s": status, "id": uuid.UUID(document_id)},
        )


async def two_workspaces(
    client: AsyncClient, alice: dict, bob: dict, embeddings: list
) -> dict[str, Any]:
    """Alice's workspace with a ready and a failed document, Bob's with a ready one."""
    alices = await personal_workspace(client, alice)
    bobs = await personal_workspace(client, bob)
    ready, ready_text = await add_ready(client, alice, alices, embeddings, "a.md", b"Alpha.")
    failed, _ = await add_ready(client, alice, alices, embeddings, "f.md", b"Broken.")
    await set_status(failed, "failed")
    bobs_doc, bobs_text = await add_ready(client, bob, bobs, embeddings, "b.md", b"Bob's notes.")
    return {
        "alices": alices,
        "bobs": bobs,
        "ready": ready,
        "ready_text": ready_text,
        "failed": failed,
        "bobs_doc": bobs_doc,
        "bobs_text": bobs_text,
    }


async def test_nothing_is_stale_while_the_model_is_unchanged(
    client: AsyncClient, user_headers: dict, bob_headers: dict, embeddings: list, queued: dict
) -> None:
    await two_workspaces(client, user_headers, bob_headers, embeddings)
    assert await run_task("documents.reembed_stale") == 0
    assert queued["documents.reembed_workspace"] == []


async def test_a_model_change_marks_documents_stale_and_the_task_reembeds_them(
    client: AsyncClient,
    user_headers: dict,
    bob_headers: dict,
    embeddings: list,
    queued: dict,
    switch_model: Callable[[], list[str]],
) -> None:
    kb = await two_workspaces(client, user_headers, bob_headers, embeddings)
    queued["documents.ingest_document"].clear()
    old_model = settings.LLM_EMBEDDING_MODEL
    models = switch_model()

    # One task per workspace with stale documents.
    assert await run_task("documents.reembed_stale") == 2
    assert sorted(queued["documents.reembed_workspace"]) == sorted([(kb["alices"],), (kb["bobs"],)])
    assert sorted(await run_queued(queued, "documents.reembed_workspace")) == [1, 1]

    # Only the ready documents, queued with their stored text; they leave search meanwhile.
    assert sorted(queued["documents.ingest_document"]) == sorted(
        [(kb["ready"], True), (kb["bobs_doc"], True)]
    )
    stale = await get_document(client, user_headers, kb["ready"])
    assert stale["status"] == "queued"
    assert stale["embedding_model"] == old_model
    assert (await get_document(client, user_headers, kb["failed"]))["status"] == "failed"
    assert await search(client, user_headers, kb["alices"], kb["ready_text"]) == []

    assert await run_queued(queued, "documents.ingest_document") == ["ready", "ready"]
    # Two ingests. The search above embedded nothing: no document was ready.
    assert models == [f"litellm_proxy/{NEW_MODEL}"] * 2
    done = await get_document(client, user_headers, kb["ready"])
    assert (done["status"], done["embedding_model"]) == ("ready", NEW_MODEL)
    # Run again, nothing is left to do.
    assert await run_task("documents.reembed_stale") == 0


async def test_retrieval_stays_workspace_scoped_after_reembedding(
    client: AsyncClient,
    user_headers: dict,
    bob_headers: dict,
    embeddings: list,
    queued: dict,
    switch_model: Callable[[], list[str]],
) -> None:
    kb = await two_workspaces(client, user_headers, bob_headers, embeddings)
    queued["documents.ingest_document"].clear()
    switch_model()
    await run_task("documents.reembed_stale")
    await run_queued(queued, "documents.reembed_workspace")
    await run_queued(queued, "documents.ingest_document")

    # The new vectors are in place: the exact text is found with a similarity of 1.
    [hit] = await search(client, user_headers, kb["alices"], kb["ready_text"])
    assert hit["document_id"] == kb["ready"]
    assert hit["score"] == pytest.approx(1)
    # Bob's chunk would rank first for its own text, but it is never returned to Alice.
    hits = await search(client, user_headers, kb["alices"], kb["bobs_text"], k=10)
    assert [h["document_id"] for h in hits] == [kb["ready"]]
    [bobs_hit] = await search(client, bob_headers, kb["bobs"], kb["bobs_text"])
    assert bobs_hit["document_id"] == kb["bobs_doc"]
    assert bobs_hit["score"] == pytest.approx(1)


async def test_reindex_queues_every_ready_and_failed_document_of_one_workspace(
    client: AsyncClient, user_headers: dict, bob_headers: dict, embeddings: list, queued: dict
) -> None:
    kb = await two_workspaces(client, user_headers, bob_headers, embeddings)
    processing, _ = await add_ready(
        client, user_headers, kb["alices"], embeddings, "p.md", b"Busy."
    )
    await set_status(processing, "processing")
    queued["documents.ingest_document"].clear()

    assert await run_task("documents.reembed_workspace", kb["alices"], True) == 2
    # The ready one reuses its text; the failed one is parsed again; Bob's isn't touched.
    assert sorted(queued["documents.ingest_document"]) == sorted(
        [(kb["ready"], True), (kb["failed"], False)]
    )
    assert (await get_document(client, user_headers, kb["failed"]))["status"] == "queued"
    assert (await get_document(client, bob_headers, kb["bobs_doc"]))["status"] == "ready"
    assert await run_queued(queued, "documents.ingest_document") == ["ready", "ready"]


# The migration ---------------------------------------------------------------------------

BACKEND = Path(__file__).resolve().parents[1]
REAL_HEAD = ScriptDirectory.from_config(reembed.alembic_config()).get_current_head()


@pytest.fixture
async def migrated() -> AsyncIterator[None]:
    """Mark the test database (made by create_all) as being at the newest migration."""
    async with engine.begin() as connection:
        await connection.execute(
            text("CREATE TABLE alembic_version (version_num varchar(32) PRIMARY KEY)")
        )
        await connection.execute(
            text("INSERT INTO alembic_version VALUES (:head)"), {"head": REAL_HEAD}
        )
    yield
    async with engine.begin() as connection:
        await connection.execute(text("DROP TABLE alembic_version"))


@pytest.fixture
def scratch_alembic(tmp_path: Path) -> Config:
    """A copy of the migrations, so the one `prepare` writes never lands in the project."""
    shutil.copytree(
        BACKEND / "alembic", tmp_path / "alembic", ignore=shutil.ignore_patterns("__pycache__")
    )
    config = Config()  # no ini file: env.py then leaves the logging config alone
    config.set_main_option("script_location", str(tmp_path / "alembic"))
    return config


async def column_and_index() -> tuple[str, str]:
    async with engine.connect() as connection:
        column = await reembed.embedding_column(connection)
        index = (
            await connection.execute(
                text("SELECT indexdef FROM pg_indexes WHERE indexname = :n"),
                {"n": "ix_document_chunks_embedding"},
            )
        ).scalar_one()
    return column.sql_type, index


async def test_prepare_writes_a_migration_that_resizes_the_column(
    migrated: None, scratch_alembic: Config
) -> None:
    path = await reembed.prepare(NEW_MODEL, 12, scratch_alembic)
    assert path is not None
    assert path.name == f"{int(REAL_HEAD) + 1:04d}_embeddings_test_embed_2_12.py"
    assert f'down_revision: str | None = "{REAL_HEAD}"' in path.read_text()

    await anyio.to_thread.run_sync(command.upgrade, scratch_alembic, "head")
    try:
        column, index = await column_and_index()
        assert column == "vector(12)"
        assert "hnsw" in index and "vector_cosine_ops" in index
    finally:
        await anyio.to_thread.run_sync(command.downgrade, scratch_alembic, REAL_HEAD)
    column, index = await column_and_index()
    assert column == f"vector({settings.EMBEDDING_DIMENSIONS})"
    assert "hnsw" in index


async def test_prepare_writes_nothing_when_the_size_is_unchanged(
    migrated: None, scratch_alembic: Config
) -> None:
    assert await reembed.prepare(NEW_MODEL, settings.EMBEDDING_DIMENSIONS, scratch_alembic) is None


async def test_prepare_waits_for_pending_migrations(
    migrated: None, scratch_alembic: Config
) -> None:
    assert await reembed.prepare(NEW_MODEL, 12, scratch_alembic) is not None
    # The migration it wrote isn't applied yet, so a second run doesn't write another.
    with pytest.raises(reembed.ReembedError, match="make migrate"):
        await reembed.prepare(NEW_MODEL, 16, scratch_alembic)


def test_large_models_get_a_halfvec_column() -> None:
    old = reembed.Column("vector(1536)", 1536)
    source = reembed.render_migration(
        revision="0007",
        down_revision="0006",
        model="text-embedding-3-large",
        old=old,
        dimensions=3072,
    )
    assert '_switch("halfvec(3072)", "halfvec_cosine_ops")' in source
    assert '_switch("vector(1536)", "vector_cosine_ops")' in source
    compile(source, "migration.py", "exec")


@pytest.mark.parametrize("dimensions", [0, 4001])
async def test_sizes_pgvector_cannot_index_are_refused(dimensions: int) -> None:
    with pytest.raises(ValueError, match="pgvector can index"):
        await reembed.prepare(NEW_MODEL, dimensions)


# The commands ----------------------------------------------------------------------------


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []

    def send_task(name: str, **options: Any) -> SimpleNamespace:
        calls.append((name, options))
        return SimpleNamespace(id="task-1")

    monkeypatch.setattr(celery_app, "send_task", send_task)
    return calls


async def test_start_queues_the_reembedding_once_everything_agrees(
    migrated: None, embeddings: list, sent: list
) -> None:
    task_id = await reembed.start(settings.LLM_EMBEDDING_MODEL, settings.EMBEDDING_DIMENSIONS)
    assert task_id == "task-1"
    assert sent == [("documents.reembed_stale", {})]
    assert embeddings == [["ping"]]  # the model was asked for one vector first


async def test_start_refuses_before_the_settings_change(migrated: None, sent: list) -> None:
    with pytest.raises(reembed.ReembedError, match="EMBEDDING_DIMENSIONS=12"):
        await reembed.start(NEW_MODEL, 12)
    assert sent == []


async def test_start_refuses_before_the_column_is_resized(
    migrated: None, monkeypatch: pytest.MonkeyPatch, sent: list
) -> None:
    monkeypatch.setattr(settings, "EMBEDDING_DIMENSIONS", 12)
    with pytest.raises(reembed.ReembedError, match="--prepare"):
        await reembed.start(settings.LLM_EMBEDDING_MODEL, 12)
    assert sent == []


async def test_start_refuses_a_model_of_another_size(
    migrated: None, monkeypatch: pytest.MonkeyPatch, sent: list
) -> None:
    async def aembedding(**kwargs: Any) -> Any:
        return SimpleNamespace(data=[{"embedding": [0.1] * 3}])

    monkeypatch.setattr(llm.litellm, "aembedding", aembedding)
    with pytest.raises(reembed.ReembedError, match="returns 3 dimensions"):
        await reembed.start(settings.LLM_EMBEDDING_MODEL, settings.EMBEDDING_DIMENSIONS)
    assert sent == []


async def test_start_needs_the_migrations_applied(sent: list) -> None:
    with pytest.raises(reembed.ReembedError, match=r"\(none\)"):
        await reembed.start(settings.LLM_EMBEDDING_MODEL, settings.EMBEDDING_DIMENSIONS)


def test_the_reindex_command_queues_one_workspace(
    sent: list, capsys: pytest.CaptureFixture[str]
) -> None:
    workspace_id = uuid.uuid4()
    cli.main(["reindex", "--workspace", str(workspace_id)])
    assert sent == [
        (
            "documents.reembed_workspace",
            {"args": [str(workspace_id)], "kwargs": {"everything": True}},
        )
    ]
    assert "task-1" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="Not a workspace id"):
        cli.main(["reindex", "--workspace", "nope"])


def test_the_reembed_tasks_go_to_the_ingest_queue() -> None:
    router = celery_app.amqp.router
    for name in ("documents.reembed_workspace", "documents.reembed_stale"):
        assert router.route({}, name)["queue"].name == "ingest"
