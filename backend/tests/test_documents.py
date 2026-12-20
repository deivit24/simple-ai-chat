"""Documents: uploads (direct and multipart), ingestion end to end, failures, cleanup jobs.

Embeddings never reach LiteLLM: `embeddings` (conftest.py) swaps `litellm.aembedding` for
deterministic vectors. Celery runs eagerly in tests, but a task's `asyncio.run` can't nest in
the test's event loop, so `.delay()` is recorded and the tasks are run in a thread with
`apply()`, which (unlike a direct call) gives them a request, with its retry count.
"""

import hashlib
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import anyio
import httpx
import litellm
import pytest
from celery.exceptions import Retry
from httpx import AsyncClient
from sqlalchemy import text

from app.core import llm, storage
from app.core.celery_app import celery_app
from app.core.chunking import HEADING_SEPARATOR as SEP
from app.core.config import settings
from app.core.db import engine
from app.core.storage import s3
from tests.conftest import API, bearer, login, register
from tests.test_workspaces import add_member

pytestmark = pytest.mark.anyio

NOTES = b"# Handbook\n\nWelcome to the team.\n\n## Holidays\n\nYou get 25 days a year.\n"


@pytest.fixture(autouse=True)
def queued(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[tuple]]:
    """Record .delay() of the document tasks instead of running them inline."""
    recorded: dict[str, list[tuple]] = {}
    for name in ("documents.ingest_document", "documents.delete_document"):
        calls = recorded.setdefault(name, [])
        monkeypatch.setattr(celery_app.tasks[name], "delay", lambda *a, _c=calls: _c.append(a))
    return recorded


async def run_task(name: str, *args: Any) -> Any:
    task = celery_app.tasks[name]
    return await anyio.to_thread.run_sync(lambda: task.apply(args=args).get())


async def ingest(document_id: str) -> str:
    return await run_task("documents.ingest_document", document_id)


async def personal_workspace(client: AsyncClient, headers: dict) -> str:
    [workspace] = (await client.get(f"{API}/workspaces", headers=headers)).json()
    return workspace["id"]


async def upload(
    client: AsyncClient,
    headers: dict,
    workspace_id: str,
    content: bytes = NOTES,
    filename: str = "handbook.md",
    content_type: str = "text/markdown",
) -> httpx.Response:
    return await client.post(
        f"{API}/workspaces/{workspace_id}/documents/upload",
        files={"file": (filename, content, content_type)},
        headers=headers,
    )


async def uploaded(client: AsyncClient, headers: dict, **kwargs: Any) -> dict:
    response = await upload(client, headers, await personal_workspace(client, headers), **kwargs)
    assert response.status_code == 201, response.text
    return response.json()


async def get_document(client: AsyncClient, headers: dict, document_id: str) -> dict:
    response = await client.get(f"{API}/documents/{document_id}", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


async def chunks_of(client: AsyncClient, headers: dict, document_id: str) -> list[dict]:
    response = await client.get(f"{API}/documents/{document_id}/chunks", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()["items"]


def object_exists(key: str) -> bool:
    try:
        s3().head_object(Bucket=settings.S3_BUCKET, Key=key)
    except Exception:
        return False
    return True


# Ingestion end to end --------------------------------------------------------------------


async def test_upload_then_ingest_makes_a_ready_document(
    client: AsyncClient, user_headers: dict, embeddings: list, queued: dict
) -> None:
    document = await uploaded(client, user_headers)
    assert document["status"] == "queued"
    assert document["sha256"] == hashlib.sha256(NOTES).hexdigest()
    assert queued["documents.ingest_document"] == [(document["id"], False)]

    assert await ingest(document["id"]) == "ready"

    ready = await get_document(client, user_headers, document["id"])
    assert ready["status"] == "ready"
    assert ready["chunk_count"] == 2
    assert ready["embedding_model"] == settings.LLM_EMBEDDING_MODEL
    assert ready["download_url"].startswith("http")
    chunks = await chunks_of(client, user_headers, document["id"])
    assert [(c["content"], c["metadata"]["headings"]) for c in chunks] == [
        ("Welcome to the team.", ["Handbook"]),
        ("You get 25 days a year.", ["Handbook", "Holidays"]),
    ]
    # One batch, each text prefixed with where it comes from.
    assert embeddings == [
        [
            f"handbook.md{SEP}Handbook\n\nWelcome to the team.",
            f"handbook.md{SEP}Handbook{SEP}Holidays\n\nYou get 25 days a year.",
        ]
    ]
    # The extracted text is stored next to the original.
    prefix = f"documents/{document['workspace_id']}/{document['id']}"
    assert object_exists(f"{prefix}/original") and object_exists(f"{prefix}/extracted.md")

    async with engine.connect() as connection:
        row = (
            await connection.execute(
                text("SELECT workspace_id, content_tsv IS NOT NULL FROM document_chunks LIMIT 1")
            )
        ).one()
    assert str(row[0]) == document["workspace_id"] and row[1] is True


async def test_a_second_run_replaces_the_chunks(
    client: AsyncClient, user_headers: dict, embeddings: list, queued: dict
) -> None:
    document = await uploaded(client, user_headers)
    await ingest(document["id"])
    before = {c["id"] for c in await chunks_of(client, user_headers, document["id"])}

    response = await client.post(f"{API}/documents/{document['id']}/reindex", headers=user_headers)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "queued"
    assert queued["documents.ingest_document"][-1] == (document["id"], True)  # reuses the text
    assert await run_task("documents.ingest_document", document["id"], True) == "ready"

    after = await chunks_of(client, user_headers, document["id"])
    assert len(after) == 2 and before.isdisjoint(c["id"] for c in after)
    response = await client.post(f"{API}/documents/{document['id']}/reindex", headers=user_headers)
    assert response.status_code == 200
    response = await client.post(f"{API}/documents/{document['id']}/reindex", headers=user_headers)
    assert response.status_code == 409  # already queued


# Direct uploads --------------------------------------------------------------------------


async def test_direct_upload_with_a_presigned_post(
    client: AsyncClient, user_headers: dict, queued: dict
) -> None:
    workspace_id = await personal_workspace(client, user_headers)
    body = {
        "filename": "notes.md",
        "size_bytes": len(NOTES),
        "content_type": "",
        "sha256": hashlib.sha256(NOTES).hexdigest(),
    }
    response = await client.post(
        f"{API}/workspaces/{workspace_id}/documents", json=body, headers=user_headers
    )
    assert response.status_code == 201, response.text
    document, target = response.json()["document"], response.json()["upload"]
    assert document["status"] == "pending_upload"
    assert document["content_type"] == "text/markdown"  # from the extension
    assert target["fields"]["Content-Type"] == "text/markdown"

    complete = f"{API}/documents/{document['id']}/complete"
    early = await client.post(complete, headers=user_headers)
    assert early.status_code == 400
    assert early.json()["detail"] == "The file hasn't been uploaded yet"

    # What the browser does. (Inside docker, MinIO isn't at the public URL: same bucket path.)
    url = target["url"].replace(
        settings.S3_PUBLIC_ENDPOINT_URL or settings.S3_ENDPOINT_URL or "",
        settings.S3_ENDPOINT_URL or "",
    )
    async with httpx.AsyncClient() as http:
        too_big = await http.post(
            url,
            data=target["fields"],
            files={"file": ("notes.md", b"x" * (settings.MAX_UPLOAD_MB * 1024 * 1024 + 1))},
        )
        assert too_big.status_code == 400  # the storage enforces the size policy itself
        stored = await http.post(url, data=target["fields"], files={"file": ("notes.md", NOTES)})
        assert stored.status_code == 204, stored.text

    response = await client.post(complete, headers=user_headers)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "queued"
    assert queued["documents.ingest_document"] == [(document["id"], False)]
    again = await client.post(complete, headers=user_headers)
    assert again.json()["status"] == "queued"
    assert len(queued["documents.ingest_document"]) == 1


async def test_a_size_mismatch_is_refused_on_complete(
    client: AsyncClient, user_headers: dict
) -> None:
    workspace_id = await personal_workspace(client, user_headers)
    body = {
        "filename": "a.txt",
        "size_bytes": 999,
        "sha256": "a" * 64,
        "content_type": "text/plain",
    }
    document = (
        await client.post(
            f"{API}/workspaces/{workspace_id}/documents", json=body, headers=user_headers
        )
    ).json()["document"]
    await storage.put_text(f"documents/{workspace_id}/{document['id']}/original", "short")
    response = await client.post(f"{API}/documents/{document['id']}/complete", headers=user_headers)
    assert response.status_code == 400
    assert "were announced" in response.json()["detail"]


# Validation and dedup --------------------------------------------------------------------


async def test_the_same_file_is_kept_once_per_workspace(
    client: AsyncClient, user_headers: dict
) -> None:
    await uploaded(client, user_headers)
    response = await upload(
        client, user_headers, await personal_workspace(client, user_headers), filename="copy.md"
    )
    assert response.status_code == 409
    assert response.json()["detail"] == 'This file is already in the workspace, as "handbook.md"'

    other = (
        await client.post(f"{API}/workspaces", json={"name": "Other"}, headers=user_headers)
    ).json()
    assert (await upload(client, user_headers, other["id"])).status_code == 201


async def test_uploads_are_limited_in_size_and_type(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace_id = await personal_workspace(client, user_headers)
    response = await upload(
        client, user_headers, workspace_id, b"\x89PNG", "photo.png", "image/png"
    )
    assert response.status_code == 415
    assert "Upload one of" in response.json()["detail"]

    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 1)
    response = await upload(client, user_headers, workspace_id, b"a" * (1024 * 1024 + 1), "big.txt")
    assert response.status_code == 413
    body = {"filename": "big.pdf", "size_bytes": 2 * 1024 * 1024, "sha256": "b" * 64}
    response = await client.post(
        f"{API}/workspaces/{workspace_id}/documents", json=body, headers=user_headers
    )
    assert response.status_code == 413


async def test_roles_decide_who_reads_and_who_uploads(
    client: AsyncClient, user_headers: dict
) -> None:
    document = await uploaded(client, user_headers)
    await register(client, "mallory")
    stranger = bearer(await login(client, "mallory"))
    assert (
        await client.get(f"{API}/documents/{document['id']}", headers=stranger)
    ).status_code == 404
    response = await client.delete(f"{API}/documents/{document['id']}", headers=stranger)
    assert response.status_code == 404

    workspace = {"id": document["workspace_id"]}
    viewer = await add_member(client, user_headers, workspace, "victor", "viewer")
    assert (
        await client.get(f"{API}/documents/{document['id']}", headers=viewer)
    ).status_code == 200
    listed = await client.get(f"{API}/workspaces/{workspace['id']}/documents", headers=viewer)
    assert [d["id"] for d in listed.json()] == [document["id"]]
    response = await upload(client, viewer, workspace["id"], b"other", "other.txt", "text/plain")
    assert response.status_code == 403
    assert (
        await client.delete(f"{API}/documents/{document['id']}", headers=viewer)
    ).status_code == 403


# Failures --------------------------------------------------------------------------------


async def test_a_file_that_cant_be_parsed_fails_without_retrying(
    client: AsyncClient, user_headers: dict, embeddings: list
) -> None:
    document = await uploaded(
        client,
        user_headers,
        content=b"not really a pdf",
        filename="report.pdf",
        content_type="application/pdf",
    )
    assert await ingest(document["id"]) == "failed"
    failed = await get_document(client, user_headers, document["id"])
    assert failed["status"] == "failed"
    assert failed["error"] == "The file is not a valid PDF"
    assert embeddings == []


async def test_an_unreachable_llm_retries_then_fails_with_a_clear_error(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    async def unreachable(**kwargs: Any) -> Any:
        calls.append(1)
        raise litellm.APIConnectionError("refused", "openai", "m")

    monkeypatch.setattr(llm.litellm, "aembedding", unreachable)
    document = await uploaded(client, user_headers)
    task = celery_app.tasks["documents.ingest_document"]

    # Any attempt but the last asks Celery for a retry, and the document waits for it.
    with pytest.raises(Retry):
        await anyio.to_thread.run_sync(lambda: task.apply(args=[document["id"]]).get())
    assert (await get_document(client, user_headers, document["id"]))["status"] == "processing"

    # The last attempt gives up with a readable error instead of raising.
    last = await anyio.to_thread.run_sync(
        lambda: task.apply(args=[document["id"]], retries=task.max_retries).get()
    )
    assert last == "failed"
    assert len(calls) == 2
    failed = await get_document(client, user_headers, document["id"])
    assert failed["status"] == "failed"
    assert failed["error"] == (
        "The LLM provider is unavailable. Check the LLM settings, then reindex to try again."
    )


async def test_a_wrong_embedding_size_fails(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def short(*, input: list[str], **kwargs: Any) -> Any:
        return SimpleNamespace(data=[{"embedding": [0.1, 0.2]} for _ in input])

    monkeypatch.setattr(llm.litellm, "aembedding", short)
    document = await uploaded(client, user_headers)
    assert await ingest(document["id"]) == "failed"
    error = (await get_document(client, user_headers, document["id"]))["error"]
    assert error == "The embedding model returns 2 dimensions, but EMBEDDING_DIMENSIONS is 8"


# Delete and the cleanup jobs -------------------------------------------------------------


async def test_delete_hides_the_document_and_the_task_removes_everything(
    client: AsyncClient, user_headers: dict, embeddings: list, queued: dict
) -> None:
    document = await uploaded(client, user_headers)
    await ingest(document["id"])
    response = await client.delete(f"{API}/documents/{document['id']}", headers=user_headers)
    assert response.status_code == 204
    assert queued["documents.delete_document"] == [(document["id"],)]
    assert (
        await client.get(f"{API}/documents/{document['id']}", headers=user_headers)
    ).status_code == 404
    workspace_id = document["workspace_id"]
    assert (
        await client.get(f"{API}/workspaces/{workspace_id}/documents", headers=user_headers)
    ).json() == []
    # A deleted file can be uploaded again.
    assert (await upload(client, user_headers, workspace_id)).status_code == 201

    assert await run_task("documents.delete_document", document["id"]) is True
    async with engine.connect() as connection:
        left = (
            await connection.execute(
                text("SELECT count(*) FROM document_chunks WHERE document_id = :id"),
                {"id": uuid.UUID(document["id"])},
            )
        ).scalar()
    assert left == 0
    assert not object_exists(f"documents/{workspace_id}/{document['id']}/original")


async def test_reap_stuck_fails_old_processing_and_requeues_old_queued(
    client: AsyncClient, user_headers: dict, queued: dict
) -> None:
    stuck = await uploaded(client, user_headers)
    waiting = await uploaded(
        client, user_headers, content=b"other", filename="b.txt", content_type="text/plain"
    )
    fresh = await uploaded(
        client, user_headers, content=b"third", filename="c.txt", content_type="text/plain"
    )
    old = datetime.now(UTC) - timedelta(hours=1)
    async with engine.begin() as connection:
        for document, status in ((stuck, "processing"), (waiting, "queued")):
            await connection.execute(
                text("UPDATE documents SET status = :s, updated_at = :t WHERE id = :id"),
                {"s": status, "t": old, "id": uuid.UUID(document["id"])},
            )
    queued["documents.ingest_document"].clear()

    assert await run_task("documents.reap_stuck") == {"failed": 1, "requeued": 1}
    assert (await get_document(client, user_headers, stuck["id"]))["status"] == "failed"
    assert queued["documents.ingest_document"] == [(waiting["id"],)]
    assert (await get_document(client, user_headers, fresh["id"]))["status"] == "queued"


async def test_purge_deleted_removes_old_rows_workspaces_and_orphans(
    client: AsyncClient, user_headers: dict
) -> None:
    workspace = (
        await client.post(f"{API}/workspaces", json={"name": "Gone"}, headers=user_headers)
    ).json()
    document = (await upload(client, user_headers, workspace["id"])).json()
    await client.delete(f"{API}/workspaces/{workspace['id']}", headers=user_headers)
    orphan = f"documents/{workspace['id']}/{uuid.uuid4()}/original"
    await storage.put_text(orphan, "left behind")
    old = datetime.now(UTC) - timedelta(days=2)
    async with engine.begin() as connection:
        await connection.execute(text("UPDATE documents SET deleted_at = :t"), {"t": old})
        await connection.execute(
            text("UPDATE workspaces SET deleted_at = :t WHERE NOT is_personal"), {"t": old}
        )

    # Orphans only go once they are a day old: this one was just written.
    assert await run_task("documents.purge_deleted") == {
        "documents": 1,
        "workspaces": 1,
        "orphans": 0,
    }
    assert not object_exists(f"documents/{workspace['id']}/{document['id']}/original")
    assert object_exists(orphan)
    async with engine.connect() as connection:
        count = (await connection.execute(text("SELECT count(*) FROM workspaces"))).scalar()
    assert count == 1  # only the personal one is left
    s3().delete_object(Bucket=settings.S3_BUCKET, Key=orphan)


def test_document_tasks_go_to_the_ingest_queue() -> None:
    router = celery_app.amqp.router
    for name in (
        "documents.ingest_document",
        "documents.delete_document",
        "documents.reap_stuck",
        "documents.purge_deleted",
    ):
        assert router.route({}, name)["queue"].name == "ingest"
