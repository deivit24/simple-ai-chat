"""Conversations, streamed replies (SSE), stop and cancel, titles and the orphan cleanup.

LiteLLM is never reached: `stream_reply` swaps `litellm.acompletion` (as seen by
`app.core.llm`) for a stub, so the real wrapper still translates errors and reads usage.
Tasks are looked up by name in the Celery registry, which keeps the suite independent of the
code structure.
"""

import contextlib
import json
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import anyio
import litellm
import pytest
from httpx import AsyncClient
from litellm.types.utils import Delta, StreamingChoices
from litellm.types.utils import Usage as LiteLLMUsage
from sqlalchemy import text

from app.core import llm
from app.core.celery_app import celery_app
from app.core.config import settings
from app.core.db import engine
from app.core.redis import redis_client
from app.main import app
from tests.conftest import API

pytestmark = pytest.mark.anyio

type Events = list[tuple[str, dict[str, Any]]]


# Helpers ---------------------------------------------------------------------------


def text_chunk(content: str) -> litellm.ModelResponseStream:
    return litellm.ModelResponseStream(choices=[StreamingChoices(delta=Delta(content=content))])


def usage_chunk(
    prompt_tokens: int, completion_tokens: int, cost: float | None = None
) -> litellm.ModelResponseStream:
    chunk = litellm.ModelResponseStream(
        choices=[],
        usage=LiteLLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )
    if cost is not None:
        chunk._hidden_params = {"response_cost": cost}
    return chunk


def stream_reply(
    monkeypatch: pytest.MonkeyPatch,
    make_chunks: Callable[[], AsyncIterator[Any]] | list[str] | Exception,
) -> list[dict[str, Any]]:
    """Answer every completion with `make_chunks` (texts, a generator factory, or an error).

    Returns the kwargs of each call, to check what was sent to the model.
    """
    calls: list[dict[str, Any]] = []

    async def from_texts(texts: list[str]) -> AsyncIterator[Any]:
        for chunk in texts:
            yield text_chunk(chunk)
        yield usage_chunk(12, len(texts), cost=0.0042)

    async def acompletion(**kwargs: Any) -> AsyncIterator[Any]:
        calls.append(kwargs)
        if isinstance(make_chunks, Exception):
            raise make_chunks
        return from_texts(make_chunks) if isinstance(make_chunks, list) else make_chunks()

    monkeypatch.setattr(llm.litellm, "acompletion", acompletion)
    return calls


def parse_sse(body: str) -> Events:
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def names(events: Events) -> list[str]:
    return [name for name, _ in events]


def reply_text(events: Events) -> str:
    return "".join(data["text"] for name, data in events if name == "delta")


async def new_conversation(client: AsyncClient, headers: dict, **body: Any) -> dict:
    response = await client.post(f"{API}/conversations", json=body, headers=headers)
    assert response.status_code == 201, response.text
    return response.json()


async def send(client: AsyncClient, headers: dict, conversation_id: str, content: str) -> Events:
    response = await client.post(
        f"{API}/conversations/{conversation_id}/messages",
        json={"content": content},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    return parse_sse(response.text)


async def messages_of(client: AsyncClient, headers: dict, conversation_id: str) -> list[dict]:
    response = await client.get(f"{API}/conversations/{conversation_id}", headers=headers)
    assert response.status_code == 200, response.text
    return response.json()["messages"]


@pytest.fixture(autouse=True)
def queued_titles(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record chat.generate_title.delay() calls instead of running the task inline.

    (Celery is eager in tests, and the task's asyncio.run can't nest in the test's loop.)
    """
    queued: list[str] = []
    task = celery_app.tasks["chat.generate_title"]
    monkeypatch.setattr(task, "delay", lambda conversation_id: queued.append(conversation_id))
    # Long histories queue a summary (see test_branches.py): not run here either.
    monkeypatch.setattr(celery_app.tasks["chat.summarize_conversation"], "delay", lambda *a: None)
    return queued


# Conversations ---------------------------------------------------------------------


async def test_conversations_require_login(client: AsyncClient) -> None:
    response = await client.get(f"{API}/conversations")
    assert response.status_code == 401


async def test_create_list_update_delete(client: AsyncClient, user_headers: dict) -> None:
    first = await new_conversation(client, user_headers)
    assert first["model"] == "test-chat"
    assert first["title"] is None
    second = await new_conversation(client, user_headers, system_prompt="Be brief", temperature=0.2)
    assert second["system_prompt"] == "Be brief"

    url = f"{API}/conversations"
    listed = (await client.get(url, headers=user_headers)).json()
    assert [c["id"] for c in listed["items"]] == [second["id"], first["id"]]  # newest first

    response = await client.patch(
        f"{url}/{first['id']}", json={"title": " Trip plans ", "pinned": True}, headers=user_headers
    )
    assert response.status_code == 200, response.text
    assert response.json()["title"] == "Trip plans"
    listed = (await client.get(url, headers=user_headers)).json()
    assert [c["id"] for c in listed["items"]] == [first["id"], second["id"]]  # pinned first

    searched = (await client.get(url, params={"q": "trip"}, headers=user_headers)).json()
    assert [c["id"] for c in searched["items"]] == [first["id"]]

    await client.patch(f"{url}/{second['id']}", json={"archived": True}, headers=user_headers)
    active = (await client.get(url, headers=user_headers)).json()
    archived = (await client.get(url, params={"archived": True}, headers=user_headers)).json()
    assert [c["id"] for c in active["items"]] == [first["id"]]
    assert [c["id"] for c in archived["items"]] == [second["id"]]
    assert archived["items"][0]["archived_at"] is not None

    response = await client.delete(f"{url}/{first['id']}", headers=user_headers)
    assert response.status_code == 204
    response = await client.get(f"{url}/{first['id']}", headers=user_headers)
    assert response.status_code == 404


async def test_models_outside_the_allow_list_are_refused(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "LLM_ALLOWED_MODELS", ["test-chat"])
    response = await client.post(
        f"{API}/conversations", json={"model": "gpt-5-pro"}, headers=user_headers
    )
    assert response.status_code == 400
    assert response.json() == {"detail": "Model 'gpt-5-pro' is not available"}


async def test_other_users_get_404(
    client: AsyncClient,
    user_headers: dict,
    bob_headers: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream_reply(monkeypatch, ["Hi"])
    conversation = await new_conversation(client, user_headers)
    events = await send(client, user_headers, conversation["id"], "Hello")
    message_id = events[0][1]["assistant_message_id"]
    url = f"{API}/conversations/{conversation['id']}"

    responses = [
        await client.get(url, headers=bob_headers),
        await client.patch(url, json={"title": "mine now"}, headers=bob_headers),
        await client.delete(url, headers=bob_headers),
        await client.post(f"{url}/messages", json={"content": "hi"}, headers=bob_headers),
        await client.post(f"{url}/messages/{message_id}/stop", headers=bob_headers),
    ]
    assert [r.status_code for r in responses] == [404] * 5
    assert (await client.get(f"{API}/conversations", headers=bob_headers)).json()["total"] == 0
    assert len(await messages_of(client, user_headers, conversation["id"])) == 2


# Streaming -------------------------------------------------------------------------


async def test_stream_events_and_persistence(
    client: AsyncClient,
    user_headers: dict,
    monkeypatch: pytest.MonkeyPatch,
    queued_titles: list[str],
) -> None:
    calls = stream_reply(monkeypatch, ["Hello", " there"])
    conversation = await new_conversation(client, user_headers, temperature=0.3)

    response = await client.post(
        f"{API}/conversations/{conversation['id']}/messages",
        json={"content": "Say hello"},
        headers=user_headers,
    )
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"

    events = parse_sse(response.text)
    assert names(events) == ["message.created", "delta", "delta", "usage", "done"]
    assert reply_text(events) == "Hello there"
    assert events[-2][1] == {"prompt_tokens": 12, "completion_tokens": 2, "cost_usd": 0.0042}
    assert events[-1][1] == {"status": "complete"}

    question, answer = await messages_of(client, user_headers, conversation["id"])
    created = events[0][1]
    assert question["id"] == created["user_message_id"]
    assert (question["role"], question["content"]) == ("user", "Say hello")
    assert question["status"] == "complete"
    assert answer["id"] == created["assistant_message_id"]
    assert answer["role"] == "assistant"
    assert answer["content"] == "Hello there"
    assert answer["status"] == "complete"
    assert answer["model"] == "test-chat"
    assert (answer["prompt_tokens"], answer["completion_tokens"]) == (12, 2)
    assert answer["cost_usd"] == pytest.approx(0.0042)
    assert answer["latency_ms"] is not None
    assert answer["error"] is None

    [call] = calls
    assert call["model"] == "litellm_proxy/test-chat"
    assert call["stream"] is True
    assert call["temperature"] == 0.3
    me = (await client.get(f"{API}/users/me", headers=user_headers)).json()
    assert call["user"] == me["id"]  # spend is attributed per user on the proxy
    assert [m["role"] for m in call["messages"]] == ["system", "user"]
    assert call["messages"][-1]["content"] == "Say hello"

    assert queued_titles == [conversation["id"]]


async def test_history_is_sent_and_only_the_first_reply_queues_a_title(
    client: AsyncClient,
    user_headers: dict,
    monkeypatch: pytest.MonkeyPatch,
    queued_titles: list[str],
) -> None:
    calls = stream_reply(monkeypatch, ["ok"])
    conversation = await new_conversation(client, user_headers)
    await send(client, user_headers, conversation["id"], "first")
    await client.patch(
        f"{API}/conversations/{conversation['id']}", json={"title": "Named"}, headers=user_headers
    )
    await send(client, user_headers, conversation["id"], "second")

    sent = [(m["role"], m["content"]) for m in calls[-1]["messages"][1:]]
    assert sent == [("user", "first"), ("assistant", "ok"), ("user", "second")]
    assert queued_titles == [conversation["id"]]


async def test_history_is_trimmed_to_the_token_budget(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = stream_reply(monkeypatch, ["ok"])
    conversation = await new_conversation(client, user_headers)
    long = "word " * 200  # ~200 tokens
    for question in ("old " + long, "recent " + long):
        await send(client, user_headers, conversation["id"], question)

    # `test-chat` is unknown to LiteLLM, so its window is LLM_CONTEXT_WINDOW.
    monkeypatch.setattr(settings, "LLM_CONTEXT_WINDOW", 320)
    monkeypatch.setattr(settings, "LLM_RESPONSE_TOKENS", 0)
    await send(client, user_headers, conversation["id"], "and now?")

    sent = [(m["role"], m["content"][:6]) for m in calls[-1]["messages"][1:]]
    # The oldest turn didn't fit. Its reply did, but history must start with the user.
    assert sent == [("user", "recent"), ("assistant", "ok"), ("user", "and no")]


async def test_message_too_long_for_the_context_is_refused_before_streaming(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = stream_reply(monkeypatch, ["never"])
    monkeypatch.setattr(settings, "LLM_CONTEXT_WINDOW", 100)
    conversation = await new_conversation(client, user_headers)
    response = await client.post(
        f"{API}/conversations/{conversation['id']}/messages",
        json={"content": "word " * 500},
        headers=user_headers,
    )
    assert response.status_code == 413
    assert calls == []
    assert await messages_of(client, user_headers, conversation["id"]) == []


@pytest.mark.parametrize(
    ("error", "code", "detail"),
    [
        (litellm.RateLimitError("slow", "openai", "m"), "rate_limited", "rate limited"),
        (litellm.ContextWindowExceededError("long", "m", "openai"), "context_window", "too long"),
        (litellm.AuthenticationError("no", "openai", "m"), "provider_error", "credentials"),
        (litellm.APIConnectionError("refused", "openai", "m"), "unavailable", "unavailable"),
    ],
)
async def test_provider_errors_become_an_error_event(
    client: AsyncClient,
    user_headers: dict,
    monkeypatch: pytest.MonkeyPatch,
    queued_titles: list[str],
    error: Exception,
    code: str,
    detail: str,
) -> None:
    stream_reply(monkeypatch, error)
    conversation = await new_conversation(client, user_headers)
    events = await send(client, user_headers, conversation["id"], "Hello")

    assert names(events) == ["message.created", "error"]
    assert events[1][1]["code"] == code
    assert detail in events[1][1]["message"]
    _, answer = await messages_of(client, user_headers, conversation["id"])
    assert answer["status"] == "error"
    assert answer["error"] == events[1][1]["message"]
    assert queued_titles == []


async def test_errors_mid_stream_keep_the_partial_reply(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fails_halfway() -> AsyncIterator[Any]:
        yield text_chunk("Partial")
        raise litellm.ServiceUnavailableError("down", "openai", "m")

    stream_reply(monkeypatch, fails_halfway)
    conversation = await new_conversation(client, user_headers)
    events = await send(client, user_headers, conversation["id"], "Hello")

    assert names(events) == ["message.created", "delta", "error"]
    assert events[-1][1] == {"message": "The LLM provider is unavailable", "code": "unavailable"}
    _, answer = await messages_of(client, user_headers, conversation["id"])
    assert (answer["status"], answer["content"]) == ("error", "Partial")


async def test_unexpected_errors_are_not_leaked(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def bug() -> AsyncIterator[Any]:
        yield text_chunk("Hi")
        raise RuntimeError("secret internals")

    stream_reply(monkeypatch, bug)
    conversation = await new_conversation(client, user_headers)
    events = await send(client, user_headers, conversation["id"], "Hello")
    assert events[-1] == (
        "error",
        {"message": "Something went wrong while writing the reply", "code": "internal"},
    )


# Stop and cancel -------------------------------------------------------------------


async def test_stop_endpoint_cancels_and_keeps_the_partial_reply(
    client: AsyncClient,
    user_headers: dict,
    monkeypatch: pytest.MonkeyPatch,
    queued_titles: list[str],
) -> None:
    conversation = await new_conversation(client, user_headers)
    url = f"{API}/conversations/{conversation['id']}"

    async def long_reply() -> AsyncIterator[Any]:
        yield text_chunk("w0 ")
        # Press stop while the reply streams, as the browser would.
        reply = (await messages_of(client, user_headers, conversation["id"]))[-1]
        assert reply["status"] == "streaming"
        response = await client.post(f"{url}/messages/{reply['id']}/stop", headers=user_headers)
        assert response.status_code == 202
        for i in range(1, 50):
            yield text_chunk(f"w{i} ")

    stream_reply(monkeypatch, long_reply)
    events = await send(client, user_headers, conversation["id"], "Count")

    assert names(events)[-2:] == ["usage", "done"]
    assert events[-1][1] == {"status": "cancelled"}
    text_sent = reply_text(events)
    assert 0 < len(text_sent.split()) < 50
    _, answer = await messages_of(client, user_headers, conversation["id"])
    assert (answer["status"], answer["content"]) == ("cancelled", text_sent)
    assert answer["completion_tokens"] > 0  # estimated: the provider never sent usage
    assert queued_titles == []
    assert await redis_client.exists(f"stop:{answer['id']}") == 0


async def test_stop_after_the_reply_finished_is_a_no_op(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream_reply(monkeypatch, ["Done"])
    conversation = await new_conversation(client, user_headers)
    events = await send(client, user_headers, conversation["id"], "Hi")
    url = f"{API}/conversations/{conversation['id']}/messages"

    message_id = events[0][1]["assistant_message_id"]
    response = await client.post(f"{url}/{message_id}/stop", headers=user_headers)
    assert response.status_code == 202
    assert await redis_client.exists(f"stop:{message_id}") == 0
    response = await client.post(f"{url}/{uuid.uuid4()}/stop", headers=user_headers)
    assert response.status_code == 404


async def post_and_disconnect(
    path: str, headers: dict[str, str], body: dict, *, after_chunks: int, spec_version: str
) -> None:
    """POST to the app over raw ASGI and hang up after `after_chunks` body chunks.

    ASGI < 2.4 servers report it as an `http.disconnect` message; 2.4+ as an OSError on send.
    """
    enough = anyio.Event()
    request_sent = False
    chunks = 0

    async def receive() -> dict[str, Any]:
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        await enough.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal chunks
        if message["type"] != "http.response.body":
            return
        if enough.is_set():
            raise OSError("client went away")
        chunks += 1
        if chunks >= after_chunks:
            enough.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [
            (b"host", b"test"),
            (b"content-type", b"application/json"),
            *((k.lower().encode(), v.encode()) for k, v in headers.items()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("test", 80),
    }
    with contextlib.suppress(Exception):  # 2.4+: Starlette re-raises it as ClientDisconnect
        await app(scope, receive, send)


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_client_disconnect_saves_the_partial_reply(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch, spec_version: str
) -> None:
    async def slow_reply() -> AsyncIterator[Any]:
        for i in range(100):
            yield text_chunk(f"w{i} ")
            await anyio.sleep(0.01)

    stream_reply(monkeypatch, slow_reply)
    conversation = await new_conversation(client, user_headers)
    await post_and_disconnect(
        f"{API}/conversations/{conversation['id']}/messages",
        user_headers,
        {"content": "Count"},
        after_chunks=3,  # message.created and two deltas
        spec_version=spec_version,
    )

    _, answer = await messages_of(client, user_headers, conversation["id"])
    assert answer["status"] == "cancelled"
    assert answer["content"].startswith("w0 w1 ")
    assert len(answer["content"].split()) < 100


# Rate limit ------------------------------------------------------------------------


async def test_messages_are_rate_limited_per_user(
    client: AsyncClient,
    user_headers: dict,
    bob_headers: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", True)
    url = f"{API}/conversations/{uuid.uuid4()}/messages"  # 404s still count
    statuses = [
        (await client.post(url, json={"content": "hi"}, headers=user_headers)).status_code
        for _ in range(settings.CHAT_MESSAGES_PER_MINUTE + 1)
    ]
    assert statuses[:-1] == [404] * settings.CHAT_MESSAGES_PER_MINUTE
    assert statuses[-1] == 429
    # Same client IP, different user: not limited.
    response = await client.post(url, json={"content": "hi"}, headers=bob_headers)
    assert response.status_code == 404


# Background tasks ------------------------------------------------------------------


async def test_title_task_names_the_conversation(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream_reply(monkeypatch, ["Lisbon in May is lovely."])
    conversation = await new_conversation(client, user_headers)
    await send(client, user_headers, conversation["id"], "Where should I travel in May?")

    calls: list[dict[str, Any]] = []

    async def title_completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        message = {"role": "assistant", "content": ' "Lisbon in May." '}
        return litellm.ModelResponse(choices=[{"message": message}])

    monkeypatch.setattr(llm.litellm, "acompletion", title_completion)
    task = celery_app.tasks["chat.generate_title"]
    # The task runs its own event loop (asyncio.run), so give it a thread.
    title = await anyio.to_thread.run_sync(task, conversation["id"])

    assert title == "Lisbon in May"
    detail = await client.get(f"{API}/conversations/{conversation['id']}", headers=user_headers)
    assert detail.json()["title"] == title
    [call] = calls
    assert call["model"] == f"litellm_proxy/{settings.LLM_TITLE_MODEL}"
    # Thinking is asked to be off, and the cap leaves room for a model that thinks anyway.
    assert call["reasoning_effort"] == "none"
    assert call["max_tokens"] >= 500
    assert "Where should I travel in May?" in call["messages"][-1]["content"]

    # A conversation that has a title keeps it.
    assert await anyio.to_thread.run_sync(task, conversation["id"]) is None
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("answer", "title"),
    [
        ("A Weekend Trip To Lisbon In May", "A Weekend Trip To"),
        ("**Lisbon Travel Tips!**\n\nThe user asked where to travel.", "Lisbon Travel Tips"),
        ("", None),  # e.g. a reasoning model that spent its budget thinking: no title
    ],
)
async def test_titles_are_at_most_four_words_of_the_first_line(
    client: AsyncClient,
    user_headers: dict,
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
    title: str | None,
) -> None:
    stream_reply(monkeypatch, ["Lisbon."])
    conversation = await new_conversation(client, user_headers)
    await send(client, user_headers, conversation["id"], "Where should I travel in May?")

    async def title_completion(**kwargs: Any) -> Any:
        message = {"role": "assistant", "content": answer}
        return litellm.ModelResponse(choices=[{"message": message}])

    monkeypatch.setattr(llm.litellm, "acompletion", title_completion)
    task = celery_app.tasks["chat.generate_title"]
    assert await anyio.to_thread.run_sync(task, conversation["id"]) == title
    detail = await client.get(f"{API}/conversations/{conversation['id']}", headers=user_headers)
    assert detail.json()["title"] == title


async def test_orphaned_streams_are_failed(client: AsyncClient, user_headers: dict) -> None:
    conversation = await new_conversation(client, user_headers)
    stale, fresh = uuid.uuid4(), uuid.uuid4()
    now = datetime.now(UTC)
    insert = text(
        "INSERT INTO messages (id, conversation_id, role, content, status, created_at)"
        " VALUES (:id, :cid, 'assistant', 'half', 'streaming', :created_at)"
    )
    async with engine.begin() as connection:
        for message_id, created_at in ((stale, now - timedelta(minutes=30)), (fresh, now)):
            await connection.execute(
                insert,
                {"id": message_id, "cid": uuid.UUID(conversation["id"]), "created_at": created_at},
            )

    task = celery_app.tasks["chat.purge_orphan_streams"]
    assert await anyio.to_thread.run_sync(task) == 1

    by_id = {m["id"]: m for m in await messages_of(client, user_headers, conversation["id"])}
    assert by_id[str(stale)]["status"] == "error"
    assert by_id[str(stale)]["error"] == "The response was interrupted"
    assert by_id[str(fresh)]["status"] == "streaming"


def test_chat_tasks_are_routed() -> None:
    router = celery_app.amqp.router
    assert router.route({}, "chat.generate_title")["queue"].name == "llm"
    assert router.route({}, "chat.purge_orphan_streams")["queue"].name == "default"
    assert router.route({}, "auth.send_verification_email")["queue"].name == "default"
