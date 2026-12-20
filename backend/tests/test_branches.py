"""Message branches (edit and regenerate), rolling summaries, export, feedback and search.

The model is the `stream_reply` stub from test_chat.py, so every call's messages can be
checked: the history a reply is given must be its own branch, walked up `parent_id`.
"""

import itertools
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import anyio
import litellm
import pytest
from httpx import AsyncClient
from sqlalchemy import text

from app.core import llm
from app.core.celery_app import celery_app
from app.core.config import settings
from app.core.db import engine
from tests.conftest import API
from tests.test_chat import (
    messages_of,
    names,
    new_conversation,
    parse_sse,
    reply_text,
    stream_reply,
    text_chunk,
    usage_chunk,
)

pytestmark = pytest.mark.anyio

type Events = list[tuple[str, dict[str, Any]]]


@pytest.fixture(autouse=True)
def queued(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[str, ...]]]:
    """Record the chat tasks' .delay() calls instead of running them inline."""
    calls: list[tuple[str, tuple[str, ...]]] = []
    for name in ("chat.generate_title", "chat.summarize_conversation"):
        task = celery_app.tasks[name]
        monkeypatch.setattr(task, "delay", lambda *args, name=name: calls.append((name, args)))
    return calls


def summaries(queued: list[tuple[str, tuple[str, ...]]]) -> list[tuple[str, ...]]:
    return [args for name, args in queued if name == "chat.summarize_conversation"]


def numbered_replies(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Answer "reply 1", "reply 2"... so each reply can be told apart in the history."""
    count = itertools.count(1)

    async def chunks() -> AsyncIterator[Any]:
        yield text_chunk(f"reply {next(count)}")
        yield usage_chunk(10, 2)

    return stream_reply(monkeypatch, chunks)


def history(call: dict[str, Any]) -> list[tuple[str, str]]:
    """(role, content) of what the model was sent, after the system prompt."""
    return [(m["role"], m["content"]) for m in call["messages"][1:]]


async def post(client: AsyncClient, headers: dict, url: str, body: dict | None = None) -> Events:
    response = await client.post(url, json=body, headers=headers)
    assert response.status_code == 200, response.text
    return parse_sse(response.text)


async def send(
    client: AsyncClient, headers: dict, conversation_id: str, content: str, **body: Any
) -> Events:
    url = f"{API}/conversations/{conversation_id}/messages"
    return await post(client, headers, url, {"content": content, **body})


async def regenerate(
    client: AsyncClient, headers: dict, conversation_id: str, message_id: str, **body: Any
) -> Events:
    url = f"{API}/conversations/{conversation_id}/messages/{message_id}/regenerate"
    return await post(client, headers, url, body or None)


def created(events: Events) -> dict[str, Any]:
    assert events[0][0] == "message.created"
    return events[0][1]


# Branches ----------------------------------------------------------------------------


async def test_messages_form_a_chain(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    conversation = await new_conversation(client, user_headers)
    first = created(await send(client, user_headers, conversation["id"], "one"))
    second = created(await send(client, user_headers, conversation["id"], "two"))

    assert first["parent_id"] is None
    assert second["parent_id"] == first["assistant_message_id"]
    q1, a1, q2, a2 = await messages_of(client, user_headers, conversation["id"])
    assert [q1["parent_id"], a1["parent_id"], q2["parent_id"], a2["parent_id"]] == [
        None,
        q1["id"],
        a1["id"],
        q2["id"],
    ]


async def test_an_edited_question_branches_and_each_branch_keeps_its_history(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = numbered_replies(monkeypatch)
    conversation = await new_conversation(client, user_headers)
    cid = conversation["id"]
    first = created(await send(client, user_headers, cid, "one"))
    second = created(await send(client, user_headers, cid, "two"))

    # Edit "two": a sibling under the same parent, which never sees the original.
    edited = created(
        await send(
            client, user_headers, cid, "two, edited", parent_id=first["assistant_message_id"]
        )
    )
    assert edited["parent_id"] == first["assistant_message_id"]
    assert history(calls[-1]) == [
        ("user", "one"),
        ("assistant", "reply 1"),
        ("user", "two, edited"),
    ]

    # Without parent_id, a message continues the newest branch: the edited one.
    await send(client, user_headers, cid, "three")
    assert history(calls[-1]) == [
        ("user", "one"),
        ("assistant", "reply 1"),
        ("user", "two, edited"),
        ("assistant", "reply 3"),
        ("user", "three"),
    ]

    # The original branch is still there to continue.
    await send(client, user_headers, cid, "back", parent_id=second["assistant_message_id"])
    assert history(calls[-1]) == [
        ("user", "one"),
        ("assistant", "reply 1"),
        ("user", "two"),
        ("assistant", "reply 2"),
        ("user", "back"),
    ]
    messages = await messages_of(client, user_headers, cid)
    assert len(messages) == 10  # every branch is returned
    siblings = [m["content"] for m in messages if m["parent_id"] == first["assistant_message_id"]]
    assert siblings == ["two", "two, edited"]


async def test_editing_the_first_question_starts_a_new_root(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = numbered_replies(monkeypatch)
    conversation = await new_conversation(client, user_headers)
    await send(client, user_headers, conversation["id"], "one")
    await send(client, user_headers, conversation["id"], "two")

    events = await send(client, user_headers, conversation["id"], "one, edited", parent_id=None)

    assert created(events)["parent_id"] is None
    assert history(calls[-1]) == [("user", "one, edited")]
    roots = [
        m for m in await messages_of(client, user_headers, conversation["id"]) if not m["parent_id"]
    ]
    assert [m["content"] for m in roots] == ["one", "one, edited"]


async def test_the_parent_must_be_a_reply_of_the_same_conversation(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    conversation = await new_conversation(client, user_headers)
    other = await new_conversation(client, user_headers)
    first = created(await send(client, user_headers, conversation["id"], "one"))
    foreign = created(await send(client, user_headers, other["id"], "elsewhere"))
    url = f"{API}/conversations/{conversation['id']}/messages"

    cases = [
        (str(uuid.uuid4()), 404),
        (foreign["assistant_message_id"], 404),
        (first["user_message_id"], 400),  # a question can't follow a question
    ]
    for parent_id, status in cases:
        response = await client.post(
            url, json={"content": "x", "parent_id": parent_id}, headers=user_headers
        )
        assert response.status_code == status, (parent_id, response.text)
    assert len(await messages_of(client, user_headers, conversation["id"])) == 2


# Regenerate --------------------------------------------------------------------------


async def test_regenerate_adds_a_sibling_reply_with_the_same_history(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = numbered_replies(monkeypatch)
    conversation = await new_conversation(client, user_headers)
    cid = conversation["id"]
    await send(client, user_headers, cid, "one")
    second = created(await send(client, user_headers, cid, "two"))

    events = await regenerate(client, user_headers, cid, second["assistant_message_id"])

    assert names(events) == ["message.created", "delta", "usage", "done"]
    again = created(events)
    assert again["user_message_id"] == second["user_message_id"]  # no new question
    assert again["assistant_message_id"] != second["assistant_message_id"]
    assert reply_text(events) == "reply 3"
    assert history(calls[-1]) == [("user", "one"), ("assistant", "reply 1"), ("user", "two")]

    messages = {m["id"]: m for m in await messages_of(client, user_headers, cid)}
    assert len(messages) == 5
    old, new = messages[second["assistant_message_id"]], messages[again["assistant_message_id"]]
    assert old["parent_id"] == new["parent_id"] == second["user_message_id"]
    assert (old["content"], new["content"]) == ("reply 2", "reply 3")

    # The next message continues from the newest reply.
    await send(client, user_headers, cid, "three")
    assert history(calls[-1])[-2:] == [("assistant", "reply 3"), ("user", "three")]


async def test_regenerate_can_switch_model_and_retry_a_failed_reply(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream_reply(monkeypatch, litellm.APIConnectionError("refused", "openai", "m"))
    conversation = await new_conversation(client, user_headers)
    failed = created(await send(client, user_headers, conversation["id"], "hello"))

    calls = stream_reply(monkeypatch, ["Hi!"])
    # By the question itself: the failed reply is the other way to point at it.
    events = await regenerate(
        client, user_headers, conversation["id"], failed["user_message_id"], model="other-model"
    )

    assert events[-1] == ("done", {"status": "complete"})
    assert calls[-1]["model"] == "litellm_proxy/other-model"
    assert history(calls[-1]) == [("user", "hello")]
    statuses = [
        (m["role"], m["status"])
        for m in await messages_of(client, user_headers, conversation["id"])
    ]
    assert statuses == [("user", "complete"), ("assistant", "error"), ("assistant", "complete")]


async def test_regenerate_is_404_for_strangers_and_unknown_messages(
    client: AsyncClient, user_headers: dict, bob_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    conversation = await new_conversation(client, user_headers)
    first = created(await send(client, user_headers, conversation["id"], "one"))
    url = f"{API}/conversations/{conversation['id']}/messages"

    stranger = await client.post(
        f"{url}/{first['assistant_message_id']}/regenerate", headers=bob_headers
    )
    unknown = await client.post(f"{url}/{uuid.uuid4()}/regenerate", headers=user_headers)
    assert (stranger.status_code, unknown.status_code) == (404, 404)
    assert len(await messages_of(client, user_headers, conversation["id"])) == 2


# Summaries ---------------------------------------------------------------------------


async def overflowing_conversation(
    client: AsyncClient, headers: dict, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, list[dict]]:
    """Two long turns, then a context window that only fits the last one: (id, messages)."""
    conversation = await new_conversation(client, headers)
    long = "word " * 200  # ~200 tokens
    for question in ("old " + long, "recent " + long):
        await send(client, headers, conversation["id"], question)
    # `test-chat` is unknown to LiteLLM, so its window is LLM_CONTEXT_WINDOW.
    monkeypatch.setattr(settings, "LLM_CONTEXT_WINDOW", 320)
    monkeypatch.setattr(settings, "LLM_RESPONSE_TOKENS", 0)
    return conversation["id"], await messages_of(client, headers, conversation["id"])


async def test_an_overflowing_history_queues_one_summary(
    client: AsyncClient,
    user_headers: dict,
    monkeypatch: pytest.MonkeyPatch,
    queued: list[tuple[str, tuple[str, ...]]],
) -> None:
    calls = numbered_replies(monkeypatch)
    cid, (_, a1, *_) = await overflowing_conversation(client, user_headers, monkeypatch)
    assert summaries(queued) == []  # everything fitted so far

    events = await send(client, user_headers, cid, "and now?")

    assert events[-1] == ("done", {"status": "complete"})
    assert [content[:6] for _, content in history(calls[-1])] == ["recent", "reply ", "and no"]
    # The first turn didn't fit: it is what gets summarized.
    assert summaries(queued) == [(cid, a1["id"])]
    # Only one summary job at a time per conversation.
    await send(client, user_headers, cid, "and then?")
    assert len(summaries(queued)) == 1


async def test_a_failure_to_queue_the_summary_never_breaks_the_chat(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    cid, _ = await overflowing_conversation(client, user_headers, monkeypatch)

    def broken(*args: str) -> None:
        raise ConnectionError("broker down")

    monkeypatch.setattr(celery_app.tasks["chat.summarize_conversation"], "delay", broken)
    events = await send(client, user_headers, cid, "and now?")
    assert events[-1] == ("done", {"status": "complete"})


async def run_summary(
    monkeypatch: pytest.MonkeyPatch, cid: str, upto: str, summary: str
) -> list[dict[str, Any]]:
    """Run chat.summarize_conversation with the model answering `summary`; its calls."""
    calls: list[dict[str, Any]] = []
    # The window was shrunk to overflow the chat model, which shares it with the title model.
    monkeypatch.setattr(settings, "LLM_CONTEXT_WINDOW", 100_000)

    async def completion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        message = {"role": "assistant", "content": f"  {summary}\n"}
        return litellm.ModelResponse(choices=[{"message": message}])

    monkeypatch.setattr(llm.litellm, "acompletion", completion)
    task = celery_app.tasks["chat.summarize_conversation"]
    # The task runs its own event loop (asyncio.run), so give it a thread.
    assert await anyio.to_thread.run_sync(task, cid, upto) == summary
    return calls


async def stored_summary(cid: str) -> tuple[str | None, str | None]:
    async with engine.connect() as connection:
        row = (
            await connection.execute(
                text("SELECT summary, summary_upto_message_id FROM conversations WHERE id = :id"),
                {"id": uuid.UUID(cid)},
            )
        ).one()
    return row[0], None if row[1] is None else str(row[1])


async def test_the_summary_replaces_the_messages_it_covers_on_their_branch(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    cid, (_, a1, *_) = await overflowing_conversation(client, user_headers, monkeypatch)

    [call] = await run_summary(monkeypatch, cid, a1["id"], "The user asked about old words.")

    assert call["model"] == f"litellm_proxy/{settings.LLM_TITLE_MODEL}"
    assert call["max_tokens"] == 600
    assert call["reasoning_effort"] == "none"
    transcript = call["messages"][-1]["content"]
    assert "user: old word" in transcript and "assistant: reply 1" in transcript
    assert "recent" not in transcript and "Previous summary" not in transcript
    assert await stored_summary(cid) == ("The user asked about old words.", a1["id"])

    # With room again, the prompt has the summary and only the messages after it.
    calls = numbered_replies(monkeypatch)
    await send(client, user_headers, cid, "next?")
    system = calls[-1]["messages"][0]["content"]
    assert "Summary of the earlier part of this conversation" in system
    assert system.endswith("The user asked about old words.")
    assert [content[:6] for _, content in history(calls[-1])] == ["recent", "reply ", "next?"]

    # A branch that doesn't contain the summarized messages doesn't get the summary.
    await send(client, user_headers, cid, "fresh start", parent_id=None)
    assert "Summary of the earlier" not in calls[-1]["messages"][0]["content"]
    assert history(calls[-1]) == [("user", "fresh start")]


async def test_a_later_summary_extends_the_previous_one(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    cid, (_, a1, _, a2) = await overflowing_conversation(client, user_headers, monkeypatch)
    await run_summary(monkeypatch, cid, a1["id"], "First part.")

    [call] = await run_summary(monkeypatch, cid, a2["id"], "First and second part.")

    transcript = call["messages"][-1]["content"]
    assert transcript.startswith("Previous summary:\nFirst part.\n")
    assert "user: recent word" in transcript and "old word" not in transcript
    assert await stored_summary(cid) == ("First and second part.", a2["id"])
    # Asking for the same point again does nothing.
    task = celery_app.tasks["chat.summarize_conversation"]
    assert await anyio.to_thread.run_sync(task, cid, a2["id"]) is None


def test_the_summary_task_is_routed_to_the_llm_queue() -> None:
    router = celery_app.amqp.router
    assert router.route({}, "chat.summarize_conversation")["queue"].name == "llm"


# Export ------------------------------------------------------------------------------


async def branched_conversation(client: AsyncClient, headers: dict) -> tuple[str, Events, Events]:
    """'one' then 'two', and 'two' edited: (id, first send, edited send)."""
    conversation = await new_conversation(client, headers)
    cid = conversation["id"]
    await client.patch(
        f"{API}/conversations/{cid}", json={"title": "Trip: Lisbon & Porto!"}, headers=headers
    )
    first = await send(client, headers, cid, "one")
    await send(client, headers, cid, "two")
    edited = await send(
        client, headers, cid, "two, edited", parent_id=created(first)["assistant_message_id"]
    )
    return cid, first, edited


async def test_export_markdown_is_the_newest_branch(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    cid, _, _ = await branched_conversation(client, user_headers)

    response = await client.get(f"{API}/conversations/{cid}/export", headers=user_headers)

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/markdown")
    assert response.headers["content-disposition"] == (
        'attachment; filename="trip-lisbon-porto.md"'
    )
    body = response.text
    assert body.startswith("# Trip: Lisbon & Porto!\n\n- Model: test-chat\n")
    assert "### You\n\none\n" in body and "### Assistant (test-chat)\n\nreply 1" in body
    assert "two, edited" in body and "reply 3" in body
    assert "\ntwo\n" not in body and "reply 2" not in body  # the other branch


async def test_export_json_of_a_chosen_branch(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    cid, _, _ = await branched_conversation(client, user_headers)
    messages = await messages_of(client, user_headers, cid)
    old_leaf = next(m for m in messages if m["content"] == "reply 2")

    response = await client.get(
        f"{API}/conversations/{cid}/export",
        params={"format": "json", "leaf_id": old_leaf["id"]},
        headers=user_headers,
    )

    assert response.status_code == 200, response.text
    assert response.headers["content-type"] == "application/json"
    assert response.headers["content-disposition"].endswith('filename="trip-lisbon-porto.json"')
    exported = json.loads(response.text)
    assert exported["conversation"]["id"] == cid
    assert [m["content"] for m in exported["messages"]] == ["one", "reply 1", "two", "reply 2"]
    assert exported["messages"][1]["prompt_tokens"] == 10
    assert exported["exported_at"]


async def test_export_errors(
    client: AsyncClient, user_headers: dict, bob_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    cid, _, _ = await branched_conversation(client, user_headers)
    other = await new_conversation(client, user_headers)
    url = f"{API}/conversations/{cid}/export"
    foreign_leaf = created(await send(client, user_headers, other["id"], "x"))

    assert (await client.get(url, headers=bob_headers)).status_code == 404
    response = await client.get(
        url, params={"leaf_id": foreign_leaf["assistant_message_id"]}, headers=user_headers
    )
    assert response.status_code == 404
    assert (
        await client.get(url, params={"format": "pdf"}, headers=user_headers)
    ).status_code == 422


async def test_an_empty_conversation_exports_its_header(
    client: AsyncClient, user_headers: dict
) -> None:
    conversation = await new_conversation(client, user_headers)
    response = await client.get(
        f"{API}/conversations/{conversation['id']}/export", headers=user_headers
    )
    assert response.status_code == 200
    assert response.text.startswith("# Untitled conversation\n")
    assert 'filename="conversation.md"' in response.headers["content-disposition"]


# Feedback ----------------------------------------------------------------------------


async def test_feedback_can_be_set_changed_and_cleared(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    conversation = await new_conversation(client, user_headers)
    reply_id = created(await send(client, user_headers, conversation["id"], "one"))[
        "assistant_message_id"
    ]
    url = f"{API}/messages/{reply_id}/feedback"

    response = await client.post(url, json={"rating": 1}, headers=user_headers)
    assert response.status_code == 200, response.text
    assert (response.json()["rating"], response.json()["comment"]) == (1, None)

    response = await client.post(
        url, json={"rating": -1, "comment": "  Wrong date.  "}, headers=user_headers
    )
    assert (response.json()["rating"], response.json()["comment"]) == (-1, "Wrong date.")
    _, answer = await messages_of(client, user_headers, conversation["id"])
    assert answer["feedback"]["rating"] == -1
    assert answer["feedback"]["comment"] == "Wrong date."

    assert (await client.delete(url, headers=user_headers)).status_code == 204
    _, answer = await messages_of(client, user_headers, conversation["id"])
    assert answer["feedback"] is None
    assert (await client.delete(url, headers=user_headers)).status_code == 204  # idempotent


async def test_feedback_is_404_for_strangers_and_only_for_replies(
    client: AsyncClient, user_headers: dict, bob_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    numbered_replies(monkeypatch)
    conversation = await new_conversation(client, user_headers)
    first = created(await send(client, user_headers, conversation["id"], "one"))
    reply_url = f"{API}/messages/{first['assistant_message_id']}/feedback"

    assert (
        await client.post(reply_url, json={"rating": 1}, headers=bob_headers)
    ).status_code == 404
    assert (await client.delete(reply_url, headers=bob_headers)).status_code == 404
    unknown = await client.post(
        f"{API}/messages/{uuid.uuid4()}/feedback", json={"rating": 1}, headers=user_headers
    )
    assert unknown.status_code == 404
    question = await client.post(
        f"{API}/messages/{first['user_message_id']}/feedback",
        json={"rating": 1},
        headers=user_headers,
    )
    assert question.status_code == 400
    for bad in ({"rating": 0}, {"rating": 2}, {"rating": 1, "comment": "x" * 2001}):
        response = await client.post(reply_url, json=bad, headers=user_headers)
        assert response.status_code == 422, bad
    _, answer = await messages_of(client, user_headers, conversation["id"])
    assert answer["feedback"] is None


# Search ------------------------------------------------------------------------------


async def test_title_search_is_case_insensitive_literal_and_private(
    client: AsyncClient, user_headers: dict, bob_headers: dict
) -> None:
    url = f"{API}/conversations"
    ids = {}
    for title in ("Trip to Lisbon", "Budget: 100% done", "Groceries", "Archived Lisbon notes"):
        conversation = await new_conversation(client, user_headers)
        await client.patch(
            f"{url}/{conversation['id']}", json={"title": title}, headers=user_headers
        )
        ids[title] = conversation["id"]
    await client.patch(
        f"{url}/{ids['Archived Lisbon notes']}", json={"archived": True}, headers=user_headers
    )
    bobs = await new_conversation(client, bob_headers)
    await client.patch(f"{url}/{bobs['id']}", json={"title": "Lisbon too"}, headers=bob_headers)

    async def search(q: str, headers: dict = user_headers, **params: Any) -> list[str]:
        response = await client.get(url, params={"q": q, **params}, headers=headers)
        assert response.status_code == 200, response.text
        return [c["title"] for c in response.json()["items"]]

    assert await search("LISBON") == ["Trip to Lisbon"]
    assert await search("lisbon", archived=True) == ["Archived Lisbon notes"]
    assert await search("100%") == ["Budget: 100% done"]
    assert await search("%") == ["Budget: 100% done"]  # a literal %, not a wildcard
    assert await search("_") == []
    assert await search("nothing like it") == []
    assert await search("lisbon", bob_headers) == ["Lisbon too"]
    assert (await client.get(url, params={"q": "x" * 201}, headers=user_headers)).status_code == 422
