"""LiteLLM integration: the app.core.llm wrapper, /models and /health/llm.

No test reaches a real model. They patch `litellm` (as `app.core.llm.litellm`) or the
wrapper's own functions; the autouse `unmocked_llm` fixture fails anything left unpatched.
"""

import os
from typing import Any

import httpx
import litellm
import openai
import pytest
from httpx import AsyncClient

from app.core import llm
from app.core.config import settings
from app.core.exceptions import (
    BadGateway,
    BadRequest,
    PayloadTooLarge,
    ServiceUnavailable,
    TooManyRequests,
)
from tests.conftest import API

pytestmark = pytest.mark.anyio

PROXY_MODELS = ["claude-sonnet", "test-chat", "test-embed"]


@pytest.fixture
def proxy_models(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Serve PROXY_MODELS as the proxy's /v1/models; the list counts the fetches."""
    calls: list[int] = []

    async def fetch() -> list[str]:
        calls.append(1)
        return PROXY_MODELS

    monkeypatch.setattr(llm, "_fetch_proxy_models", fetch)
    return calls


def record_calls(monkeypatch: pytest.MonkeyPatch, name: str, result: Any) -> list[dict]:
    """Replace litellm.<name> with a stub returning `result`; return its recorded kwargs."""
    calls: list[dict] = []

    async def stub(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(llm.litellm, name, stub)
    return calls


def embedding_response(size: int) -> Any:
    return litellm.EmbeddingResponse(data=[{"embedding": [0.1] * size, "index": 0}])


def completion_response(text: str) -> Any:
    return litellm.ModelResponse(choices=[{"message": {"role": "assistant", "content": text}}])


# The wrapper -----------------------------------------------------------------------


async def test_rerank_goes_through_the_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.types.rerank import RerankResponse

    monkeypatch.setattr(settings, "RERANK_MODEL", "test-rerank")
    results = [
        {"index": 2, "relevance_score": 0.8},
        {"index": 2, "relevance_score": 0.7},  # a repeat: skipped
        {"index": 9, "relevance_score": 0.6},  # not one of the documents: skipped
        {"index": 0, "relevance_score": 0.1},
    ]
    calls = record_calls(monkeypatch, "arerank", RerankResponse(id="r", results=results))

    ranked = await llm.rerank("q", ["a", "b", "c"], top_n=3, user_id="u1")

    assert ranked == [llm.Ranked(2, 0.8), llm.Ranked(0, 0.1)]
    [kwargs] = calls
    assert kwargs["model"] == "litellm_proxy/test-rerank"
    assert (kwargs["query"], kwargs["documents"], kwargs["top_n"]) == ("q", ["a", "b", "c"], 3)
    assert (kwargs["api_base"], kwargs["api_key"]) == (settings.LLM_API_BASE, "test-key")


async def test_rerank_errors_are_translated(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(BadRequest):  # no RERANK_MODEL
        await llm.rerank("q", ["a"], top_n=1)
    monkeypatch.setattr(settings, "RERANK_MODEL", "test-rerank")
    record_calls(monkeypatch, "arerank", litellm.RateLimitError("slow", "cohere", "test-rerank"))
    with pytest.raises(TooManyRequests):
        await llm.rerank("q", ["a"], top_n=1)


async def test_complete_goes_through_the_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = record_calls(monkeypatch, "acompletion", completion_response("hello"))
    text = await llm.complete([{"role": "user", "content": "hi"}], user_id="u1", max_tokens=5)
    assert text == "hello"
    [kwargs] = calls
    assert kwargs["model"] == "litellm_proxy/test-chat"
    assert kwargs["api_base"] == settings.LLM_API_BASE
    assert kwargs["api_key"] == "test-key"
    assert kwargs["user"] == "u1"
    assert kwargs["max_tokens"] == 5


async def test_complete_reasons_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = record_calls(monkeypatch, "acompletion", completion_response("hello"))
    await llm.complete([{"role": "user", "content": "hi"}])
    assert "reasoning_effort" not in calls[0]


def answer_unless_reasoning_is_sent(
    monkeypatch: pytest.MonkeyPatch, refusal: Exception | None
) -> list[dict]:
    """Completions that answer "short" without reasoning_effort, and with it raise `refusal`
    (or answer too, when it is None)."""
    calls: list[dict] = []

    async def acompletion(**kwargs: Any) -> Any:
        calls.append(kwargs)
        if "reasoning_effort" in kwargs and refusal is not None:
            raise refusal
        return completion_response("short")

    monkeypatch.setattr(llm.litellm, "acompletion", acompletion)
    monkeypatch.setattr(llm, "_REASONING_REFUSED", set())
    return calls


async def test_complete_without_reasoning_asks_for_none(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = answer_unless_reasoning_is_sent(monkeypatch, refusal=None)
    assert await llm.complete([{"role": "user", "content": "hi"}], reasoning=False) == "short"
    [call] = calls
    assert call["reasoning_effort"] == "none"


async def test_a_model_that_refuses_reasoning_none_is_asked_without_it_from_then_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refusal = litellm.UnsupportedParamsError(
        status_code=400, message="reasoning_effort=none is not supported for test-chat"
    )
    calls = answer_unless_reasoning_is_sent(monkeypatch, refusal)
    messages = [{"role": "user", "content": "hi"}]

    assert await llm.complete(messages, reasoning=False) == "short"
    assert ["reasoning_effort" in c for c in calls] == [True, False]
    # Remembered for the model: one request next time.
    assert await llm.complete(messages, reasoning=False) == "short"
    assert ["reasoning_effort" in c for c in calls] == [True, False, False]
    # Other models are still asked.
    await llm.complete(messages, model="other", reasoning=False)
    assert calls[-2]["reasoning_effort"] == "none"


async def test_a_bad_request_for_another_reason_is_raised_and_not_remembered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(llm, "_REASONING_REFUSED", set())
    calls = record_calls(
        monkeypatch, "acompletion", litellm.BadRequestError("credit too low", "m", "anthropic")
    )
    with pytest.raises(BadRequest):
        await llm.complete([{"role": "user", "content": "hi"}], reasoning=False)
    assert ["reasoning_effort" in c for c in calls] == [True, False]
    assert not llm._REASONING_REFUSED


async def test_proxy_without_a_key_gets_a_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    # LiteLLM's proxy client refuses to send a request without a key, even to an open proxy.
    monkeypatch.setattr(settings, "LLM_API_KEY", None)
    calls = record_calls(monkeypatch, "acompletion", completion_response("hi"))
    await llm.complete([{"role": "user", "content": "hi"}])
    assert calls[0]["api_key"] == llm.NO_KEY_PLACEHOLDER


async def test_direct_mode_uses_plain_model_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "LLM_API_BASE", None)
    calls = record_calls(monkeypatch, "aembedding", embedding_response(8))
    [vector] = await llm.embed(["ping"])
    assert len(vector) == 8
    [kwargs] = calls
    assert kwargs["model"] == "test-embed"
    assert "api_base" not in kwargs


async def test_stream_chat_yields_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    async def chunks() -> Any:
        for text in ("Hel", "lo"):
            yield text

    calls = record_calls(monkeypatch, "acompletion", chunks())
    received = [chunk async for chunk in llm.stream_chat([{"role": "user", "content": "hi"}])]
    assert received == ["Hel", "lo"]
    assert calls[0]["stream"] is True
    assert calls[0]["stream_options"] == {"include_usage": True}


def _proxy_unreachable() -> Exception:
    """What LiteLLM raises when a proxy refuses the connection: an InternalServerError
    caused by the OpenAI SDK's APIConnectionError."""
    request = httpx.Request("POST", "http://llm.invalid/v1/embeddings")
    error = litellm.InternalServerError("Connection error.", "litellm_proxy", "m")
    error.__cause__ = openai.APIConnectionError(request=request)
    return error


def test_token_counting_for_chunks_works_offline() -> None:
    assert llm.count_text_tokens("hello world") == 2
    assert "litellm" in os.environ.get("TIKTOKEN_CACHE_DIR", "")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (litellm.RateLimitError("slow down", "openai", "m"), TooManyRequests),
        (litellm.ContextWindowExceededError("too long", "m", "openai"), PayloadTooLarge),
        (litellm.BadRequestError("bad", "m", "openai"), BadRequest),
        (litellm.AuthenticationError("no", "openai", "m"), BadGateway),
        (litellm.ServiceUnavailableError("down", "openai", "m"), ServiceUnavailable),
        (litellm.APIConnectionError("refused", "openai", "m"), ServiceUnavailable),
        (litellm.InternalServerError("boom", "openai", "m"), BadGateway),
        (_proxy_unreachable(), ServiceUnavailable),
    ],
)
async def test_litellm_errors_become_app_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: type[Exception]
) -> None:
    record_calls(monkeypatch, "acompletion", error)
    with pytest.raises(expected):
        await llm.complete([{"role": "user", "content": "hi"}])


def test_token_helpers_fall_back_for_unknown_models() -> None:
    messages = [{"role": "user", "content": "hello there"}]
    assert llm.count_tokens(messages) > 0
    assert llm.context_window("no-such-model-alias") == settings.LLM_CONTEXT_WINDOW


# GET /models -----------------------------------------------------------------------


async def test_models_requires_login(client: AsyncClient) -> None:
    response = await client.get(f"{API}/models")
    assert response.status_code == 401


async def test_models_lists_chat_models_and_caches(
    client: AsyncClient, user_headers: dict, proxy_models: list[int]
) -> None:
    for _ in range(2):
        response = await client.get(f"{API}/models", headers=user_headers)
        assert response.status_code == 200
        # The embedding model is not a chat model.
        assert response.json() == {"default": "test-chat", "models": ["claude-sonnet", "test-chat"]}
    assert len(proxy_models) == 1  # the second request came from the Redis cache


async def test_models_filtered_by_allow_list(
    client: AsyncClient,
    user_headers: dict,
    proxy_models: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "LLM_ALLOWED_MODELS", ["test-chat", "not-on-proxy"])
    response = await client.get(f"{API}/models", headers=user_headers)
    assert response.json()["models"] == ["test-chat"]


async def test_models_in_direct_mode(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "LLM_API_BASE", None)
    response = await client.get(f"{API}/models", headers=user_headers)
    assert response.json() == {"default": "test-chat", "models": ["test-chat"]}


async def test_models_proxy_unreachable(
    client: AsyncClient, user_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unreachable() -> list[str]:
        raise ServiceUnavailable("The LLM proxy is unreachable")

    monkeypatch.setattr(llm, "_fetch_proxy_models", unreachable)
    response = await client.get(f"{API}/models", headers=user_headers)
    assert response.status_code == 503
    assert response.json() == {"detail": "The LLM proxy is unreachable"}


# GET /health/llm -------------------------------------------------------------------


async def test_llm_health_is_superuser_only(client: AsyncClient, user_headers: dict) -> None:
    response = await client.get(f"{API}/health/llm", headers=user_headers)
    assert response.status_code == 403


async def test_llm_health_ok(
    client: AsyncClient, admin_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    completions = record_calls(monkeypatch, "acompletion", completion_response("ok"))
    record_calls(monkeypatch, "aembedding", embedding_response(8))
    response = await client.get(f"{API}/health/llm", headers=admin_headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "ok"
    assert body["mode"] == "proxy"
    assert body["chat"]["ok"] and body["chat"]["model"] == "test-chat"
    assert body["embedding"]["ok"] and body["embedding"]["model"] == "test-embed"
    assert completions[0]["max_tokens"] == 1


async def test_llm_health_reports_failures(
    client: AsyncClient, admin_headers: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_calls(monkeypatch, "acompletion", litellm.AuthenticationError("no", "openai", "m"))
    record_calls(monkeypatch, "aembedding", embedding_response(3))
    response = await client.get(f"{API}/health/llm", headers=admin_headers)
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["chat"]["error"] == "The LLM provider rejected the configured credentials"
    assert "returns 3 dimensions" in body["embedding"]["error"]
