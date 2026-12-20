"""The only module that talks to language models.

Every chat, completion, embedding and rerank call goes through here, via the LiteLLM SDK, so any
provider works and tests have one place to mock. No other module may import `litellm`.

Two modes, picked by `LLM_API_BASE`:

- **Proxy** (set): requests go to your LiteLLM proxy, which routes each model alias using its
  own config.yaml. Fallbacks, budgets and per-key limits belong there, not here.
- **Direct** (blank): the SDK calls providers itself, with keys such as `OPENAI_API_KEY` from
  the environment. Model names then need LiteLLM's provider prefix (`anthropic/claude-...`).

LiteLLM errors are translated into `app.core.exceptions` types, so the API answers with
clean 400, 413, 429, 502 or 503 responses.
"""

import os

# Use the model cost map bundled with LiteLLM instead of downloading it on import.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import json
import logging
import math
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import httpx
import litellm
import openai
import tiktoken

from app.core.config import settings
from app.core.exceptions import (
    AppError,
    BadGateway,
    BadRequest,
    PayloadTooLarge,
    ServiceUnavailable,
    TooManyRequests,
)
from app.core.redis import redis_client

litellm.drop_params = True  # skip params a provider doesn't support instead of failing
litellm.suppress_debug_info = True  # no "Give Feedback / Get Help" banners in the logs

logger = logging.getLogger(__name__)

type ChatMessage = dict[str, Any]

# Sent when LLM_API_KEY is blank. A proxy without a master key accepts any key, but LiteLLM's
# `litellm_proxy/` client refuses to send a request with none ("Missing credentials").
NO_KEY_PLACEHOLDER = "no-key"
MODELS_CACHE_KEY = "llm:models"
MODELS_CACHE_SECONDS = 300
MODELS_TIMEOUT_SECONDS = 10


def _model(name: str) -> str:
    # Through a proxy, the "litellm_proxy/" prefix makes the SDK send an OpenAI-shaped request
    # to the proxy, which then routes by the model alias configured in its config.yaml.
    return f"litellm_proxy/{name}" if settings.LLM_API_BASE else name


def _common(user_id: str | None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "timeout": settings.LLM_REQUEST_TIMEOUT,
        "num_retries": settings.LLM_MAX_RETRIES,
    }
    if settings.LLM_API_BASE:
        kwargs |= {
            "api_base": settings.LLM_API_BASE,
            "api_key": settings.LLM_API_KEY or NO_KEY_PLACEHOLDER,
        }
    if user_id:
        kwargs["user"] = user_id  # the proxy attributes spend per end user
    return kwargs


def _to_app_error(exc: openai.APIError) -> AppError:
    if isinstance(exc, litellm.ContextWindowExceededError):  # before BadRequestError: a subclass
        return PayloadTooLarge("The conversation is too long for the model's context")
    if isinstance(exc, litellm.RateLimitError):
        return TooManyRequests("The model is rate limited, try again shortly")
    if isinstance(exc, litellm.BadRequestError):
        return BadRequest("The model rejected the request")
    if isinstance(exc, litellm.AuthenticationError):
        return BadGateway("The LLM provider rejected the configured credentials")
    if isinstance(exc, litellm.ServiceUnavailableError) or _is_connection_error(exc):
        return ServiceUnavailable("The LLM provider is unavailable")
    return BadGateway("The LLM provider returned an error")


def _is_connection_error(exc: BaseException) -> bool:
    """True if the endpoint couldn't be reached (refused, DNS, timeout).

    Through a proxy, LiteLLM reports a refused connection as an InternalServerError whose
    cause is the OpenAI SDK's APIConnectionError, so the whole chain is checked.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        if isinstance(current, openai.APIConnectionError | httpx.TransportError):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


@contextmanager
def _translate_errors() -> Iterator[None]:
    """Turn LiteLLM exceptions into AppErrors. Provider messages are logged, not returned."""
    try:
        yield
    except openai.APIError as exc:  # LiteLLM's exceptions all subclass the OpenAI SDK's
        logger.warning("LLM call failed: %s: %s", type(exc).__name__, exc)
        raise _to_app_error(exc) from exc


async def stream_chat(
    messages: list[ChatMessage],
    *,
    model: str | None = None,
    user_id: str | None = None,
    **params: Any,
) -> AsyncGenerator[Any]:
    """Yield LiteLLM stream chunks. The last one carries `usage`."""
    with _translate_errors():
        response = await litellm.acompletion(
            model=_model(model or settings.LLM_CHAT_MODEL),
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
            **_common(user_id),
            **params,
        )
        async for chunk in response:
            yield chunk


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None


def chunk_text(chunk: Any) -> str:
    """The text a `stream_chat` chunk adds to the reply ("" for role or usage-only chunks)."""
    choices = getattr(chunk, "choices", None)
    delta = getattr(choices[0], "delta", None) if choices else None
    return getattr(delta, "content", None) or ""


def chunk_usage(chunk: Any, *, model: str | None = None) -> Usage | None:
    """Token usage and cost carried by a `stream_chat` chunk (the last one), else None.

    Cost comes from LiteLLM (the proxy's `x-litellm-response-cost`, or the SDK's own pricing)
    and, failing that, from the model cost map. Proxy aliases it doesn't know get None.
    """
    usage = getattr(chunk, "usage", None)
    if usage is None:
        return None
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    hidden = getattr(chunk, "_hidden_params", None) or {}
    cost = _finite(hidden.get("response_cost"))
    if cost is None:
        cost = _finite(getattr(usage, "cost", None))
    if cost is None:
        cost = token_cost(prompt_tokens, completion_tokens, model=model)
    return Usage(prompt_tokens, completion_tokens, cost)


def token_cost(
    prompt_tokens: int, completion_tokens: int, *, model: str | None = None
) -> float | None:
    """USD cost of a call from LiteLLM's model cost map, or None for unknown models."""
    try:
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=model or settings.LLM_CHAT_MODEL,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    except Exception:
        return None
    return _finite(prompt_cost + completion_cost)


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


async def complete(
    messages: list[ChatMessage],
    *,
    model: str | None = None,
    user_id: str | None = None,
    reasoning: bool = True,
    **params: Any,
) -> str:
    """Return the full text of one non-streamed completion.

    `reasoning=False` is for short utility answers (titles, summaries, search queries): it asks
    the model not to think first (`reasoning_effort="none"`). Thinking counts against
    `max_tokens`, so a reasoning model can spend a small budget on it and answer nothing. A
    model or proxy that rejects the parameter gets the request again without it, and isn't
    asked again in this process.
    """
    name = model or settings.LLM_CHAT_MODEL
    if reasoning or name in _REASONING_REFUSED:
        return await _complete(messages, name, user_id, **params)
    try:
        return await _complete(messages, name, user_id, reasoning_effort="none", **params)
    except BadRequest:
        text = await _complete(messages, name, user_id, **params)
        # Only now: the plain request worked, so the 400 was about the parameter.
        _REASONING_REFUSED.add(name)
        logger.info("%s doesn't accept reasoning_effort=none; sending it without", name)
        return text


# Models that rejected reasoning_effort="none" (see `complete`).
_REASONING_REFUSED: set[str] = set()


async def _complete(
    messages: list[ChatMessage], model: str, user_id: str | None, **params: Any
) -> str:
    with _translate_errors():
        response = await litellm.acompletion(
            model=_model(model), messages=messages, **_common(user_id), **params
        )
    return response.choices[0].message.content or ""


async def embed(texts: list[str], *, user_id: str | None = None) -> list[list[float]]:
    """Embed `texts` with `LLM_EMBEDDING_MODEL`, one vector per text, in order."""
    with _translate_errors():
        response = await litellm.aembedding(
            model=_model(settings.LLM_EMBEDDING_MODEL), input=texts, **_common(user_id)
        )
    return [item["embedding"] for item in response.data]


@dataclass(frozen=True)
class Ranked:
    """One document of a `rerank` call: its position in the input and its relevance."""

    index: int
    score: float


async def rerank(
    query: str, documents: list[str], *, top_n: int, user_id: str | None = None
) -> list[Ranked]:
    """Order `documents` by relevance to `query` with RERANK_MODEL, best first, at most `top_n`.

    Raises BadRequest when RERANK_MODEL is not set, and the usual AppErrors when the call
    fails. Indexes the model returns twice, or outside `documents`, are skipped.
    """
    if not settings.RERANK_MODEL:
        raise BadRequest("No rerank model is configured")
    with _translate_errors():
        response = await litellm.arerank(
            model=_model(settings.RERANK_MODEL),
            query=query,
            documents=documents,
            top_n=top_n,
            **_common(user_id),
        )
    ranked: list[Ranked] = []
    seen: set[int] = set()
    for result in response.results or []:
        index, score = result.get("index"), _finite(result.get("relevance_score"))
        if not isinstance(index, int) or not 0 <= index < len(documents) or index in seen:
            continue
        seen.add(index)
        ranked.append(Ranked(index, score if score is not None else 0.0))
    return ranked[:top_n]


async def list_models() -> list[str]:
    """Models users may chat with: the proxy's list (cached), filtered by LLM_ALLOWED_MODELS.

    In direct mode there is nothing to ask, so the allow-list (or the default model) is it.
    """
    allowed = settings.LLM_ALLOWED_MODELS
    if not settings.LLM_API_BASE:
        return allowed or [settings.LLM_CHAT_MODEL]
    if cached := await redis_client.get(MODELS_CACHE_KEY):
        models: list[str] = json.loads(cached)
    else:
        models = await _fetch_proxy_models()
        await redis_client.set(MODELS_CACHE_KEY, json.dumps(models), ex=MODELS_CACHE_SECONDS)
    if allowed:
        return [m for m in models if m in allowed]
    not_chat = {settings.LLM_EMBEDDING_MODEL, settings.RERANK_MODEL}
    return [m for m in models if m not in not_chat]


async def _fetch_proxy_models() -> list[str]:
    headers = {"Authorization": f"Bearer {settings.LLM_API_KEY}"} if settings.LLM_API_KEY else {}
    try:
        async with httpx.AsyncClient(timeout=MODELS_TIMEOUT_SECONDS) as client:
            response = await client.get(f"{settings.LLM_API_BASE}/v1/models", headers=headers)
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise BadGateway(f"The LLM proxy answered {exc.response.status_code}") from exc
    except httpx.HTTPError as exc:
        raise ServiceUnavailable("The LLM proxy is unreachable") from exc
    return sorted(model["id"] for model in response.json()["data"])


def count_tokens(messages: list[ChatMessage], *, model: str | None = None) -> int:
    """Token count of `messages` for `model`, or an estimate (~4 characters per token)."""
    try:
        return litellm.token_counter(model=model or settings.LLM_CHAT_MODEL, messages=messages)
    except Exception:
        return sum(len(str(m.get("content") or "")) for m in messages) // 4


# OpenAI's embedding tokenizer. Other providers' tokenizers differ a little: fine for sizing
# chunks. LiteLLM ships its data file; importing `default_encoding` points TIKTOKEN_CACHE_DIR
# there, so counting works offline instead of downloading it on first use.
TEXT_ENCODING = "cl100k_base"


@lru_cache
def _text_encoding() -> tiktoken.Encoding:
    try:
        import litellm.litellm_core_utils.default_encoding  # noqa: F401
    except ImportError:  # moved in a LiteLLM release: tiktoken downloads the file instead
        logger.warning("LiteLLM's bundled tokenizer was not found; tiktoken will download it")
    return tiktoken.get_encoding(TEXT_ENCODING)


def count_text_tokens(text: str) -> int:
    """Tokens in a plain text, used to size document chunks."""
    return len(_text_encoding().encode(text, disallowed_special=()))


def context_window(model: str | None = None) -> int:
    """Max input tokens of `model`. Proxy aliases may be unknown: then LLM_CONTEXT_WINDOW."""
    try:
        info = litellm.get_model_info(model or settings.LLM_CHAT_MODEL)
    except Exception:
        return settings.LLM_CONTEXT_WINDOW
    return info.get("max_input_tokens") or settings.LLM_CONTEXT_WINDOW
