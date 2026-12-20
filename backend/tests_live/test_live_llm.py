"""One small call of each kind the app makes, against the configured LiteLLM endpoint."""

import math

import pytest

from app.core import llm
from app.core.config import settings

pytestmark = pytest.mark.anyio


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.hypot(*a) * math.hypot(*b))


async def test_the_proxy_lists_the_chat_model() -> None:
    models = await llm.list_models()
    assert settings.LLM_CHAT_MODEL in models, f"{settings.LLM_CHAT_MODEL} not in {models}"


async def test_a_completion_answers() -> None:
    reply = await llm.complete(
        [{"role": "user", "content": "Reply with the single word: ok"}], max_tokens=5
    )
    assert reply.strip()


async def test_a_streamed_reply_ends_with_usage() -> None:
    text, usage = "", None
    async for chunk in llm.stream_chat(
        [{"role": "user", "content": "Count from 1 to 3."}], max_tokens=20
    ):
        text += llm.chunk_text(chunk)
        usage = llm.chunk_usage(chunk) or usage
    assert text.strip()
    assert usage is not None and usage.completion_tokens > 0


async def test_the_title_model_answers() -> None:
    reply = await llm.complete(
        [{"role": "user", "content": "Reply with the single word: ok"}],
        model=settings.LLM_TITLE_MODEL,
        max_tokens=5,
    )
    assert reply.strip()


async def test_embeddings_have_the_configured_size_and_meaning() -> None:
    cat, kitten, invoice = await llm.embed(
        ["a small cat", "a young kitten", "the quarterly invoice is overdue"]
    )
    assert len(cat) == settings.EMBEDDING_DIMENSIONS, (
        f"{settings.LLM_EMBEDDING_MODEL} returns {len(cat)} dimensions, "
        f"EMBEDDING_DIMENSIONS is {settings.EMBEDDING_DIMENSIONS}"
    )
    assert cosine(cat, kitten) > cosine(cat, invoice)


@pytest.mark.skipif(not settings.RERANK_MODEL, reason="RERANK_MODEL is not set")
async def test_the_reranker_puts_the_relevant_passage_first() -> None:
    passages = [
        "Invoices are due in 30 days.",
        "Cats sleep most of the day.",
        "Paris is in France.",
    ]
    [best, *_] = await llm.rerank("How long do cats sleep?", passages, top_n=3)
    assert best.index == 1
