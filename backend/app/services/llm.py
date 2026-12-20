import asyncio
import time
from collections.abc import Awaitable, Callable

from app.core import llm
from app.core.config import settings
from app.core.exceptions import AppError, BadRequest
from app.schemas.llm import LLMCheck, LLMHealth, ModelList


def check_model(model: str) -> str:
    """Refuse models outside LLM_ALLOWED_MODELS (when set). The proxy validates the rest."""
    allowed = settings.LLM_ALLOWED_MODELS
    if allowed and model not in allowed:
        raise BadRequest(f"Model '{model}' is not available")
    return model


class LLMService:
    """The model catalogue and a live health check of the configured LLM endpoint."""

    async def list_models(self) -> ModelList:
        return ModelList(default=settings.LLM_CHAT_MODEL, models=await llm.list_models())

    async def health(self) -> LLMHealth:
        chat, embedding = await asyncio.gather(
            _timed(settings.LLM_CHAT_MODEL, _check_chat),
            _timed(settings.LLM_EMBEDDING_MODEL, _check_embedding),
        )
        return LLMHealth(
            status="ok" if chat.ok and embedding.ok else "error",
            mode="proxy" if settings.LLM_API_BASE else "direct",
            chat=chat,
            embedding=embedding,
        )


async def _check_chat() -> str | None:
    await llm.complete([{"role": "user", "content": "Reply with: ok"}], max_tokens=1)
    return None


async def _check_embedding() -> str | None:
    [vector] = await llm.embed(["ping"])
    if len(vector) != settings.EMBEDDING_DIMENSIONS:
        return (
            f"The model returns {len(vector)} dimensions but EMBEDDING_DIMENSIONS is "
            f"{settings.EMBEDDING_DIMENSIONS}"
        )
    return None


async def _timed(model: str, check: Callable[[], Awaitable[str | None]]) -> LLMCheck:
    """Run one check; an AppError or a returned message marks it failed."""
    started = time.perf_counter()
    try:
        error = await check()
    except AppError as exc:
        error = exc.detail
    latency_ms = round((time.perf_counter() - started) * 1000)
    return LLMCheck(ok=error is None, model=model, latency_ms=latency_ms, error=error)
