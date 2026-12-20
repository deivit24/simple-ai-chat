from typing import Literal

from pydantic import BaseModel


class ModelList(BaseModel):
    default: str
    models: list[str]


class LLMCheck(BaseModel):
    ok: bool
    model: str
    latency_ms: int
    error: str | None = None


class LLMHealth(BaseModel):
    status: Literal["ok", "error"]
    mode: Literal["proxy", "direct"]
    chat: LLMCheck
    embedding: LLMCheck
