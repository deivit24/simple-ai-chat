"""Test fixtures.

Tests talk to the app over HTTP (plus the `app.wiring` contract), so the same
suite runs unchanged against the flat, layered and domain-driven structures.
They need the docker compose services: run them with `make test`.
"""

import os

# Must happen before anything imports app.core.config.
os.environ["ENVIRONMENT"] = "test"
os.environ["EMAIL_BACKEND"] = "memory"
os.environ["RATE_LIMIT_ENABLED"] = "false"
os.environ["REQUIRE_EMAIL_VERIFICATION"] = "true"
os.environ["S3_BUCKET"] = "test-media"
# Tests never reach a real LLM: the unmocked_llm fixture fails any call that isn't patched.
os.environ["LLM_API_BASE"] = "http://llm.invalid"
os.environ["LLM_API_KEY"] = "test-key"
os.environ["LLM_CHAT_MODEL"] = "test-chat"
os.environ["LLM_TITLE_MODEL"] = "test-chat"
os.environ["LLM_EMBEDDING_MODEL"] = "test-embed"
os.environ["EMBEDDING_DIMENSIONS"] = "8"
os.environ["LLM_ALLOWED_MODELS"] = "[]"
os.environ["RERANK_MODEL"] = ""
if not os.environ.get("POSTGRES_DB", "").endswith("_test"):
    os.environ["POSTGRES_DB"] = os.environ.get("POSTGRES_DB", "app") + "_test"

import hashlib
import re
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import asyncpg
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlmodel import SQLModel

from app.core import llm
from app.core.config import settings
from app.core.db import SessionLocal, engine
from app.core.email import outbox
from app.core.redis import redis_client
from app.core.storage import ensure_bucket
from app.main import app
from app.wiring import create_superuser

API = settings.API_V1_PREFIX
PASSWORD = "correct-horse-battery"


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="session", autouse=True)
async def database(anyio_backend: str) -> AsyncIterator[None]:
    conn = await asyncpg.connect(
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD,
        database="postgres",
    )
    try:
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1", settings.POSTGRES_DB
        )
        if not exists:
            await conn.execute(f'CREATE DATABASE "{settings.POSTGRES_DB}"')
    finally:
        await conn.close()

    async with engine.begin() as connection:
        # The schema comes from create_all, not the migrations, so enable pgvector here too.
        await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await connection.run_sync(SQLModel.metadata.drop_all)
        await connection.run_sync(SQLModel.metadata.create_all)
    ensure_bucket()
    yield
    async with engine.begin() as connection:
        await connection.run_sync(SQLModel.metadata.drop_all)


@pytest.fixture(autouse=True)
async def clean_state() -> AsyncIterator[None]:
    yield
    tables = ", ".join(f'"{t.name}"' for t in SQLModel.metadata.sorted_tables)
    async with engine.begin() as connection:
        await connection.execute(text(f"TRUNCATE {tables} CASCADE"))
    outbox.clear()
    await redis_client.flushdb()


@pytest.fixture(autouse=True)
def unmocked_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if a test reaches LiteLLM without mocking it (see tests/test_llm.py)."""

    async def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unmocked LLM call: patch app.core.llm in this test")

    for name in ("acompletion", "aembedding", "arerank"):
        monkeypatch.setattr(llm.litellm, name, refuse)
    monkeypatch.setattr(llm, "_fetch_proxy_models", refuse)


def fake_vector(text_: str) -> list[float]:
    """Same text, same vector: a hash projected to EMBEDDING_DIMENSIONS."""
    digest = hashlib.sha256(text_.encode()).digest()
    return [b / 255 for b in digest[: settings.EMBEDDING_DIMENSIONS]]


@pytest.fixture
def embeddings(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Answer every embedding request; returns the batches of texts that were sent."""
    calls: list[list[str]] = []

    async def aembedding(*, input: list[str], **kwargs: Any) -> Any:
        calls.append(list(input))
        return SimpleNamespace(data=[{"embedding": fake_vector(t)} for t in input])

    monkeypatch.setattr(llm.litellm, "aembedding", aembedding)
    return calls


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http:
        yield http


# Helpers ---------------------------------------------------------------------------


def token_from_last_email() -> str:
    match = re.search(r"token=([\w.-]+)", outbox[-1].get_content())
    assert match, "no token link in the last email"
    return match.group(1)


async def register(client: AsyncClient, username: str, *, verify: bool = True) -> dict:
    response = await client.post(
        f"{API}/auth/register",
        json={"username": username, "email": f"{username}@example.com", "password": PASSWORD},
    )
    assert response.status_code == 201, response.text
    if verify:
        response = await client.post(
            f"{API}/auth/verify-email", json={"token": token_from_last_email()}
        )
        assert response.status_code == 200, response.text
    return response.json()


async def login(client: AsyncClient, username: str, password: str = PASSWORD) -> dict:
    response = await client.post(
        f"{API}/auth/login", data={"username": username, "password": password}
    )
    assert response.status_code == 200, response.text
    return response.json()


def bearer(tokens: dict) -> dict[str, str]:
    return {"Authorization": f"Bearer {tokens['access_token']}"}


@pytest.fixture
async def user_headers(client: AsyncClient) -> dict[str, str]:
    await register(client, "alice")
    return bearer(await login(client, "alice"))


@pytest.fixture
async def admin_headers(client: AsyncClient) -> dict[str, str]:
    async with SessionLocal() as session:
        await create_superuser(session, "admin", "admin@example.com", PASSWORD)
    return bearer(await login(client, "admin"))


@pytest.fixture
async def bob_headers(client: AsyncClient) -> dict[str, str]:
    await register(client, "bob")
    return bearer(await login(client, "bob"))
