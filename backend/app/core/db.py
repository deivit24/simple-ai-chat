"""Async database engine and session helpers."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.config import settings


def _engine_kwargs() -> dict[str, Any]:
    # Tests and Celery workers hop between event loops: pooled connections
    # are bound to one loop, so don't pool there.
    if settings.ENVIRONMENT == "test":
        return {"poolclass": NullPool}
    return {"pool_pre_ping": True, "pool_size": 10, "max_overflow": 20}


engine = create_async_engine(settings.DATABASE_URL, **_engine_kwargs())
SessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def get_session() -> AsyncIterator[AsyncSession]:
    async with SessionLocal() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]


@asynccontextmanager
async def standalone_session() -> AsyncIterator[AsyncSession]:
    """Session for code outside a request (CLI, Celery tasks): own NullPool engine."""
    local_engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    try:
        async with AsyncSession(local_engine, expire_on_commit=False) as session:
            yield session
    finally:
        await local_engine.dispose()
