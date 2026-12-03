"""Async PostgreSQL database wiring.

SQLite is intentionally rejected.  Foundation durability depends on
PostgreSQL row locks, JSONB, composite foreign keys, and transactional outbox
semantics; silently falling back to SQLite would make tests lie about the
runtime contract.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine


def assert_postgres_url(url: str) -> None:
    if not url.startswith("postgresql+asyncpg://"):
        raise ValueError("Generation Studio requires a PostgreSQL+asyncpg URL; SQLite/sync drivers are not supported")


def create_engine(url: str, **kwargs: Any) -> AsyncEngine:
    assert_postgres_url(url)
    return create_async_engine(url, pool_pre_ping=True, future=True, **kwargs)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


@asynccontextmanager
async def session_scope(factory: async_sessionmaker[AsyncSession]) -> AsyncIterator[AsyncSession]:
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def dispose_engine(engine: AsyncEngine) -> None:
    await engine.dispose()


__all__ = ["assert_postgres_url", "create_engine", "create_session_factory", "dispose_engine", "session_scope"]
