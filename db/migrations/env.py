"""Alembic environment; refuses non-PostgreSQL URLs."""

from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

from alembic import context
from generation_studio.character_catalog_postgres import CATALOG_TABLES
from generation_studio.models import Base
from sqlalchemy import MetaData, pool
from sqlalchemy.ext.asyncio import async_engine_from_config

config = context.config
if config.config_file_name:
    fileConfig(config.config_file_name)
target_metadata = MetaData()
for table in Base.metadata.tables.values():
    table.to_metadata(target_metadata)
for table in CATALOG_TABLES:
    table.to_metadata(target_metadata)


def _url() -> str:
    url = os.environ.get("GENERATION_STUDIO_DATABASE_URL") or config.get_main_option("sqlalchemy.url")
    if not url.startswith("postgresql+asyncpg://"):
        raise RuntimeError("Generation Studio migrations require PostgreSQL 16; SQLite is prohibited")
    return url


def run_migrations_offline() -> None:
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True, dialect_opts={"paramstyle": "named"})
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = _url()
    connectable = async_engine_from_config(configuration, prefix="sqlalchemy.", poolclass=pool.NullPool)
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
