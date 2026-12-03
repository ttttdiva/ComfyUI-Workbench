"""Execute the shipped triplet predicate against loopback PostgreSQL.

The connection comes from the environment or the local launcher config.
Passwords and row bodies are never written to assertions or stdout.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import asyncpg
import pytest

ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "db" / "migrations" / "versions" / "0066_moss_caption_result_triplet.py"

# Labels are the only values the test reports. Documents stay in the query.
CASES = (
    ("valid", '{"long":"a","medium":"b","short":"c"}', True),
    ("empty_object", "{}", False),
    ("missing1", '{"medium":"b","short":"c"}', False),
    ("missing2", '{"short":"c"}', False),
    ("extra_key", '{"long":"a","medium":"b","short":"c","extra":"x"}', False),
    ("empty_string", '{"long":"","medium":"b","short":"c"}', False),
    ("json_null_key", '{"long":null,"medium":"b","short":"c"}', False),
    ("json_null_doc", "null", False),
    ("array", '["long","medium","short"]', False),
    ("number_value", '{"long":1,"medium":"b","short":"c"}', False),
    ("bool_value", '{"long":true,"medium":"b","short":"c"}', False),
    ("top_string", '"hello"', False),
    ("top_number", "1", False),
    ("sql_null", None, True),
)


def _load_migration(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_expression() -> str:
    current = _load_migration(
        ROOT / "db" / "migrations" / "versions" / "0065_moss_caption_jobs.py",
        "moss_caption_triplet_0065",
    )
    follow = _load_migration(MIGRATION, "moss_caption_triplet_0066")
    assert current.RESULT_TRIPLET_CHECK_SQL == follow.RESULT_TRIPLET_CHECK_SQL
    assert "jsonb_typeof(result_json->'long') = 'string'" not in follow.RESULT_TRIPLET_CHECK_SQL
    return follow.RESULT_TRIPLET_CHECK_SQL


def _main_checkout() -> Path | None:
    git = ROOT / ".git"
    if not git.is_file():
        return None
    for line in git.read_text(encoding="utf-8").splitlines():
        if line.startswith("gitdir:"):
            gitdir = Path(line.split(":", 1)[1].strip())
            # <checkout>/.git/worktrees/<name>
            return gitdir.parents[2]
    return None


def _loopback_endpoint() -> dict[str, object] | None:
    env_url = os.environ.get("GENERATION_STUDIO_DATABASE_URL", "").strip()
    if env_url:
        parsed = urlparse(env_url.replace("postgresql+asyncpg://", "postgresql://", 1))
        if parsed.hostname not in {"127.0.0.1", "localhost"}:
            pytest.fail("triplet predicate test refuses a non-loopback database")
        return {
            "host": parsed.hostname,
            "port": parsed.port or 5432,
            "user": parsed.username,
            "password": parsed.password,
            "database": (parsed.path or "/").lstrip("/"),
        }
    candidates = [ROOT / "runtime" / "generation-studio" / "config.json"]
    main = _main_checkout()
    if main is not None:
        candidates.append(main / "runtime" / "generation-studio" / "config.json")
    for path in candidates:
        if not path.is_file():
            continue
        database = json.loads(path.read_text(encoding="utf-8"))["database"]
        if database["host"] not in {"127.0.0.1", "localhost"}:
            pytest.fail("triplet predicate test refuses a non-loopback database")
        return {
            "host": database["host"],
            "port": int(database["port"]),
            "user": database["user"],
            "password": database["password"],
            "database": database["name"],
        }
    return None


async def _probe(endpoint: dict[str, object], expression: str) -> list[str]:
    conn = await asyncpg.connect(
        host=endpoint["host"],
        port=endpoint["port"],
        user=endpoint["user"],
        password=endpoint["password"],
        database=endpoint["database"],
        timeout=10,
        server_settings={"statement_timeout": "10s", "lock_timeout": "1s"},
    )
    failures: list[str] = []
    try:
        async with conn.transaction():
            await conn.execute(
                f"""
                CREATE TEMP TABLE moss_triplet_predicate_probe (
                  result_json jsonb,
                  CONSTRAINT ck_moss_caption_items_result_triplet CHECK ({expression})
                ) ON COMMIT DROP
                """
            )
            for label, document, accepted in CASES:
                select_value = await conn.fetchval(
                    f"SELECT ({expression}) FROM (SELECT $1::jsonb AS result_json) sample",
                    document,
                )
                if bool(select_value) is not accepted:
                    failures.append(f"select {label}")
                try:
                    async with conn.transaction():
                        await conn.execute(
                            "INSERT INTO moss_triplet_predicate_probe(result_json) VALUES ($1::jsonb)",
                            document,
                        )
                    inserted = True
                except asyncpg.CheckViolationError:
                    inserted = False
                if inserted is not accepted:
                    failures.append(f"check {label}")
            persisted = await conn.fetchval("SELECT to_regclass('public.moss_triplet_predicate_probe') IS NOT NULL")
            if persisted:
                failures.append("persistent probe table")
            raise asyncpg.InterfaceError("force rollback")
    except asyncpg.InterfaceError as exc:
        if "force rollback" not in str(exc):
            raise
    finally:
        await conn.close()
    return failures


def test_shipped_triplet_predicate_accepts_only_complete_triplets() -> None:
    endpoint = _loopback_endpoint()
    if endpoint is None:
        pytest.skip("loopback Generation Studio database config is absent")
    expression = _load_expression()
    failures = asyncio.run(_probe(endpoint, expression))
    assert failures == []
