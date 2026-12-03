"""Asset content 配信が Core hydrate や同期 sha256 で直列化されないことの回帰テスト。"""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from generation_studio.core import PostgresCoreStore
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.storage import CasStorage


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        role=MembershipRole.OWNER,
    )


def _put(storage: CasStorage, payload: bytes) -> tuple[str, str, Path]:
    checksum = hashlib.sha256(payload).hexdigest()
    key = storage.object_key(checksum)
    path = storage._path_for_key(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return key, checksum, path


def test_verify_cached_reuses_success_for_same_file_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    storage = CasStorage(tmp_path / "cas")
    key, checksum, _ = _put(storage, b"thumbnail-bytes")
    calls: list[str] = []
    original = storage.verify
    monkeypatch.setattr(storage, "verify", lambda k, c: calls.append(k) or original(k, c))

    assert storage.verify_cached(key, checksum) is True
    assert storage.verify_cached(key, checksum) is True
    assert calls == [key]
    # key が checksum と一致しない要求は hash せず拒否する。
    assert storage.verify_cached(key, "f" * 64) is False
    assert calls == [key]


def test_verify_cached_rechecks_changed_file_and_never_caches_failure(tmp_path: Path) -> None:
    storage = CasStorage(tmp_path / "cas")
    key, checksum, path = _put(storage, b"original-bytes")
    assert storage.verify_cached(key, checksum) is True

    path.write_bytes(b"tampered-bytes-with-other-size")
    assert storage.verify_cached(key, checksum) is False
    assert storage.verify_cached(key, checksum) is False

    # size が同じでも mtime が変われば再検証する。
    path.write_bytes(b"original-bytez")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert storage.verify_cached(key, checksum) is False


@pytest.mark.asyncio
async def test_postgres_get_asset_direct_skips_core_hydrate() -> None:
    session = MagicMock()
    session.scalar = AsyncMock(return_value=None)
    factory = MagicMock()
    factory.return_value.__aenter__ = AsyncMock(return_value=session)
    factory.return_value.__aexit__ = AsyncMock(return_value=False)
    store = PostgresCoreStore.__new__(PostgresCoreStore)
    store.session_factory = factory
    store._hydrate = AsyncMock()

    assert await store.get_asset_direct(_scope(), "ast_aaaaaaaaaaaa") is None
    store._hydrate.assert_not_awaited()
    session.scalar.assert_awaited_once()
    # 既存の get_asset は従来どおり hydrate してから同じ lookup を使う。
    assert await store.get_asset(_scope(), "ast_aaaaaaaaaaaa") is None
    store._hydrate.assert_awaited_once()


def test_content_route_uses_direct_lookup_and_verifies_off_the_event_loop() -> None:
    from apps.api.main import create_app

    payload = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00"
    app = create_app(scope=_scope())
    with TestClient(app) as client:
        uploaded = client.post("/api/v1/assets/upload", content=payload, headers={"Content-Type": "video/mp4"})
        assert uploaded.status_code == 201, uploaded.text
        route = uploaded.json()["content_url"]

        studio = app.state.studio
        loop_threads: list[int] = []
        verify_threads: list[int] = []
        lookup = studio.core_store.get_asset

        async def get_asset_direct(scope: ScopeContext, asset_id: str):
            loop_threads.append(threading.get_ident())
            return await lookup(scope, asset_id)

        studio.core_store.get_asset_direct = get_asset_direct
        original_verify = studio.storage.verify_cached

        def verify_cached(storage_key: str, checksum: str) -> bool:
            verify_threads.append(threading.get_ident())
            return original_verify(storage_key, checksum)

        studio.storage.verify_cached = verify_cached

        complete = client.get(route)
        partial = client.get(route, headers={"Range": "bytes=2-5"})

    assert complete.status_code == 200 and complete.content == payload
    assert partial.status_code == 206 and partial.content == payload[2:6]
    assert len(loop_threads) == 2 and len(verify_threads) == 2
    assert not set(verify_threads) & set(loop_threads)
