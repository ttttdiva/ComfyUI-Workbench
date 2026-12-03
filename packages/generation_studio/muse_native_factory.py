"""73 の明示設定から Muse native provider を構築する。"""
from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from .muse_native_client import MuseNativeClient
from .muse_native_config import NativeMuseAuthSupplier, NativeMuseConfigMissing
from .muse_native_provider import MuseNativeProvider


class _ClientAdapter:
    def __init__(self, client):
        self.client = client

    async def start_session(self, auth, *, title):
        return await self.client.create_session(auth, title=title)

    async def history(self, auth, session_id, *, limit):
        return await self.client.history(auth, session_id, limit=limit)

    async def send(self, auth, session_id, text):
        return await self.client.send(auth, session_id, text)


class _ConfiguredProvider(MuseNativeProvider):
    def __init__(self, client, supplier, available):
        super().__init__(client, supplier)
        self._available = available

    def is_available(self):
        return self._available


def _missing_auth():
    raise NativeMuseConfigMissing("native Muse configuration is missing or invalid")


def create_native_muse_provider(*, environ: Mapping[str, str] | None = None, repo_root: Path | None = None, client=None):
    env = os.environ if environ is None else environ
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    supplier = _missing_auth
    available = False
    try:
        supplier = NativeMuseAuthSupplier(
            root, cookie_file=env.get("GENERATION_STUDIO_MUSE_NATIVE_COOKIE_FILE", ""),
            node_id=env.get("GENERATION_STUDIO_MUSE_NATIVE_NODE_ID", ""),
            vm_id=env.get("GENERATION_STUDIO_MUSE_NATIVE_VM_ID") or None,
        )
        supplier()
        available = True
    except NativeMuseConfigMissing:
        pass
    return _ConfiguredProvider(_ClientAdapter(client if client is not None else MuseNativeClient()), supplier, available)
