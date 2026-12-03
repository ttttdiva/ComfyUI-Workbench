"""素材画像をスコープ付きメタデータと CAS から解決する。"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping
from typing import Any

from .domain import ScopeContext


def create_material_asset_resolver(run_store: Any, storage: Any):
    """API と worker が共有する素材画像 resolver を作る。"""
    async def resolve_material_asset(
        scope: ScopeContext,
        asset_id: str,
        checksum: str,
        *,
        include_bytes: bool = False,
    ) -> dict[str, Any]:
        """スコープ付き Run メタデータと CAS から素材画像を解決する。"""

        metadata = await run_store.resolve_asset_metadata(scope, asset_id)

        def _meta(name: str, default: Any = None) -> Any:
            if isinstance(metadata, Mapping):
                return metadata.get(name, default)
            return getattr(metadata, name, default)

        workspace = _meta("workspace_id")
        project = _meta("project_id")
        resolved_id = _meta("asset_id")
        resolved_checksum = _meta("checksum")
        mime_type = str(_meta("mime_type", "") or "").lower().strip()
        storage_key = _meta("storage_key")
        if (
            workspace != scope.workspace_id
            or project != scope.project_id
            or resolved_id != asset_id
            or resolved_checksum != checksum
            or mime_type not in {"image/png", "image/jpeg", "image/webp"}
            or not isinstance(storage_key, str)
            or not storage_key
        ):
            raise ValueError("material reference asset is outside the current scope")
        byte_size = _meta("byte_size")
        if isinstance(byte_size, bool) or not isinstance(byte_size, int) or byte_size < 1 or byte_size > 8 * 1024 * 1024:
            raise ValueError("material reference asset exceeds the image limit")
        if not await asyncio.to_thread(storage.verify, storage_key, checksum):
            raise ValueError("material reference asset checksum verification failed")
        result: dict[str, Any] = {
            "asset_id": asset_id,
            "checksum": checksum,
            "mime_type": mime_type,
        }
        if include_bytes:
            try:
                with storage.open(storage_key) as handle:
                    image_bytes = await asyncio.to_thread(handle.read, 8 * 1024 * 1024 + 1)
            except (OSError, ValueError) as exc:
                raise ValueError("material reference asset could not be read") from exc
            if len(image_bytes) > 8 * 1024 * 1024 or len(image_bytes) != byte_size:
                raise ValueError("material reference asset exceeds the image limit")
            if hashlib.sha256(image_bytes).hexdigest() != checksum:
                raise ValueError("material reference asset checksum verification failed")
            result["image_bytes"] = image_bytes
        return result

    return resolve_material_asset
