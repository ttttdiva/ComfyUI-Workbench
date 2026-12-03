"""認証Project scopeを保持するBooru Atlas明示取込API。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from generation_studio.style_tuning import StyleTuningError
from generation_studio.style_tuning_atlas import AtlasImportService
from pydantic import BaseModel, ConfigDict, Field

from apps.api.variation_program_routes import _auth_call, _require_write, _scope_from_context

BASE = "/api/v1/style-tuning/atlas/imports"


class AtlasStart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idempotency_key: str = Field(strict=True, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


def create_style_tuning_atlas_router(
    *,
    auth_dependency: Any,
    cache_root: Path | str = ".runtime/style-tuning-atlas",
    transport: Any = None,
    service: Any = None,
) -> APIRouter:
    service = service or AtlasImportService(cache_root, transport=transport)

    @asynccontextmanager
    async def lifespan(_: Any):
        try:
            yield
        finally:
            await service.close()

    router = APIRouter(lifespan=lifespan)

    async def scope(request: Request):
        return _scope_from_context(await _auth_call(auth_dependency, request))

    async def invoke(method: str, *args: Any):
        try:
            return await getattr(service, method)(*args)
        except StyleTuningError as exc:
            raise HTTPException(
                exc.status, detail={"code": exc.code, "message": str(exc), "retryable": False}
            ) from None
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001 -- 外部データと内部pathを公開しないHTTP境界
            raise HTTPException(
                503,
                detail={"code": "atlas_unavailable", "message": "公開データ取込を利用できません。"},
            ) from None

    scope_dependency = Depends(scope)

    @router.post(BASE, status_code=202)
    async def start(payload: AtlasStart, current=scope_dependency):
        _require_write(current)
        return await invoke("start", current, payload.idempotency_key)

    @router.get(BASE + "/{import_id}")
    async def status(import_id: str, current=scope_dependency):
        return await invoke("get", current, import_id)

    @router.post(BASE + "/{import_id}/cancel")
    async def cancel(import_id: str, current=scope_dependency):
        _require_write(current)
        return await invoke("cancel", current, import_id)

    @router.get(BASE + "/{import_id}/catalog")
    async def catalog(import_id: str, current=scope_dependency):
        return await invoke("catalog", current, import_id)

    return router
