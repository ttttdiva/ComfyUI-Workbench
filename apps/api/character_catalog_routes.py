"""既存の認証とProject scopeで作品キャラ選択を公開する。"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from generation_studio.character_catalog import (
    CatalogError,
    CharacterCatalogService,
    require_catalog_write,
)
from generation_studio.domain import ScopeContext
from pydantic import BaseModel, ConfigDict, Field, StrictBool


class FavoriteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    favorite: StrictBool


class ComponentizeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    work_id: str = Field(min_length=1, max_length=80)
    expected_project_id: str = Field(pattern=r"^prj_[A-Za-z0-9_-]+$", max_length=80)
    idempotency_key: str = Field(min_length=8, max_length=256)


class ImportPreviewInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["candidate_json", "legacy_export"]
    content: str = Field(min_length=1, max_length=2 * 1024 * 1024)


class ImportCommitInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    selected_candidate_ids: list[str] = Field(min_length=1, max_length=5000)
    idempotency_key: str = Field(min_length=8, max_length=256)


def create_character_catalog_router(
    store: Any, component_store: Any, scope_dependency: Any
) -> APIRouter:
    router = APIRouter(prefix="/api/v1/character-catalog", tags=["character-catalog"])
    service = CharacterCatalogService(store, component_store)
    scope_dep = Depends(scope_dependency)

    async def invoke(method: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            if not callable(method):
                raise HTTPException(503, "キャラクターカタログを利用できません。")
            return await method(*args, **kwargs)
        except HTTPException:
            raise
        except CatalogError as exc:
            raise HTTPException(exc.status_code, {"code": exc.code, "message": str(exc)}) from exc
        except Exception as exc:
            # DB例外、provider情報やファイルパスは公開しない。
            raise HTTPException(
                503, "キャラクターカタログの処理に失敗しました。再読込してください。"
            ) from exc

    @router.get("/works")
    async def works(scope: ScopeContext = scope_dep) -> Any:
        return await invoke(getattr(store, "list_works", None), scope)

    @router.get("/characters")
    async def characters(
        q: str = Query(default="", max_length=160),
        work_id: str | None = Query(default=None, max_length=80),
        favorite: bool | None = None,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0, le=1_000_000),
        scope: ScopeContext = scope_dep,
    ) -> Any:
        return await invoke(
            getattr(store, "list_characters", None),
            scope,
            query=q,
            work_id=work_id,
            favorite=favorite,
            limit=limit,
            offset=offset,
        )

    @router.post("/characters/{character_id}/favorite")
    async def favorite(
        character_id: str, payload: FavoriteInput, scope: ScopeContext = scope_dep
    ) -> Any:
        return await invoke(
            getattr(store, "set_favorite", None), scope, character_id, payload.favorite
        )

    @router.post("/characters/{character_id}/componentize")
    async def componentize(
        character_id: str, payload: ComponentizeInput, scope: ScopeContext = scope_dep
    ) -> Any:
        from apps.api.variation_program_routes import _canonical_component_response

        result = await invoke(
            service.componentize,
            scope,
            character_id,
            payload.work_id,
            payload.idempotency_key,
            payload.expected_project_id,
        )
        return _canonical_component_response(result)

    @router.post("/imports/preview")
    async def preview(payload: ImportPreviewInput, scope: ScopeContext = scope_dep) -> Any:
        return await invoke(service.preview_import, scope, payload.content, payload.format)

    @router.post("/imports/{preview_id}/commit")
    async def commit(
        preview_id: str, payload: ImportCommitInput, scope: ScopeContext = scope_dep
    ) -> Any:
        try:
            require_catalog_write(scope)
        except CatalogError as exc:
            raise HTTPException(exc.status_code, {"code": exc.code, "message": str(exc)}) from exc
        return await invoke(
            getattr(store, "commit_import", None),
            scope,
            preview_id,
            payload.checksum,
            payload.selected_candidate_ids,
            payload.idempotency_key,
        )

    return router
