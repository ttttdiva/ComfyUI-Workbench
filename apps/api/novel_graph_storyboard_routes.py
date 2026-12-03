"""任意の86連携を既存認証・scope・Sequence保存に接続する。"""

from __future__ import annotations

import inspect
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException
from generation_studio.domain import ScopeContext
from generation_studio.novel_graph_storyboard import NovelGraphError, NovelGraphStale, NovelGraphUnavailable
from pydantic import BaseModel, ConfigDict, Field


class NovelGraphSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    work_id: str = Field(min_length=1, max_length=200)
    episode_ids: list[str] = Field(min_length=1, max_length=128)


class NovelGraphImport(NovelGraphSelection):
    expected_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    image_model_selection_id: str = Field(min_length=1, max_length=200)
    operation_idempotency_key: str = Field(min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


def create_novel_graph_storyboard_router(
    client_dependency: Callable[..., Any], scope_dependency: Callable[..., Any], import_callback: Callable[..., Any] | None,
) -> APIRouter:
    """clientはサーバー設定由来。callbackはscope内の既存Sequenceとprovenanceを同一保存する。"""
    router = APIRouter(prefix="/api/v1/novel-graph/storyboard", tags=["novel-graph-storyboard"])

    async def fetch(client: Any, payload: NovelGraphSelection, expected: str | None = None) -> Any:
        if client is None:
            raise HTTPException(503, detail={"code": "novel_graph_not_configured", "message": "86連携が設定されていません。"})
        try:
            return await client.preview(payload.work_id, payload.episode_ids, expected_sha256=expected)
        except NovelGraphStale as exc:
            raise HTTPException(409, detail={"code": "novel_graph_stale", "message": str(exc)}) from exc
        except NovelGraphUnavailable as exc:
            raise HTTPException(503, detail={"code": "novel_graph_unavailable", "message": str(exc)}) from exc
        except NovelGraphError as exc:
            raise HTTPException(422, detail={"code": "novel_graph_invalid_selection", "message": str(exc)}) from exc

    @router.post("/preview")
    async def preview(payload: NovelGraphSelection, scope: ScopeContext = Depends(scope_dependency), client: Any = Depends(client_dependency)) -> Any:
        return await fetch(client, payload)

    @router.post("/import", status_code=201)
    async def import_storyboard(payload: NovelGraphImport, scope: ScopeContext = Depends(scope_dependency), client: Any = Depends(client_dependency)) -> Any:
        if not scope.can_write() or not scope.project_id:
            raise HTTPException(403, detail="project write access is required")
        if import_callback is None:
            raise HTTPException(503, detail={"code": "novel_graph_import_unavailable", "message": "Storyboard保存先が設定されていません。"})
        result = await fetch(client, payload, payload.expected_sha256)
        # provenanceを含むサーバー取得結果を渡し、クライアントからの偽造を防ぐ。
        saved = import_callback(scope, result, payload.image_model_selection_id, payload.operation_idempotency_key)
        return await saved if inspect.isawaitable(saved) else saved

    return router
