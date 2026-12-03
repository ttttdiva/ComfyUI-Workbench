"""Authenticated HTTP boundary for the workspace Tag Dictionary."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from generation_studio.domain import ScopeContext
from generation_studio.tag_dictionary import (
    MAX_IMPORT_BYTES,
    TagDictionaryAccessDenied,
    TagDictionaryError,
    TagDictionaryNotFound,
    TagDictionaryValidationError,
    TagEntryInput,
)
from pydantic import BaseModel, ConfigDict, Field

TAG_DICTIONARY_PATH = "/api/v1/tag-dictionary"
TagCategoryQuery = Literal["general", "character", "copyright", "artist", "meta", "style", "quality", "rating", "custom"]


class TagFavoriteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    favorite: bool


class TagImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: Literal["csv", "json"]
    content: str = Field(min_length=1, max_length=MAX_IMPORT_BYTES)


def _map_error(exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, TagDictionaryAccessDenied):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, TagDictionaryNotFound):
        return HTTPException(status_code=404, detail="tag not found")
    if isinstance(exc, (TagDictionaryValidationError, ValueError)):
        return HTTPException(status_code=422, detail=str(exc).splitlines()[0][:240])
    if isinstance(exc, TagDictionaryError):
        return HTTPException(status_code=503, detail="tag dictionary is unavailable")
    return HTTPException(status_code=503, detail="tag dictionary is unavailable")


def _entry(value: Any) -> dict[str, Any]:
    return value.model_dump(mode="json")


def create_tag_dictionary_router(store: Any, scope_dependency: Any) -> APIRouter:
    router = APIRouter(prefix=TAG_DICTIONARY_PATH, tags=["tag-dictionary"])

    def _store() -> Any:
        if store is None or not hasattr(store, "suggest"):
            raise HTTPException(status_code=503, detail="tag dictionary is unavailable")
        return store

    @router.get("/suggest")
    async def suggest(
        response: Response,
        q: str = Query(min_length=1, max_length=160),
        limit: int = Query(default=12, ge=1, le=50),
        category: TagCategoryQuery | None = None,
        scope: ScopeContext = Depends(scope_dependency),
    ) -> dict[str, Any]:
        try:
            items = await _store().suggest(scope, q, limit=limit, category=category)
        except Exception as exc:
            raise _map_error(exc) from exc
        response.headers["Cache-Control"] = "no-store"
        return {"items": [_entry(item) for item in items]}

    @router.get("/related")
    async def related(
        response: Response,
        tags: list[str] = Query(min_length=1, max_length=64),
        limit: int = Query(default=12, ge=1, le=50),
        scope: ScopeContext = Depends(scope_dependency),
    ) -> dict[str, Any]:
        try:
            items = await _store().related(scope, tags, limit=limit)
        except Exception as exc:
            raise _map_error(exc) from exc
        response.headers["Cache-Control"] = "no-store"
        return {"items": [_entry(item) for item in items]}

    @router.get("/entries")
    async def list_entries(
        q: str = Query(default="", max_length=160),
        category: TagCategoryQuery | None = None,
        favorite: bool | None = None,
        source: Literal["builtin", "custom", "imported"] | None = None,
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0, le=1_000_000),
        scope: ScopeContext = Depends(scope_dependency),
    ) -> dict[str, Any]:
        try:
            items, total = await _store().list_entries(scope, query=q, category=category, favorite=favorite, source=source, limit=limit, offset=offset)
        except Exception as exc:
            raise _map_error(exc) from exc
        return {"items": [_entry(item) for item in items], "total": total}

    @router.put("/entries/{name}")
    async def upsert_entry(name: str, payload: TagEntryInput, scope: ScopeContext = Depends(scope_dependency)) -> dict[str, Any]:
        try:
            return _entry(await _store().upsert(scope, name, payload))
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.post("/entries/{name}/favorite")
    async def set_favorite(name: str, payload: TagFavoriteRequest, scope: ScopeContext = Depends(scope_dependency)) -> dict[str, Any]:
        try:
            return _entry(await _store().set_favorite(scope, name, payload.favorite))
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.delete("/entries/{name}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_entry(name: str, scope: ScopeContext = Depends(scope_dependency)) -> Response:
        try:
            await _store().delete(scope, name)
        except Exception as exc:
            raise _map_error(exc) from exc
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.post("/import")
    async def import_entries(payload: TagImportRequest, scope: ScopeContext = Depends(scope_dependency)) -> dict[str, Any]:
        try:
            result = await _store().import_entries(scope, payload.content, payload.format)
        except Exception as exc:
            raise _map_error(exc) from exc
        return result.as_payload()

    return router


__all__ = ["TAG_DICTIONARY_PATH", "create_tag_dictionary_router"]
