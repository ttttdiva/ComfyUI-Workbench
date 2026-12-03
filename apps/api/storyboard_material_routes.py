"""Storyboard 素材抽選のHTTP境界。

既存 ``variation_program_store`` をread-onlyで呼び出すだけの薄いrouteであり、
新しい素材DB、prompt engine、Run/Queueは作らない。抽選結果は呼び出し側が
既存Sequenceのprovenanceへ保存し、再開時も同じenvelopeを利用する。
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from generation_studio.character_catalog import CatalogError
from generation_studio.domain import ScopeContext
from generation_studio.storyboard_character_pin import draw_with_character_pin
from generation_studio.storyboard_material_source_preset import (
    MaterialSourcePresetAccessDenied,
    MaterialSourcePresetNotFound,
)
from generation_studio.storyboard_materials import (
    MaterialSourcePresetReference,
    StoryboardMaterialSelection,
    StoryboardMaterialStoreUnavailable,
    StoryboardMaterialUnavailable,
    draw_storyboard_materials,
)
from generation_studio.variation_program_postgres import PromptProgramNotFound
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

STORYBOARD_MATERIALS_PATH = "/api/v1/storyboard-materials"
STORYBOARD_MATERIAL_DRAW_PATH = f"{STORYBOARD_MATERIALS_PATH}/random"


class CharacterReference(BaseModel):
    """既存component/revisionまたはCharacter CatalogのID。名前は受け付けない。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    component_id: str | None = Field(default=None, min_length=1, max_length=200)
    component_revision_id: str | None = Field(default=None, min_length=1, max_length=200)
    character_catalog_id: str | None = Field(default=None, min_length=1, max_length=200)

    @model_validator(mode="after")
    def require_id(self):
        if not any((self.component_id, self.component_revision_id, self.character_catalog_id)):
            raise ValueError("character reference requires an ID")
        return self


class StoryboardMaterialDrawRequest(BaseModel):
    """抽選の相関IDだけを受け取るwire DTO。

    抽選seed・重み・新しいユーザー向け生成設定はHTTP契約に含めない。
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    story_id: str | None = Field(default=None, min_length=1, max_length=176)
    character: CharacterReference | None = None
    source_preset: MaterialSourcePresetReference | None = None

    @field_validator("story_id")
    @classmethod
    def story_id_is_safe(cls, value: str | None) -> str | None:
        if value is not None and any(ord(char) < 32 or ord(char) == 127 for char in value):
            raise ValueError("story_id contains control characters")
        return value


def _scope_from_context(value: Any) -> ScopeContext:
    value = getattr(value, "scope", value)
    if isinstance(value, ScopeContext):
        return value
    try:
        return ScopeContext.model_validate(value)
    except Exception as exc:  # pragma: no cover - defensive auth boundary
        raise HTTPException(status_code=401, detail="authentication required") from exc


async def _auth_call(dependency: Callable[..., Any], request: Request) -> Any:
    try:
        result = dependency(request)
    except TypeError:
        result = dependency()
    return await result if inspect.isawaitable(result) else result


def _error(code: str, message: str, status_code: int, *, role_id: str | None = None) -> HTTPException:
    detail: dict[str, Any] = {"code": code, "message": message, "retryable": status_code >= 500}
    if role_id:
        detail["role_id"] = role_id
    return HTTPException(status_code=status_code, detail=detail)


def create_storyboard_material_router(
    store: Any,
    auth_dependency: Callable[..., Any],
    *,
    prefix: str = "",
    catalog_store: Any = None,
) -> APIRouter:
    """既存Variation storeを用いるStoryboard素材抽選routerを作る。

    AppStateへのmountは ``apps.api.main`` のownerが行う。route factory自身は
    storeを変更せず、単発storyの素材抽選結果を返すだけである。
    """

    router = APIRouter(prefix=prefix)

    async def require_scope(request: Request) -> ScopeContext:
        return _scope_from_context(await _auth_call(auth_dependency, request))

    @router.post(STORYBOARD_MATERIAL_DRAW_PATH, response_model=StoryboardMaterialSelection)
    async def draw_materials(
        payload: StoryboardMaterialDrawRequest,
        scope: ScopeContext = Depends(require_scope),  # noqa: B008
    ) -> StoryboardMaterialSelection:
        try:
            if payload.source_preset:
                from generation_studio.storyboard_material_source_preset import draw_with_source_preset

                result = draw_with_source_preset(
                    store,
                    scope,
                    source_preset=payload.source_preset,
                    character_pin=payload.character,
                    catalog_store=catalog_store,
                    story_id=payload.story_id,
                )
            elif payload.character:
                result = draw_with_character_pin(
                    store,
                    scope,
                    story_id=payload.story_id,
                    catalog_store=catalog_store,
                    **payload.character.model_dump(),
                )
            else:
                result = draw_storyboard_materials(store, scope, story_id=payload.story_id)
            return await result if inspect.isawaitable(result) else result
        except MaterialSourcePresetNotFound as exc:
            raise _error("storyboard_material_source_preset_not_found", str(exc), 404) from exc
        except MaterialSourcePresetAccessDenied as exc:
            raise _error("storyboard_material_source_preset_access_denied", str(exc), 403) from exc
        except StoryboardMaterialUnavailable as exc:
            raise _error("storyboard_materials_unavailable", str(exc), 409, role_id=exc.role_id) from exc
        except StoryboardMaterialStoreUnavailable as exc:
            raise _error("storyboard_materials_not_configured", str(exc), 503) from exc
        except (CatalogError, PromptProgramNotFound) as exc:
            raise _error("storyboard_character_not_found", "Character reference not found or ambiguous", 404) from exc

    return router


__all__ = [
    "CharacterReference",
    "STORYBOARD_MATERIALS_PATH",
    "STORYBOARD_MATERIAL_DRAW_PATH",
    "StoryboardMaterialDrawRequest",
    "create_storyboard_material_router",
]
