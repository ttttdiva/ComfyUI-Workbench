"""既存認証・Project scope・Image Runを使う画風探索HTTP境界。"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from generation_studio.security import reject_secret_or_path
from generation_studio.style_tuning import (
    ALGORITHM,
    ArtistCatalog,
    Phase,
    StyleTuningError,
    parse_catalog,
)
from generation_studio.style_tuning_catalog import workspace_artist_catalog
from generation_studio.style_tuning_service import StyleTuningService
from generation_studio.style_tuning_store import InMemoryStyleTuningStore, PostgresStyleTuningStore
from pydantic import BaseModel, ConfigDict, Field, model_validator

from apps.api.image_generation_contracts import ImageGenerationSemanticRequest
from apps.api.style_tuning_bridge import WorkbenchTuningBridge
from apps.api.variation_program_routes import _auth_call, _require_write, _scope_from_context

BASE = "/api/v1/style-tuning/sessions"
KEY = r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$"
PAIR = r"^stpair_[a-f0-9]{40}$"
BATCH = r"^stbatch_[a-f0-9]{40}$"


class TuningProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,159}$")
    name: str = Field(default="既定profile", min_length=1, max_length=120)
    prompt_set_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,159}$")

    @model_validator(mode="after")
    def safe(self) -> TuningProfile:
        reject_secret_or_path(self.name, "style_tuning.profile.name")
        return self


class TuningCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="NAI画風探索", min_length=1, max_length=120)
    catalog: ArtistCatalog
    image_request: ImageGenerationSemanticRequest
    idempotency_key: str = Field(pattern=KEY)
    atlas_import_id: str | None = Field(default=None, pattern=r"^atlas_[a-f0-9]{40}$")
    algorithm: str = Field(default=ALGORITHM, max_length=120)
    profile: TuningProfile = Field(default_factory=TuningProfile)
    base_prompts: list[str] = Field(default_factory=list, max_length=10)
    manual_pool: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    phase3_pool: list[str] = Field(default_factory=list, max_length=6)
    preset_name: str = Field(default="探索preset", min_length=1, max_length=120)

    @model_validator(mode="after")
    def safe(self) -> TuningCreate:
        reject_secret_or_path(self.title, "style_tuning.title")
        parse_catalog(self.catalog.model_dump(mode="json", by_alias=True))
        reject_secret_or_path(self.preset_name, "style_tuning.preset_name")
        for prompt in self.base_prompts:
            ImageGenerationSemanticRequest(prompt=prompt)
            if not prompt.strip():
                raise ValueError("base promptは空にできません。")
        if len(set(self.phase3_pool)) != len(self.phase3_pool) or set(self.phase3_pool) - {
            row.artist_id for row in self.catalog.candidates
        }:
            raise ValueError("第3段階poolはカタログ内の重複しない作家IDです。")
        if self.algorithm == ALGORITHM and (
            self.base_prompts
            or self.manual_pool
            or self.phase3_pool
            or self.profile != TuningProfile()
            or self.preset_name != "探索preset"
        ):
            raise ValueError("profile・複数prompt・手動poolには新しい探索算法を指定してください。")
        if self.image_request.image_model_selection_id is None:
            raise ValueError("具体的なImage Model選択が必要です。")
        if (
            self.image_request.assistant_artifact_id is not None
            or self.image_request.creation_artifact_pin is not None
        ):
            raise ValueError("画風探索は独立Runです。元Creationの所有pinを外してください。")
        if self.image_request.seed is not None and self.image_request.seed > (2**32 - 1):
            raise ValueError("NovelAIのSeed上限は4294967295です。")
        if self.image_request.accept_metered_generation:
            raise ValueError("課金同意は探索開始で保存せず、生成操作ごとに指定してください。")
        return self


class TuningOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_revision: int = Field(strict=True, ge=1)
    idempotency_key: str = Field(pattern=KEY)


class TuningNext(TuningOperation):
    action: Literal["next", "resume"] = "next"
    accept_metered_generation: bool = Field(default=False, strict=True)
    batch_size: int = Field(default=2, strict=True, ge=1, le=10)


class TuningSkip(TuningOperation):
    pair_id: str | None = Field(default=None, pattern=PAIR)
    batch_id: str | None = Field(default=None, pattern=BATCH)

    @model_validator(mode="after")
    def identity(self) -> TuningSkip:
        if (self.pair_id is None) == (self.batch_id is None):
            raise ValueError("pair_idまたはbatch_idの一方を指定してください。")
        return self


class TuningRate(TuningSkip):
    left: int | None = Field(default=None, strict=True, ge=1, le=5)
    right: int | None = Field(default=None, strict=True, ge=1, le=5)
    ratings: dict[str, Annotated[int, Field(strict=True, ge=1, le=5)] | None] | None = None

    @model_validator(mode="after")
    def valid_ratings(self) -> TuningRate:
        if self.pair_id is not None:
            if self.left is None or self.right is None or self.ratings is not None:
                raise ValueError("旧pairには左右の★1〜5が必要です。")
        elif self.left is not None or self.right is not None or self.ratings is None:
            raise ValueError("batchにはslotごとのratingsが必要です。")
        if self.ratings is not None and any(
            value is not None and (type(value) is not int or not 1 <= value <= 5)
            for value in self.ratings.values()
        ):
            raise ValueError("batch評価は★1〜5またはnullです。")
        return self


class TuningPhase(TuningOperation):
    phase: Phase


class TuningPresetSave(TuningOperation):
    name: str = Field(min_length=1, max_length=120)

    @model_validator(mode="after")
    def safe(self) -> TuningPresetSave:
        reject_secret_or_path(self.name, "style_tuning.preset.name")
        return self


class TuningFork(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idempotency_key: str = Field(pattern=KEY)
    title: str | None = Field(default=None, min_length=1, max_length=120)
    algorithm: str | None = Field(default=None, max_length=120)
    profile: TuningProfile | None = None
    catalog: ArtistCatalog | None = None
    atlas_import_id: str | None = Field(default=None, pattern=r"^atlas_[a-f0-9]{40}$")
    image_request: ImageGenerationSemanticRequest | None = None
    base_prompts: list[str] | None = Field(default=None, max_length=10)
    manual_pool: list[dict[str, Any]] | None = Field(default=None, max_length=100)
    phase3_pool: list[str] | None = Field(default=None, max_length=6)
    preset_name: str | None = Field(default=None, min_length=1, max_length=120)


def create_style_tuning_router(
    *,
    program_store: Any,
    auth_dependency: Any,
    prepare: Any,
    enqueue: Any,
    lookup: Any,
    selection: Any,
    project_job: Any,
    service: Any = None,
    tag_store: Any = None,
    atlas_imports: Any = None,
) -> APIRouter:
    router = APIRouter()
    if service is None:
        store = None
        if getattr(program_store, "is_fake", None) is True:
            store = InMemoryStyleTuningStore()
        elif getattr(program_store, "is_fake", None) is False:
            factory = getattr(program_store, "session_factory", None)
            if factory is not None:
                store = PostgresStyleTuningStore(factory)
        if store is not None:
            service = StyleTuningService(
                store,
                WorkbenchTuningBridge(
                    prepare=prepare,
                    enqueue=enqueue,
                    lookup=lookup,
                    selection=selection,
                    project_job=project_job,
                ),
                atlas_imports=atlas_imports,
            )

    async def scope(request: Request):
        return _scope_from_context(await _auth_call(auth_dependency, request))

    async def invoke(method: str, *args: Any):
        if service is None:
            raise HTTPException(
                503,
                detail={
                    "code": "tuning_store_unavailable",
                    "message": "画風探索のPostgreSQLが利用できません。",
                },
            )
        try:
            return await getattr(service, method)(*args)
        except StyleTuningError as exc:
            raise HTTPException(
                exc.status, detail={"code": exc.code, "message": str(exc), "retryable": False}
            ) from None
        except HTTPException:
            raise
        except (ValueError, TypeError):
            raise HTTPException(
                422,
                detail={
                    "code": "tuning_invalid",
                    "message": "保存された候補または生成設定を検証できません。",
                },
            ) from None
        except Exception as exc:
            raise HTTPException(
                503,
                detail={
                    "code": "tuning_unavailable",
                    "message": "画風探索を完了できません。状態を再読込してください。",
                    "retryable": False,
                },
            ) from exc

    scope_dep = Depends(scope)

    @router.get("/api/v1/style-tuning/catalog")
    async def catalog(current=scope_dep):
        try:
            return await workspace_artist_catalog(tag_store, current)
        except Exception as exc:
            raise HTTPException(
                503,
                detail={
                    "code": "tuning_catalog_unavailable",
                    "message": "既存作家辞書を読み込めません。",
                },
            ) from exc

    @router.get(BASE)
    async def list_sessions(current=scope_dep):
        return await invoke("list", current)

    @router.post(BASE, status_code=201)
    async def create(payload: TuningCreate, current=scope_dep):
        _require_write(current)
        return await invoke("create", current, payload)

    @router.get(BASE + "/{session_id}")
    async def get(session_id: str, current=scope_dep):
        return await invoke("get", current, session_id)

    @router.get(BASE + "/{session_id}/history")
    async def history(session_id: str, current=scope_dep):
        return await invoke("history", current, session_id)

    @router.post(BASE + "/{session_id}/next", status_code=202)
    async def next_pair(session_id: str, payload: TuningNext, current=scope_dep):
        _require_write(current)
        return await invoke("next", current, session_id, payload)

    @router.post(BASE + "/{session_id}/rate")
    async def rate(session_id: str, payload: TuningRate, current=scope_dep):
        _require_write(current)
        return await invoke("rate", current, session_id, payload)

    @router.post(BASE + "/{session_id}/skip")
    async def skip(session_id: str, payload: TuningSkip, current=scope_dep):
        _require_write(current)
        return await invoke("skip", current, session_id, payload)

    @router.post(BASE + "/{session_id}/undo")
    async def undo(session_id: str, payload: TuningOperation, current=scope_dep):
        _require_write(current)
        return await invoke("undo", current, session_id, payload)

    @router.post(BASE + "/{session_id}/phase")
    async def phase(session_id: str, payload: TuningPhase, current=scope_dep):
        _require_write(current)
        return await invoke("phase", current, session_id, payload)

    @router.post(BASE + "/{session_id}/fork", status_code=201)
    async def fork(session_id: str, payload: TuningFork, current=scope_dep):
        _require_write(current)
        return await invoke("fork", current, session_id, payload)

    @router.get(BASE + "/{session_id}/presets")
    async def presets(session_id: str, current=scope_dep):
        return await invoke("presets", current, session_id)

    @router.post(BASE + "/{session_id}/presets")
    async def save_preset(session_id: str, payload: TuningPresetSave, current=scope_dep):
        _require_write(current)
        return await invoke("save_preset", current, session_id, payload)

    return router
