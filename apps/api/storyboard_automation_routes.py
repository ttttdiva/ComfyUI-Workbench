"""Storyboard automationの薄いHTTP境界。

認証・scope・write policyは既存Sequence routerから注入し、ここでは新しい
認証やqueueを作らない。評価/PostProcessの実装は既存serviceへ注入されたhookを使う。
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

from apps.api.storyboard_material_routes import CharacterReference
from generation_studio.storyboard_character_pin import draw_with_character_pin
from generation_studio.character_catalog import CatalogError
from generation_studio.variation_program_postgres import PromptProgramNotFound

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from generation_studio.storyboard_automation import (
    StoryboardAutomationConflict,
    StoryboardAutomationError,
    StoryboardAutomationInvalidSavedRequest,
    StoryboardAutomationNotFound,
    StoryboardAutomationRequest,
    StoryboardAutomationService,
    StoryboardAutomationUnavailable,
)
from generation_studio.storyboard_automation_runtime import (
    StoryboardImageReviewer,
    StoryboardPostprocessor,
)
from generation_studio.storyboard_materials import (
    MaterialSourcePresetReference,
    StoryboardMaterialResolutionError,
    StoryboardMaterialStoreUnavailable,
    StoryboardMaterialUnavailable,
    draw_storyboard_materials,
    planner_material_selection_payload,
    pose_party_size_and_template,
    resolve_pose_revision_for_selection,
)
from generation_studio.storyboard_material_source_preset import (
    MaterialSourcePresetAccessDenied,
    MaterialSourcePresetNotFound,
)
from pydantic import BaseModel, ConfigDict, Field, model_validator


class StoryboardAutomationStartBody(BaseModel):
    """Sequence ID以外のautomation設定。"""

    model_config = ConfigDict(extra="forbid")

    operation_idempotency_key: str = Field(
        min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$"
    )
    revision: int | None = Field(default=None, ge=1)
    seed: int | None = None
    image_model_selection_id: str | None = Field(default=None, max_length=200)
    generation_settings: dict[str, Any] = Field(default_factory=dict)
    input_asset_ids: tuple[str, ...] = Field(default=(), max_length=3)
    variables: dict[str, Any] = Field(default_factory=dict)
    material_selection: dict[str, Any] | None = None
    character: CharacterReference | None = None
    source_preset: MaterialSourcePresetReference | None = None
    planner_direction: str | None = Field(default=None, max_length=2_000)
    planner_scene_count: int | None = Field(default=None, ge=1, le=128)
    planner_context: dict[str, Any] = Field(default_factory=dict)
    planner_provider_id: str | None = Field(default=None, max_length=64)
    planner_model_id: str | None = Field(default=None, max_length=128)
    planner_external_egress_approved: bool = False
    proposal: dict[str, Any] | None = None
    review_enabled: bool = False
    review_provider_id: str | None = Field(default=None, max_length=64)
    review_model_id: str | None = Field(default=None, max_length=128)
    review_criteria: str | None = Field(default=None, max_length=4_000)
    max_retries: int = Field(default=0, ge=0, le=4)
    postprocess_enabled: bool = False
    postprocess_stages: tuple[dict[str, Any], ...] | None = Field(default=None, max_length=2)
    postprocess_retry_failed: bool = False
    schedule_enabled: bool = False
    schedule_interval_seconds: int | None = Field(default=None, ge=60, le=31_536_000)

    @classmethod
    def _normalize_materials(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source in ("materials", "variation_values", "variation_inputs", "four_values"):
            if source in data and "material_selection" not in data:
                data["material_selection"] = data[source]
            data.pop(source, None)
        return data

    # Pydantic v2 accepts a plain mapping here; the core request performs the
    # strict material-role validation and rejects unknown roles before persistence.
    _normalize_materials = model_validator(mode="before")(_normalize_materials)


class StoryboardAutomationResumeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_idempotency_key: str | None = Field(
        default=None, min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$"
    )
    planning_job_id: str | None = Field(default=None, pattern=r"^pgj_[A-Za-z0-9_-]{8,160}$")


class StoryboardAutomationScheduleBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_idempotency_key: str = Field(
        min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$"
    )
    enabled: bool = False
    interval_seconds: int | None = Field(default=None, ge=60, le=31_536_000)
    planner_provider_id: str | None = Field(default=None, max_length=64)
    planner_model_id: str | None = Field(default=None, max_length=128)
    planner_external_egress_approved: bool | None = None
    planner_scene_count: int | None = Field(default=None, ge=1, le=128)
    image_model_selection_id: str | None = Field(default=None, max_length=200)


def _public(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _public(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_public(child) for child in value]
    return value


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _normalize_material_wire(value: Any) -> tuple[dict[str, Any], int | None, dict[str, Any] | None] | None:
    """受け取ったrandom API envelopeをplanner用素材DTOへ縮約する。"""

    if not isinstance(value, Mapping) or not isinstance(value.get("materials"), Mapping):
        return None
    payload = planner_material_selection_payload(value)
    raw_seed = value.get("selection_seed")
    seed = int(raw_seed) if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None
    raw_materials = value.get("materials") or {}
    provenance = {
        "contract_version": value.get("contract_version"),
        "story_id": value.get("story_id"),
        "selection_seed": seed,
        "materials": {
            str(role): {
                key: ref.get(key)
                for key in ("component_id", "component_revision_id", "revision", "label", "checksum")
                if isinstance(ref, Mapping) and ref.get(key) is not None
            }
            for role, ref in raw_materials.items()
            if isinstance(ref, Mapping)
        },
    }
    return payload, seed, provenance


async def _enrich_pose_planner_payload(request: Request, scope: Any, payload: dict[str, Any]) -> dict[str, Any]:
    pose = payload.get("pose")
    if not isinstance(pose, Mapping) or pose.get("template"):
        return payload
    studio = _studio_state(request)
    store = getattr(studio, "variation_program_store", None)
    if not _configured_store(store) or scope is None:
        return payload
    pose_revision = await resolve_pose_revision_for_selection(store, scope, {"pose": pose})
    if pose_revision is None:
        return payload
    party_size, template = pose_party_size_and_template(pose_revision)
    enriched_pose = dict(pose)
    enriched_pose["party_size"] = party_size
    enriched_pose["template"] = template
    return {**payload, "pose": enriched_pose}


async def _draw_material_selection(
    request: Request,
    scope: Any,
    story_id: str,
    character: CharacterReference | None = None,
    source_preset: MaterialSourcePresetReference | None = None,
    planner_direction: str | None = None,
) -> tuple[dict[str, Any], int, dict[str, Any]]:
    """既存Variation候補から一度だけ素材を引き、planner DTOへ写像する。"""

    studio = _studio_state(request)
    store = getattr(studio, "variation_program_store", None)
    if not _configured_store(store) or scope is None:
        raise StoryboardAutomationUnavailable(
            "Storyboard material selection store is not configured"
        )
    try:
        if source_preset:
            from generation_studio.storyboard_material_source_preset import draw_with_source_preset

            selection = await _maybe(
                draw_with_source_preset(
                    store,
                    scope,
                    source_preset=source_preset,
                    character_pin=character,
                    catalog_store=getattr(studio, "character_catalog_store", None),
                    preset_store=getattr(studio, "preset_store", None),
                    story_id=story_id,
                    planner_direction=planner_direction,
                )
            )
        elif character:
            selection = await _maybe(
                draw_with_character_pin(
                    store,
                    scope,
                    story_id=story_id,
                    catalog_store=getattr(studio, "character_catalog_store", None),
                    planner_direction=planner_direction,
                    **character.model_dump(),
                )
            )
        else:
            selection = await _maybe(
                draw_storyboard_materials(
                    store, scope, story_id=story_id, planner_direction=planner_direction
                )
            )
    except StoryboardMaterialResolutionError:
        raise
    except (StoryboardMaterialStoreUnavailable, StoryboardMaterialUnavailable) as exc:
        raise StoryboardAutomationUnavailable("Storyboard material store is not configured") from exc
    pose_revision = await resolve_pose_revision_for_selection(store, scope, selection)
    payload = planner_material_selection_payload(selection, pose_revision=pose_revision)
    # plannerへ渡すのはidentity/label/revisionだけ。checksumやroleごとの
    # source envelopeは、後のLibrary照合用にboundedなprovenanceとして保持する。
    provenance = {
        "contract_version": selection.contract_version,
        "story_id": selection.story_id,
        "selection_seed": selection.selection_seed,
        "materials": {
            str(role): {
                "component_id": ref.component_id,
                "component_revision_id": ref.component_revision_id,
                "revision": ref.revision,
                "label": ref.label,
                "checksum": ref.checksum,
            }
            for role, ref in selection.materials.items()
        },
    }
    if source_preset is not None:
        provenance["source_preset_reference"] = source_preset.model_dump(mode="json", exclude_none=True)
    return payload, int(selection.selection_seed), provenance


def _error_response(exc: Exception) -> HTTPException:
    if isinstance(exc, StoryboardMaterialResolutionError):
        return HTTPException(
            status_code=409,
            detail={
                "code": "storyboard_material_resolution_failed",
                "message": str(exc),
                "role_id": exc.role_id,
                "reason": exc.reason,
            },
        )
    if isinstance(exc, (CatalogError, PromptProgramNotFound)):
        return HTTPException(status_code=404, detail={"code": "storyboard_character_not_found", "message": "Character reference not found or ambiguous"})
    if isinstance(exc, MaterialSourcePresetNotFound):
        return HTTPException(
            status_code=404,
            detail={"code": "storyboard_material_source_preset_not_found", "message": str(exc)},
        )
    if isinstance(exc, MaterialSourcePresetAccessDenied):
        return HTTPException(
            status_code=403,
            detail={"code": "storyboard_material_source_preset_access_denied", "message": str(exc)},
        )
    if isinstance(exc, StoryboardAutomationNotFound):
        return HTTPException(
            status_code=404, detail={"code": "storyboard_automation_not_found", "message": str(exc)}
        )
    if isinstance(exc, StoryboardAutomationConflict):
        return HTTPException(
            status_code=409, detail={"code": "storyboard_automation_conflict", "message": str(exc)}
        )
    if isinstance(exc, StoryboardAutomationUnavailable):
        return HTTPException(
            status_code=503,
            detail={
                "code": "storyboard_automation_unavailable",
                "message": str(exc),
                "retryable": True,
            },
        )
    if bool(getattr(exc, "retryable", False)) or "unavailable" in type(exc).__name__.casefold():
        return HTTPException(
            status_code=503,
            detail={
                "code": "storyboard_automation_dependency_unavailable",
                "message": "automation dependency is unavailable",
                "retryable": True,
            },
        )
    if isinstance(exc, StoryboardAutomationInvalidSavedRequest):
        return HTTPException(status_code=422, detail={
            "code": "invalid_storyboard_automation",
            "message": "stored automation request is invalid",
            "validation_errors": exc.validation_errors,
        })
    if isinstance(exc, StoryboardAutomationError):
        return HTTPException(
            status_code=422, detail={"code": "invalid_storyboard_automation", "message": str(exc)}
        )
    return HTTPException(
        status_code=422,
        detail={"code": "storyboard_automation_error", "message": "automation failed"},
    )


def _hook_from_host(request: Request, current_service: Any, name: str) -> Any:
    for owner in (
        current_service,
        getattr(getattr(request.app, "state", None), "studio", None),
        getattr(getattr(request.app, "state", None), "storyboard_automation", None),
    ):
        value = getattr(owner, name, None) if owner is not None else None
        if callable(value):
            return value
    return None


def _studio_state(request: Request) -> Any:
    return getattr(getattr(request.app, "state", None), "studio", None)


def _configured_store(value: Any) -> bool:
    """StoreUnavailable/Noneを実storeとして扱わない。"""

    return value is not None and type(value).__name__ != "StoreUnavailable"


def _scenario_writer(request: Request, scope: Any, planner: Any) -> Any:
    """既存plannerのPromptStore経路とVariation候補でStage A/B writerを作る（未構成ならNone）。"""

    from generation_studio.storyboard_scenario_runtime import build_scenario_writer

    store = getattr(_studio_state(request), "variation_program_store", None)
    if not _configured_store(store):
        return None
    return build_scenario_writer(planner, store, scope)


def _runtime_reviewer(request: Request, scope: Any, payload: Any) -> Any:
    """既存MOSS画像入力 + PromptStore providerから評価hookを作る。"""

    if not getattr(payload, "review_enabled", False):
        return None
    criteria = getattr(payload, "review_criteria", None)
    studio = _studio_state(request)
    run_store = getattr(studio, "run_store", None)
    storage = getattr(studio, "storage", None)
    moss = getattr(studio, "moss_caption_service", None)
    providers = getattr(getattr(studio, "llm_store", None), "providers", None)
    if not criteria or not _configured_store(run_store) or not _configured_store(storage) or moss is None:
        return None
    caption_providers = getattr(moss, "providers", None)
    if not isinstance(caption_providers, Mapping):
        return None
    caption_provider = next(
        (value for value in caption_providers.values() if callable(getattr(value, "caption", None))),
        None,
    )
    if caption_provider is None or not callable(getattr(providers, "resolve", None)):
        return None
    return StoryboardImageReviewer(
        scope=scope,
        store=run_store,
        storage=storage,
        caption_provider=caption_provider,
        providers=providers,
        criteria=str(criteria),
    )


def _runtime_postprocessor(request: Request, scope: Any, sequence_id: str, payload: Any) -> Any:
    """指定stagesだけ既存image_tool Run/CASへ接続する。"""

    stages = getattr(payload, "postprocess_stages", None)
    if not getattr(payload, "postprocess_enabled", False) or not stages:
        return None
    studio = _studio_state(request)
    run_store = getattr(studio, "run_store", None)
    storage = getattr(studio, "storage", None)
    if not _configured_store(run_store) or not _configured_store(storage):
        # 実storeがない場合はfake/直接生成へのfallbackを行わず、core側で
        # waiting_dependencyとして耐久化する。
        return None
    return StoryboardPostprocessor(
        scope=scope,
        store=run_store,
        storage=storage,
        sequence_id=sequence_id,
        stages=stages,
        retry_failed=bool(getattr(payload, "postprocess_retry_failed", False)),
    )


def _prompt_compiler_from_host(
    request: Request,
    current_service: Any,
    scope: Any,
    payload: Any,
) -> Any:
    """既存Variation/model/dictionaryを閉じ込めたcompiler hookを作る。

    selection/revision/dictionaryが未接続でも代替promptは生成しない。compiler
    自身が不在依存を返してautomationをfailedへ遷移させるため、scene意図を
    そのまま本番生成へ流さない。
    """

    explicit = _hook_from_host(
        request, current_service, "storyboard_automation_prompt_compiler"
    )
    if explicit is not None:
        return explicit
    # Existing Sequence-only automation without a storyboard material/plan does
    # not need the material-aware compiler. A planner/story start does.
    if payload is None or not (
        getattr(payload, "planner_direction", None)
        or getattr(payload, "material_selection", None)
    ):
        return None
    try:
        from generation_studio.storyboard_automation_compiler import (
            StoryboardPromptCompilerError,
            create_storyboard_automation_prompt_compiler,
        )
    except ImportError as exc:
        import_error = exc

        async def unavailable_compiler(**_kwargs: Any) -> Any:
            raise StoryboardAutomationUnavailable(
                "Storyboard prompt compiler is unavailable"
            ) from import_error

        return unavailable_compiler
    studio = _studio_state(request)
    variation_store = getattr(studio, "variation_program_store", None)
    if not _configured_store(variation_store):
        variation_store = getattr(current_service, "prompt_component_store", None)
    resolver = getattr(current_service, "selection_resolver_async", None)
    if not callable(resolver):
        resolver = getattr(current_service, "selection_resolver", None)
    if not callable(resolver):
        candidate = getattr(resolver, "resolve", None) if resolver is not None else None
        if callable(candidate):
            resolver = candidate
    if not callable(resolver):
        catalog = getattr(studio, "image_catalog", None)
        candidate = getattr(catalog, "resolve", None) if catalog is not None else None
        if callable(candidate):
            resolver = candidate
    if getattr(studio, "adapter", None) is not None:
        # 生成と同じcatalogの推奨情報をPromptStoreへ渡す。
        async def resolve_with_prompt_metadata(selection_id: str) -> Any:
            from apps.api.main import _resolve_image_selection
            selection, catalog = await _resolve_image_selection(studio, selection_id, {}, scope=scope)
            public = next((entry for entry in catalog.get("selections", ())
                           if entry.get("image_model_selection_id") == selection_id), {})
            return {**selection, "recommendation": public.get("recommendation"),
                    "base_model_label": public.get("base_model_label"), "recommendation_catalog": catalog}
        resolver = resolve_with_prompt_metadata
    dictionary = None
    dictionary_provider = None
    for owner in (studio, current_service):
        for name in (
            "shortcode_dictionary",
            "prompt_shortcode_dictionary",
            "storyboard_shortcode_dictionary",
        ):
            candidate = getattr(owner, name, None) if owner is not None else None
            if candidate is not None:
                dictionary = candidate
                break
        if dictionary is None:
            for name in (
                "shortcode_dictionary_provider",
                "prompt_shortcode_dictionary_provider",
                "storyboard_shortcode_dictionary_provider",
            ):
                candidate = getattr(owner, name, None) if owner is not None else None
                if callable(candidate):
                    dictionary_provider = candidate
                    break
        if dictionary is not None or dictionary_provider is not None:
            break
    try:
        from generation_studio.storyboard_automation_runtime import StoryboardScenePromptFormatter
        return create_storyboard_automation_prompt_compiler(
            scope=scope,
            scene_prompt_formatter=StoryboardScenePromptFormatter(scope=scope, store=getattr(studio, "llm_store", None)),
            component_revision_store=variation_store,
            image_selection_resolver=resolver,
            shortcode_dictionary=dictionary,
            shortcode_dictionary_provider=dictionary_provider,
            prompt_profile_settings_provider=getattr(getattr(studio, "run_store", None), "get_prompt_profile_rules_enabled", None),
        )
    except StoryboardPromptCompilerError as exc:
        compiler_error = exc
        # Existing shortcode dictionary is a required server-owned dependency.
        # Keep a failing hook so a scene intent cannot silently reach generation.
        async def unavailable_compiler(**_kwargs: Any) -> Any:
            raise StoryboardAutomationUnavailable(
                "Storyboard prompt compiler is unavailable"
            ) from compiler_error

        return unavailable_compiler


def attach_storyboard_automation_routes(
    router: APIRouter,
    *,
    resolve_service: Callable[..., Any],
    resolve_scope: Callable[..., Any],
    require_write: Callable[..., Any],
    planner_resolver: Callable[..., Any] | None = None,
) -> None:
    """既存Sequence routerへautomation endpointsを追加する。"""

    def make_service(
        request: Request,
        current_service: Any,
        payload: Any = None,
        scope: Any = None,
        planner_override: Any = None,
        sequence_id: str | None = None,
    ) -> StoryboardAutomationService:
        planner = planner_override
        if planner is None and (
            payload is not None
            and getattr(payload, "planner_direction", None)
            and planner_resolver is not None
        ):
            planner = planner_resolver(request, current_service, scope)
        if planner is None:
            planner = getattr(current_service, "storyboard_planner", None)
        runtime_reviewer = _runtime_reviewer(request, scope, payload) if payload is not None else None
        runtime_postprocessor = (
            _runtime_postprocessor(request, scope, str(sequence_id or ""), payload)
            if payload is not None
            else None
        )
        # Runtime adapter is canonical when its existing store dependencies are
        # configured. Explicit host hooks remain a narrow test/integration seam.
        reviewer = runtime_reviewer or _hook_from_host(
            request, current_service, "storyboard_automation_reviewer"
        )
        prompt_compiler = _prompt_compiler_from_host(
            request, current_service, scope, payload
        )
        postprocessor = runtime_postprocessor
        if postprocessor is None and getattr(payload, "postprocess_stages", None) is None:
            postprocessor = _hook_from_host(
                request, current_service, "storyboard_automation_postprocessor"
            )
        return StoryboardAutomationService(
            current_service,
            planner=planner,
            reviewer=reviewer,
            postprocessor=postprocessor,
            prompt_compiler=prompt_compiler,
            scenario_writer=_scenario_writer(request, scope, planner),
        )

    async def guard(current_service: Any) -> None:
        await _maybe(require_write(current_service))

    @router.post(
        "/sequences/{sequence_id}/automation/start",
        response_model=None,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def start_automation(
        sequence_id: str,
        payload: StoryboardAutomationStartBody,
        request: Request,
        current_service: Any = Depends(resolve_service),
        scope: Any = Depends(resolve_scope),
    ) -> Any:
        await guard(current_service)
        values = payload.model_dump(mode="python")
        values["sequence_id"] = sequence_id
        values.pop("character", None)
        values.pop("source_preset", None)
        try:
            if (payload.character or payload.source_preset) and (payload.material_selection or not payload.planner_direction):
                raise StoryboardAutomationError("character and source_preset require a new planned story without material_selection")
            normalized_wire = _normalize_material_wire(values.get("material_selection"))
            if normalized_wire is not None:
                selected, selection_seed, selection_provenance = normalized_wire
                values["material_selection"] = await _enrich_pose_planner_payload(request, scope, selected)
                values["material_selection_seed"] = selection_seed
                values["material_selection_provenance"] = selection_provenance
            if values.get("postprocess_stages"):
                # stage指定自体が「指定時のみ加工」のwire契約。別の
                # enable操作を要求せず、空stagesは加工なしとして扱う。
                values["postprocess_enabled"] = True
            # 企画を含む新規storyだけ、既存Variation storeから素材を一度
            # 抽選する。既存Sequenceの再実行は、保存済みautomation stateを
            # そのままreplayし、別の抽選を発生させない。
            if payload.planner_direction and not values.get("material_selection"):
                stored = await StoryboardAutomationService(current_service).get(sequence_id)
                stored_config = dict(stored.get("config") or {}) if isinstance(stored, Mapping) else {}
                if (
                    isinstance(stored, Mapping)
                    and str(stored.get("operation_idempotency_key") or "")
                    == payload.operation_idempotency_key
                    and stored_config.get("material_selection")
                ):
                    previous = stored_config.get("material_selection_provenance") or {}
                    requested_char = payload.character.model_dump(exclude_none=True) if payload.character else None
                    if previous.get("character_reference") != requested_char:
                        raise StoryboardAutomationConflict("character reference differs from the original request")
                    previous_preset = previous.get("source_preset_reference")
                    requested_preset = payload.source_preset.model_dump(mode="json", exclude_none=True) if payload.source_preset else None
                    if previous_preset != requested_preset:
                        raise StoryboardAutomationConflict("idempotency key was already used with a different source_preset")
                    values["material_selection"] = stored_config["material_selection"]
                    values["material_selection_seed"] = stored_config.get("material_selection_seed")
                    values["material_selection_provenance"] = stored_config.get(
                        "material_selection_provenance"
                    )
                else:
                    selected, selection_seed, selection_provenance = await _draw_material_selection(
                        request,
                        scope,
                        sequence_id,
                        character=payload.character,
                        source_preset=payload.source_preset,
                        planner_direction=payload.planner_direction,
                    )
                    if payload.character and "character_reference" not in selection_provenance:
                        selection_provenance["character_reference"] = payload.character.model_dump(exclude_none=True)
                    if payload.source_preset and "source_preset_reference" not in selection_provenance:
                        selection_provenance["source_preset_reference"] = payload.source_preset.model_dump(mode="json", exclude_none=True)
                    values["material_selection"] = selected
                    values["material_selection_seed"] = selection_seed
                    values["material_selection_provenance"] = selection_provenance
                    if payload.character and not values.get("planner_context"):
                        from generation_studio.storyboard_planner import planner_context_from_material_selection
                        mat_ctx = planner_context_from_material_selection(selected)
                        if mat_ctx is not None:
                            values["planner_context"] = mat_ctx.model_dump(mode="json")
            result = await make_service(
                request, current_service, payload, scope, sequence_id=sequence_id
            ).start(
                StoryboardAutomationRequest.model_validate(values)
            )
            return _public(result)
        except Exception as exc:
            raise _error_response(exc) from exc

    @router.get("/sequences/{sequence_id}/automation", response_model=None)
    async def get_automation(
        sequence_id: str,
        current_service: Any = Depends(resolve_service),
    ) -> Any:
        try:
            result = await StoryboardAutomationService(current_service).get(sequence_id)
            if result is None:
                raise StoryboardAutomationNotFound("automation state not found")
            return _public(result)
        except Exception as exc:
            raise _error_response(exc) from exc

    @router.post(
        "/sequences/{sequence_id}/automation/resume",
        response_model=None,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def resume_automation(
        sequence_id: str,
        payload: StoryboardAutomationResumeBody | None = Body(default=None),
        request: Request = None,  # type: ignore[assignment]
        current_service: Any = Depends(resolve_service),
        scope: Any = Depends(resolve_scope),
    ) -> Any:
        await guard(current_service)
        try:
            key = payload.operation_idempotency_key if payload is not None else None
            read_service = StoryboardAutomationService(current_service)
            stored = await read_service.get(sequence_id)
            planner = None
            config = dict(stored.get("config") or {}) if isinstance(stored, Mapping) else {}
            planning = dict(stored.get("planning") or {}) if isinstance(stored, Mapping) else {}
            hook_payload = None
            if isinstance(stored, Mapping):
                try:
                    hook_payload = StoryboardAutomationRequest.model_validate(
                        {
                            "sequence_id": sequence_id,
                            "operation_idempotency_key": stored.get(
                                "operation_idempotency_key"
                            ),
                            **config,
                        }
                    )
                except Exception:
                    # core.resume will return the durable validation error;
                    # do not construct a runtime hook from untrusted metadata.
                    hook_payload = None
            if (
                hook_payload is not None
                and planning.get("status") == "pending"
                and not config.get("proposal")
                and config.get("planner_direction")
                and planner_resolver is not None
            ):
                planner = planner_resolver(request, current_service, scope)
            if hook_payload is not None and payload is not None and payload.planning_job_id is not None:
                from generation_studio.storyboard_planner import PromptStoreStoryboardProvider, StoryboardPlanner
                provider = getattr(planner, "provider", None)
                if not isinstance(provider, PromptStoreStoryboardProvider):
                    raise StoryboardAutomationUnavailable("Storyboard planning recovery is unavailable")
                planner = StoryboardPlanner(provider=PromptStoreStoryboardProvider(
                    provider.prompt_store, scope=scope, wait_seconds=provider.wait_seconds,
                    poll_seconds=provider.poll_seconds, legacy_fake_fallback=provider.legacy_fake_fallback,
                    recovery_job_id=payload.planning_job_id,
                ))
            result = await make_service(
                request,
                current_service,
                payload=hook_payload,
                scope=scope,
                planner_override=planner,
                sequence_id=sequence_id,
            ).resume(sequence_id, key)
            return _public(result)
        except Exception as exc:
            raise _error_response(exc) from exc

    @router.put("/sequences/{sequence_id}/automation/schedule", response_model=None)
    async def configure_automation_schedule(
        sequence_id: str,
        payload: StoryboardAutomationScheduleBody,
        request: Request,
        current_service: Any = Depends(resolve_service),
    ) -> Any:
        # scheduleはdue/event metadataを保存するだけで、GPU/jobを起動しない。
        await guard(current_service)
        try:
            result = await StoryboardAutomationService(current_service).configure_schedule(
                sequence_id,
                operation_idempotency_key=payload.operation_idempotency_key,
                enabled=payload.enabled,
                interval_seconds=payload.interval_seconds,
                recipe_updates={key: getattr(payload, key) for key in (
                    "planner_provider_id", "planner_model_id", "planner_external_egress_approved",
                    "planner_scene_count", "image_model_selection_id",
                ) if key in payload.model_fields_set},
            )
            return _public(result)
        except Exception as exc:
            raise _error_response(exc) from exc


__all__ = [
    "StoryboardAutomationResumeBody",
    "StoryboardAutomationScheduleBody",
    "StoryboardAutomationStartBody",
    "attach_storyboard_automation_routes",
]
