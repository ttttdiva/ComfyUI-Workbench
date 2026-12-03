"""HTTP boundary for server-owned image recommendations.

The router reads an existing Preset revision and resolves its catalog
recommendation metadata. It does not create a Run or persist a second
recommendation store; the normal image submit path can consume the
``execution`` projection and persist the audit projection with its Run.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from generation_studio.domain import ScopeContext
from generation_studio.image_recommendations import (
    CatalogRecommendationDefinition,
    ImageRecommendationProjection,
    ImageRecommendationResolveRequest,
    RecommendationResourceError,
    RecommendationResourceMismatch,
    RecommendationValidationError,
    canonical_catalog_resource_id,
    recommendation_definitions_from_metadata,
    resolve_image_recommendations,
)
from generation_studio.lora_library import LoraLibraryEntry, lora_library_snapshot
from generation_studio.preset import PresetNotFound, PresetRevision
from pydantic import BaseModel, ConfigDict

IMAGE_RECOMMENDATIONS_PATH = "/api/v1/image-recommendations"
IMAGE_RECOMMENDATIONS_CATALOG_PATH = f"{IMAGE_RECOMMENDATIONS_PATH}/catalog"
IMAGE_RECOMMENDATIONS_RESOLVE_PATH = f"{IMAGE_RECOMMENDATIONS_PATH}/resolve"
_PUBLIC_FORBIDDEN_KEY = re.compile(r"(?:token|secret|password|credential|authorization|cookie|provider[_-]?(?:model|payload|request|response)|workflow|graph|path|endpoint|host)", re.IGNORECASE)
_PUBLIC_PATH_VALUE = re.compile(r"(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[/\\])\.\.(?:[/\\]|$))")


class RecommendationCatalogResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: tuple[dict[str, Any], ...] = ()
    loras: tuple[dict[str, Any], ...] = ()
    available: bool = False


def _scope_from_context(value: Any) -> ScopeContext:
    raw = getattr(value, "scope", value)
    if isinstance(raw, ScopeContext):
        return raw
    try:
        return ScopeContext.model_validate(raw)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="authentication required") from exc


async def _auth_call(dependency: Callable[..., Any], request: Request) -> Any:
    try:
        parameters = tuple(inspect.signature(dependency).parameters.values())
    except (TypeError, ValueError):
        parameters = ()
    accepts_request = any(
        parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for parameter in parameters
    ) or any(parameter.kind == inspect.Parameter.VAR_POSITIONAL for parameter in parameters)
    result = dependency(request) if accepts_request else dependency()
    if inspect.isawaitable(result):
        return await result
    return result


async def _call(method: Any, *args: Any, **kwargs: Any) -> Any:
    if not callable(method):
        raise HTTPException(status_code=503, detail="Preset service is unavailable")
    result = method(*args, **kwargs)
    return await result if inspect.isawaitable(result) else result


def _row_value(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, BaseModel):
        return getattr(row, key, default)
    if isinstance(row, Mapping):
        return row.get(key, default)
    return default


def _catalog_snapshot(catalog: Any) -> Any:
    if catalog is None:
        return None
    method = getattr(catalog, "snapshot", None)
    if callable(method):
        return method()
    return catalog


def _catalog_rows(catalog: Any, key: str) -> tuple[Any, ...]:
    snapshot = _catalog_snapshot(catalog)
    if snapshot is None:
        return ()
    value = snapshot.get(key, ()) if isinstance(snapshot, Mapping) else getattr(snapshot, key, ())
    return tuple(value or ())


def _model_row_aliases(row: Any) -> set[str]:
    return {
        str(_row_value(row, key, ""))
        for key in ("image_model_selection_id", "selection_id", "model_id")
        if _row_value(row, key, None)
    }


def _find_model_row(catalog: Any, model_id: str | None) -> Any | None:
    if not model_id:
        return None
    for row in (*_catalog_rows(catalog, "selections"), *_catalog_rows(catalog, "models")):
        if model_id in _model_row_aliases(row):
            return row
    return None


def _public_row(row: Any) -> dict[str, Any]:
    if isinstance(row, BaseModel):
        raw = row.model_dump(mode="json")
    if isinstance(row, Mapping):
        raw = deepcopy(dict(row))
    if not isinstance(row, (BaseModel, Mapping)):
        return {}
    allowed = {
        "model_id", "image_model_selection_id", "engine_id", "family_id", "label",
        "executor_kind", "transport", "provider_family", "default_for_provider",
        "max_input_assets", "max_reference_assets", "requires_metered_confirmation",
        "structured_capabilities", "supported_attachment_roles", "lora_options", "max_loras",
        "base_model_label", "recommendation_available", "recommendation_source_ref",
        "recommendation_revision", "recommendation", "controls", "defaults", "capabilities",
        "fixed_recipe", "available", "issues",
    }
    def safe(value: Any, depth: int = 0) -> Any:
        if depth > 8:
            return None
        if value is None or isinstance(value, (str, bool, int, float)):
            if isinstance(value, str) and ("\x00" in value or _PUBLIC_PATH_VALUE.search(value)):
                return None
            return value
        if isinstance(value, Mapping):
            return {
                str(key): safe(child, depth + 1)
                for key, child in value.items()
                if isinstance(key, str) and not _PUBLIC_FORBIDDEN_KEY.search(key)
            }
        if isinstance(value, (list, tuple)):
            return [safe(child, depth + 1) for child in value[:256]]
        return None

    result = {key: safe(raw[key]) for key in allowed if key in raw}

    def sanitize_recommendation(target: dict[str, Any]) -> None:
        raw_recommendation = target.get("recommendation")
        if isinstance(raw_recommendation, Mapping):
            try:
                target["recommendation"] = ImageRecommendationProjection.model_validate(raw_recommendation).model_dump(mode="json")
            except (TypeError, ValueError):
                target.pop("recommendation", None)
                target["recommendation_available"] = False
                target.pop("recommendation_source_ref", None)
                target.pop("recommendation_revision", None)
        source_ref = target.get("recommendation_source_ref")
        if source_ref is not None:
            try:
                ImageRecommendationProjection(source_ref=source_ref)
            except (TypeError, ValueError):
                target.pop("recommendation_source_ref", None)

    sanitize_recommendation(result)
    options: list[dict[str, Any]] = []
    for option in result.get("lora_options") or ():
        if not isinstance(option, Mapping):
            continue
        option_allowed = {
            "adapter_id", "label", "display_name", "category", "preview_url",
            "base_model_label", "recommendation_available", "recommendation_source_ref",
            "recommendation_revision", "recommendation",
        }
        option_payload = {key: safe(option[key]) for key in option_allowed if key in option}
        sanitize_recommendation(option_payload)
        options.append(option_payload)
    if "lora_options" in result:
        result["lora_options"] = options
    return result


def _public_catalog(catalog: Any, entries: Mapping[str, LoraLibraryEntry]) -> RecommendationCatalogResponse:
    models: list[dict[str, Any]] = []
    loras: dict[str, dict[str, Any]] = {}
    model_rows = _catalog_rows(catalog, "models") or _catalog_rows(catalog, "selections")
    for row in model_rows:
        public = _public_row(row)
        option_rows = []
        for option in public.get("lora_options") or ():
            adapter_id = str(option.get("adapter_id", "")) if isinstance(option, Mapping) else ""
            enriched = dict(option) if isinstance(option, Mapping) else {"adapter_id": adapter_id}
            entry = entries.get(adapter_id)
            if entry is not None:
                enriched.update(entry.public())
            option_rows.append(enriched)
            loras[adapter_id] = enriched
        public["lora_options"] = option_rows
        models.append(public)
    # The sidecar-backed inventory is useful even while Comfy is offline.
    for adapter_id, entry in entries.items():
        loras.setdefault(adapter_id, entry.public())
    return RecommendationCatalogResponse(
        models=tuple(models),
        loras=tuple(loras.values()),
        available=bool(models or loras),
    )


def _prompt_parts(value: Any) -> tuple[str, str]:
    if isinstance(value, str):
        return value, ""
    if not isinstance(value, Mapping):
        return "", ""
    positive = value.get("positive", value.get("prompt", value.get("text", "")))
    negative = value.get("negative", value.get("negative_prompt", ""))
    return (positive if isinstance(positive, str) else "", negative if isinstance(negative, str) else "")


def _preset_settings(revision: PresetRevision) -> dict[str, Any]:
    settings: dict[str, Any] = {}
    if isinstance(revision.image_settings, Mapping):
        settings.update(deepcopy(dict(revision.image_settings)))
    if isinstance(revision.generation_settings, Mapping):
        settings.update(deepcopy(dict(revision.generation_settings)))
    # These fields identify the selected resources and are not provider
    # controls. LoRA selections are returned separately by the resolver.
    for key in (
        "model",
        "model_id",
        "image_model_id",
        "image_model_selection_id",
        "loras",
        "lora_stack",
        "recommendation_switches",
    ):
        settings.pop(key, None)
    return settings


def _preset_loras(revision: PresetRevision) -> tuple[str, ...]:
    for source in (revision.image_settings, revision.generation_settings):
        if not isinstance(source, Mapping):
            continue
        values = source.get("loras", source.get("lora_stack"))
        if isinstance(values, (str, bytes)):
            return (str(values),)
        if isinstance(values, (list, tuple)):
            output: list[str] = []
            for value in values:
                if isinstance(value, str):
                    output.append(value)
                elif isinstance(value, Mapping):
                    adapter_id = value.get("adapter_id", value.get("resource_id"))
                    if isinstance(adapter_id, str):
                        output.append(adapter_id)
            return tuple(output)
    return ()


def _preset_model_id(revision: PresetRevision) -> str | None:
    if revision.model_id:
        return revision.model_id
    for source in (revision.image_settings, revision.generation_settings):
        if not isinstance(source, Mapping):
            continue
        for key in ("image_model_selection_id", "image_model_id", "model_id", "model"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _canonical_model_id(catalog: Any, model_id: str | None) -> str | None:
    row = _find_model_row(catalog, model_id)
    if row is None:
        return model_id
    return str(_row_value(row, "model_id", model_id))


def _validate_revision_model(catalog: Any, revision: PresetRevision | None, request_model_id: str | None) -> str:
    revision_model = _preset_model_id(revision) if revision is not None else None
    selected = request_model_id or revision_model
    if not selected:
        raise RecommendationResourceError("Preset revision has no image model selection")
    if request_model_id and revision_model and _canonical_model_id(catalog, request_model_id) != _canonical_model_id(catalog, revision_model):
        raise RecommendationResourceMismatch("requested model does not match the Preset revision")
    return selected


class ImageRecommendationService:
    """Small persistence adapter over the existing Preset and catalog stores."""

    def __init__(
        self,
        preset_store: Any,
        image_catalog: Any,
        *,
        lora_entries: Callable[[], Mapping[str, LoraLibraryEntry]] = lora_library_snapshot,
    ) -> None:
        self.preset_store = preset_store
        self.image_catalog = image_catalog
        self.lora_entries = lora_entries

    async def _revision(
        self,
        scope: ScopeContext,
        preset_id: str,
        *,
        preset_revision: int | None = None,
        preset_revision_id: str | None = None,
    ) -> PresetRevision:
        try:
            if preset_revision_id:
                getter = getattr(self.preset_store, "get_revision_by_id", None)
                if getter is None:
                    raise PresetNotFound("preset revision not found")
                return await _call(getter, scope, preset_id, preset_revision_id)
            if preset_revision is not None:
                return await _call(getattr(self.preset_store, "get_revision", None), scope, preset_id, preset_revision)
            return await _call(getattr(self.preset_store, "get", None), scope, preset_id)
        except PresetNotFound:
            raise
        except HTTPException:
            raise
        except Exception as exc:
            raise RecommendationValidationError("Preset revision could not be loaded") from exc

    async def resolve(self, scope: ScopeContext, payload: ImageRecommendationResolveRequest) -> dict[str, Any]:
        revision: PresetRevision | None = None
        if payload.preset_id is not None:
            revision = await self._revision(
                scope,
                payload.preset_id,
                preset_revision=payload.preset_revision,
                preset_revision_id=payload.preset_revision_id,
            )
        selected_model = _validate_revision_model(self.image_catalog, revision, payload.selected_model_id) if revision is not None else payload.selected_model_id
        if selected_model is None:
            raise RecommendationResourceError("Preset revision has no image model selection")
        selected_loras = (
            payload.loras
            if "loras" in payload.model_fields_set
            else (tuple(_preset_loras(revision)) if revision is not None else ())
        )
        base_settings = _preset_settings(revision) if revision is not None else {}
        if payload.generation_settings is not None:
            base_settings = deepcopy(dict(payload.generation_settings))
        draft_positive, draft_negative = _prompt_parts(revision.prompt) if revision is not None else ("", "")
        if payload.positive_prompt is not None:
            draft_positive = payload.positive_prompt
        if payload.negative_prompt is not None:
            draft_negative = payload.negative_prompt
        recommendation_revisions: list[PresetRevision] = []
        if payload.recommendation_preset_refs:
            for reference in payload.recommendation_preset_refs:
                loaded_revision = await self._revision(
                    scope,
                    reference.preset_id,
                    preset_revision=reference.preset_revision,
                    preset_revision_id=reference.preset_revision_id,
                )
                # A durable pin may retain both the numeric revision and the
                # immutable revision ID. Resolve by ID when present, then
                # verify every supplied identity instead of silently dropping
                # one representation.
                if reference.preset_revision is not None and loaded_revision.revision != reference.preset_revision:
                    raise RecommendationResourceMismatch("recommendation Preset revision number is stale")
                if reference.checksum is not None and loaded_revision.checksum != reference.checksum:
                    raise RecommendationResourceMismatch("recommendation Preset revision checksum is stale")
                recommendation_revisions.append(loaded_revision)
            definitions_list = [
                definition
                for recommendation_revision in recommendation_revisions
                for definition in recommendation_definitions_from_metadata(recommendation_revision.metadata)
            ]
        else:
            # Legacy single-Preset callers are retained until normal submit
            # sends recommendation_preset_refs explicitly.
            definitions_list = recommendation_definitions_from_metadata(revision.metadata) if revision is not None else []
        definitions = tuple(definitions_list)
        seen_definitions: dict[tuple[str, str], CatalogRecommendationDefinition] = {}
        for definition in definitions:
            key = (
                definition.resource_kind,
                canonical_catalog_resource_id(
                    self.image_catalog,
                    definition.resource_kind,
                    definition.resource_id,
                ),
            )
            previous = seen_definitions.get(key)
            if previous is not None and previous.model_dump(mode="python", exclude={"resource_id"}) != definition.model_dump(mode="python", exclude={"resource_id"}):
                raise RecommendationResourceMismatch("multiple recommendation Presets disagree for one resource")
            if previous is None:
                seen_definitions[key] = definition.model_copy(update={"resource_id": key[1]})
        definitions = tuple(seen_definitions.values())
        result = resolve_image_recommendations(
            model_id=selected_model,
            selected_loras=selected_loras,
            generation_settings=base_settings,
            positive_prompt=draft_positive,
            negative_prompt=draft_negative,
            model_settings_enabled=payload.model_settings_enabled,
            model_prompt_enabled=payload.model_prompt_enabled,
            recommendations=definitions,
            catalog=self.image_catalog,
        )
        audit = result.audit_payload()
        execution = result.execution_payload()
        recommendation_pins = [
            {
                "preset_id": recommendation_revision.preset_id,
                "revision": recommendation_revision.revision,
                "revision_id": recommendation_revision.revision_id,
                "checksum": recommendation_revision.checksum,
            }
            for recommendation_revision in recommendation_revisions
        ]
        execution["recommendation_preset_refs"] = recommendation_pins
        return {
            "preset": (
                {
                    "preset_id": revision.preset_id,
                    "revision": revision.revision,
                    "revision_id": revision.revision_id,
                    "checksum": revision.checksum,
                }
                if revision is not None
                else None
            ),
            "recommendation_preset_refs": recommendation_pins,
            "model_id": result.model_id,
            "generation_settings": dict(result.actual_settings),
            "positive_prompt": result.positive_prompt,
            "negative_prompt": result.negative_prompt,
            "execution": execution,
            "audit": audit,
            "trace": audit["trace"],
            "conflicts": audit["conflicts"],
        }

    def catalog(self) -> RecommendationCatalogResponse:
        return _public_catalog(self.image_catalog, self.lora_entries())


def create_image_recommendation_router(
    preset_store: Any,
    image_catalog: Any,
    auth_dependency: Callable[..., Any],
    *,
    lora_entries: Callable[[], Mapping[str, LoraLibraryEntry]] = lora_library_snapshot,
    prefix: str = "",
) -> APIRouter:
    """Create the authenticated recommendation router.

    ``prefix`` is kept for composition roots that mount the route beside the
    canonical paths; the endpoint paths remain stable by default.
    """

    if preset_store is None or image_catalog is None or not callable(auth_dependency):
        raise TypeError("recommendation router dependencies are invalid")
    service = ImageRecommendationService(preset_store, image_catalog, lora_entries=lora_entries)
    router = APIRouter(prefix=prefix, tags=["image-recommendations"])

    async def scope(request: Request) -> ScopeContext:
        return _scope_from_context(await _auth_call(auth_dependency, request))

    scope_dep = Depends(scope)

    def error(exc: Exception) -> HTTPException:
        if isinstance(exc, PresetNotFound):
            return HTTPException(status_code=404, detail="Preset revision not found")
        if isinstance(exc, RecommendationResourceMismatch):
            return HTTPException(status_code=409, detail={"code": exc.code, "message": str(exc)})
        if isinstance(exc, RecommendationResourceError):
            return HTTPException(status_code=422, detail={"code": exc.code, "message": str(exc)})
        if isinstance(exc, RecommendationValidationError):
            return HTTPException(status_code=422, detail={"code": exc.code, "message": str(exc)})
        if isinstance(exc, ValueError):
            return HTTPException(status_code=422, detail={"code": "recommendation_invalid", "message": "Recommendation request is invalid"})
        return HTTPException(status_code=503, detail="Image recommendation service is unavailable")

    @router.get(IMAGE_RECOMMENDATIONS_CATALOG_PATH, response_model=RecommendationCatalogResponse)
    @router.get("/api/v1/image-generation/recommendations/catalog", response_model=RecommendationCatalogResponse)
    @router.get("/api/v1/image-generation/recommendations", response_model=RecommendationCatalogResponse)
    async def get_catalog(_scope: ScopeContext = scope_dep) -> RecommendationCatalogResponse:
        try:
            return service.catalog()
        except Exception as exc:
            raise error(exc) from exc

    @router.get(f"{IMAGE_RECOMMENDATIONS_PATH}/loras", response_model=list[dict[str, Any]])
    async def get_loras(_scope: ScopeContext = scope_dep) -> list[dict[str, Any]]:
        try:
            return [entry.public() for entry in service.lora_entries().values()]
        except Exception as exc:
            raise error(exc) from exc

    @router.post(IMAGE_RECOMMENDATIONS_RESOLVE_PATH, response_model=None)
    @router.post("/api/v1/image-generation/recommendations/resolve", response_model=None)
    async def resolve(payload: ImageRecommendationResolveRequest, _scope: ScopeContext = scope_dep) -> dict[str, Any]:
        try:
            return await service.resolve(_scope, payload)
        except HTTPException:
            raise
        except PresetNotFound as exc:
            raise error(exc) from exc
        except Exception as exc:
            raise error(exc) from exc

    return router


__all__ = [
    "IMAGE_RECOMMENDATIONS_CATALOG_PATH",
    "IMAGE_RECOMMENDATIONS_PATH",
    "IMAGE_RECOMMENDATIONS_RESOLVE_PATH",
    "ImageRecommendationService",
    "RecommendationCatalogResponse",
    "create_image_recommendation_router",
]
