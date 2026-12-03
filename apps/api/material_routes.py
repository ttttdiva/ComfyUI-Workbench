"""素材登録に関する HTTP 境界。

素材タイトルの提案は Prompt Assistant と同じ ``PromptRequest`` /
``PromptGenerationJob`` を使う。タイトル生成に画像は渡さず、タグ・caption・
ヒントだけをテキストとして worker へ渡す。API プロセスに外部 provider の
credential や transport を持たせないため、外部 provider は常に queued job
として返す。
"""

# FastAPI dependency markers are declarative defaults; ruff cannot distinguish
# them from ordinary function calls.
# ruff: noqa: B008

from __future__ import annotations

import inspect
import os
import re
import unicodedata
from collections.abc import Callable, Mapping
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from generation_studio.domain import IdempotencyConflict, ScopeContext, ScopeViolation
from generation_studio.llm import (
    LLMError,
    PromptRequest,
    ProviderUnavailable,
)
from generation_studio.security import reject_prompt_source, reject_secret_or_path
from pydantic import BaseModel, ConfigDict, Field, model_validator

MaterialCategory = Literal["character", "style", "prop", "background", "outfit"]

_OPAQUE_PROVIDER = re.compile(r"(?:llp|lmd)_[A-Za-z0-9_-]{8,160}$")
_INTERNAL_PROVIDER = re.compile(r"[a-z][a-z0-9_-]{1,63}$")
_INTERNAL_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/_-]{1,127}$")
_IDEMPOTENCY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


class MaterialTitleConsentRequest(BaseModel):
    """The same explicit consent fields used by Prompt Assistant jobs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    approved: bool = False
    external_egress: bool = False
    max_cost_micros: int | None = Field(default=None, ge=0, le=1_000_000_000)


class MaterialTitleSuggestionRequest(BaseModel):
    """Input accepted by ``POST /api/v1/materials/suggest-title``."""

    model_config = ConfigDict(extra="forbid")

    material_category: MaterialCategory
    tags: tuple[str, ...] = Field(default=(), max_length=256)
    caption: str | None = Field(default=None, max_length=16_000)
    hints: str | None = Field(default=None, max_length=4_000)
    provider_id: str | None = Field(default=None, min_length=2, max_length=176)
    model_id: str | None = Field(default=None, min_length=2, max_length=176)
    # Existing assistant clients use a nested consent object.  The root
    # aliases are accepted as well because the material endpoint's original
    # wire proposal listed these fields alongside provider/model.
    consent: MaterialTitleConsentRequest | None = None
    approved: bool | None = None
    external_egress: bool | None = None
    max_cost_micros: int | None = Field(default=None, ge=0, le=1_000_000_000)
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=256)

    @model_validator(mode="after")
    def validate_material_text(self) -> MaterialTitleSuggestionRequest:
        if len(self.tags) > 256:
            raise ValueError("tags must contain at most 256 entries")
        for value in self.tags:
            if not isinstance(value, str) or not value.strip() or len(value) > 240:
                raise ValueError("each tag must be a non-empty string of at most 240 characters")
            reject_prompt_source(value, "material.tags")
        for field_name, value in (("caption", self.caption), ("hints", self.hints)):
            if value is not None:
                reject_prompt_source(value, f"material.{field_name}")
        if self.provider_id is not None and not (
            _OPAQUE_PROVIDER.fullmatch(self.provider_id)
            or _INTERNAL_PROVIDER.fullmatch(self.provider_id)
        ):
            raise ValueError("provider_id must be a server-owned identifier")
        if self.model_id is not None and not (
            _OPAQUE_PROVIDER.fullmatch(self.model_id)
            or _INTERNAL_MODEL.fullmatch(self.model_id)
        ):
            raise ValueError("model_id must be a server-owned identifier")
        if self.provider_id is not None and self.model_id is None:
            # A provider may have more than one model.  The route can select a
            # server-owned default only when the client omitted both values.
            raise ValueError("provider_id and model_id must be supplied together")
        if self.model_id is not None and self.provider_id is None:
            raise ValueError("provider_id and model_id must be supplied together")
        if self.idempotency_key is not None and not _IDEMPOTENCY.fullmatch(self.idempotency_key):
            raise ValueError("idempotency_key is invalid")
        reject_secret_or_path(self.model_dump(mode="json"), "material.title_request")
        return self


def _value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, BaseModel):
        return getattr(value, key, default)
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _dump(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value


async def _call(value: Any, *args: Any, **kwargs: Any) -> Any:
    result = value(*args, **kwargs)
    return await result if inspect.isawaitable(result) else result


def _error(code: str, message: str, status_code: int, *, retryable: bool = False) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message, "retryable": retryable},
    )


def _public_provider_row(row: Any) -> tuple[str, str]:
    return str(_value(row, "provider_id", "")), str(_value(row, "model_id", ""))


def _resolve_provider_pair(
    registry: Any,
    requested_provider: str | None,
    requested_model: str | None,
    configured_pair: tuple[str | None, str | None] = (None, None),
) -> tuple[str, str, Any]:
    """Resolve public IDs through the live server-owned capability catalog."""

    capabilities_method = getattr(registry, "capabilities", None)
    if not callable(capabilities_method):
        raise ProviderUnavailable("provider catalog is unavailable")
    rows = tuple(capabilities_method() or ())
    if not rows:
        raise ProviderUnavailable("provider catalog is unavailable")

    # Configuration is deliberately read as an identifier only.  It never
    # reads .env/runtime content and never exposes a credential.
    configured_provider = (
        requested_provider
        or os.environ.get("GENERATION_STUDIO_ASSISTANT_LLM_PROVIDER", "").strip()
        or os.environ.get("assistant_llm_provider", "").strip()
        or (configured_pair[0] or "")
    )
    configured_model = (
        requested_model
        or os.environ.get("GENERATION_STUDIO_ASSISTANT_LLM_MODEL", "").strip()
        or os.environ.get("assistant_llm_model", "").strip()
        or (configured_pair[1] or "")
    )

    # A configured pair can use either public or canonical IDs.  Resolve it
    # only by an exact catalog match; never guess a model from arbitrary text.
    if configured_provider or configured_model:
        for row in rows:
            internal_provider, internal_model = _public_provider_row(row)
            public_provider = _value(row, "public_provider_id")
            public_model = _value(row, "public_model_id")
            provider_match = configured_provider in {internal_provider, public_provider}
            model_match = configured_model in {internal_model, public_model}
            if provider_match and model_match and bool(_value(row, "enabled", True)):
                return internal_provider, internal_model, row
        # When only a public provider is configured, use its server-owned
        # default model.  Request bodies still require an explicit pair.
        if configured_provider and not configured_model:
            candidates = [
                row for row in rows
                if configured_provider in {_value(row, "provider_id"), _value(row, "public_provider_id")}
                and bool(_value(row, "enabled", True))
            ]
            default = next((row for row in candidates if bool(_value(row, "default", False))), None)
            if default is None and len(candidates) == 1:
                default = candidates[0]
            if default is not None:
                provider_id, model_id = _public_provider_row(default)
                return provider_id, model_id, default
        raise ProviderUnavailable("provider/model is not in the server-owned catalog")

    # No request/config override: choose the catalog's explicit default, then
    # a configured local row.  The catalog remains the authority for this
    # fallback and can be changed without changing this route.
    default = next(
        (
            row
            for row in rows
            if bool(_value(row, "default", False)) and bool(_value(row, "enabled", True))
        ),
        None,
    )
    if default is None:
        default = next(
            (
                row
                for row in rows
                if bool(_value(row, "enabled", True)) and bool(_value(row, "local_only", False))
            ),
            None,
        )
    if default is None:
        raise ProviderUnavailable("no assistant provider is configured")
    provider_id, model_id = _public_provider_row(default)
    return provider_id, model_id, default


def _consent(payload: MaterialTitleSuggestionRequest) -> MaterialTitleConsentRequest:
    if payload.consent is not None:
        return payload.consent
    return MaterialTitleConsentRequest(
        approved=bool(payload.approved),
        external_egress=bool(payload.external_egress),
        max_cost_micros=payload.max_cost_micros,
    )


def _configured_pair_from_store(store: Any) -> tuple[str | None, str | None]:
    """Read optional server-side assistant defaults without reading secrets."""

    objects = [store, _value(store, "config"), _value(store, "settings")]
    for owner in objects:
        if owner is None:
            continue
        if isinstance(owner, Mapping):
            provider = owner.get("assistant_llm_provider") or owner.get("llm_provider")
            model = owner.get("assistant_llm_model") or owner.get("llm_model")
        else:
            provider = getattr(owner, "assistant_llm_provider", None) or getattr(owner, "llm_provider", None)
            model = getattr(owner, "assistant_llm_model", None) or getattr(owner, "llm_model", None)
        provider = provider.strip() if isinstance(provider, str) else None
        model = model.strip() if isinstance(model, str) else None
        if provider or model:
            return provider, model
    return None, None


def _title_request_text(payload: MaterialTitleSuggestionRequest) -> str:
    tags = tuple(tag.strip() for tag in payload.tags if tag.strip())
    # Keep the category/group information in the user message as well as the
    # server-owned system prompt. This makes fake providers and old prompt
    # asset packs obey the same prioritisation rule during a rolling deploy.
    lines = [
        "素材タイトル候補を作成してください。",
        f"素材カテゴリ: {payload.material_category}",
        "Taggerタグ（character / copyright groupを優先）: " + (", ".join(tags) or "なし"),
    ]
    if payload.caption:
        lines.append(f"caption: {payload.caption.strip()}")
    if payload.hints:
        lines.append(f"命名ヒント: {payload.hints.strip()}")
    lines.append("日本語タイトルを最大5件、各20文字以内目安で返してください。画像は入力しません。")
    return "\n".join(lines)[:16_000]


def _candidate_values(output: Any) -> list[Any]:
    """Extract the material-title typed envelope without exposing raw output."""

    raw = _dump(output)
    if isinstance(raw, Mapping):
        structured = raw.get("structured_content")
        if isinstance(structured, Mapping):
            for key in ("candidates", "title_candidates", "material_title_candidates", "items"):
                value = structured.get(key)
                if isinstance(value, (list, tuple)):
                    return list(value)
        for key in ("candidates", "title_candidates", "material_title_candidates"):
            value = raw.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
        # Some typed output models serialize their envelope directly.
        for key in ("titles", "items"):
            value = raw.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
        positive = raw.get("positive")
        if isinstance(positive, str) and positive.strip():
            return [positive.strip()]
    structured = getattr(output, "structured_content", None)
    if isinstance(structured, Mapping):
        for key in ("candidates", "title_candidates", "material_title_candidates", "items"):
            value = structured.get(key)
            if isinstance(value, (list, tuple)):
                return list(value)
    for key in ("candidates", "title_candidates", "material_title_candidates"):
        value = getattr(output, key, None)
        if isinstance(value, (list, tuple)):
            return list(value)
    positive = getattr(output, "positive", None)
    return [positive.strip()] if isinstance(positive, str) and positive.strip() else []


def _normalise_title(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = " ".join(unicodedata.normalize("NFKC", value).strip().split())
    if not value:
        return None
    return value[:20]


def _normalise_handle(value: Any, title: str, category: str) -> str:
    source = value if isinstance(value, str) and value.strip() else title
    source = unicodedata.normalize("NFKC", source)
    chars = [char for char in source if char.isalpha() or char.isnumeric() or char in "_-"]
    handle = "".join(chars)[:64]
    if not handle:
        handle = category
    # Category is an allowlisted ASCII fallback, so this should only fail if
    # a future category is added without updating the literal above.
    if not handle:
        handle = "material"
    return handle[:64]


def _unique_handle(base: str, occupied: set[str]) -> str:
    candidate = base
    suffix_number = 2
    while unicodedata.normalize("NFKC", candidate).casefold() in occupied:
        suffix = f"-{suffix_number}"
        candidate = f"{base[: max(1, 64 - len(suffix))]}{suffix}"
        suffix_number += 1
    occupied.add(unicodedata.normalize("NFKC", candidate).casefold())
    return candidate


async def _existing_handles(store: Any, scope: ScopeContext) -> set[str]:
    if store is None:
        return set()
    method = next(
        (
            getattr(store, name, None)
            for name in ("list_components", "list_prompt_components")
            if callable(getattr(store, name, None))
        ),
        None,
    )
    if method is None:
        return set()
    try:
        rows = await _call(
            method,
            scope,
            component_kind=None,
            role_id=None,
            # Handle uniqueness is enforced across the whole project,
            # including archived components.  A newly suggested material
            # must therefore avoid an archived handle as well.
            status=None,
            namespace_prefix=None,
            include_revisions=True,
        )
    except TypeError:
        rows = await _call(method, scope)
    handles: set[str] = set()
    for row in rows or ():
        handle = _value(row, "handle")
        if isinstance(handle, str) and handle:
            handles.add(unicodedata.normalize("NFKC", handle).casefold())
    return handles


async def _public_candidates(
    output: Any,
    *,
    component_store: Any,
    scope: ScopeContext,
    category: str,
) -> list[dict[str, str]]:
    occupied = await _existing_handles(component_store, scope)
    result: list[dict[str, str]] = []
    for value in _candidate_values(output):
        if len(result) >= 5:
            break
        item = _dump(value)
        if isinstance(item, str):
            title_value, handle_value, reason_value = item, None, None
        elif isinstance(item, Mapping):
            title_value = item.get("title") or item.get("label") or item.get("name")
            handle_value = item.get("handle")
            reason_value = item.get("reason")
        else:
            title_value, handle_value, reason_value = None, None, None
        title = _normalise_title(title_value)
        if title is None:
            continue
        handle = _unique_handle(_normalise_handle(handle_value, title, category), occupied)
        candidate: dict[str, str] = {"title": title, "handle": handle}
        if isinstance(reason_value, str) and reason_value.strip():
            reason = " ".join(reason_value.strip().split())[:240]
            reject_prompt_source(reason, "material.title_reason")
            candidate["reason"] = reason
        result.append(candidate)
    if not result:
        raise _error(
            "material_title_output_invalid",
            "素材タイトル候補の型付き出力を解釈できませんでした",
            502,
            retryable=True,
        )
    return result


async def _output_from_job(store: Any, scope: ScopeContext, job: Any) -> Any:
    """Read the typed output through the durable PromptDraft lineage.

    ``PromptGenerationJob`` intentionally contains no model output field. A
    successful worker writes the output to its immutable PromptRevision, so
    this helper never depends on a private/provider response projection.
    """

    direct = _value(job, "output")
    if direct is not None:
        return direct
    draft_id = _value(job, "draft_id")
    getter = getattr(store, "get_draft", None)
    if not draft_id or not callable(getter):
        return None
    try:
        draft = await _call(getter, scope, draft_id)
    except (KeyError, ScopeViolation):
        return None
    revision_id = _value(draft, "current_revision_id")
    revisions = _value(draft, "revisions", ()) or ()
    for revision in revisions:
        if revision_id is None or _value(revision, "revision_id") == revision_id:
            output = _value(revision, "output")
            if output is not None:
                return output
    return None


def _job_status(job: Any) -> str:
    value = _value(job, "status", "queued")
    return str(value)


def _job_id(job: Any) -> str:
    return str(_value(job, "job_id", ""))


def _job_category(job: Any) -> str:
    """Read the category from the server-owned title request text."""

    request = _value(job, "request")
    text = _value(request, "request", "")
    if isinstance(text, str):
        match = re.search(r"^素材カテゴリ:\s*(character|style|prop|background|outfit)\s*$", text, re.MULTILINE)
        if match:
            return match.group(1)
    return "character"


def create_materials_router(
    llm_store: Any,
    component_store: Any,
    scope_dependency: Callable[..., Any],
) -> APIRouter:
    """Create the authenticated material title route."""

    router = APIRouter(prefix="/api/v1/materials", tags=["materials"])

    async def _make_request(payload: MaterialTitleSuggestionRequest, scope: ScopeContext) -> tuple[PromptRequest, Any]:
        providers = getattr(llm_store, "providers", None)
        if providers is None:
            raise ProviderUnavailable("Prompt Assistant provider catalog is unavailable")
        provider_id, model_id, capability = _resolve_provider_pair(
            providers,
            payload.provider_id,
            payload.model_id,
            _configured_pair_from_store(llm_store),
        )
        consent = _consent(payload)
        requires_egress = bool(_value(capability, "requires_external_egress", False))
        supports_budget = bool(_value(capability, "supports_cost_budget", False))
        if requires_egress and not (consent.approved and consent.external_egress):
            raise _error("assistant_external_egress_consent_required", "外部 provider の利用には同意が必要です", 422)
        if not requires_egress and consent.external_egress:
            raise _error("assistant_external_egress_not_allowed", "この provider は外部 egress を受け付けません", 422)
        if supports_budget and (consent.max_cost_micros is None or consent.max_cost_micros <= 0):
            raise _error("assistant_cost_budget_required", "この provider には正の max_cost_micros が必要です", 422)
        if not supports_budget and consent.max_cost_micros not in {None, 0}:
            raise _error("assistant_cost_budget_not_supported", "この provider は max_cost_micros を受け付けません", 422)

        request = PromptRequest(
            media="image",
            purpose="material_title",
            request=_title_request_text(payload),
            provider_id=provider_id,
            model_id=model_id,
            external_egress_approved=bool(consent.approved and consent.external_egress),
            max_cost_micros=consent.max_cost_micros if supports_budget else None,
            timeout_ms=120_000,
            idempotency_key=payload.idempotency_key or f"material-title-{uuid4().hex}",
            # Material-title jobs never carry context assets or image bytes.
            context_asset_ids=(),
        )
        return request, capability

    async def _get_title_job(scope: ScopeContext, job_id: str) -> Any:
        getter = getattr(llm_store, "get_job", None)
        if not callable(getter):
            raise ProviderUnavailable("Prompt Assistant job persistence is unavailable")
        try:
            job = await _call(getter, scope, job_id)
        except (KeyError, ScopeViolation) as exc:
            raise _error("material_title_job_not_found", "素材タイトル job が見つかりません", 404) from exc
        if _value(job, "purpose") != "material_title":
            raise _error("material_title_job_not_found", "素材タイトル job が見つかりません", 404)
        return job

    @router.post("/suggest-title", response_model=None)
    async def suggest_title(
        payload: MaterialTitleSuggestionRequest,
        request: Request,
        scope: ScopeContext = Depends(scope_dependency),
    ) -> Response:
        try:
            if not scope.project_id:
                raise _error("assistant_project_scope_required", "素材タイトル生成には project scope が必要です", 422)
            if not callable(getattr(llm_store, "create_job", None)):
                raise ProviderUnavailable("Prompt Assistant job persistence is unavailable")
            prompt_request, capability = await _make_request(payload, scope)
            job = await _call(llm_store.create_job, scope, prompt_request)

            # Fake provider execution is safe and useful for API contract tests.
            # All real providers remain worker-owned; the API returns the
            # durable job receipt without invoking an adapter here.
            provider_kind = str(_value(capability, "provider_kind", ""))
            processor = getattr(llm_store, "process_job", None)
            if (
                provider_kind == "fake"
                or prompt_request.provider_id == "fake"
                or prompt_request.provider_id == "llp_fake_local"
            ) and callable(processor):
                await _call(processor, scope, _job_id(job))
                completed = await _get_title_job(scope, _job_id(job))
                if _job_status(completed) == "succeeded":
                    output = await _output_from_job(llm_store, scope, completed)
                    candidates = await _public_candidates(
                        output,
                        component_store=component_store,
                        scope=scope,
                        category=payload.material_category,
                    )
                    return JSONResponse(status_code=status.HTTP_200_OK, content={"candidates": candidates})

            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={"job_id": _job_id(job), "status": _job_status(job)},
            )
        except HTTPException:
            raise
        except IdempotencyConflict as exc:
            raise _error("material_title_idempotency_conflict", "同じ idempotency key に別の素材タイトル要求があります", 409) from exc
        except (ProviderUnavailable, LLMError, ValueError, TypeError) as exc:
            # Do not return provider response text, credentials, or a raw
            # parser exception at the API boundary.
            raise _error("material_title_generation_unavailable", "素材タイトル生成を開始できません", 503, retryable=True) from exc

    @router.get("/suggest-title/{job_id}", response_model=None)
    async def get_suggested_title(
        job_id: str,
        scope: ScopeContext = Depends(scope_dependency),
    ) -> Response:
        if not re.fullmatch(r"pgj_[A-Za-z0-9_-]{8,160}", job_id):
            raise _error("material_title_job_not_found", "素材タイトル job が見つかりません", 404)
        try:
            job = await _get_title_job(scope, job_id)
            state = _job_status(job)
            if state in {"queued", "running", "recovering"}:
                return JSONResponse(status_code=status.HTTP_200_OK, content={"job_id": job_id, "status": state})
            if state == "failed":
                raise _error("material_title_generation_failed", "素材タイトル生成に失敗しました", 502, retryable=True)
            if state == "cancelled":
                raise _error("material_title_generation_cancelled", "素材タイトル生成はキャンセルされました", 409)
            candidates = await _public_candidates(
                await _output_from_job(llm_store, scope, job),
                component_store=component_store,
                scope=scope,
                category=_job_category(job),
            )
            # The category is already part of the immutable request text. It
            # is intentionally not copied from raw request snapshots here.
            return JSONResponse(status_code=status.HTTP_200_OK, content={"candidates": candidates})
        except HTTPException:
            raise
        except (ProviderUnavailable, LLMError, ValueError, TypeError) as exc:
            raise _error("material_title_generation_unavailable", "素材タイトル結果を取得できません", 503, retryable=True) from exc

    return router


__all__ = [
    "MaterialTitleConsentRequest",
    "MaterialTitleSuggestionRequest",
    "create_materials_router",
]
