"""Storyboard automation の既存 Prompt/Model 投影。

このモジュールは新しい prompt engine や model/LoRA catalog を持たない。
Storyboard で選ばれた component_revision_id を既存 Variation
Component store から scope 付きで再解決し、既存 template evaluator と
shortcode dictionary を通して Sequence item へ投影するだけである。

router/coordinator は次の依存を context へ注入する。

* scope: 現在の ScopeContext
* component_revision_store (または variation_store):
  get_component_revision(scope, revision_id) を持つ既存 store
* image_model_selection: 既に解決済みの ImageSelectionSnapshot /
  ResolvedImageSelection または同等 mapping
* shortcode_dictionary: 既存 ShortcodeDictionary またはその JSON

非同期 store を使用するため公開 factory は async である。compiler は
model/LoRA の自動選択を行わず、request/Sequence/model selection に既に
記録された値を trace へ投影する。
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from pydantic import BaseModel

from .prompt_profiles import PromptProfile, resolve_prompt_profile
from .prompt_shortcodes import (
    ShortcodeDictionary,
    ShortcodeEntry,
    ShortcodeExpansionContext,
    build_shortcode_dictionary_from_dict,
    expand_prompt_shortcodes,
)
from .variation_dynamic_prompt import evaluate_prompt_template
from .variation_program import (
    PromptComponentKind,
    PromptComponentRevision,
    PromptEvaluationResult,
    normalize_prompt_renderer_target,
    render_typed_prompt_atom,
    rewrite_prompt_emphasis,
)

COMPILER_CONTRACT_VERSION = "storyboard-automation-prompt.v1"
_MATERIAL_ROLE_ALIASES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("location", ("location", "background", "place"), "background"),
    ("character", ("character", "characters"), "character"),
    ("outfit", ("outfit", "clothing", "costume"), "outfit"),
    ("emotion", ("emotion", "expression", "feeling"), "expression"),
)
_OPTIONAL_MATERIAL_ROLE_ALIASES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("pose", ("pose",), "pose"),
)
_ROLE_SHORTCODE_TO_MATERIAL = {
    "location": "location",
    "background": "location",
    "character": "character",
    "outfit": "outfit",
    "emotion": "emotion",
    "expression": "emotion",
}
_SHORTCODE_TOKEN_RE = re.compile(r"(?<!:)(?P<escape>\\)?<(?P<token>[^<>:]+)>")
_LORA_KEY_RE = re.compile(
    r"^lora(?:[_-]?(?P<slot>[1-4]))?[_-]?(?P<field>id|resource_id|adapter_id|strength|enabled)$",
    re.IGNORECASE,
)
_SECRET_OR_PATH_RE = re.compile(
    r"(?:token|secret|password|credential|authorization|cookie|api[_-]?key|path|endpoint|host|workflow|graph)",
    re.IGNORECASE,
)
_SAFE_SETTING_RE = re.compile(
    r"^(?:width|height|steps|cfg|guidance|sampler|scheduler|seed|denoise|clip[_-]?skip|noise|quality|scale|strength|batch|"
    r"aspect(?:[_-]?ratio)?|upscale|tile|lora(?:[_-]?[1-4])?(?:[_-]?(?:id|resource[_-]?id|adapter[_-]?id|strength|enabled))?)$",
    re.IGNORECASE,
)


class StoryboardPromptCompilerError(RuntimeError):
    """入力または既存 revision の整合性エラー。"""


class StoryboardPromptCompilerUnavailable(StoryboardPromptCompilerError):
    """既存 store/dictionary/model selection が未接続。"""


class StoryboardPromptCompilerMismatch(StoryboardPromptCompilerError):
    """保存済み選択と実 store/model の identity が一致しない。"""


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _value(value: Any, *names: str, default: Any = None) -> Any:
    source = _mapping(value)
    for name in names:
        if name in source:
            return source[name]
        candidate = getattr(value, name, None)
        if candidate is not None:
            return candidate
    return default


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(child) for child in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _digest(value: Any) -> str:
    payload = json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _bounded_text(value: Any, limit: int = 100_000) -> str:
    return str(value or "").strip()[:limit]


def _scope_ids(scope: Any) -> tuple[str | None, str | None]:
    return (
        _value(scope, "workspace_id", default=None),
        _value(scope, "project_id", default=None),
    )


def _check_scope(value: Any, scope: Any, *, label: str) -> None:
    workspace, project = _scope_ids(scope)
    row = _mapping(value)
    row_workspace = row.get("workspace_id")
    row_project = row.get("project_id")
    if row_workspace not in (None, "") and workspace not in (None, row_workspace):
        raise StoryboardPromptCompilerMismatch(f"{label} is outside the current workspace scope")
    if row_project not in (None, "") and project not in (None, row_project):
        raise StoryboardPromptCompilerMismatch(f"{label} is outside the current project scope")


def _materials_source(
    sequence: Any,
    state: Mapping[str, Any],
    request: Any,
    context: Mapping[str, Any],
) -> Mapping[str, Any]:
    candidates = (
        _value(request, "material_selection", default=None),
        _value(context, "material_selection", default=None),
        _value(state.get("materials", {}), "selection", default=None),
        _value(sequence, "provenance", default={}),
    )
    for candidate in candidates:
        source = _mapping(candidate)
        if "materials" in source and isinstance(source["materials"], Mapping):
            return dict(source["materials"])
        if any(key in source for _, aliases, _ in _MATERIAL_ROLE_ALIASES for key in aliases):
            return source
    raise StoryboardPromptCompilerUnavailable("Storyboard material selection is not configured")


def _item_uses_drawn_pose(item: Any) -> bool:
    overrides = _mapping(_value(item, "overrides", default={}))
    envelope = overrides.get("storyboard_planner_scene.v1")
    if not isinstance(envelope, Mapping):
        return False
    delta = envelope.get("delta")
    if not isinstance(delta, Mapping):
        return False
    flag = delta.get("uses_drawn_pose", delta.get("usesDrawnPose"))
    return flag is True


def _material_ref(source: Mapping[str, Any], role: str) -> dict[str, Any]:
    raw: Any = None
    component_role = role
    for target_role, aliases, component_role in (*_MATERIAL_ROLE_ALIASES, *_OPTIONAL_MATERIAL_ROLE_ALIASES):
        if target_role == role:
            raw = next((source[key] for key in aliases if key in source), None)
            break
    if raw is None:
        raise StoryboardPromptCompilerUnavailable(f"Storyboard material role is missing: {role}")
    value = _mapping(raw)
    component_id = value.get("component_id") or value.get("candidate_id") or value.get("componentId")
    revision_id = (
        value.get("component_revision_id")
        or value.get("candidate_revision_id")
        or value.get("componentRevisionId")
    )
    if not component_id or not revision_id:
        raise StoryboardPromptCompilerUnavailable(f"Storyboard material role {role} has no pinned revision")
    raw_revision = value.get("revision")
    revision: int | None
    try:
        revision = int(raw_revision) if raw_revision is not None else None
    except (TypeError, ValueError) as exc:
        raise StoryboardPromptCompilerMismatch(f"Storyboard material role {role} has an invalid revision") from exc
    return {
        "storyboard_role": role,
        "component_role": component_role,
        "component_id": str(component_id),
        "component_revision_id": str(revision_id),
        "revision": revision,
        "label": _bounded_text(value.get("label"), 400),
        "namespace_path": _bounded_text(value.get("namespace_path"), 512),
        "checksum": _bounded_text(value.get("checksum"), 128),
    }


async def _resolve_revision(
    ref: Mapping[str, Any],
    *,
    scope: Any,
    context: Mapping[str, Any],
) -> PromptComponentRevision:
    revision_id = str(ref["component_revision_id"])
    raw: Any = None
    provided = context.get("component_revisions") or context.get("material_revisions")
    if isinstance(provided, Mapping):
        raw = provided.get(revision_id) or provided.get(str(ref["component_id"]))
    elif isinstance(provided, (list, tuple)):
        raw = next(
            (
                item
                for item in provided
                if str(_value(item, "component_revision_id", "id", default="")) == revision_id
            ),
            None,
        )
    if raw is None:
        store = (
            context.get("component_revision_store")
            or context.get("variation_store")
            or context.get("prompt_component_store")
        )
        getter = getattr(store, "get_component_revision", None) if store is not None else None
        if not callable(getter):
            raise StoryboardPromptCompilerUnavailable(
                "Variation Component revision store is not configured"
            )
        try:
            raw = getter(scope, revision_id)
        except TypeError:
            raw = getter(revision_id, scope=scope)
        raw = await _maybe(raw)
    if raw is None:
        raise StoryboardPromptCompilerUnavailable(f"Prompt Component revision is unavailable: {revision_id}")
    _check_scope(raw, scope, label=f"Prompt Component revision {revision_id}")
    data = _mapping(raw)
    # PostgreSQL stores role/kind/status on the stable component, while the
    # immutable revision projection can carry default None/empty values.
    # Resolve those fields from the same scoped component, never from the
    # client-supplied material role.
    if not data.get("role_id"):
        store = context.get("component_revision_store") or context.get("variation_store") or context.get("prompt_component_store")
        component_getter = getattr(store, "get_component", None) if store is not None else None
        if callable(component_getter):
            component = await _maybe(component_getter(scope, str(ref["component_id"])))
            _check_scope(component, scope, label="Prompt Component")
            stable = _mapping(component)
            if str(stable.get("component_id") or "") != str(ref["component_id"]):
                raise StoryboardPromptCompilerMismatch("selected component identity changed")
            for key in ("role_id", "namespace_path", "component_kind", "status"):
                if stable.get(key) is not None:
                    data[key] = stable[key]
    # Existing aggregate adapters may wrap a revision under revision or
    # latest_revision. A pinned revision ID is still authoritative.
    nested = data.get("revision") if isinstance(data.get("revision"), Mapping) else data.get("latest_revision")
    if isinstance(nested, Mapping) and not data.get("positive_segments") and not data.get("template_source"):
        merged = dict(data)
        merged.update(dict(nested))
        data = merged
    data.setdefault("component_id", ref["component_id"])
    data.setdefault("component_revision_id", revision_id)
    data.setdefault("namespace_path", ref.get("namespace_path") or "storyboard/automation")
    data.setdefault("role_id", ref["component_role"])
    data.setdefault("component_kind", PromptComponentKind.SELECTABLE.value)
    data.setdefault("status", "active")
    if data.get("id") and not data.get("component_revision_id"):
        data["component_revision_id"] = data["id"]
    try:
        revision = PromptComponentRevision.model_validate(data)
    except (TypeError, ValueError) as exc:
        raise StoryboardPromptCompilerMismatch(f"Prompt Component revision {revision_id} is invalid") from exc
    if revision.component_revision_id != revision_id:
        raise StoryboardPromptCompilerMismatch("selected component revision identity changed")
    if revision.component_id != str(ref["component_id"]):
        raise StoryboardPromptCompilerMismatch("selected component identity changed")
    if str(revision.role_id or "") != str(ref["component_role"]):
        raise StoryboardPromptCompilerMismatch("selected component role changed")
    component_kind = (
        revision.component_kind.value
        if hasattr(revision.component_kind, "value")
        else str(revision.component_kind)
    )
    if component_kind != PromptComponentKind.SELECTABLE.value:
        raise StoryboardPromptCompilerMismatch("selected component is not selectable")
    expected_revision = ref.get("revision")
    if expected_revision is not None and revision.revision != expected_revision:
        raise StoryboardPromptCompilerMismatch("selected component revision number changed")
    expected_checksum = str(ref.get("checksum") or "")
    if expected_checksum and revision.checksum and revision.checksum != expected_checksum:
        raise StoryboardPromptCompilerMismatch("selected component revision checksum changed")
    status = revision.status.value if hasattr(revision.status, "value") else str(revision.status)
    if status != "active":
        raise StoryboardPromptCompilerMismatch("selected component revision is not active")
    return revision


def _fragment_resolver(
    revisions: Iterable[PromptComponentRevision],
    context: Mapping[str, Any],
) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    extra = context.get("fragment_revisions") or context.get("prompt_fragments") or ()
    values = [
        *revisions,
        *(
            extra.values()
            if isinstance(extra, Mapping)
            else extra
            if isinstance(extra, (list, tuple))
            else ()
        ),
    ]
    for raw in values:
        source = _mapping(raw)
        kind = source.get("component_kind")
        if kind not in (PromptComponentKind.FRAGMENT, "fragment"):
            continue
        path = str(source.get("namespace_path") or "").strip()
        if not path:
            continue
        segments = source.get("positive_segments") or ()
        text = " ".join(str(_value(item, "template_source", default="")) for item in segments)
        result[path] = {
            "revision_id": str(source.get("component_revision_id") or source.get("id") or ""),
            "template_source": text or str(source.get("template_source") or ""),
        }
    return result


def _variables(
    sequence: Any,
    item: Any,
    refs: Mapping[str, Mapping[str, Any]],
    context: Mapping[str, Any],
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    supplied = context.get("variables")
    if isinstance(supplied, Mapping):
        values.update(deepcopy(dict(supplied)))
    for role, ref in refs.items():
        label = ref.get("label") or ref.get("component_id")
        values[f"storyboard.{role}"] = label
        values[f"material.{role}"] = label
    values["scene.title"] = _value(item, "title", default="")
    values["scene.description"] = _value(item, "description", default="")
    values["sequence.title"] = _value(sequence, "title", default="")
    return values


def _result_trace(result: Any) -> dict[str, Any]:
    if isinstance(result, PromptEvaluationResult):
        data = result.model_dump(mode="json")
    else:
        data = _jsonable(result)
    return {
        key: data[key]
        for key in ("rendered_text", "variable_traces", "reference_traces", "choice_traces", "variables")
        if isinstance(data, Mapping) and key in data
    }


def _evaluate_revision(
    revision: PromptComponentRevision,
    *,
    role: str,
    variables: Mapping[str, Any],
    resolver: Mapping[str, Any],
    seed: int,
    ordinal: int,
    profile: PromptProfile | None = None,
) -> tuple[str, str, dict[str, Any]]:
    component_variables = dict(variables)
    positive_parts: list[str] = []
    positive_trace: list[dict[str, Any]] = []
    segments = tuple(revision.positive_segments or ())
    for segment in segments:
        source = _bounded_text(_value(segment, "template_source", default=""))
        if not source:
            continue
        literal = bool(_value(segment, "literal_tag", default=False))
        if literal:
            result: Any = {
                "rendered_text": source,
                "variables": {},
                "variable_traces": (),
                "reference_traces": (),
                "choice_traces": (),
            }
        else:
            result = evaluate_prompt_template(
                source,
                resolver=resolver,
                master_seed=seed,
                combination_ordinal=ordinal,
                stage_id=f"storyboard:{role}",
                component_revision_id=revision.component_revision_id,
                labels={f"role:{role}"},
                variables=component_variables,
            )
        rendered = _bounded_text(_value(result, "rendered_text", default=""))
        if rendered:
            if profile is not None:
                rendered = render_typed_prompt_atom(
                    {"atom_key": str(_value(segment, "segment_key", default="")),
                     "text": rendered, "category": str(_value(segment, "category", default="")),
                     "weight": _value(segment, "weight", default=1), "literal_tag": literal},
                    profile=profile,
                )
            positive_parts.append(rendered)
        result_variables = _value(result, "variables", default={})
        if isinstance(result_variables, Mapping):
            component_variables.update(result_variables)
        positive_trace.append(
            {
                "segment_key": _bounded_text(_value(segment, "segment_key", default=""), 160),
                "source": source,
                "rendered_text": rendered,
                "evaluation": _result_trace(result),
            }
        )
    negative_source = _bounded_text(revision.negative_template_source)
    negative_result: Any = None
    negative = ""
    if negative_source:
        negative_result = evaluate_prompt_template(
            negative_source,
            resolver=resolver,
            master_seed=seed,
            combination_ordinal=ordinal,
            stage_id=f"storyboard:{role}",
            component_revision_id=revision.component_revision_id,
            labels={f"role:{role}"},
            variables=component_variables,
        )
        negative = _bounded_text(_value(negative_result, "rendered_text", default=""))
    trace = {
        "role": role,
        "component_id": revision.component_id,
        "component_revision_id": revision.component_revision_id,
        "revision": revision.revision,
        "label": revision.label,
        "namespace_path": revision.namespace_path,
        "checksum": revision.checksum,
        "positive_segments": positive_trace,
        "negative": {
            "source": negative_source,
            "rendered_text": negative,
            "evaluation": _result_trace(negative_result) if negative_result is not None else {},
        },
    }
    positive = ", ".join(part for part in positive_parts if part)
    natural = _bounded_text(getattr(revision, "natural_text", None))
    if profile is not None and natural:
        if profile.text_mode == "natural":
            positive = natural
        elif profile.text_mode == "hybrid":
            positive = ", ".join(filter(None, (positive, natural)))
    return positive, negative, trace


def _selection_projection(value: Any, selection_id: str) -> dict[str, Any]:
    source = _mapping(value)
    nested = source.get("selection") or source.get("resolved")
    if isinstance(nested, Mapping):
        merged = dict(nested)
        merged.update({key: child for key, child in source.items() if child is not None})
        source = merged
    actual_id = str(
        source.get("image_model_selection_id")
        or source.get("selection_id")
        or source.get("id")
        or selection_id
    )
    if actual_id != selection_id:
        raise StoryboardPromptCompilerMismatch("selected image model identity changed")
    return {
        "image_model_selection_id": actual_id,
        "engine_id": source.get("engine_id"),
        "family_id": source.get("family_id"),
        "model_id": source.get("model_id"),
        "provider_id": source.get("provider_id"),
        "provider_model_id": source.get("provider_model_id"),
        "external_model_id": source.get("external_model_id"),
        "novelai_api_model_id": source.get("novelai_api_model_id"),
        "workflow_definition_id": source.get("workflow_definition_id"),
        "workflow_version_id": source.get("workflow_version_id"),
        "workflow_hash": source.get("workflow_hash"),
        "compiler_version": source.get("compiler_version"),
        "renderer_target": source.get("renderer_target") or source.get("prompt_renderer_target"),
        "model_family": source.get("model_family") or source.get("family_id") or source.get("provider_family"),
        "provider_family": source.get("provider_family"),
        "recommendation": source.get("recommendation"),
        "recommendation_catalog": source.get("recommendation_catalog"),
        "base_model_label": source.get("base_model_label"),
        "settings": source.get("settings") or source.get("generation_settings") or {},
        "loras": source.get("loras") or source.get("lora_selections") or (),
    }


async def _resolve_model(sequence: Any, request: Any, context: Mapping[str, Any]) -> dict[str, Any]:
    selection_id = str(
        _value(request, "image_model_selection_id", default=None)
        or _value(sequence, "image_model_selection_id", default="")
        or _value(context, "image_model_selection_id", default=None)
    )
    if not selection_id:
        raise StoryboardPromptCompilerUnavailable("image model selection is not configured")
    raw = (
        context.get("image_model_selection")
        or context.get("selected_model")
        or context.get("model_selection")
    )
    if raw is None:
        resolver = context.get("image_selection_resolver") or context.get("selection_resolver")
        if callable(resolver):
            try:
                raw = resolver(selection_id)
            except TypeError:
                raw = resolver(selection_id=selection_id)
            raw = await _maybe(raw)
    if raw is None:
        provenance = _value(sequence, "provenance", default={})
        if isinstance(provenance, Mapping):
            raw = provenance.get("image_model_selection") or provenance.get("image_selection")
    if raw is None:
        raise StoryboardPromptCompilerUnavailable(
            "resolved image model selection is required; an opaque ID alone is not enough"
        )
    return _selection_projection(raw, selection_id)


def _renderer_target(model: Mapping[str, Any]) -> str:
    direct = model.get("renderer_target")
    if direct:
        return normalize_prompt_renderer_target(direct)
    # Catalog family IDs are opaque; its public base label carries the
    # actual model family when the executor is the generic ComfyUI provider.
    label = str(model.get("base_model_label") or "").strip().casefold()
    if label in {"sdxl", "anima", "novelai"}:
        return normalize_prompt_renderer_target("stable_diffusion" if label == "anima" else label)
    return normalize_prompt_renderer_target(
        model.get("provider_family")
        or model.get("provider_id")
        or model.get("model_family")
        or model.get("model_id"),
        default="plain",
    )


def _safe_settings(value: Any) -> dict[str, Any]:
    source = _mapping(value)
    result: dict[str, Any] = {}
    for key, child in source.items():
        name = str(key)
        if _SECRET_OR_PATH_RE.search(name) or not _SAFE_SETTING_RE.fullmatch(name):
            continue
        if isinstance(child, (str, int, float, bool)) or child is None:
            result[name] = child
        elif isinstance(child, (list, tuple)):
            result[name] = [_jsonable(item) for item in child[:16]]
    return result


def _settings_for_trace(
    sequence: Any,
    request: Any,
    model: Mapping[str, Any],
    items: Sequence[Any],
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for value in (
        model.get("settings"),
        _value(sequence, "common_presets", default={}),
        _value(sequence, "common_overrides", default={}),
        _value(request, "generation_settings", default={}),
    ):
        merged.update(_safe_settings(value))
    for item in items:
        for value in (_value(item, "presets", default={}), _value(item, "overrides", default={})):
            merged.update(_safe_settings(value))
    return merged


def _lora_trace(model: Mapping[str, Any], settings: Mapping[str, Any]) -> list[dict[str, Any]]:
    values: list[dict[str, Any]] = []
    for source in (model.get("loras"), settings.get("loras"), settings.get("lora_selections")):
        if isinstance(source, (list, tuple)):
            for raw in source:
                row = _mapping(raw)
                adapter_id = row.get("resource_id") or row.get("adapter_id") or row.get("id")
                if adapter_id:
                    values.append(
                        {
                            "resource_id": str(adapter_id),
                            "strength": row.get("strength"),
                            "enabled": row.get("enabled"),
                        }
                    )
    slots: dict[str, dict[str, Any]] = {}
    for key, value in settings.items():
        match = _LORA_KEY_RE.fullmatch(str(key))
        if not match or value in (None, ""):
            continue
        slot = match.group("slot") or "1"
        field = match.group("field").lower().replace("resource_id", "id").replace("adapter_id", "id")
        slots.setdefault(slot, {})[field] = value
    for slot, row in sorted(slots.items()):
        adapter_id = row.get("id")
        if adapter_id:
            values.append(
                {
                    "slot": int(slot),
                    "resource_id": str(adapter_id),
                    "strength": row.get("strength"),
                    "enabled": row.get("enabled"),
                }
            )
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in values:
        key = (row.get("slot"), row.get("resource_id"), row.get("strength"), row.get("enabled"))
        unique.setdefault(key, row)
    return list(unique.values())


def _dictionary(value: Any) -> ShortcodeDictionary | None:
    if value is None:
        return None
    if isinstance(value, ShortcodeDictionary):
        return value
    source = _mapping(value)
    if "entries" not in source:
        source = {"entries": source}
    return build_shortcode_dictionary_from_dict(source)


def _derived_shortcode_dictionary(
    *,
    refs: Mapping[str, Mapping[str, Any]],
    material_values: Mapping[str, str],
    revisions: Mapping[str, PromptComponentRevision],
    model: Mapping[str, Any],
    base_dictionary: ShortcodeDictionary | None = None,
    channel: str,
) -> ShortcodeDictionary | None:
    """Build only role tokens from one Scene's evaluated component values.

    There is no durable ShortcodeDictionary store in the current runtime.
    This projection therefore uses only the already selected Variation
    revisions' evaluated values and the resolved model identity. It
    deliberately does not turn Tag Dictionary vocabulary into shortcode
    entries or invent model-specific aliases. Nested/unknown tokens remain
    visible to the normal expansion result and are rejected by the automation
    boundary below.
    """

    role_shortcode_keys: dict[str, tuple[str, ...]] = {
        "location": ("location", "background"),
        "character": ("character",),
        "outfit": ("outfit",),
        "emotion": ("emotion", "expression"),
    }
    entries: dict[str, dict[str, Any]] = {}
    source_refs: list[dict[str, Any]] = []
    source_values: dict[str, str] = {}
    role_keys = {
        key
        for aliases in role_shortcode_keys.values()
        for key in aliases
    }
    if base_dictionary is not None:
        for key, entry in base_dictionary.entries.items():
            if key not in role_keys:
                entries[key] = entry.model_dump(mode="python")
    for role, keys in role_shortcode_keys.items():
        evaluated_value = _bounded_text(material_values.get(role, ""))
        if not evaluated_value:
            continue
        source_values[role] = evaluated_value
        ref = refs[role]
        choice_values = tuple(
            value
            for value in (
                ref.get("component_id"),
                ref.get("component_revision_id"),
                ref.get("label"),
            )
            if isinstance(value, str) and value
        )
        selection_tags = {
            choice: evaluated_value
            for choice in dict.fromkeys(choice_values)
        }
        for key in keys:
            entries[key] = {
                "key": key,
                "default_tags": evaluated_value,
                "selection_tags": selection_tags,
                "category": role,
                "description": "selected Variation Component revision",
            }
        source_refs.append(
            {
                "role": role,
                "component_id": revisions[role].component_id,
                "component_revision_id": revisions[role].component_revision_id,
                "revision": revisions[role].revision,
                "checksum": revisions[role].checksum,
            }
        )
    if not entries:
        return None
    model_projection = {
        key: model.get(key)
        for key in (
            "image_model_selection_id",
            "engine_id",
            "family_id",
            "model_id",
            "provider_id",
            "provider_model_id",
            "compiler_version",
        )
        if model.get(key) not in (None, "")
    }
    digest = _digest(
        {
            "contract_version": "variation-component-shortcodes.v1",
            "channel": channel,
            "base_dictionary": (
                {
                    "dictionary_id": base_dictionary.dictionary_id,
                    "revision": base_dictionary.revision,
                }
                if base_dictionary is not None
                else None
            ),
            "model": model_projection,
            "sources": source_refs,
            "source_values": source_values,
            "entry_keys": sorted(entries),
        }
    )
    dictionary_id = (
        base_dictionary.dictionary_id
        if base_dictionary is not None
        else "variation-components:" + str(model["image_model_selection_id"])
    )
    return ShortcodeDictionary(
        dictionary_id=dictionary_id,
        revision=int(digest[:15], 16) or 1,
        entries={
            key: ShortcodeEntry.model_validate(value)
            for key, value in entries.items()
        },
        metadata={
            "source": (
                "variation_component_revisions_overlay"
                if base_dictionary is not None
                else "variation_component_revisions"
            ),
            "contract_version": "variation-component-shortcodes.v1",
            "channel": channel,
            "base_dictionary": (
                {
                    "dictionary_id": base_dictionary.dictionary_id,
                    "revision": base_dictionary.revision,
                }
                if base_dictionary is not None
                else None
            ),
            "model": model_projection,
            "source_revisions": source_refs,
            "source_values": source_values,
            "entry_keys": sorted(entries),
        },
    )


def _used_material_shortcode_roles(text: str) -> set[str]:
    roles: set[str] = set()
    for match in _SHORTCODE_TOKEN_RE.finditer(text or ""):
        if match.group("escape"):
            continue
        role = _ROLE_SHORTCODE_TO_MATERIAL.get(
            str(match.group("token") or "").strip().casefold()
        )
        if role is not None:
            roles.add(role)
    return roles


def _shortcode_selections(
    refs: Mapping[str, Mapping[str, Any]],
    context: Mapping[str, Any],
) -> dict[str, str]:
    values: dict[str, str] = {}
    supplied = context.get("shortcode_selections") or context.get("prompt_selections")
    if isinstance(supplied, Mapping):
        values.update({str(key): str(child) for key, child in supplied.items() if child not in (None, "")})
    for role, ref in refs.items():
        selected = str(ref.get("label") or ref.get("component_id") or "")
        if not selected:
            continue
        values.setdefault(role, selected)
        if role == "location":
            values.setdefault("background", selected)
        if role == "emotion":
            values.setdefault("expression", selected)
    return values


def _resolve_story_context(
    sequence: Any,
    item: Any,
    context: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve story-wide appearance and character continuity context.

    Checked in priority order:
    1. Explicit story_context / character_context / reusable_context in compiler context
    2. Item-level storyboard scene envelope overrides['storyboard_scene']['context']
    3. Sequence-level provenance['storyboard_planner']['context']
    4. Sequence-level character
    """
    for key in ("story_context", "character_context", "reusable_context"):
        candidate = context.get(key)
        if isinstance(candidate, Mapping) and candidate:
            return dict(candidate)

    overrides = _mapping(_value(item, "overrides", default={}))
    scene_envelope = overrides.get("storyboard_scene") or overrides.get("storyboardScene")
    if isinstance(scene_envelope, Mapping):
        candidate = scene_envelope.get("context")
        if isinstance(candidate, Mapping) and candidate:
            return dict(candidate)

    provenance = _mapping(_value(sequence, "provenance", default={}))
    planner_envelope = provenance.get("storyboard_planner") or provenance.get("storyboardPlanner")
    if isinstance(planner_envelope, Mapping):
        candidate = planner_envelope.get("context")
        if isinstance(candidate, Mapping) and candidate:
            return dict(candidate)

    character = _mapping(_value(sequence, "character", default={}))
    if character:
        return dict(character)

    return {}


def _merge_material_with_continuity(material_text: str, continuity_text: str) -> str:
    """Merge pinned material tags with concrete appearance continuity tags without duplication."""
    material_clean = (material_text or "").strip()
    continuity_clean = (continuity_text or "").strip()
    if not material_clean:
        return continuity_clean
    if not continuity_clean:
        return material_clean
    if continuity_clean.casefold() in material_clean.casefold():
        return material_clean
    if material_clean.casefold() in continuity_clean.casefold():
        return continuity_clean

    mat_tokens = [tok.strip() for tok in material_clean.split(",") if tok.strip()]
    mat_lower = {tok.casefold() for tok in mat_tokens}
    cont_tokens = [tok.strip() for tok in continuity_clean.split(",") if tok.strip() and tok.strip().casefold() not in mat_lower]
    return ", ".join([*mat_tokens, *cont_tokens])


async def storyboard_automation_prompt_compiler(
    sequence: Any,
    state: Mapping[str, Any],
    request: Any,
    context: Mapping[str, Any],
) -> dict[str, Any]:
    """Compile all current Sequence scenes through existing 73 prompt paths.

    context is deliberately explicit so the API/worker factory can inject the
    already scope-bound Variation store and model resolver. This function
    never creates a component, chooses a model/LoRA, or persists data itself.
    The caller stores the returned trace beside the Sequence prompt.
    """

    context = dict(context or {})
    state = dict(state or {})
    sequence_map = _mapping(sequence)
    if not sequence_map:
        raise StoryboardPromptCompilerUnavailable("Sequence snapshot is required")
    scope = context.get("scope")
    if scope is None:
        raise StoryboardPromptCompilerUnavailable(
            "scope is required for Variation Component revision resolution"
        )
    model = await _resolve_model(sequence, request, context)
    renderer = _renderer_target(model)
    profile = None
    if context.get("prompt_profile_rules_enabled") is True:
        profile = resolve_prompt_profile(
            executor=model.get("engine_id"), provider_id=model.get("provider_id"),
            family=model.get("model_family"), base_model_label=model.get("base_model_label"),
        )
    seed_raw = _value(request, "seed", default=None)
    if seed_raw is None:
        seed_raw = state.get("seed", 0)
    try:
        seed = int(seed_raw or 0)
    except (TypeError, ValueError) as exc:
        raise StoryboardPromptCompilerMismatch("prompt compilation seed is invalid") from exc

    material_source = _materials_source(sequence, state, request, context)
    refs: dict[str, dict[str, Any]] = {
        role: _material_ref(material_source, role) for role, _, _ in _MATERIAL_ROLE_ALIASES
    }
    for role, aliases, _component_role in _OPTIONAL_MATERIAL_ROLE_ALIASES:
        if any(
            key in material_source and isinstance(material_source.get(key), Mapping)
            for key in aliases
        ):
            refs[role] = _material_ref(material_source, role)
    revisions: dict[str, PromptComponentRevision] = {}
    for role, ref in refs.items():
        revisions[role] = await _resolve_revision(ref, scope=scope, context=context)
    resolver = _fragment_resolver(revisions.values(), context)
    variables_base = context.get("variables") if isinstance(context.get("variables"), Mapping) else {}
    provided_dictionary = _dictionary(
        context.get("shortcode_dictionary")
        or context.get("prompt_shortcode_dictionary")
        or context.get("dictionary")
    )
    shortcode_values = _shortcode_selections(refs, context)
    items = _value(sequence, "items", default=()) or ()
    settings = _settings_for_trace(sequence, request, model, items)
    loras = _lora_trace(model, settings)
    # 明示されたスイッチだけを normal resolver に渡し、catalog の互換性を使う。
    raw_settings = _mapping(_value(request, "generation_settings", default={}))
    recommendation_switches = _mapping(raw_settings.get("recommendation_switches"))
    switches = _mapping(recommendation_switches.get("loras"))
    model_switch = _mapping(recommendation_switches.get("model"))
    model_recommendation = _mapping(model.get("recommendation"))
    selected = []
    disabled_ids = {row["resource_id"] for row in loras if row.get("slot") and row.get("enabled") is False}
    for row in sorted(loras, key=lambda value: value.get("slot") is None):
        resource_id = row["resource_id"]
        if any(x["resource_id"] == resource_id for x in selected):
            continue
        slot = row.get("slot")
        if resource_id in disabled_ids or row.get("enabled") is False or (slot and settings.get(f"lora_{slot}_enabled") is False):
            continue
        switch = _mapping(switches.get(resource_id))
        if switch.get("prompt_enabled") is True or switch.get("settings_enabled") is True:
            selected.append({"resource_id": resource_id, "prompt_enabled": switch.get("prompt_enabled"), "settings_enabled": switch.get("settings_enabled")})
    overlays = None
    if selected or model_recommendation:
        from .image_recommendations import CatalogRecommendationDefinition, resolve_image_recommendations
        catalog = model.get("recommendation_catalog")
        if not catalog:
            raise StoryboardPromptCompilerUnavailable("image recommendation catalog is required")
        catalog_rows = _value(catalog, "selections", default=()) or ()
        catalog_row = next((row for row in catalog_rows if _value(row, "image_model_selection_id") == model["image_model_selection_id"]), None)
        definitions = []
        definition_fields = ("settings", "positive_prompt", "negative_prompt", "base_model_label",
                             "source_ref", "revision", "default_settings_enabled", "default_prompt_enabled")
        if model_recommendation:
            definitions.append(CatalogRecommendationDefinition(resource_kind="model",
                resource_id=model_recommendation.get("resource_id") or model["image_model_selection_id"],
                **{key: model_recommendation[key] for key in definition_fields if key in model_recommendation}))
        formatter = context.get("scene_prompt_formatter")
        lookup = getattr(formatter, "lora_lookup", None)
        entries = await _maybe(lookup()) if selected and callable(lookup) else {}
        for selected_row in selected:
            resource_id = selected_row["resource_id"]
            entry = entries.get(resource_id) if entries else None
            projection = entry.recommendation_projection() if entry is not None else None
            if projection is None and catalog_row is not None:
                option = next((o for o in (_value(catalog_row, "lora_options", default=()) or ()) if _value(o, "adapter_id") == resource_id), None)
                projection = _value(option, "recommendation", default=None)
            data = _mapping(projection)
            if data:
                definitions.append(CatalogRecommendationDefinition(resource_kind="lora", resource_id=resource_id,
                    **{key: data[key] for key in definition_fields if key in data}))
        overlays = resolve_image_recommendations(model_id=model["image_model_selection_id"], selected_loras=selected,
            recommendations=definitions, catalog=catalog, generation_settings=settings,
            model_settings_enabled=model_switch.get("settings_enabled"),
            model_prompt_enabled=model_switch.get("prompt_enabled"))
        for key, value in overlays.actual_settings.items():
            if not _LORA_KEY_RE.fullmatch(key):
                settings.setdefault(key, value)
    model_trace = {
        key: model.get(key)
        for key in (
            "image_model_selection_id",
            "engine_id",
            "family_id",
            "model_id",
            "provider_id",
            "provider_model_id",
            "external_model_id",
            "novelai_api_model_id",
            "workflow_definition_id",
            "workflow_version_id",
            "workflow_hash",
            "compiler_version",
        )
        if model.get(key) not in (None, "")
    }
    model_trace.update({"renderer_target": renderer, "model_family": model.get("model_family"),
                        "base_model_label": model.get("base_model_label")})
    if profile is not None:
        model_trace.update({"prompt_profile_rules_enabled": True,
                            "prompt_profile_id": profile.profile_id,
                            "prompt_profile_version": profile.profile_version})
    recommendation = _mapping(model.get("recommendation"))
    if recommendation:
        model_trace["recommendation"] = {key: recommendation[key] for key in
            ("revision", "positive_prompt", "negative_prompt", "settings", "base_model_label")
            if key in recommendation}
    output_items: list[dict[str, Any]] = []
    pending_jobs: list[str] = []
    retained_jobs = list(_mapping(_value(state, "prompt_compilation", default={})).get("job_ids") or ())
    for item in items:
        item_id = str(_value(item, "item_id", default=""))
        if not item_id:
            continue
        base_positive = _bounded_text(
            _value(item, "visual_prompt", default="")
            or _value(item, "description", default="")
            or _value(item, "title", default="")
        )
        if not base_positive:
            raise StoryboardPromptCompilerMismatch(f"Sequence scene {item_id} has no prompt source")
        base_negative = _bounded_text(_value(item, "negative_prompt", default=""))
        # 保存済みの完成 prompt を再入力せず、その生成元の scene delta を使う。
        prior_compilation = _mapping(state.get("prompt_compilation"))
        prior_rows = prior_compilation.get("items") or prior_compilation.get("projection") or ()
        for prior in prior_rows:
            if _value(prior, "item_id") != item_id:
                continue
            prior_trace = _mapping(_value(prior, "trace", default={}))
            source = _mapping(prior_trace.get("source"))
            if (base_positive == prior_trace.get("compiled_prompt")
                    and base_negative == prior_trace.get("compiled_negative_prompt")
                    and "base_positive_prompt" in source):
                base_positive = source["base_positive_prompt"]
                base_negative = source.get("base_negative_prompt", "")
            break
        original_base_positive, original_base_negative = base_positive, base_negative
        formatter = context.get("scene_prompt_formatter")
        formatted = None
        if formatter is not None:
            # shortcode はローカルでのみ展開する。Formatter には値も辞書も渡さない。
            local_token = re.compile(r"(?<!:)(?:\\)?<[^<>]+>")
            positive_tokens = [m.group(0) for m in local_token.finditer(base_positive)]
            scene_positive = local_token.sub("", base_positive).strip(" ,")
            safe_model = dict(model_trace)
            safe_model.pop("recommendation", None)
            compilation = _mapping(state.get("prompt_compilation"))
            formatted = await _maybe(formatter(
                sequence={"id": _value(sequence, "id")},
                item={"item_id": item_id, "title": _value(item, "title", default=""),
                      "description": _value(item, "description", default="")},
                request={key: _value(request, key) for key in
                         ("planner_provider_id", "planner_model_id", "planner_external_egress_approved")},
                positive=scene_positive, negative="",
                trace={"model": safe_model},
                pending_job_ids=tuple(compilation.get("job_ids") or ())))
            if formatted.get("pending_job_id"):
                pending_jobs.append(str(formatted["pending_job_id"]))
                continue
            if formatted.get("job_id"):
                retained_jobs.append(str(formatted["job_id"]))
            base_positive = ", ".join([formatted["positive"], *positive_tokens])
            base_negative = ", ".join(filter(None, [base_negative, formatted["negative"]]))
        variables = _variables(sequence, item, refs, {**context, "variables": variables_base})
        material_positive: list[str] = []
        material_negative: list[str] = []
        material_positive_by_role: dict[str, str] = {}
        material_negative_by_role: dict[str, str] = {}
        material_trace: list[dict[str, Any]] = []
        for role in ("location", "character", "outfit", "emotion"):
            positive, negative, trace = _evaluate_revision(
                revisions[role],
                role=role,
                variables=variables,
                resolver=resolver,
                seed=seed,
                ordinal=int(_value(item, "ordinal", default=1) or 1),
                profile=profile,
            )
            if positive:
                material_positive.append(positive)
                material_positive_by_role[role] = positive
            if negative:
                material_negative.append(negative)
                material_negative_by_role[role] = negative
            trace["selected_material"] = refs[role]
            material_trace.append(trace)
        if _item_uses_drawn_pose(item) and "pose" in revisions:
            positive, negative, trace = _evaluate_revision(
                revisions["pose"],
                role="pose",
                variables=variables,
                resolver=resolver,
                seed=seed,
                ordinal=int(_value(item, "ordinal", default=1) or 1),
                profile=profile,
            )
            if positive:
                material_positive.append(positive)
                material_positive_by_role["pose"] = positive
            if negative:
                material_negative.append(negative)
                material_negative_by_role["pose"] = negative
            trace["selected_material"] = refs["pose"]
            material_trace.append(trace)
        story_context = _resolve_story_context(sequence, item, context)
        continuity_character = _bounded_text(
            story_context.get("base_positive")
            or story_context.get("character_appearance")
            or story_context.get("positive_prompt")
        )
        continuity_outfit = _bounded_text(
            story_context.get("invariant_outfit")
            or story_context.get("outfit_appearance")
            or story_context.get("clothing")
            or story_context.get("outfit")
        )
        continuity_negative = _bounded_text(
            story_context.get("base_negative")
            or story_context.get("negative_prompt")
        )

        effective_material_positive = dict(material_positive_by_role)
        if continuity_character:
            effective_material_positive["character"] = _merge_material_with_continuity(
                material_positive_by_role.get("character", ""),
                continuity_character,
            )
        if continuity_outfit:
            effective_material_positive["outfit"] = _merge_material_with_continuity(
                material_positive_by_role.get("outfit", ""),
                continuity_outfit,
            )

        role_tokens_in_positive = _used_material_shortcode_roles(base_positive)
        role_tokens_in_negative = _used_material_shortcode_roles(base_negative)

        deriving_shortcodes = context.get("derive_material_shortcode_dictionary") is True
        continuity_by_role = {
            "character": continuity_character,
            "outfit": continuity_outfit,
        }

        positive_parts = [base_positive]
        for role, part in effective_material_positive.items():
            if not part:
                continue
            if role not in role_tokens_in_positive:
                positive_parts.append(part)
            elif not deriving_shortcodes:
                # 明示 provided dictionary 経路で shortcode が base にある場合、
                # 素材自体は shortcode で展開されるが、provided dictionary に含まれない
                # 共通 continuity を 1 回最終 prompt に残す。
                cont_text = continuity_by_role.get(role, "")
                if cont_text and cont_text not in base_positive:
                    positive_parts.append(cont_text)

        positive_source = ", ".join(p for p in positive_parts if p)
        negative_parts = [base_negative]
        if continuity_negative and continuity_negative not in base_negative:
            negative_parts.append(continuity_negative)
        for role, part in material_negative_by_role.items():
            if part and role not in role_tokens_in_negative:
                negative_parts.append(part)
        negative_source = ", ".join(p for p in negative_parts if p)

        positive_dictionary = provided_dictionary
        negative_dictionary = provided_dictionary
        dictionary_source = "provided"
        if context.get("derive_material_shortcode_dictionary") is True:
            positive_dictionary = _derived_shortcode_dictionary(
                refs=refs,
                material_values=effective_material_positive,
                revisions=revisions,
                model=model,
                base_dictionary=provided_dictionary,
                channel="positive",
            )
            negative_dictionary = _derived_shortcode_dictionary(
                refs=refs,
                material_values=material_negative_by_role,
                revisions=revisions,
                model=model,
                base_dictionary=provided_dictionary,
                channel="negative",
            )
            dictionary_source = (
                "variation_component_revisions_overlay"
                if provided_dictionary is not None
                else "variation_component_revisions"
            )
        expansion_positive: dict[str, Any] | None = None
        expansion_negative: dict[str, Any] | None = None
        if positive_dictionary is not None:
            expansion_context = ShortcodeExpansionContext(
                model_family=str(model.get("model_family") or "") or None,
                selections=shortcode_values,
            )
            expansion_positive = expand_prompt_shortcodes(
                positive_source, positive_dictionary, expansion_context
            ).model_dump(mode="json")
        else:
            if _SHORTCODE_TOKEN_RE.search(positive_source):
                raise StoryboardPromptCompilerUnavailable(
                    "shortcode dictionary is required for positive prompt source"
                )
            positive_prompt = positive_source
        if negative_dictionary is not None:
            expansion_context = ShortcodeExpansionContext(
                model_family=str(model.get("model_family") or "") or None,
                selections=shortcode_values,
            )
            expansion_negative = expand_prompt_shortcodes(
                negative_source, negative_dictionary, expansion_context
            ).model_dump(mode="json")
        else:
            if _SHORTCODE_TOKEN_RE.search(negative_source):
                raise StoryboardPromptCompilerUnavailable(
                    "shortcode dictionary is required for negative prompt source"
                )
            negative_prompt = negative_source
        if expansion_positive is not None:
            positive_prompt = expansion_positive["expanded_prompt"]
        if expansion_negative is not None:
            negative_prompt = expansion_negative["expanded_prompt"]
        if expansion_positive is not None or expansion_negative is not None:
            unresolved = tuple(
                dict.fromkeys(
                    [
                        *(
                            expansion_positive.get("unresolved_shortcodes", [])
                            if expansion_positive is not None
                            else []
                        ),
                        *(
                            expansion_negative.get("unresolved_shortcodes", [])
                            if expansion_negative is not None
                            else []
                        ),
                        *(
                            expansion_positive.get("cycle_detected_keys", [])
                            if expansion_positive is not None
                            else []
                        ),
                        *(
                            expansion_negative.get("cycle_detected_keys", [])
                            if expansion_negative is not None
                            else []
                        ),
                        *(
                            expansion_positive.get("depth_exceeded_keys", [])
                            if expansion_positive is not None
                            else []
                        ),
                        *(
                            expansion_negative.get("depth_exceeded_keys", [])
                            if expansion_negative is not None
                            else []
                        ),
                    ]
                )
            )
            limit_exceeded = bool(
                (
                    expansion_positive.get("expansion_limit_exceeded")
                    if expansion_positive is not None
                    else False
                )
                or (
                    expansion_negative.get("expansion_limit_exceeded")
                    if expansion_negative is not None
                    else False
                )
            )
            if unresolved or limit_exceeded:
                suffix = ", expansion limit exceeded" if limit_exceeded else ""
                problem_text = ", ".join(str(value) for value in unresolved[:16]) or "none"
                raise StoryboardPromptCompilerUnavailable(
                    "shortcode expansion has unresolved or cyclic tokens: "
                    + problem_text
                    + suffix
                )
        if overlays is not None:
            positive_prompt = ", ".join(filter(None, (positive_prompt, overlays.positive_prompt)))
            negative_prompt = ", ".join(filter(None, (negative_prompt, overlays.negative_prompt)))
        if profile is None:
            positive_prompt = rewrite_prompt_emphasis(positive_prompt, target=renderer)
            negative_prompt = rewrite_prompt_emphasis(negative_prompt, target=renderer)
        else:
            # 部品は既に型付き描画済み。重み構文を含む部品を再描画すると、
            # 内側の括弧を含む重み構文が通常の括弧として再エスケープされる。
            protected_parts: dict[str, str] = {}
            for index, part in enumerate(sorted(set(material_positive), key=len, reverse=True)):
                if not part or part not in positive_prompt:
                    continue
                token = f"PROMPTPROFILEPROTECTED{index}TOKEN"
                while token in positive_prompt:
                    token += "X"
                positive_prompt = positive_prompt.replace(part, token)
                protected_parts[token] = part
            positive_prompt = render_typed_prompt_atom(
                {"atom_key": "storyboard-positive", "text": positive_prompt, "category": "prompt"},
                target=renderer, profile=profile,
            )
            for token, part in protected_parts.items():
                positive_prompt = positive_prompt.replace(token, part)
            negative_prompt = render_typed_prompt_atom(
                {"atom_key": "storyboard-negative", "text": negative_prompt, "category": "prompt", "channel": "negative"},
                target=renderer, profile=profile,
            )
        trace_dictionary = positive_dictionary or negative_dictionary
        trace = {
            "contract_version": COMPILER_CONTRACT_VERSION,
            "item_id": item_id,
            "ordinal": _value(item, "ordinal", default=None),
            "seed": seed,
            "compiled_prompt": positive_prompt,
            "compiled_negative_prompt": negative_prompt,
            "model": model_trace,
            "generation_settings": settings,
            "loras": loras,
            "materials": material_trace,
            "appearance_continuity": {
                "character": continuity_character or None,
                "outfit": continuity_outfit or None,
                "applied": bool(continuity_character or continuity_outfit),
            },
            "shortcode": (
                {
                    "dictionary_id": trace_dictionary.dictionary_id,
                    "dictionary_revision": trace_dictionary.revision,
                    "dictionary_revision_str": trace_dictionary.revision_str,
                    "source": dictionary_source,
                    "metadata": trace_dictionary.metadata,
                    "positive_dictionary": (
                        {
                            "dictionary_id": positive_dictionary.dictionary_id,
                            "dictionary_revision": positive_dictionary.revision,
                            "metadata": positive_dictionary.metadata,
                        }
                        if positive_dictionary is not None
                        else None
                    ),
                    "negative_dictionary": (
                        {
                            "dictionary_id": negative_dictionary.dictionary_id,
                            "dictionary_revision": negative_dictionary.revision,
                            "metadata": negative_dictionary.metadata,
                        }
                        if negative_dictionary is not None
                        else None
                    ),
                    "selections": shortcode_values,
                    "positive": expansion_positive,
                    "negative": expansion_negative,
                }
                if trace_dictionary is not None
                else {
                    "dictionary_id": None,
                    "dictionary_revision": None,
                    "selections": shortcode_values,
                }
            ),
            "source": {
                "base_positive_prompt": original_base_positive,
                "base_negative_prompt": original_base_negative,
                "material_positive_prompt": material_positive,
                "material_negative_prompt": material_negative,
                "continuity_positive_prompt": [p for p in (continuity_character, continuity_outfit) if p],
                "continuity_negative_prompt": [continuity_negative] if continuity_negative else [],
            },
        }
        if formatted is not None:
            trace["scene_formatter"] = {k: v for k, v in formatted.items() if k not in ("positive", "negative")}
        trace["trace_checksum"] = _digest(trace)
        output_items.append(
            {
                "item_id": item_id,
                "visual_prompt": positive_prompt[:100_000],
                "negative_prompt": negative_prompt[:100_000],
                "trace": trace,
            }
        )
    if pending_jobs:
        from .storyboard_automation_runtime import StoryboardScenePromptPending
        raise StoryboardScenePromptPending(list(dict.fromkeys([*retained_jobs, *pending_jobs])))
    if not output_items:
        raise StoryboardPromptCompilerUnavailable("Sequence has no scenes to compile")
    return {
        "contract_version": COMPILER_CONTRACT_VERSION,
        "image_model_selection_id": model["image_model_selection_id"],
        "renderer_target": renderer,
        "items": output_items,
    }


def _scope_fields(scope: Any) -> tuple[str | None, ...]:
    return tuple(
        str(_value(scope, name, default="") or "") or None
        for name in ("principal_id", "session_id", "workspace_id", "project_id")
    )


def _require_factory_scope(scope: Any) -> None:
    if scope is None:
        raise StoryboardPromptCompilerUnavailable(
            "scope-bound compiler requires a resolved ScopeContext"
        )
    fields = _scope_fields(scope)
    if not fields[0] or not fields[1] or not fields[2] or not fields[3]:
        raise StoryboardPromptCompilerUnavailable(
            "scope-bound compiler requires principal, session, workspace, and project"
        )


def _assert_same_scope(expected: Any, received: Any) -> None:
    if received is None:
        return
    expected_fields = _scope_fields(expected)
    received_fields = _scope_fields(received)
    if any(
        left and right and left != right
        for left, right in zip(expected_fields, received_fields, strict=True)
    ):
        raise StoryboardPromptCompilerMismatch(
            "compiler context scope does not match its bound scope"
        )


def _callable_parameters(callback: Callable[..., Any]) -> tuple[inspect.Parameter, ...]:
    try:
        return tuple(inspect.signature(callback).parameters.values())
    except (TypeError, ValueError):
        return ()


async def _invoke_bound_model_resolver(
    resolver: Callable[..., Any],
    scope: Any,
    selection_id: str,
) -> Any:
    parameters = _callable_parameters(resolver)
    names = {parameter.name for parameter in parameters}
    if "scope" in names or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters
    ):
        return await _maybe(resolver(selection_id, scope=scope))
    positional = tuple(
        parameter
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    if len(positional) >= 2:
        return await _maybe(resolver(scope, selection_id))
    return await _maybe(resolver(selection_id))


async def _invoke_bound_dictionary_provider(
    provider: Callable[..., Any],
    scope: Any,
) -> Any:
    parameters = _callable_parameters(provider)
    names = {parameter.name for parameter in parameters}
    if "scope" in names or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters
    ):
        return await _maybe(provider(scope=scope))
    positional = tuple(
        parameter
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    return await _maybe(provider(scope)) if positional else await _maybe(provider())


def create_storyboard_automation_prompt_compiler(
    *,
    scope: Any,
    component_revision_store: Any,
    image_selection_resolver: Callable[..., Any],
    shortcode_dictionary: ShortcodeDictionary | Mapping[str, Any] | None = None,
    shortcode_dictionary_provider: Callable[..., Any] | None = None,
    derive_material_shortcode_dictionary: bool = True,
    scene_prompt_formatter: Callable[..., Any] | None = None,
    prompt_profile_settings_provider: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """Create a scope-bound compiler using only existing durable services.

    The returned hook closes over the worker/API scope, Variation Component
    store, and live image catalog resolver. Caller-provided context cannot
    replace these dependencies. A shortcode dictionary must be an existing
    immutable dictionary, an explicit provider, or the selected Variation
    Component revision projection. The projection only exposes existing role
    tokens and is never persisted.
    """

    _require_factory_scope(scope)
    if not callable(getattr(component_revision_store, "get_component_revision", None)):
        raise StoryboardPromptCompilerUnavailable(
            "scope-bound compiler requires the existing Variation Component revision store"
        )
    if not callable(image_selection_resolver):
        raise StoryboardPromptCompilerUnavailable(
            "scope-bound compiler requires the existing image catalog selection resolver"
        )
    if shortcode_dictionary is not None and shortcode_dictionary_provider is not None:
        raise StoryboardPromptCompilerMismatch(
            "provide either shortcode_dictionary or shortcode_dictionary_provider, not both"
        )
    fixed_dictionary: ShortcodeDictionary | None = None
    if shortcode_dictionary is not None:
        try:
            fixed_dictionary = _dictionary(shortcode_dictionary)
        except (TypeError, ValueError) as exc:
            raise StoryboardPromptCompilerUnavailable(
                "existing shortcode dictionary is invalid"
            ) from exc
        if fixed_dictionary is None:
            raise StoryboardPromptCompilerUnavailable(
                "existing shortcode dictionary is unavailable"
            )
    if shortcode_dictionary_provider is not None and not callable(shortcode_dictionary_provider):
        raise StoryboardPromptCompilerUnavailable(
            "shortcode dictionary provider is not callable"
        )
    if (
        fixed_dictionary is None
        and shortcode_dictionary_provider is None
        and not derive_material_shortcode_dictionary
    ):
        raise StoryboardPromptCompilerUnavailable(
            "scope-bound compiler requires an existing shortcode dictionary source "
            "or explicit Variation Component derivation"
        )

    async def bound_compiler(
        sequence: Any,
        state: Mapping[str, Any],
        request: Any,
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        supplied = dict(context or {})
        _assert_same_scope(scope, supplied.get("scope"))
        bound_context = dict(supplied)
        # Do not allow a persisted/test projection to bypass the durable
        # scope-bound store or the live catalog resolver.
        for key in (
            "component_revisions",
            "material_revisions",
            "image_model_selection",
            "selected_model",
            "model_selection",
        ):
            bound_context.pop(key, None)
        bound_context["scope"] = scope
        if prompt_profile_settings_provider is not None:
            bound_context["prompt_profile_rules_enabled"] = bool(
                await _invoke_bound_dictionary_provider(prompt_profile_settings_provider, scope)
            )
        bound_context["scene_prompt_formatter"] = scene_prompt_formatter
        bound_context["component_revision_store"] = component_revision_store

        async def resolve_model(selection_id: str) -> Any:
            return await _invoke_bound_model_resolver(
                image_selection_resolver, scope, selection_id
            )

        bound_context["image_selection_resolver"] = resolve_model
        if fixed_dictionary is not None:
            bound_context["shortcode_dictionary"] = fixed_dictionary
        elif shortcode_dictionary_provider is not None:
            raw_dictionary = await _invoke_bound_dictionary_provider(
                shortcode_dictionary_provider, scope
            )
            if raw_dictionary is None:
                raise StoryboardPromptCompilerUnavailable(
                    "existing shortcode dictionary provider returned no dictionary"
                )
            try:
                resolved_dictionary = _dictionary(raw_dictionary)
            except (TypeError, ValueError) as exc:
                raise StoryboardPromptCompilerUnavailable(
                    "existing shortcode dictionary provider returned invalid data"
                ) from exc
            if resolved_dictionary is None:
                raise StoryboardPromptCompilerUnavailable(
                    "existing shortcode dictionary provider returned no dictionary"
                )
            bound_context["shortcode_dictionary"] = resolved_dictionary
        elif derive_material_shortcode_dictionary:
            bound_context["derive_material_shortcode_dictionary"] = True
        return await storyboard_automation_prompt_compiler(
            sequence,
            state,
            request,
            bound_context,
        )

    bound_compiler.requires_storyboard_materials = True
    return bound_compiler


build_storyboard_automation_prompt_compiler = create_storyboard_automation_prompt_compiler


__all__ = [
    "COMPILER_CONTRACT_VERSION",
    "StoryboardPromptCompilerError",
    "StoryboardPromptCompilerMismatch",
    "StoryboardPromptCompilerUnavailable",
    "build_storyboard_automation_prompt_compiler",
    "create_storyboard_automation_prompt_compiler",
    "storyboard_automation_prompt_compiler",
]
