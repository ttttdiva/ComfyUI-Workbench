"""Storyboard素材抽選における既存素材束/組合せPresetの抽選元接続。

本モジュールは、既存Variation Program / Schema / Preset / Bundleの
定義やrevision参照から storyboard material role の候補poolを再利用し、
決定論的に抽選する契約を提供する。
新コンテンツ分類gate、禁止語ハードコード、新preset DB、別sampling engineは作成しない。
"""

from __future__ import annotations

import inspect
import secrets
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from .domain import ScopeContext, opaque_id
from .storyboard_materials import (
    STORYBOARD_MATERIAL_ROLES,
    MaterialSourcePresetReference,
    StoryboardMaterialRef,
    StoryboardMaterialResolutionError,
    StoryboardMaterialRole,
    StoryboardMaterialSelection,
    _candidate_refs,
    _field,
    _list_components,
    _revision_model,
    _scope_matches,
    _value,
    choose_storyboard_material,
    draw_storyboard_materials,
    resolve_storyboard_direction_pins,
)
from .variation_program import PromptComponentRevision


class MaterialSourcePresetError(LookupError):
    """Preset / Program / Bundle参照の解決失敗ベース例外。"""


class MaterialSourcePresetNotFound(MaterialSourcePresetError):
    """指定されたPreset / Program / Schema / Bundleがstoreに存在しないか、scope外。"""


class MaterialSourcePresetAccessDenied(PermissionError):
    """Preset / Program / Schemaの所有scopeと要求scopeが一致しない。"""


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _extract_stages(obj: Any) -> tuple[Any, ...]:
    """任意のProgram / Revision / AggregateProjectionからstagesを抽出する。"""
    if obj is None:
        return ()
    # 1. 直接のstages属性または辞書キー
    stages = getattr(obj, "stages", None)
    if stages is None and isinstance(obj, Mapping):
        stages = obj.get("stages")
    if stages:
        return tuple(stages)
    # 2. latest_revision内のstages
    latest = getattr(obj, "latest_revision", None)
    if latest is None and isinstance(obj, Mapping):
        latest = obj.get("latest_revision")
    if latest is not None:
        st = getattr(latest, "stages", None)
        if st is None and isinstance(latest, Mapping):
            st = latest.get("stages")
        if st:
            return tuple(st)
    # 3. definition_json内のstages
    definition = getattr(obj, "definition_json", None)
    if definition is None and isinstance(obj, Mapping):
        definition = obj.get("definition_json")
    if definition is not None:
        st = getattr(definition, "stages", None)
        if st is None and isinstance(definition, Mapping):
            st = definition.get("stages")
        if st:
            return tuple(st)
    return ()


def _extract_material_components_map(preset_obj: Any) -> Mapping[str, Any]:
    """PresetRevisionまたは辞書から素材コンポーネントマッピングを抽出する。"""
    data = _value(preset_obj) if not isinstance(preset_obj, Mapping) else preset_obj
    # 探索優先度: settings -> generation_settings -> metadata -> image_settings -> components
    candidates = (
        data.get("settings"),
        data.get("generation_settings"),
        data.get("metadata"),
        data.get("image_settings"),
    )
    for section in candidates:
        if isinstance(section, Mapping):
            components_map = section.get("material_components") or section.get("materials")
            if isinstance(components_map, Mapping):
                return components_map
    if isinstance(data.get("components"), Mapping):
        return data["components"]
    return {}


async def _resolve_bundle_candidates(
    store: Any,
    scope: ScopeContext,
    bundle_id: str,
) -> tuple[
    dict[StoryboardMaterialRole, list[tuple[PromptComponentRevision, StoryboardMaterialRef]]],
    frozenset[StoryboardMaterialRole],
]:
    """starter_prompt_bundlesカタログまたはストアからBundle定義を照合し、素材候補を抽出する。"""
    from .variation_starter_library import starter_prompt_bundles

    target_bundle = None
    bundles = starter_prompt_bundles() if callable(starter_prompt_bundles) else []
    target_bundle = next((b for b in bundles if str(b.get("id")) == bundle_id), None)

    # starterカタログにない場合、store側のbundle保持（テスト用・拡張用）も安全に確認
    if target_bundle is None:
        bundle_store = getattr(store, "bundle_store", None) or getattr(store, "bundles", None)
        if isinstance(bundle_store, Mapping) and bundle_id in bundle_store:
            target_bundle = bundle_store[bundle_id]
        elif hasattr(store, "get_bundle"):
            try:
                target_bundle = await _maybe_await(store.get_bundle(scope, bundle_id))
            except Exception:
                target_bundle = None

    if target_bundle is None:
        raise MaterialSourcePresetNotFound(f"bundle not found: {bundle_id}")

    bundle_scope = target_bundle.get("scope")
    if isinstance(bundle_scope, Mapping):
        wsp = bundle_scope.get("workspace_id")
        prj = bundle_scope.get("project_id")
        req_wsp = getattr(scope, "workspace_id", None) or _field(scope, "workspace_id", None)
        req_prj = getattr(scope, "project_id", None) or _field(scope, "project_id", None)
        if wsp and req_wsp and str(wsp) != str(req_wsp):
            raise MaterialSourcePresetAccessDenied(f"bundle workspace mismatch: {wsp} != {req_wsp}")
        if prj and req_prj and str(prj) != str(req_prj):
            raise MaterialSourcePresetAccessDenied(f"bundle project mismatch: {prj} != {req_prj}")

    role_overrides = target_bundle.get("role_overrides") or ()
    result: dict[StoryboardMaterialRole, list[tuple[PromptComponentRevision, StoryboardMaterialRef]]] = {
        role: [] for role in StoryboardMaterialRole
    }
    declared: set[StoryboardMaterialRole] = set()

    for override in role_overrides:
        if not isinstance(override, Mapping):
            continue
        role_str = str(override.get("role_id") or "").casefold()
        if role_str not in STORYBOARD_MATERIAL_ROLES:
            continue
        role = StoryboardMaterialRole(role_str)
        declared.add(role)
        comp_id = override.get("component_id")
        comp_rev_id = override.get("component_revision_id")

        rows = await _list_components(store, scope, role_str)
        cands = _candidate_refs(rows, role_id=role_str, scope=scope)
        for pair in cands:
            _, ref = pair
            if comp_rev_id and ref.component_revision_id == str(comp_rev_id):
                result[role].append(pair)
            elif comp_id and ref.component_id == str(comp_id):
                result[role].append(pair)

    return result, frozenset(declared)


async def _resolve_program_candidates(
    store: Any,
    scope: ScopeContext,
    program_id: str | None,
    program_revision_id: str | None,
) -> tuple[
    dict[StoryboardMaterialRole, list[tuple[PromptComponentRevision, StoryboardMaterialRef]]],
    frozenset[StoryboardMaterialRole],
]:
    """既存Program / Revisionからステージ基準（prefixes/labels）を照合し候補を抽出する。"""
    prog = None
    if program_revision_id and hasattr(store, "get_program_revision"):
        try:
            prog = await _maybe_await(store.get_program_revision(scope, program_revision_id))
        except (PermissionError, MaterialSourcePresetAccessDenied):
            raise MaterialSourcePresetAccessDenied(f"program access denied: {program_revision_id}")
        except Exception as exc:
            raise MaterialSourcePresetNotFound(f"program revision not found: {program_revision_id}") from exc
    elif program_id:
        if hasattr(store, "get_latest_program_revision"):
            try:
                prog = await _maybe_await(store.get_latest_program_revision(scope, program_id))
            except (PermissionError, MaterialSourcePresetAccessDenied):
                raise MaterialSourcePresetAccessDenied(f"program access denied: {program_id}")
            except Exception:
                prog = None
        if prog is None and hasattr(store, "get_program"):
            try:
                try:
                    prog = await _maybe_await(store.get_program(scope, program_id, include_revisions=True))
                except TypeError:
                    prog = await _maybe_await(store.get_program(scope, program_id))
            except (PermissionError, MaterialSourcePresetAccessDenied):
                raise MaterialSourcePresetAccessDenied(f"program access denied: {program_id}")
            except Exception as exc:
                raise MaterialSourcePresetNotFound(f"program not found: {program_id}") from exc
        elif prog is None and hasattr(store, "get_variation_program"):
            try:
                prog = await _maybe_await(store.get_variation_program(scope, program_id))
            except Exception as exc:
                raise MaterialSourcePresetNotFound(f"program not found: {program_id}") from exc

    if prog is None:
        raise MaterialSourcePresetNotFound(f"program not found: {program_id or program_revision_id}")

    prog_data = _value(prog) if not isinstance(prog, Mapping) else prog
    if not _scope_matches(prog_data, scope):
        raise MaterialSourcePresetAccessDenied("program scope mismatch")

    stages = _extract_stages(prog)
    if not stages and hasattr(prog, "latest_revision_id") and hasattr(store, "get_program_revision"):
        latest_rev_id = getattr(prog, "latest_revision_id", None)
        if latest_rev_id:
            rev_obj = await _maybe_await(store.get_program_revision(scope, latest_rev_id))
            stages = _extract_stages(rev_obj)

    result: dict[StoryboardMaterialRole, list[tuple[PromptComponentRevision, StoryboardMaterialRef]]] = {
        role: [] for role in StoryboardMaterialRole
    }
    declared: set[StoryboardMaterialRole] = set()

    for stage in stages:
        stage_data = _value(stage) if not isinstance(stage, Mapping) else stage
        role_str = str(stage_data.get("role_id") or "").casefold()
        if role_str not in STORYBOARD_MATERIAL_ROLES:
            continue
        role = StoryboardMaterialRole(role_str)
        declared.add(role)
        prefixes = stage_data.get("default_namespace_prefixes") or ()
        req_labels = set(stage_data.get("default_requires_labels") or ())

        rows = await _list_components(store, scope, role_str)
        cands = _candidate_refs(rows, role_id=role_str, scope=scope)
        for pair in cands:
            model, ref = pair
            if prefixes and not any(ref.namespace_path.startswith(p) for p in prefixes):
                continue
            if req_labels and not req_labels.issubset(set(getattr(model, "labels", ()) or ())):
                continue
            result[role].append(pair)

    return result, frozenset(declared)


async def _resolve_schema_candidates(
    store: Any,
    scope: ScopeContext,
    schema_id: str | None,
    schema_revision_id: str | None,
) -> tuple[
    dict[StoryboardMaterialRole, list[tuple[PromptComponentRevision, StoryboardMaterialRef]]],
    frozenset[StoryboardMaterialRole],
]:
    """PromptSchemaの存在とスコープを検証する（Schema単独はステージを持たないため候補0）。"""
    schema_obj = None
    if schema_revision_id and hasattr(store, "get_schema_revision"):
        try:
            schema_obj = await _maybe_await(store.get_schema_revision(scope, schema_revision_id))
        except (PermissionError, MaterialSourcePresetAccessDenied):
            raise MaterialSourcePresetAccessDenied(f"schema access denied: {schema_revision_id}")
        except Exception as exc:
            raise MaterialSourcePresetNotFound(f"schema revision not found: {schema_revision_id}") from exc
    elif schema_id:
        if hasattr(store, "get_latest_schema_revision"):
            try:
                schema_obj = await _maybe_await(store.get_latest_schema_revision(scope, schema_id))
            except (PermissionError, MaterialSourcePresetAccessDenied):
                raise MaterialSourcePresetAccessDenied(f"schema access denied: {schema_id}")
            except Exception:
                schema_obj = None
        if schema_obj is None and hasattr(store, "get_schema"):
            try:
                schema_obj = await _maybe_await(store.get_schema(scope, schema_id, include_revisions=True))
            except (PermissionError, MaterialSourcePresetAccessDenied):
                raise MaterialSourcePresetAccessDenied(f"schema access denied: {schema_id}")
            except Exception as exc:
                raise MaterialSourcePresetNotFound(f"schema not found: {schema_id}") from exc

    if schema_obj is None:
        raise MaterialSourcePresetNotFound(f"schema not found: {schema_id or schema_revision_id}")

    schema_data = _value(schema_obj) if not isinstance(schema_obj, Mapping) else schema_obj
    if not _scope_matches(schema_data, scope):
        raise MaterialSourcePresetAccessDenied("schema scope mismatch")

    # PromptSchemaRevisionはcategory_order, reusable_tagsを定義するものであり、
    # コンポーネントステージはPromptProgramが所有する。
    # したがってSchema単独では素材候補poolは解決されない。
    return {role: [] for role in StoryboardMaterialRole}, frozenset()


async def _resolve_preset_candidates(
    store: Any,
    scope: ScopeContext,
    preset_id: str | None,
    preset_revision_id: str | None,
    preset_store: Any = None,
) -> tuple[
    dict[StoryboardMaterialRole, list[tuple[PromptComponentRevision, StoryboardMaterialRef]]],
    frozenset[StoryboardMaterialRole],
]:
    """既存Preset / Revisionから各roleの候補Componentを同定する。"""
    effective_store = preset_store or getattr(store, "preset_store", store)
    preset = None

    if preset_revision_id:
        for method_name in ("get_revision", "get_preset_revision"):
            method = getattr(effective_store, method_name, None)
            if callable(method):
                try:
                    preset = await _maybe_await(method(scope, preset_revision_id))
                    break
                except (PermissionError, MaterialSourcePresetAccessDenied):
                    raise MaterialSourcePresetAccessDenied(f"preset access denied: {preset_revision_id}")
                except Exception:
                    continue
        if preset is None:
            raise MaterialSourcePresetNotFound(f"preset revision not found: {preset_revision_id}")
    elif preset_id:
        for method_name in ("get_preset", "get"):
            method = getattr(effective_store, method_name, None)
            if callable(method):
                try:
                    preset = await _maybe_await(method(scope, preset_id))
                    break
                except (PermissionError, MaterialSourcePresetAccessDenied):
                    raise MaterialSourcePresetAccessDenied(f"preset access denied: {preset_id}")
                except Exception:
                    continue
        if preset is None:
            raise MaterialSourcePresetNotFound(f"preset not found: {preset_id}")

    if preset is None:
        raise MaterialSourcePresetNotFound(f"preset not found: {preset_id or preset_revision_id}")

    preset_data = _value(preset) if not isinstance(preset, Mapping) else preset
    if not _scope_matches(preset_data, scope):
        raise MaterialSourcePresetAccessDenied("preset scope mismatch")

    components_map = _extract_material_components_map(preset)
    result: dict[StoryboardMaterialRole, list[tuple[PromptComponentRevision, StoryboardMaterialRef]]] = {
        role: [] for role in StoryboardMaterialRole
    }
    declared: set[StoryboardMaterialRole] = set()

    for role in StoryboardMaterialRole:
        role_str = role.value
        spec = components_map.get(role_str) if isinstance(components_map, Mapping) else None
        if spec is None:
            continue
        declared.add(role)
        target_ids = set()
        target_rev_ids = set()
        target_prefixes = set()

        if isinstance(spec, (list, tuple)):
            for item in spec:
                if isinstance(item, str):
                    target_ids.add(item)
                elif isinstance(item, Mapping):
                    if item.get("component_id"):
                        target_ids.add(str(item["component_id"]))
                    if item.get("component_revision_id"):
                        target_rev_ids.add(str(item["component_revision_id"]))
                    if item.get("namespace_prefix"):
                        target_prefixes.add(str(item["namespace_prefix"]))
        elif isinstance(spec, Mapping):
            if spec.get("component_id"):
                target_ids.add(str(spec["component_id"]))
            if spec.get("component_revision_id"):
                target_rev_ids.add(str(spec["component_revision_id"]))
            if spec.get("namespace_prefix"):
                target_prefixes.add(str(spec["namespace_prefix"]))

        rows = await _list_components(store, scope, role_str)
        cands = _candidate_refs(rows, role_id=role_str, scope=scope)
        for pair in cands:
            _, ref = pair
            if target_rev_ids and ref.component_revision_id in target_rev_ids:
                result[role].append(pair)
            elif target_ids and ref.component_id in target_ids:
                result[role].append(pair)
            elif target_prefixes and any(ref.namespace_path.startswith(p) for p in target_prefixes):
                result[role].append(pair)

    return result, frozenset(declared)


async def draw_with_source_preset(
    store: Any,
    scope: ScopeContext,
    *,
    source_preset: MaterialSourcePresetReference | Mapping[str, Any] | None = None,
    preset_store: Any = None,
    character_pin: Any = None,
    catalog_store: Any = None,
    story_id: str | None = None,
    selection_seed: int | None = None,
    planner_direction: str | None = None,
) -> StoryboardMaterialSelection:
    """指定されたPreset / Program / Schema / Bundleから候補poolを抽出し、素材を抽選する。

    source_presetが未指定の場合は、既存のdraw_storyboard_materialsへフォールバックし、
    全素材からの通常抽選を保持する。
    character_pinが同時に指定された場合は、character roleはその固定値を適用し、
    残りroleはsource preset poolから抽選する。ソースがposeを宣言していないときは
    poseだけグローバルpoolへfallbackする。
    planner_direction の固定 role は指示を優先し、未固定だけ source pool から引く。
    """
    if source_preset is None:
        if character_pin is not None:
            from .storyboard_character_pin import draw_with_character_pin

            pin_kwargs = character_pin.model_dump() if hasattr(character_pin, "model_dump") else dict(character_pin)
            return await draw_with_character_pin(
                store,
                scope,
                catalog_store=catalog_store,
                story_id=story_id,
                selection_seed=selection_seed,
                planner_direction=planner_direction,
                **pin_kwargs,
            )
        return await draw_storyboard_materials(
            store,
            scope,
            story_id=story_id,
            selection_seed=selection_seed,
            planner_direction=planner_direction,
        )

    ref = (
        source_preset
        if isinstance(source_preset, MaterialSourcePresetReference)
        else MaterialSourcePresetReference.model_validate(source_preset)
    )

    if ref.bundle_id:
        pool, declared_roles = await _resolve_bundle_candidates(store, scope, ref.bundle_id)
    elif ref.program_id or ref.program_revision_id:
        pool, declared_roles = await _resolve_program_candidates(store, scope, ref.program_id, ref.program_revision_id)
    elif ref.schema_id or ref.schema_revision_id:
        pool, declared_roles = await _resolve_schema_candidates(store, scope, ref.schema_id, ref.schema_revision_id)
    elif ref.preset_id or ref.preset_revision_id:
        pool, declared_roles = await _resolve_preset_candidates(
            store, scope, ref.preset_id, ref.preset_revision_id, preset_store=preset_store
        )
    else:
        raise MaterialSourcePresetNotFound("unrecognized preset source reference")

    effective_story_id = str(story_id or opaque_id("sbm"))
    seed = secrets.randbits(63) if selection_seed is None else int(selection_seed)
    if seed < 0 or seed >= 1 << 63:
        raise ValueError("selection_seed is outside the server-owned range")

    direction_pins, party_size = (
        await resolve_storyboard_direction_pins(store, scope, planner_direction)
        if planner_direction
        else ({}, None)
    )
    selected: dict[StoryboardMaterialRole, StoryboardMaterialRef] = {}
    for role in StoryboardMaterialRole:
        if role in direction_pins:
            selected[role] = direction_pins[role]
            continue
        cands = pool.get(role) or []
        if not cands and role == StoryboardMaterialRole.POSE and role not in declared_roles:
            rows = await _list_components(store, scope, role.value)
            cands = list(_candidate_refs(rows, role_id=role.value, scope=scope))
        selected[role] = choose_storyboard_material(
            cands,
            role_id=role.value,
            story_id=effective_story_id,
            seed=seed,
            party_size=party_size if role is StoryboardMaterialRole.POSE else None,
        )

    if character_pin is not None:
        from .storyboard_character_pin import draw_with_character_pin

        pin_kwargs = character_pin.model_dump() if hasattr(character_pin, "model_dump") else dict(character_pin)
        pinned = await draw_with_character_pin(
            store,
            scope,
            catalog_store=catalog_store,
            story_id=effective_story_id,
            selection_seed=seed,
            planner_direction=planner_direction,
            **pin_kwargs,
        )
        character_ref = pinned.materials[StoryboardMaterialRole.CHARACTER]
        if (
            StoryboardMaterialRole.CHARACTER in direction_pins
            and direction_pins[StoryboardMaterialRole.CHARACTER].component_id != character_ref.component_id
        ):
            raise StoryboardMaterialResolutionError(StoryboardMaterialRole.CHARACTER.value, "contradiction")
        if StoryboardMaterialRole.CHARACTER not in direction_pins:
            selected[StoryboardMaterialRole.CHARACTER] = character_ref

    return StoryboardMaterialSelection(
        story_id=effective_story_id,
        selection_seed=seed,
        materials=selected,
    )


__all__ = [
    "MaterialSourcePresetAccessDenied",
    "MaterialSourcePresetError",
    "MaterialSourcePresetNotFound",
    "MaterialSourcePresetReference",
    "draw_with_source_preset",
]
