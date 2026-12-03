"""既存素材抽選に、scope内の人物参照を一つだけ固定する。"""
from __future__ import annotations

from typing import Any

from .storyboard_materials import (
    StoryboardMaterialResolutionError,
    StoryboardMaterialRole,
    StoryboardMaterialSelection,
    _candidate_refs,
    _list_components,
    _revision_model,
    _value,
    draw_storyboard_materials,
    resolve_storyboard_direction_pins,
)
from .variation_program_postgres import PromptProgramNotFound


async def draw_with_character_pin(
    store: Any, scope: Any, *, component_id: str | None = None,
    component_revision_id: str | None = None, character_catalog_id: str | None = None,
    catalog_store: Any = None, story_id: str | None = None,
    selection_seed: int | None = None, planner_direction: str | None = None,
) -> StoryboardMaterialSelection:
    """人物を正規storeで解決し、残りroleは既存抽選に委ねる。

    catalog IDは既にcomponent化された一意の素材に限る。複数作品等で
    曖昧な場合はcomponent IDを指定する。再開は返却envelopeを保存して使う。
    """
    if not any((component_id, component_revision_id, character_catalog_id)):
        raise ValueError("character reference is required")
    if character_catalog_id:
        if catalog_store is None:
            raise ValueError("character catalog store is required")
        character = await catalog_store.get_character(scope, character_catalog_id)
        work_ids = {str(work['work_id']) for work in character.get('works', [])}
    else:
        work_ids = set()
    rows = await _list_components(store, scope, 'character')
    candidates = list(_candidate_refs(rows, role_id='character', scope=scope))
    if character_catalog_id:
        namespaces = {f'character-catalog/{character_catalog_id}/{work_id}' for work_id in work_ids}
        candidates = [pair for pair in candidates if pair[1].namespace_path in namespaces]
    if component_id:
        candidates = [pair for pair in candidates if pair[1].component_id == component_id]
    if component_revision_id:
        # revisionの存在とscopeは正規storeが検証する。過去revisionも保持する。
        revision = _value(await store.get_component_revision(scope, component_revision_id))
        candidates = [pair for pair in candidates if pair[1].component_id == revision.get('component_id')]
        if len(candidates) == 1:
            stable_model, ref = candidates[0]
            stable = _value(stable_model)
            # PostgreSQL revision rows omit the stable component's role and
            # namespace; a hydrated model represents those fields as None/"".
            # Preserve the scope-checked component identity instead of treating
            # those defaults as a different character.
            revision = dict(revision)
            for key in ('role_id', 'namespace_path', 'component_kind', 'status'):
                if not revision.get(key) and stable.get(key):
                    revision[key] = stable[key]
            model = _revision_model(stable, revision)
            if model.role_id != 'character' or model.component_revision_id != component_revision_id:
                candidates = []
            else:
                candidates = [(model, ref.model_copy(update={
                    'component_revision_id': model.component_revision_id, 'revision': model.revision,
                    'label': model.label, 'namespace_path': model.namespace_path, 'checksum': model.checksum or '',
                }))]
    if len(candidates) != 1:
        raise PromptProgramNotFound('Character component not found or ambiguous')
    selection = await draw_storyboard_materials(
        store, scope, story_id=story_id, selection_seed=selection_seed, planner_direction=planner_direction,
    )
    direction_pins, _party_size = (
        await resolve_storyboard_direction_pins(store, scope, planner_direction)
        if planner_direction else ({}, None)
    )
    pinned_character = candidates[0][1]
    if StoryboardMaterialRole.CHARACTER in direction_pins:
        if direction_pins[StoryboardMaterialRole.CHARACTER].component_id != pinned_character.component_id:
            raise StoryboardMaterialResolutionError(StoryboardMaterialRole.CHARACTER.value, 'contradiction')
        return selection
    materials = dict(selection.materials)
    materials[StoryboardMaterialRole.CHARACTER] = pinned_character
    return selection.model_copy(update={'materials': materials})
