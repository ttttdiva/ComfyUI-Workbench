"""画像生成時の素材 revision のスコープと固定値を検証する。"""

import inspect
import unicodedata
from collections.abc import Mapping

from fastapi import HTTPException
from generation_studio.llm import MaterialBindingConflict
from generation_studio.domain import ScopeViolation


def _value(item, key, default=None):
    return item.get(key, default) if isinstance(item, Mapping) else getattr(item, key, default)


async def resolve_material_bindings(store, scope, bindings):
    get_component = getattr(store, "get_component", None)
    get_revision = getattr(store, "get_component_revision", None)
    if not callable(get_component) or not callable(get_revision):
        raise HTTPException(status_code=503, detail="material revision resolver is unavailable")
    resolved = []
    for binding in bindings:
        try:
            component = get_component(scope, binding.component_id, include_revisions=False)
            revision = get_revision(scope, binding.component_revision_id)
            if inspect.isawaitable(component):
                component = await component
            if inspect.isawaitable(revision):
                revision = await revision
            handle = str(_value(component, "handle", "") or "")
            if (str(_value(component, "component_id", _value(component, "id", ""))) != binding.component_id
                or str(_value(revision, "component_id", "")) != binding.component_id
                or str(_value(revision, "component_revision_id", _value(revision, "id", ""))) != binding.component_revision_id
                or str(_value(revision, "checksum", "")) != binding.checksum
                or unicodedata.normalize("NFKC", handle).casefold() != binding.handle.casefold()):
                raise ValueError("stale material binding")
        except ScopeViolation:
            raise
        except Exception as exc:
            raise MaterialBindingConflict("material binding could not be resolved") from exc
        resolved.append(revision)
    return resolved
