from __future__ import annotations

import pytest

from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.preset import (
    InMemoryPresetStore,
    PresetAccessDenied,
    PresetLayerRevision,
    PresetModelConflict,
    PresetNotFound,
    PresetRevisionConflict,
    PresetStack,
    PresetValidationError,
)


def scope(role: MembershipRole = MembershipRole.OWNER, *, principal: str | None = None, project: str | None = None) -> ScopeContext:
    return ScopeContext(
        principal_id=principal or opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=project or opaque_id("prj"),
        role=role,
    )


def test_sparse_patch_creates_immutable_revision_and_dedupes_attachments() -> None:
    owner = scope()
    store = InMemoryPresetStore()
    asset_id = opaque_id("ast")
    first = store.create(owner, {"name": "Base", "prompt": {"positive": "room", "negative": "blur"}, "image_settings": {"steps": 20}, "attachments": [{"asset_id": asset_id}, {"asset_id": asset_id, "role": "reference"}]})
    assert first.revision == 1
    assert len(first.attachments) == 1
    second = store.patch(owner, first.preset_id, {"image_settings": {"cfg": 6.5}}, expected_revision=1)
    assert second.revision == 2
    assert second.image_settings == {"steps": 20, "cfg": 6.5}
    assert first.image_settings == {"steps": 20}
    assert second.checksum != first.checksum
    with pytest.raises(PresetRevisionConflict):
        store.patch(owner, first.preset_id, {"description": "stale"}, expected_revision=1)


def test_stack_order_later_scalars_and_nested_settings_win() -> None:
    owner = scope()
    store = InMemoryPresetStore()
    first = store.create(owner, {"name": "A", "prompt": {"positive": "one", "shared": "a"}, "image_settings": {"steps": 20, "cfg": 5}, "generation_settings": {"seed": 1}, "model_id": "model-a", "attachments": [{"asset_id": opaque_id("ast")}]})
    second = store.create(owner, {"name": "B", "prompt": {"positive": "two"}, "image_settings": {"cfg": 7}, "generation_settings": {"seed": 2}, "model_id": "model-a", "attachments": [{"asset_id": opaque_id("ast")}]})
    resolved = store.resolve_stack(owner, [first.preset_id, second.preset_id])
    assert resolved.prompt == {"positive": "two", "shared": "a"}
    assert resolved.image_settings == {"steps": 20, "cfg": 7}
    assert resolved.generation_settings["seed"] == 2
    assert len(resolved.attachments) == 2
    assert resolved.layers == (first.preset_id, second.preset_id)
    assert all(isinstance(item, PresetLayerRevision) for item in resolved.layer_revisions)
    assert [item.preset_id for item in resolved.layer_revisions] == [first.preset_id, second.preset_id]
    assert [item.revision_id for item in resolved.layer_revisions] == [first.revision_id, second.revision_id]
    assert [item.stack_order for item in resolved.layer_revisions] == [0, 1]


def test_incompatible_model_stack_fails_closed() -> None:
    owner = scope()
    store = InMemoryPresetStore()
    first = store.create(owner, {"name": "A", "model_id": "model-a"})
    second = store.create(owner, {"name": "B", "model_id": "model-b"})
    with pytest.raises(PresetModelConflict) as error:
        store.resolve_stack(owner, [first.preset_id, second.preset_id])
    assert error.value.fail_closed is True


def test_remove_only_one_layer_preserves_local_override() -> None:
    first = opaque_id("pst")
    second = opaque_id("pst")
    stack = PresetStack(preset_ids=(first, second, first), local_override={"prompt": "local"})
    updated = InMemoryPresetStore.remove_layer(stack, first)
    assert updated.preset_ids == (second, first)
    assert updated.local_override == {"prompt": "local"}


def test_workspace_project_acl_isolation_and_user_ownership() -> None:
    owner = scope()
    other_principal = scope(principal=opaque_id("prn"), project=owner.project_id)
    other_project = scope(project=opaque_id("prj"))
    store = InMemoryPresetStore()
    item = store.create(owner, {"name": "private"})
    with pytest.raises(PresetNotFound):
        store.get(other_principal, item.preset_id)
    with pytest.raises(PresetNotFound):
        store.get(other_project, item.preset_id)
    with pytest.raises(PresetNotFound):
        store.patch(other_principal, item.preset_id, {"name": "nope"})


def test_preset_rejects_raw_provider_and_workflow_transport_fields() -> None:
    owner = scope()
    store = InMemoryPresetStore()
    with pytest.raises(ValueError):
        store.create(owner, {"name": "unsafe", "generation_settings": {"raw_graph": {"nodes": []}}})
    with pytest.raises(ValueError):
        store.create(owner, {"name": "unsafe provider", "metadata": {"provider_payload": {"secret": "x"}}})


def test_preset_rejects_whitespace_only_names() -> None:
    with pytest.raises(ValueError):
        InMemoryPresetStore().create(scope(), {"name": "   "})
