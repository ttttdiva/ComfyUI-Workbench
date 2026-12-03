"""領域branchのsource解決・保存・再dispatchを外部APIなしで検証する。"""

import copy

import pytest
from generation_studio.canvas import (
    CanvasBranchSource,
    CanvasExecutionDispatcher,
    InMemoryCanvasStore,
)
from generation_studio.domain import MembershipRole, ScopeContext


def draft():
    box = {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4}
    return {"schema_version": 1, "kind": "edit", "target_aspect_ratio": "1:1", "regions": [{"region_id": "cup_1", "operation": "replace", "description": "青いカップ", "source_box": box, "target_box": box}]}


@pytest.mark.parametrize("change", ["asset", "missing", "wrong_operation", "mask"])
def test_branch_draft_rejects_untrusted_source_and_wrong_operation(change):
    plan = draft()
    value = {"source_node_id": "cvn_region_parent", "operation": "region_edit", "region_plan": plan}
    if change == "asset":
        plan["regions"][0]["source_asset_id"] = "ast_forged_source"
    elif change == "missing":
        value.pop("region_plan")
    elif change == "wrong_operation":
        value["operation"] = "ai_edit"
    else:
        value["mask_asset_id"] = "ast_forged_mask00"
    with pytest.raises(ValueError):
        CanvasBranchSource.model_validate(value)


@pytest.mark.asyncio
async def test_region_branch_pins_parent_and_preserves_plan_for_generation():
    scope = ScopeContext(principal_id="prn_region_test01", session_id="ses_region_test01", workspace_id="wsp_region_test01", project_id="prj_region_test01", role=MembershipRole.OWNER)
    source_id = "ast_region_parent"
    calls = []

    async def resolve(_scope, binding):
        assert binding.source_id == source_id
        return {"asset_id": source_id, "checksum": "a" * 64, "mime_type": "image/png", "state": "ready", "width": 1024, "height": 1024, "workspace_id": scope.workspace_id, "project_id": scope.project_id}

    async def dispatch(_scope, _node, **kwargs):
        calls.append(kwargs)
        return {"run_id": "run_region_branch01"}

    store = InMemoryCanvasStore(source_resolver=resolve, dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch))
    canvas = await store.create_canvas(scope, title="領域branch")
    revision = await store.get_current_revision(scope, canvas.canvas_id)

    async def act(action, payload, key):
        nonlocal revision
        result = await store.execute_action(scope, canvas.canvas_id, {"action_type": action, "expected_revision_checksum": revision.checksum, "idempotency_key": key, "payload": payload})
        revision = result.revision
        return result

    await act("add_node", {"node": {"node_id": "cvn_region_parent", "kind": "image", "title": "親"}}, "region-parent-add")
    await act("bind_existing_output", {"node_id": "cvn_region_parent", "binding": {"source_type": "asset", "source_id": source_id}}, "region-parent-bind")
    parent_before = copy.deepcopy(revision.graph.nodes[0].model_dump(mode="json"))
    await act("add_node", {"node": {"node_id": "cvn_region_child01", "kind": "image", "title": "置換", "instruction": "カップを青くする", "execution": {"kind": "image", "model_id": "ims_region_bfl001"}}, "branch_source": {"source_node_id": "cvn_region_parent", "operation": "region_edit", "region_plan": draft()}}, "region-child-add")
    parent, child = revision.graph.nodes
    assert parent.model_dump(mode="json") == parent_before
    plan = child.payload["image_semantics"]["region_plan"]
    assert plan["regions"][0]["source_asset_id"] == source_id
    assert "ast_canvas_region_validation" not in str(child.model_dump(mode="json"))
    await act("generate_node", {"node_id": child.node_id, "generation_settings": {"aspect_ratio": "1:1", "grounding": False}, "accept_metered_generation": True}, "region-child-generate")
    assert len(calls) == 1
    assert calls[0]["payload"]["image_semantics"]["region_plan"] == plan
    assert tuple(calls[0]["payload"]["input_asset_ids"]) == (source_id,)
    assert calls[0]["payload"]["attachment_roles"] == {source_id: "reference"}
