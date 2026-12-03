"""通常VideoのH3複数LoRA selectionからRun controlsまでの回帰。GPU不要。"""
from __future__ import annotations

import copy

import pytest

from generation_studio.comfy import comfy_lora_adapter_id
from generation_studio.video import VideoValidationError, VideoWorkflowUnavailable

from tests.backend.test_video_h3_lora import AGE, AGE_ID, fixture


SECOND = "MM-H3 - Motion Detail v1.safetensors"
SECOND_ID = comfy_lora_adapter_id(SECOND)


def multi_selected(f):
    body = copy.deepcopy(f.body)
    body["workflow_selection"]["h3_loras"] = [
        {"adapter_id": AGE_ID, "strength": 0.4},
        {"adapter_id": SECOND_ID, "strength": 1.2},
    ]
    f.adapter.lora_names = (AGE, SECOND)
    f.adapter.h3_lora_folder_names = (AGE, SECOND)
    return body


@pytest.mark.asyncio
async def test_ordered_multi_selection_reaches_immutable_run_controls():
    f = fixture()
    plan = await f.store.create_plan(f.scope, multi_selected(f))
    assert [item.adapter_id for item in plan.workflow_selection.h3_loras] == [AGE_ID, SECOND_ID]
    preview = await f.store.preview_plan(f.scope, plan.video_plan_id)
    application = await f.store.apply_preview(
        f.scope,
        preview.video_preview_id,
        idempotency_key="h3-multi-apply-01",
        expected_preview_checksum=preview.preview_checksum,
    )
    job = await f.store.run_application(
        f.scope,
        application.video_application_id,
        proposal_checksum=application.proposal_checksum,
        idempotency_key="h3-multi-run-01",
    )
    run = await f.queue.get_run(f.scope, job.run_id)
    assert run is not None
    assert run.request_json["workflow_controls"] == {
        "h3_loras": [
            {"adapter_id": AGE_ID, "strength": 0.4},
            {"adapter_id": SECOND_ID, "strength": 1.2},
        ]
    }


@pytest.mark.asyncio
async def test_duplicate_and_conflicting_single_multi_selection_are_rejected():
    f = fixture()
    duplicate = copy.deepcopy(f.body)
    duplicate["workflow_selection"]["h3_loras"] = [
        {"adapter_id": AGE_ID, "strength": 0.4},
        {"adapter_id": AGE_ID, "strength": 0.8},
    ]
    with pytest.raises(VideoValidationError):
        await f.store.create_plan(f.scope, duplicate)

    conflicting = copy.deepcopy(f.body)
    conflicting["workflow_selection"]["h3_lora"] = {"adapter_id": AGE_ID, "strength": 0.4}
    conflicting["workflow_selection"]["h3_loras"] = [{"adapter_id": AGE_ID, "strength": 0.8}]
    with pytest.raises(VideoValidationError):
        await f.store.create_plan(f.scope, conflicting)


@pytest.mark.asyncio
async def test_missing_member_is_rechecked_at_preview_and_never_silently_omitted():
    f = fixture()
    plan = await f.store.create_plan(f.scope, multi_selected(f))
    f.adapter.lora_names = (AGE,)
    f.adapter.h3_lora_folder_names = (AGE,)
    with pytest.raises(VideoWorkflowUnavailable):
        await f.store.preview_plan(f.scope, plan.video_plan_id)


@pytest.mark.asyncio
async def test_multi_selection_caps_at_eight_items_before_inventory_lookup():
    f = fixture()
    body = copy.deepcopy(f.body)
    body["workflow_selection"]["h3_loras"] = [
        {"adapter_id": f"wad_video_lora_{index:02d}", "strength": 1.0}
        for index in range(1, 10)
    ]
    with pytest.raises(VideoValidationError, match="too many"):
        await f.store.create_plan(f.scope, body)
