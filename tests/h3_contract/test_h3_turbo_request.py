from __future__ import annotations

import pytest
from pydantic import ValidationError

from generation_studio.comfy import comfy_unet_model_id
from generation_studio.domain import H3TurboSettings
from generation_studio.h3_turbo import BASE_MODEL_FILENAME
from generation_studio.video import (
    InMemoryVideoStore, VideoWorkflowSelection, VideoWorkflowSelector,
    VideoWorkflowUnavailable, VideoValidationError, _validate_selector_capability,
    normalize_h3_turbo_contract,
)


def selection(**updates):
    data = {"workflow_selector_id": "wsl_turbotest01", "workflow_version_id": "wfv_turbotest01",
            "render_profile_id": "rpf_turbotest01", "generation_model_id": comfy_unet_model_id(BASE_MODEL_FILENAME),
            "adapter_id": "wad_turbotest01", "verified": True}
    return {**data, **updates}


def selector(mode="T2VA", **evidence):
    return VideoWorkflowSelector(selector_id="wsl_turbotest01", workflow_version_id="wfv_turbotest01",
        render_profile_id="rpf_turbotest01", model_id=comfy_unet_model_id(BASE_MODEL_FILENAME),
        adapter_id="wad_turbotest01", verified=True,
        capabilities=("text_to_video", "image_to_video"),
        evidence={"native_h3": True, "h3_turbo": True, "h3_mode": mode,
                  "supported_binding_roles": ["first_frame"] if mode == "I2VA" else [], **evidence})


def bindings(mode):
    return [{"role": "first_frame"}] if mode == "I2VA" else []


@pytest.mark.parametrize("steps", [4, 6, 8])
@pytest.mark.parametrize("mode", ["T2VA", "I2VA"])
def test_normalized_contract(mode, steps):
    selected = VideoWorkflowSelection.model_validate(selection(generation_method="h3_turbo", named_parameters=[{"name": "steps", "value": steps}]))
    contract = normalize_h3_turbo_contract(selector(mode), selected, bindings(mode))
    assert contract == {"generation_method": "h3_turbo", "h3_mode": mode, "relay_hires": False,
                        "h3_turbo_settings": {"steps": steps, "strength": 1.0, "low_vram": False}}
    assert VideoWorkflowSelection.model_validate(selected.model_dump(mode="json")) == selected


def test_default_and_legacy_restore():
    legacy = VideoWorkflowSelection.model_validate(selection())
    assert "generation_method" not in legacy.model_dump(mode="json")
    assert "h3_turbo_settings" not in legacy.model_dump(mode="json")
    assert VideoWorkflowSelection.model_validate(legacy.model_dump(mode="json")) == legacy
    assert VideoWorkflowSelection.model_validate(selection(generation_method="h3_turbo")).h3_turbo_settings == H3TurboSettings()


@pytest.mark.parametrize("bad", [True, 4.0, "6", 5, None])
def test_strict_steps(bad):
    with pytest.raises(ValidationError):
        VideoWorkflowSelection.model_validate(selection(generation_method="h3_turbo", named_parameters=[{"name": "steps", "value": bad}]))


@pytest.mark.parametrize("settings", [{"strength": True}, {"strength": 0.5}, {"low_vram": True}, {"low_vram": 0}, {"unknown": 1}])
def test_fixed_settings(settings):
    with pytest.raises(ValidationError):
        VideoWorkflowSelection.model_validate(selection(generation_method="h3_turbo", h3_turbo_settings=settings))


@pytest.mark.parametrize("updates", [
    {"generation_method": "unknown"}, {"generation_method": "h3_turbo", "relay_hires": True},
    {"generation_method": "h3_turbo", "relay_hires": 0},
    {"generation_method": "h3", "h3_turbo_settings": {}},
    {"generation_method": "h3_turbo", "h3_turbo_settings": {"steps": 4}, "named_parameters": [{"name": "steps", "value": 6}]},
    {"generation_method": "h3_turbo", "named_parameters": [{"name": "steps", "value": 6}, {"name": "steps", "value": 6}]},
    {"generation_method": "h3_turbo", "stage_settings": [{"stage": "repair"}]},
])
def test_bad_selection_fails(updates):
    with pytest.raises(ValidationError):
        VideoWorkflowSelection.model_validate(selection(**updates))


@pytest.mark.parametrize("evidence", [{"pika_h3": {"mode": "T2VA"}}, {"h3_candidate": {"generation_method": "h3_fast_tail"}}, {"relay_hires": True}, {"h3_turbo": False}])
def test_exclusivity(evidence):
    selected = VideoWorkflowSelection.model_validate(selection(generation_method="h3_turbo"))
    with pytest.raises(VideoWorkflowUnavailable):
        normalize_h3_turbo_contract(selector(**evidence), selected, [])


@pytest.mark.parametrize("mode", ["FL2VA", "RF2VA", "unknown", None])
def test_unknown_or_unsupported_mode_fails(mode):
    selected = VideoWorkflowSelection.model_validate(selection(generation_method="h3_turbo"))
    with pytest.raises(VideoWorkflowUnavailable):
        normalize_h3_turbo_contract(selector(mode), selected, [])


def test_wrong_base_and_roles_fail():
    selected = VideoWorkflowSelection.model_validate(selection(generation_method="h3_turbo"))
    with pytest.raises(VideoWorkflowUnavailable):
        normalize_h3_turbo_contract(selector().model_copy(update={"model_id": "gmd_otherbase01"}), selected, [])
    with pytest.raises(VideoValidationError):
        normalize_h3_turbo_contract(selector("I2VA"), selected, [])


def test_capability_does_not_ignore_method_or_steps():
    sel = selection(generation_method="h3_turbo", named_parameters=[{"name": "steps", "value": 4}])
    payload = {"workflow_selection": sel, "media_settings": {}, "asset_bindings": []}
    _validate_selector_capability(selector(), payload)
    with pytest.raises(VideoWorkflowUnavailable):
        _validate_selector_capability(selector(h3_turbo=False), payload)
    with pytest.raises(VideoWorkflowUnavailable):
        _validate_selector_capability(selector(), {**payload, "workflow_selection": selection()})
    with pytest.raises(VideoWorkflowUnavailable):
        _validate_selector_capability(selector(), {**payload, "h3_mode": "FL2VA"})


def test_worker_submission_is_closed_before_integration():
    class Plan:
        workflow_selection = VideoWorkflowSelection.model_validate(selection(generation_method="h3_turbo"))
    with pytest.raises(VideoWorkflowUnavailable, match="runtime dependencies"):
        InMemoryVideoStore._request(Plan(), "vjob_turbotest01", selector=selector())

@pytest.mark.asyncio
async def test_profile_projection_marks_live_dependencies_unverified():
    from generation_studio.domain import MembershipRole, ScopeContext
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.video import InMemoryVideoWorkflowRegistry

    scope = ScopeContext(principal_id="prn_turbotest01", session_id="ses_turbotest01", workspace_id="wsp_turbotest01", project_id="prj_turbotest01", role=MembershipRole.OWNER)
    selected = selector(profile_id="vpf_turbotest01")
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(selected, workspace_id=scope.workspace_id, project_id=scope.project_id)
    store = InMemoryVideoStore(InMemoryRunQueue(), workflow_registry=registry)
    profile = {"video_profile_id": "vpf_turbotest01", "workspace_id": scope.workspace_id, "project_id": scope.project_id,
               "workflow_selector_id": selected.selector_id, "workflow_version_id": selected.workflow_version_id,
               "render_profile_id": selected.render_profile_id, "generation_model_ids": [selected.model_id],
               "adapter_ids": [selected.adapter_id], "enabled": True, "verification": "verified"}
    row = (await store.project_profile_options(scope, [profile]))[0]
    assert row["generation_method"] == "h3_turbo"
    assert row["enabled"] is False
    assert row["turbo_dependency_status"] == "unverified"
    assert row["turbo_steps"] == [4, 6, 8]


@pytest.mark.asyncio
async def test_pending_turbo_attestation_does_not_block_other_profiles():
    import asyncio
    from generation_studio.domain import MembershipRole, ScopeContext
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.video import InMemoryVideoWorkflowRegistry

    scope = ScopeContext(principal_id="prn_turbotest01", session_id="ses_turbotest01", workspace_id="wsp_turbotest01", project_id="prj_turbotest01", role=MembershipRole.OWNER)
    chosen = selector(profile_id="vpf_turbotest01")
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(chosen, workspace_id=scope.workspace_id, project_id=scope.project_id)
    gate = asyncio.Event()
    class SlowVerifier:
        async def verify_h3_turbo(self, _selector):
            await gate.wait()
            return True
    store = InMemoryVideoStore(InMemoryRunQueue(), workflow_registry=registry, h3_turbo_verifier=SlowVerifier())
    profile = {"video_profile_id": "vpf_turbotest01", "workspace_id": scope.workspace_id, "project_id": scope.project_id,
               "workflow_selector_id": chosen.selector_id, "workflow_version_id": chosen.workflow_version_id,
               "render_profile_id": chosen.render_profile_id, "generation_model_ids": [chosen.model_id],
               "adapter_ids": [chosen.adapter_id], "enabled": True, "verification": "verified"}
    other = {"video_profile_id": "vpf_other_test01", "workspace_id": scope.workspace_id,
             "project_id": scope.project_id, "enabled": False, "verification": "unverified"}
    rows = await asyncio.wait_for(store.project_profile_options(scope, [profile, other]), timeout=1)
    assert len(rows) == 2 and rows[0]["enabled"] is False and rows[1]["video_profile_id"] == "vpf_other_test01"
    gate.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    rows = await store.project_profile_options(scope, [profile, other])
    assert rows[0]["enabled"] is True


@pytest.mark.asyncio
async def test_plan_restore_and_submission_are_separate_gates():
    from generation_studio.domain import MembershipRole, ScopeContext
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.video import InMemoryVideoWorkflowRegistry, VideoPlan

    scope = ScopeContext(principal_id="prn_turbotest01", session_id="ses_turbotest01", workspace_id="wsp_turbotest01", project_id="prj_turbotest01", role=MembershipRole.OWNER)
    registry = InMemoryVideoWorkflowRegistry()
    chosen = selector()
    registry.register(chosen, workspace_id=scope.workspace_id, project_id=scope.project_id)
    queue = InMemoryRunQueue()
    store = InMemoryVideoStore(queue, workflow_registry=registry)
    body = {"mode": "manual", "prompt": "test", "workflow_selection": selection(generation_method="h3_turbo", named_parameters=[{"name": "steps", "value": 8}]),
            "asset_bindings": [], "media_settings": {"duration_ms": 1625, "fps": 24, "codec": "h264", "audio": {"enabled": False, "codec": "none"}, "poster": {"enabled": False, "mode": "first_frame"}}}
    plan = await store.create_plan(scope, body, idempotency_key="turbo-plan-0001")
    restored = VideoPlan.model_validate(plan.model_dump(mode="json"))
    assert restored.workflow_selection.h3_turbo_settings.steps == 8
    preview = await store.preview_plan(scope, plan.video_plan_id)
    app = await store.apply_preview(scope, preview.video_preview_id, expected_preview_checksum=preview.preview_checksum, idempotency_key="turbo-apply-001")
    with pytest.raises(VideoWorkflowUnavailable, match="runtime dependencies"):
        await store.run_application(scope, app.video_application_id, proposal_checksum=app.proposal_checksum, idempotency_key="turbo-run-0001")
    assert not queue._runs


def test_conflicting_mode_evidence_and_selector_are_rejected():
    selected = VideoWorkflowSelection.model_validate(selection(generation_method="h3_turbo"))
    with pytest.raises(VideoWorkflowUnavailable, match="mode evidence"):
        normalize_h3_turbo_contract(selector(native_h3_mode="FL2VA"), selected, [])
    with pytest.raises(VideoWorkflowUnavailable, match="does not match"):
        normalize_h3_turbo_contract(selector().model_copy(update={"render_profile_id": "rpf_anotherprofile"}), selected, [])
    with pytest.raises(VideoWorkflowUnavailable, match="mode"):
        _validate_selector_capability(selector(), {"workflow_selection": selected.model_dump(mode="json"), "h3_mode": "", "media_settings": {}})


@pytest.mark.parametrize("evidence", [{"pika_h3": {}}, {"h3_candidate": {}}, {"relay_hires": 0}])
def test_malformed_conflicting_evidence_fails(evidence):
    selected = VideoWorkflowSelection.model_validate(selection(generation_method="h3_turbo"))
    with pytest.raises(VideoWorkflowUnavailable):
        normalize_h3_turbo_contract(selector(**evidence), selected, [])
