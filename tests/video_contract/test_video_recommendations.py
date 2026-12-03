"""通常Videoが共有catalog recommendation traceをimmutable requestへ固定する契約。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.video import InMemoryVideoStore, InMemoryVideoWorkflowRegistry, VideoWorkflowSelector


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"), role=MembershipRole.OWNER,
    )


class _PresetStore:
    def get_revision(self, _scope, _preset_id, _revision):
        return SimpleNamespace(
            revision_id="psr_video_rec00001", revision=1, checksum="a" * 64,
            metadata={"catalog_recommendations": [{
                "kind": "catalog_recommendation", "resource_kind": "model", "resource_id": "gmd_video_aaaaaaaa",
                "revision": "model-v1", "source_ref": "https://example.test/video/model/1",
                "positive_prompt": "soft motion", "settings": {},
            }, {
                "kind": "catalog_recommendation", "resource_kind": "lora", "resource_id": "wad_video_lora_aaaaaaaa",
                "revision": "lora-v1", "source_ref": "https://example.test/video/lora/1",
                "positive_prompt": "subtle texture", "settings": {"strength": 0.4},
            }]},
        )


class _PresetStoreTwoLoras(_PresetStore):
    def get_revision(self, scope, preset_id, revision):
        value = super().get_revision(scope, preset_id, revision)
        metadata = dict(value.metadata)
        metadata["catalog_recommendations"] = [
            *metadata["catalog_recommendations"],
            {
                "kind": "catalog_recommendation",
                "resource_kind": "lora",
                "resource_id": "wad_video_lora_bbbbbbbb",
                "revision": "lora-v2",
                "source_ref": "https://example.test/video/lora/2",
                "positive_prompt": "fine grain",
                "settings": {"strength": 0.9},
            },
        ]
        return SimpleNamespace(
            revision_id=value.revision_id,
            revision=value.revision,
            checksum=value.checksum,
            metadata=metadata,
        )


def test_video_recommendation_trace_and_pins_reach_immutable_run_request() -> None:
    async def exercise() -> None:
        scope = _scope()
        registry = InMemoryVideoWorkflowRegistry()
        selector = VideoWorkflowSelector(
            selector_id="wsl_video_rec_aaaaaaaa", workflow_version_id="wfv_video_rec_aaaaaaaa",
            model_id="gmd_video_aaaaaaaa", adapter_id="wad_video_aaaaaaaa", render_profile_id="rpf_video_rec_aaaaaaaa",
            verified=True, evidence={"supported_binding_roles": []},
        )
        registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id or "")
        store = InMemoryVideoStore(InMemoryRunQueue(), workflow_registry=registry, preset_store=_PresetStore())
        plan = await store.create_plan(scope, {
            "purpose": "video_prompt", "mode": "manual", "prompt": "Draft scene",
            "workflow_selection": {
                "workflow_selector_id": selector.selector_id, "workflow_version_id": selector.workflow_version_id,
                "render_profile_id": selector.render_profile_id, "generation_model_id": selector.model_id,
                "adapter_id": selector.adapter_id, "stage_settings": [], "named_parameters": [], "verified": True,
            },
            "media_settings": {"duration_ms": 1000, "fps": 24, "width": 640, "height": 384, "codec": "h264", "audio": {"enabled": False, "codec": "none"}, "poster": {"enabled": True, "mode": "first_frame"}},
            "recommendation_preset_refs": [{"preset_id": "pst_video_rec_aaaaaaaa", "preset_revision": 1}],
            "recommendation_switches": {"model": {"prompt_enabled": True}, "loras": {}},
            "idempotency_key": "video-rec-trace-0001",
        }, idempotency_key="video-rec-trace-0001")
        assert plan.prompt.endswith("soft motion")
        assert plan.recommendation_trace[0]["resource_id"] == "gmd_video_aaaaaaaa"
        assert plan.recommendation_audit_trace[0]["source_ref"].startswith("https://")
        preview = await store.preview_plan(scope, plan.video_plan_id)
        application = await store.apply_preview(scope, preview.video_preview_id, idempotency_key="video-rec-apply-0001", expected_preview_checksum=preview.preview_checksum)
        job = await store.run_application(scope, application.video_application_id, proposal_checksum=application.proposal_checksum, idempotency_key="video-rec-run-0001")
        run = await store.queue.get_run(scope, job.run_id)
        assert run is not None
        assert run.request_json["recommendation_trace"][0]["resource_id"] == "gmd_video_aaaaaaaa"
        assert "source_ref" not in run.request_json["recommendation_trace"][0]
        assert run.request_json["recommendation_preset_refs"][0]["preset_id"] == "pst_video_rec_aaaaaaaa"

    asyncio.run(exercise())


def test_recommendation_resolution_reuses_draft_and_keeps_each_lora_strength_independent() -> None:
    async def exercise() -> None:
        scope = _scope()
        selector = VideoWorkflowSelector(
            selector_id="wsl_video_rec_bbbbbbbb", workflow_version_id="wfv_video_rec_bbbbbbbb",
            model_id="gmd_video_aaaaaaaa", adapter_id="wad_video_aaaaaaaa", render_profile_id="rpf_video_rec_bbbbbbbb",
            verified=True, evidence={"native_h3": True, "supported_binding_roles": []},
        )
        store = InMemoryVideoStore(InMemoryRunQueue(), preset_store=_PresetStore())
        body = {
            "prompt": "Draft scene", "workflow_selection": {
                "h3_lora": {"adapter_id": "wad_video_lora_aaaaaaaa", "strength": 0.7},
            },
            "recommendation_preset_refs": [{"preset_id": "pst_video_rec_aaaaaaaa", "preset_revision": 1}],
            "recommendation_switches": {"model": {"prompt_enabled": True}, "loras": {"wad_video_lora_aaaaaaaa": {"settings_enabled": True, "prompt_enabled": True}}},
        }
        first = await store._resolve_recommendations(scope, selector, dict(body))
        assert first["prompt"].count("soft motion") == 1
        assert first["recommendation_controls_snapshot"]["lora_1_strength"] == 0.4
        assert first["workflow_selection"]["h3_lora"]["strength"] == 0.4
        second = await store._resolve_recommendations(scope, selector, dict(first))
        assert second["prompt"].count("soft motion") == 1
        off = dict(first)
        off["recommendation_switches"] = {"model": {"prompt_enabled": False}, "loras": {"wad_video_lora_aaaaaaaa": {"settings_enabled": False, "prompt_enabled": False}}}
        restored = await store._resolve_recommendations(scope, selector, off)
        assert restored["prompt"] == "Draft scene"
        settings_only = dict(first)
        settings_only["recommendation_switches"] = {"model": {"settings_enabled": True, "prompt_enabled": False}, "loras": {"wad_video_lora_aaaaaaaa": {"settings_enabled": True, "prompt_enabled": False}}}
        unchanged_prompt = await store._resolve_recommendations(scope, selector, settings_only)
        assert unchanged_prompt["prompt"] == "Draft scene"

    asyncio.run(exercise())


def test_recommendations_default_to_off_independently_for_model_and_each_lora() -> None:
    async def exercise() -> None:
        scope = _scope()
        selector = VideoWorkflowSelector(
            selector_id="wsl_video_rec_default_off", workflow_version_id="wfv_video_rec_default_off",
            model_id="gmd_video_aaaaaaaa", adapter_id="wad_video_aaaaaaaa", render_profile_id="rpf_video_rec_default_off",
            verified=True, evidence={"native_h3": True, "supported_binding_roles": []},
        )
        store = InMemoryVideoStore(InMemoryRunQueue(), preset_store=_PresetStoreTwoLoras())
        resolved = await store._resolve_recommendations(
            scope,
            selector,
            {
                "prompt": "Draft scene",
                "workflow_selection": {
                    "h3_loras": [
                        {"adapter_id": "wad_video_lora_aaaaaaaa", "strength": 0.7},
                        {"adapter_id": "wad_video_lora_bbbbbbbb", "strength": 0.8},
                    ],
                },
                "recommendation_preset_refs": [{"preset_id": "pst_video_rec_aaaaaaaa", "preset_revision": 1}],
            },
        )
        assert resolved["prompt"] == "Draft scene"
        assert resolved["workflow_selection"]["h3_loras"] == [
            {"adapter_id": "wad_video_lora_aaaaaaaa", "strength": 0.7},
            {"adapter_id": "wad_video_lora_bbbbbbbb", "strength": 0.8},
        ]
        assert resolved["recommendation_switches_snapshot"] == {
            "model": {"settings_enabled": False, "prompt_enabled": False},
            "loras": {
                "wad_video_lora_aaaaaaaa": {"settings_enabled": False, "prompt_enabled": False},
                "wad_video_lora_bbbbbbbb": {"settings_enabled": False, "prompt_enabled": False},
            },
        }

    asyncio.run(exercise())
