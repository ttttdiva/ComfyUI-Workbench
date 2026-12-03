from __future__ import annotations

import asyncio
import copy

from fastapi.testclient import TestClient

from apps.api.main import _assistant_model_id, _assistant_provider_id, create_app
from packages.contracts.validate import validate_h3_exact_output, validate_h3_prompt_semantics
from generation_studio.comfy import FakeComfyAdapter, comfy_lora_adapter_id
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3 import H3BaseContent, H3Store, render_h3_plain
from generation_studio.llm import InMemoryPromptStore
from tests.h3_contract.test_h3_semantic_contract import _schema_errors


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"), role=MembershipRole.OWNER,
    )


def _worker_scope(scope: ScopeContext) -> ScopeContext:
    return scope.model_copy(update={"role": MembershipRole.WORKER})


def _job_request(scope: ScopeContext, guide_id: str, *, kind: str, key: str, provider: str = "fake", model: str = "fake-v1") -> dict:
    value = {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "kind": kind,
        "natural_request": "Create a safe cinematic bakery scene with synchronized sound.",
        "asset_bindings": [],
        "workflow_controls": {
            "variation": None, "strength": None, "denoise": None, "seed": None,
            "reference_strength": None, "pipeline_preset_id": None,
            "generation_model_id": None, "adapter_id": None,
            "duration_seconds": None, "adapter_strength": None, "stage_settings": [],
            "h3_upscale": {"enabled": False},
        },
        "provider_id": _assistant_provider_id(provider),
        "model_id": _assistant_model_id(model, provider),
        "h3_guide_revision_id": guide_id,
        "idempotency_key": key,
    }
    if kind == "h3_base":
        value["mode"] = "T2VA"
    return value


def test_h3_director_draft_motion_graphics_style_roundtrip() -> None:
    scope = _scope()
    prompt_store = InMemoryPromptStore()
    h3_store = H3Store(prompt_store)
    app = create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store)
    draft = {
        "schema_version": 1,
        "kind": "h3_director_draft",
        "mode": "quick",
        "h3_mode": "T2VA",
        "brief_ja": "AI革命",
        "duration_ms": 5_000,
        "style": "motion_graphics",
        "custom_style": "",
        "shots": [{
            "shot_id": "shot_http_000001",
            "start_time_ms": 0,
            "description_ja": "Designed typography resolves into a geometric lockup.",
            "camera": {"preset": "Static", "speed": None, "amplitude": None, "freeform": ""},
            "transition": "Cut",
            "dialogues": [{
                "dialogue_id": "dlg_http_000001",
                "speaker_stable_id": "spk_http_000001",
                "language": "Japanese",
                "exact_text": "タイトルを読み上げる",
                "voiceover": True,
                "continues_across_cut": False,
                "cutoff_at_end": False,
            }],
        }],
        "references": [],
        "on_screen_texts": [],
        "ambience": {"mode": "Auto", "custom": ""},
        "non_diegetic_music": {"mode": "Auto", "custom": ""},
        "speaker_registry": [{"stable_id": "spk_http_000001", "display_name": "Narrator", "voice_id": None}],
        "reference_registry": [],
    }
    with TestClient(app) as client:
        saved = client.put(
            "/api/v1/h3/director-draft",
            json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "draft": draft},
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["draft"]["style"] == "Motion graphics"

        reloaded = client.get("/api/v1/h3/director-draft")
        assert reloaded.status_code == 200, reloaded.text
        assert reloaded.json()["draft"]["style"] == "Motion graphics"
        assert reloaded.json()["draft"]["shots"][0]["dialogues"][0]["dialogue_id"].startswith("dlg_")


def test_h3_job_workflow_controls_adapter_strength_validation() -> None:
    scope = _scope()
    lora_name = "test_lora.safetensors"
    adapter = FakeComfyAdapter(
        lora_names=(lora_name,),
        h3_lora_folder_names=(lora_name,),
    )
    adapter_id = comfy_lora_adapter_id(lora_name)
    prompt_store = InMemoryPromptStore(
        verified_workflow_ids={"wfv_aaaaaaaaaaaa"},
        verified_profile_ids={"rpf_aaaaaaaaaaaa"},
    )
    h3_store = H3Store(
        prompt_store,
        verified_selectors={"wsl_aaaaaaaaaaaa": ("wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa")},
    )
    app = create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store, adapter=adapter)

    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")

        orphan = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-orphan-strength")
        orphan["workflow_controls"]["adapter_id"] = None
        orphan["workflow_controls"]["adapter_strength"] = 0.65
        assert client.post("/api/v1/h3/jobs", json=orphan).status_code == 422

        with_strength = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-adapter-strength")
        with_strength["workflow_controls"]["adapter_id"] = adapter_id
        with_strength["workflow_controls"]["adapter_strength"] = 0.65
        assert client.post("/api/v1/h3/jobs", json=with_strength).status_code == 202

        adapter_only = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-adapter-only")
        adapter_only["workflow_controls"]["adapter_id"] = adapter_id
        adapter_only["workflow_controls"]["adapter_strength"] = None
        assert client.post("/api/v1/h3/jobs", json=adapter_only).status_code == 202

        both_null = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-both-null")
        assert client.post("/api/v1/h3/jobs", json=both_null).status_code == 202


def test_h3_capabilities_and_jobs_use_only_dedicated_lora_inventory() -> None:
    scope = _scope()
    h3_motion = "H3_Motion_BoosterV2.safetensors"
    h3_mystic = "MysticXXX_MMH3-V3.safetensors"
    wan_only = "wan_only_lora.safetensors"
    adapter = FakeComfyAdapter(
        # The connected ComfyUI enum is intentionally broader than the H3
        # inventory.  The API must not project WAN-only entries into H3.
        lora_names=(h3_motion, h3_mystic, wan_only),
        h3_lora_folder_names=(h3_motion, h3_mystic),
    )
    prompt_store = InMemoryPromptStore(
        verified_workflow_ids={"wfv_aaaaaaaaaaaa"},
        verified_profile_ids={"rpf_aaaaaaaaaaaa"},
    )
    h3_store = H3Store(
        prompt_store,
        verified_selectors={"wsl_aaaaaaaaaaaa": ("wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa")},
    )
    app = create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store, adapter=adapter)

    with TestClient(app) as client:
        capabilities_response = client.get("/api/v1/h3/capabilities")
        assert capabilities_response.status_code == 200, capabilities_response.text
        registry = capabilities_response.json()["verified_selectors"][0]["control_registry"]
        assert {item["label"] for item in registry["adapter_options"]} == {h3_motion, h3_mystic}
        assert comfy_lora_adapter_id(wan_only) not in registry["adapter_ids"]

        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        accepted = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-dedicated-accepted")
        accepted["workflow_controls"]["adapter_id"] = comfy_lora_adapter_id(h3_mystic)
        accepted["workflow_controls"]["adapter_strength"] = 0.65
        accepted_response = client.post("/api/v1/h3/jobs", json=accepted)
        assert accepted_response.status_code == 202, accepted_response.text

        rejected = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-dedicated-wan-rejected")
        rejected["workflow_controls"]["adapter_id"] = comfy_lora_adapter_id(wan_only)
        rejected_response = client.post("/api/v1/h3/jobs", json=rejected)
        assert rejected_response.status_code == 422
        assert rejected_response.json()["error"]["message"] == "selected H3 LoRA is not available in the current H3 LoRA inventory"


def test_h3_http_natural_job_preview_edit_validate_apply_confirm_history_reuse() -> None:
    scope = _scope()
    confirmed: list[str] = []

    async def confirm_to_verified_video(*_args, **_kwargs):
        confirmed.append("called")
        return {"compose_id": "cmp_aaaaaaaaaaaa", "batch_id": "bat_aaaaaaaaaaaa", "run_id": "run_aaaaaaaaaaaa"}

    prompt_store = InMemoryPromptStore(
        verified_workflow_ids={"wfv_aaaaaaaaaaaa"},
        verified_profile_ids={"rpf_aaaaaaaaaaaa"},
        confirm_callback=confirm_to_verified_video,
    )
    h3_store = H3Store(
        prompt_store,
        verified_selectors={
            "wsl_aaaaaaaaaaaa": ("wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa"),
            "wsl_bbbbbbbbbbbb": ("wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa"),
        },
    )
    app = create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store)

    with TestClient(app) as client:
        capabilities_response = client.get("/api/v1/h3/capabilities")
        assert capabilities_response.status_code == 200
        capabilities = capabilities_response.json()
        assert _schema_errors("h3-capabilities.schema.json", capabilities) == []
        assert {item["workflow_selector_id"] for item in capabilities["verified_selectors"]} == {
            "wsl_aaaaaaaaaaaa", "wsl_bbbbbbbbbbbb",
        }
        guides_response = client.get("/api/v1/h3/guides")
        assert guides_response.status_code == 200
        guides = guides_response.json()
        assert len(guides) == 2
        for guide in guides:
            assert _schema_errors("h3-guide-revision.schema.json", guide) == []
        base_guide = next(item for item in guides if item["guide_type"] == "base")

        create_response = client.post(
            "/api/v1/h3/jobs",
            json=_job_request(scope, base_guide["h3_guide_revision_id"], kind="h3_base", key="h3-http-base-001"),
        )
        assert create_response.status_code == 202, create_response.text
        queued = create_response.json()
        assert _schema_errors("h3-plan-job.schema.json", queued) == []
        assert queued["workflow_controls"] == _job_request(
            scope, base_guide["h3_guide_revision_id"], kind="h3_base", key="ignored"
        )["workflow_controls"]
        assert queued["status"] == "queued"
        assert confirmed == []

        asyncio.run(h3_store.process_job(_worker_scope(scope), queued["h3_job_id"]))
        job_response = client.get(f"/api/v1/h3/jobs/{queued['h3_job_id']}")
        assert job_response.status_code == 200
        job = job_response.json()
        assert job["status"] == "succeeded"
        assert _schema_errors("h3-plan-job.schema.json", job) == []

        plan_response = client.get(f"/api/v1/h3/plans/{job['h3_plan_id']}")
        assert plan_response.status_code == 200
        plan = plan_response.json()
        assert _schema_errors("h3-plan.schema.json", plan) == []
        assert plan["workflow_controls"] == queued["workflow_controls"]
        content = {key: plan[key] for key in (
            "kind", "mode", "alignment_instruction", "integrated_multimodal_description",
            "overall_soundscape", "non_diegetic_music",
        )}
        content.pop("alignment_instruction")
        assert validate_h3_prompt_semantics(content) == []

        first_preview = client.post(
            f"/api/v1/h3/plans/{plan['h3_plan_id']}/preview", json={"idempotency_key": "h3-http-preview-001"},
        )
        assert first_preview.status_code == 200
        assert _schema_errors("h3-preview.schema.json", first_preview.json()) == []
        base_exact = first_preview.json()["exact_output"]
        assert validate_h3_exact_output(base_exact, "h3_base") == []
        assert "integrated_multimodal_description:" in base_exact
        assert "overall_soundscape:" in base_exact
        assert "non_diegetic_music:" in base_exact
        assert base_exact.index("integrated_multimodal_description:") < base_exact.index("overall_soundscape:") < base_exact.index("non_diegetic_music:")
        assert confirmed == []
        initial_validation = client.post(
            f"/api/v1/h3/previews/{first_preview.json()['h3_preview_id']}/validate",
            json={
                "expected_plan_checksum": plan["plan_checksum"],
                "idempotency_key": "h3-http-validation-initial",
            },
        )
        assert initial_validation.status_code == 200 and initial_validation.json()["valid"] is True
        assert initial_validation.json()["validated_plan_checksum"] == plan["plan_checksum"]
        raw_bypass = client.post(
            f"/api/v1/h3/previews/{first_preview.json()['h3_preview_id']}/revisions",
            json={"exact_output": base_exact + " raw untyped edit", "idempotency_key": "h3-http-raw-bypass"},
        )
        assert raw_bypass.status_code == 422

        edited_content = copy.deepcopy(content)
        edited_content["overall_soundscape"] = "Quiet room ambience, footsteps, and a wooden door closing remain audible."
        exact_output = render_h3_plain(H3BaseContent.model_validate(edited_content))
        provider_job_count = len(prompt_store.jobs)
        edited_validation_response = client.post(
            f"/api/v1/h3/previews/{first_preview.json()['h3_preview_id']}/validate",
            json={
                "content": edited_content,
                "expected_plan_checksum": plan["plan_checksum"],
                "idempotency_key": "h3-http-validation-edited-001",
            },
        )
        assert edited_validation_response.status_code == 200, edited_validation_response.text
        edited_validation = edited_validation_response.json()
        assert edited_validation["valid"] is True
        assert edited_validation["validated_plan_checksum"] != plan["plan_checksum"]
        assert _schema_errors("h3-validation.schema.json", edited_validation) == []
        revision_response = client.post(
            f"/api/v1/h3/previews/{first_preview.json()['h3_preview_id']}/revisions",
            json={
                "content": edited_content,
                "expected_plan_checksum": edited_validation["validated_plan_checksum"],
                "idempotency_key": "h3-http-revision-001",
            },
        )
        assert revision_response.status_code == 201, revision_response.text
        revision = revision_response.json()
        assert revision["exact_output"] == exact_output and revision["immutable"] is True
        assert revision["internal_plan_checksum"] == edited_validation["validated_plan_checksum"]
        assert revision["asset_bindings"] == plan["asset_bindings"]
        assert len(prompt_store.jobs) == provider_job_count, "typed manual edit must not invoke the LLM"
        assert _schema_errors("h3-revision.schema.json", revision) == []

        second_edit = copy.deepcopy(edited_content)
        second_edit["non_diegetic_music"] = "Sparse upright piano notes at a restrained slow tempo."
        second_edit_validation_response = client.post(
            f"/api/v1/h3/previews/{first_preview.json()['h3_preview_id']}/validate",
            json={
                "content": second_edit,
                "expected_plan_checksum": revision["internal_plan_checksum"],
                "idempotency_key": "h3-http-validation-edited-002",
            },
        )
        assert second_edit_validation_response.status_code == 200, second_edit_validation_response.text
        second_edit_validation = second_edit_validation_response.json()
        assert second_edit_validation["valid"] is True
        assert second_edit_validation["validated_plan_checksum"] != revision["internal_plan_checksum"]
        second_revision_response = client.post(
            f"/api/v1/h3/previews/{first_preview.json()['h3_preview_id']}/revisions",
            json={
                "content": second_edit,
                "expected_plan_checksum": second_edit_validation["validated_plan_checksum"],
                "idempotency_key": "h3-http-revision-002",
            },
        )
        assert second_revision_response.status_code == 201, second_revision_response.text
        second_revision = second_revision_response.json()
        assert second_revision["parent_revision_id"] == revision["h3_revision_id"]
        assert second_revision["revision"] == revision["revision"] + 1
        assert second_revision["internal_plan_checksum"] == second_edit_validation["validated_plan_checksum"]
        assert _schema_errors("h3-revision.schema.json", second_revision) == []
        stale_revision_response = client.post(
            f"/api/v1/h3/previews/{first_preview.json()['h3_preview_id']}/revisions",
            json={
                "content": edited_content,
                "expected_plan_checksum": plan["plan_checksum"],
                "idempotency_key": "h3-http-revision-stale-001",
            },
        )
        assert stale_revision_response.status_code == 409, "stale plan checksum must reject a lost update"
        stale_apply = client.post(
            f"/api/v1/h3/revisions/{revision['h3_revision_id']}/apply",
            json={"workflow_selector_id": "wsl_aaaaaaaaaaaa", "idempotency_key": "h3-http-stale-apply"},
        )
        assert stale_apply.status_code == 409, "a validation for the parent preview must not validate an edited revision"

        second_preview = client.post(
            f"/api/v1/h3/plans/{plan['h3_plan_id']}/preview", json={"idempotency_key": "h3-http-preview-002"},
        )
        assert second_preview.status_code == 200
        validation_response = client.post(
            f"/api/v1/h3/previews/{second_preview.json()['h3_preview_id']}/validate",
            json={"idempotency_key": "h3-http-validation-001"},
        )
        assert validation_response.status_code == 200
        validation = validation_response.json()
        assert validation["valid"] is True and validation["errors"] == []
        assert _schema_errors("h3-validation.schema.json", validation) == []

        application_response = client.post(
            f"/api/v1/h3/revisions/{second_revision['h3_revision_id']}/apply",
            json={"workflow_selector_id": "wsl_aaaaaaaaaaaa", "idempotency_key": "h3-http-apply-001"},
        )
        assert application_response.status_code == 202, application_response.text
        application = application_response.json()
        assert application["status"] == "awaiting_confirmation" and application["run_id"] is None
        assert application["named_inputs"]["prompt"] == second_revision["exact_output"]
        assert application["semantic_diff"]["change"]
        assert application["reference_bindings"] == {}
        assert application["workflow_controls"] == plan["workflow_controls"]
        assert application["asset_bindings"] == plan["asset_bindings"]
        assert _schema_errors("h3-application.schema.json", application) == []
        assert confirmed == []
        changed_selector = client.post(
            f"/api/v1/h3/revisions/{second_revision['h3_revision_id']}/apply",
            json={"workflow_selector_id": "wsl_bbbbbbbbbbbb", "idempotency_key": "h3-http-apply-001"},
        )
        assert changed_selector.status_code == 409, "same idempotency key with a changed selector must conflict"

        confirm_response = client.post(
            f"/api/v1/h3/applications/{application['h3_application_id']}/confirm",
            json={"proposal_checksum": application["proposal_checksum"], "idempotency_key": "h3-http-apply-001"},
        )
        assert confirm_response.status_code == 202, confirm_response.text
        confirmed_application = confirm_response.json()
        assert confirmed_application["status"] == "confirmed"
        assert confirmed_application["run_id"] == "run_aaaaaaaaaaaa"
        assert confirmed == ["called"]
        assert _schema_errors("h3-application.schema.json", confirmed_application) == []

        history_response = client.get("/api/v1/h3/history")
        assert history_response.status_code == 200
        history = history_response.json()
        assert _schema_errors("h3-history.schema.json", history) == []
        assert {revision["h3_revision_id"], second_revision["h3_revision_id"]} <= {
            item["h3_revision_id"] for item in history["items"]
        }
        assert all(item["asset_bindings"] == plan["asset_bindings"] for item in history["items"])

        reuse_response = client.post(
            f"/api/v1/h3/revisions/{second_revision['h3_revision_id']}/reuse",
            json={
                "provider_id": _assistant_provider_id("fake"),
                "model_id": _assistant_model_id("fake-v1", "fake"),
                "idempotency_key": "h3-http-reuse-001",
            },
        )
        assert reuse_response.status_code == 202, reuse_response.text
        reused_job = reuse_response.json()
        assert reused_job["h3_job_id"] != job["h3_job_id"]
        assert reused_job["model_id"] == _assistant_model_id("fake-v1", "fake")
        assert _schema_errors("h3-plan-job.schema.json", reused_job) == []


def test_h3_http_reference_plan_uses_six_sections_and_server_model() -> None:
    scope = _scope()
    prompt_store = InMemoryPromptStore()
    h3_store = H3Store(prompt_store)
    app = create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store)
    with TestClient(app) as client:
        guides = client.get("/api/v1/h3/guides").json()
        reference_guide = next(item for item in guides if item["guide_type"] == "reference")
        response = client.post(
            "/api/v1/h3/jobs",
            json=_job_request(
                scope, reference_guide["h3_guide_revision_id"], kind="h3_reference", key="h3-http-ref-001",
                provider="fake", model="fake-v1",
            ),
        )
        assert response.status_code == 202, response.text
        asyncio.run(h3_store.process_job(_worker_scope(scope), response.json()["h3_job_id"]))
        plan = client.get(f"/api/v1/h3/plans/{response.json()['h3_plan_id']}").json()
        assert _schema_errors("h3-reference-plan.schema.json", plan) == []
        content = {key: plan[key] for key in (
            "kind", "subject_definitions", "summary", "retention_analysis", "detailed_description",
            "overall_soundscape", "non_diegetic_music",
        )}
        assert validate_h3_prompt_semantics(content) == []
        assert plan["section_order"] == [
            "subject_definitions", "summary", "retention_analysis", "detailed_description",
            "overall_soundscape", "non_diegetic_music",
        ]
        assert plan["model_id"] == _assistant_model_id("fake-v1", "fake")
        preview = client.post(
            f"/api/v1/h3/plans/{plan['h3_plan_id']}/preview", json={"idempotency_key": "h3-http-ref-preview-001"},
        )
        assert preview.status_code == 200
        exact = preview.json()["exact_output"]
        assert validate_h3_exact_output(exact, "h3_reference") == []
        labels = [
            "subject_definitions:", "summary:", "retention_analysis:", "detailed_description:",
            "overall_soundscape:", "non_diegetic_music:",
        ]
        assert all(label in exact for label in labels)
        assert [exact.index(label) for label in labels] == sorted(exact.index(label) for label in labels)


def test_h3_http_edit_cas_requires_checksum_and_preview_hydration_is_read_only() -> None:
    scope = _scope()
    prompt_store = InMemoryPromptStore()
    h3_store = H3Store(prompt_store)
    app = create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store)
    with TestClient(app) as client:
        guides = client.get("/api/v1/h3/guides").json()
        base_guide = next(item for item in guides if item["guide_type"] == "base")
        created = client.post(
            "/api/v1/h3/jobs",
            json=_job_request(scope, base_guide["h3_guide_revision_id"], kind="h3_base", key="h3-http-cas-base-001"),
        )
        assert created.status_code == 202
        queued = created.json()
        asyncio.run(h3_store.process_job(_worker_scope(scope), queued["h3_job_id"]))
        plan = client.get(f"/api/v1/h3/plans/{queued['h3_plan_id']}").json()
        missing_checksum = _job_request(scope, base_guide["h3_guide_revision_id"], kind="h3_base", key="h3-http-cas-missing-001")
        missing_checksum.update({"current_plan_id": plan["h3_plan_id"], "edit_instruction_ja": "\u30ab\u30e1\u30e9\u3092\u3082\u3063\u3068\u4eba\u7269\u306b\u5bc4\u305b\u3066\u3002BGM\u306f\u3044\u3089\u306a\u3044"})
        assert client.post("/api/v1/h3/jobs", json=missing_checksum).status_code == 422
        first_edit = _job_request(scope, base_guide["h3_guide_revision_id"], kind="h3_base", key="h3-http-cas-edit-001")
        first_edit.update({"current_plan_id": plan["h3_plan_id"], "edit_instruction_ja": "\u30ab\u30e1\u30e9\u3092\u3082\u3063\u3068\u4eba\u7269\u306b\u5bc4\u305b\u3066\u3002BGM\u306f\u3044\u3089\u306a\u3044", "expected_plan_checksum": plan["plan_checksum"]})
        first_response = client.post("/api/v1/h3/jobs", json=first_edit)
        assert first_response.status_code == 202, first_response.text
        asyncio.run(h3_store.process_job(_worker_scope(scope), first_response.json()["h3_job_id"]))
        # Simulate an HTTP response loss after the worker committed.  The
        # original key/body must replay the winner even though its expected
        # checksum is stale against the newly edited plan.
        replay_response = client.post("/api/v1/h3/jobs", json=first_edit)
        assert replay_response.status_code == 202, replay_response.text
        assert replay_response.json()["h3_job_id"] == first_response.json()["h3_job_id"]
        second_edit = _job_request(scope, base_guide["h3_guide_revision_id"], kind="h3_base", key="h3-http-cas-edit-002")
        second_edit.update({"current_plan_id": plan["h3_plan_id"], "edit_instruction_ja": "\u6700\u5f8c\u306b\u7b11\u9854\u306b\u3057\u3066", "expected_plan_checksum": plan["plan_checksum"]})
        assert client.post("/api/v1/h3/jobs", json=second_edit).status_code == 409
        updated_plan = client.get(f"/api/v1/h3/plans/{plan['h3_plan_id']}").json()
        preview = client.post(f"/api/v1/h3/plans/{plan['h3_plan_id']}/preview", json={"idempotency_key": "h3-http-cas-preview-001"})
        assert preview.status_code == 200
        preview_count = len(h3_store.previews)
        for _ in range(2):
            latest = client.get(f"/api/v1/h3/plans/{plan['h3_plan_id']}/preview")
            assert latest.status_code == 200
            assert latest.json()["h3_preview_id"] == preview.json()["h3_preview_id"]
        assert len(h3_store.previews) == preview_count
        assert updated_plan["plan_checksum"] != plan["plan_checksum"]


def test_h3_http_rejects_raw_bypass_secret_path_wrong_scope_and_unverified_selector() -> None:
    scope = _scope()
    prompt_store = InMemoryPromptStore()
    h3_store = H3Store(prompt_store)
    app = create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store)
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        base = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-negative-001")
        assert client.post("/api/v1/h3/jobs", json={**base, "raw_graph": {"1": {}}}).status_code == 422
        assert client.post("/api/v1/h3/jobs", json={**base, "natural_request": "C:\\private\\secret.txt"}).status_code == 422
        assert client.post("/api/v1/h3/jobs", json={**base, "natural_request": {"api_key": "do-not-send"}}).status_code == 422
        assert client.post("/api/v1/h3/jobs", json={**base, "workspace_id": "wsp_bbbbbbbbbbbb"}).status_code in {403, 404}
        unknown_asset = {
            **base,
            "idempotency_key": "h3-negative-unknown-asset",
            "asset_bindings": [{
                "source_type": "asset", "source_id": "ast_bbbbbbbbbbbb", "source_checksum": "0" * 64, "media_type": "picture",
                "label": "<Picture 1>", "role": "reference",
            }],
        }
        assert client.post("/api/v1/h3/jobs", json=unknown_asset).status_code in {404, 422}


def test_h3_reference_asset_picker_uses_scoped_cursor_and_media_filters() -> None:
    scope = _scope()
    app = create_app(scope=scope, llm_store=InMemoryPromptStore())
    now = "2026-08-08T00:00:00Z"
    for index, (kind, mime_type) in enumerate((("image", "image/png"), ("video", "video/mp4"), ("audio", "audio/wav")), 1):
        app.state.studio.core_store.register_asset({
            "schema_version": "1.0", "asset_id": f"ast_{index:012d}",
            "workspace_id": scope.workspace_id, "project_id": scope.project_id,
            "kind": kind, "mime_type": mime_type, "checksum": f"{index:064x}", "byte_size": index,
            "storage_key": f"objects/sha256/{index:02x}/{index:064x}", "state": "ready",
            "provenance": {"checksum": {"value": f"{index:064x}", "provenance": "exact"}},
            "created_at": now,
        })
    foreign = dict(app.state.studio.core_store._assets["ast_000000000001"])
    foreign.update({"asset_id": "ast_999999999999", "workspace_id": "wsp_bbbbbbbbbbbb"})
    app.state.studio.core_store.register_asset(foreign)

    with TestClient(app) as client:
        response = client.get("/api/v1/assets", params={
            "workspace_id": scope.workspace_id, "project_id": scope.project_id,
            "kind": "video", "mime_type": "video/mp4", "limit": 1,
        })
    assert response.status_code == 200, response.text
    page = response.json()
    assert page["scope"] == {"workspace_id": scope.workspace_id, "project_id": scope.project_id}
    assert page["next_cursor"] is None
    assert [item["asset_id"] for item in page["items"]] == ["ast_000000000002"]
    assert all(not item["storage_key"].startswith(("/", "\\")) and ":\\" not in item["storage_key"] for item in page["items"])


def test_h3_reference_binding_propagates_to_proposal_without_raw_graph() -> None:
    scope = _scope()
    prompt_store = InMemoryPromptStore(
        verified_workflow_ids={"wfv_aaaaaaaaaaaa"},
        verified_profile_ids={"rpf_aaaaaaaaaaaa"},
        workflow_reference_bindings={"picture_1": "asset"},
    )
    h3_store = H3Store(
        prompt_store,
        verified_selectors={"wsl_aaaaaaaaaaaa": ("wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa")},
    )
    app = create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store)
    asset_id = "ast_aaaaaaaaaaaa"
    app.state.studio.core_store.register_asset({
        "asset_id": asset_id,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": "0" * 64,
        "state": "ready",
    })
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-reference-propagation-001")
        request["asset_bindings"] = [{
            "source_type": "asset", "source_id": asset_id, "source_checksum": "0" * 64, "media_type": "picture",
            "label": "<Picture 1>", "role": "reference",
        }]
        stale = copy.deepcopy(request)
        stale["idempotency_key"] = "h3-reference-stale-checksum"
        stale["asset_bindings"][0]["source_checksum"] = "f" * 64
        assert client.post("/api/v1/h3/jobs", json=stale).status_code == 409
        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 202, response.text
        job = response.json()
        asyncio.run(h3_store.process_job(_worker_scope(scope), job["h3_job_id"]))
        plan = client.get(f"/api/v1/h3/plans/{job['h3_plan_id']}").json()
        assert plan["asset_bindings"] == request["asset_bindings"]
        preview = client.post(
            f"/api/v1/h3/plans/{job['h3_plan_id']}/preview",
            json={"idempotency_key": "h3-reference-preview-001"},
        ).json()
        validation = client.post(
            f"/api/v1/h3/previews/{preview['h3_preview_id']}/validate",
            json={"idempotency_key": "h3-reference-validation-001"},
        )
        assert validation.status_code == 200 and validation.json()["valid"] is True
        history_item = client.get(
            "/api/v1/h3/history", params={"plan_id": plan["h3_plan_id"]},
        ).json()["items"][-1]
        assert history_item["asset_bindings"] == request["asset_bindings"]
        revision_id = history_item["h3_revision_id"]
        application_response = client.post(
            f"/api/v1/h3/revisions/{revision_id}/apply",
            json={"workflow_selector_id": "wsl_aaaaaaaaaaaa", "idempotency_key": "h3-reference-apply-001"},
        )
        assert application_response.status_code == 202, application_response.text
        application = application_response.json()
        assert application["reference_bindings"] == {"picture_1": asset_id}
        assert application["asset_bindings"] == request["asset_bindings"]
        assert "raw_graph" not in application and "path" not in application
        proposal = prompt_store.proposals[application["workflow_proposal_id"]]
        assert proposal.reference_bindings == {"picture_1": asset_id}
