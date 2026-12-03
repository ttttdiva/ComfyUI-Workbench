from types import SimpleNamespace

import pytest

from generation_studio.storyboard_automation import StoryboardAutomationService
from generation_studio.storyboard_automation_compiler import create_storyboard_automation_prompt_compiler
from generation_studio.storyboard_automation_coordinator import StoryboardAutomationCoordinator
from generation_studio.storyboard_automation_runtime import StoryboardScenePromptFormatter
from tests.backend.test_storyboard_automation import _service
from tests.backend.test_storyboard_automation_compiler import _request, _scope, _store


@pytest.mark.asyncio
@pytest.mark.parametrize("label", ["SDXL", "Anima"])
async def test_sdxl_catalog_label_delivers_japanese_pose_to_model_formatter(label):
    from generation_studio.storyboard_automation_compiler import storyboard_automation_prompt_compiler
    from generation_studio.storyboard_automation_runtime import StoryboardScenePromptPending
    from tests.backend.test_storyboard_automation_compiler import _context, _sequence

    sequence = _sequence()
    intent = "片膝をつき上体を前に倒して岩の隙間を覗き込む"
    sequence = sequence.model_copy(update={"items": (sequence.items[0].model_copy(update={"description": intent, "visual_prompt": intent}),)})
    store = FakePromptStore()
    context = _context(_store())
    context["image_model_selection"] = {"image_model_selection_id": "ims_local_storyboard", "family_id": "ifm_opaque", "provider_family": "comfyui", "base_model_label": label}
    context["scene_prompt_formatter"] = StoryboardScenePromptFormatter(scope=_scope(), store=store)
    with pytest.raises(StoryboardScenePromptPending):
        await storyboard_automation_prompt_compiler(sequence, {}, _request(), context)
    instruction = store.requests[0].request
    assert '"renderer_target": "stable_diffusion"' in instruction
    assert "in English model prompt tags" in instruction
    assert intent in instruction
    assert sequence.items[0].description == intent


def test_renderer_catalog_fallback_respects_explicit_and_natural_targets():
    from generation_studio.storyboard_automation_compiler import _renderer_target
    assert _renderer_target({"base_model_label": "SDXL", "renderer_target": "novelai"}) == "novelai"
    assert _renderer_target({"base_model_label": "Anima", "family_id": "ifm_opaque", "provider_family": "comfyui"}) == "stable_diffusion"
    assert _renderer_target({"base_model_label": "NovelAI"}) == "novelai"
    assert _renderer_target({"model_family": "moss", "provider_family": "comfyui"}) == "plain"


class FakePromptStore:
    def __init__(self):
        self.providers = SimpleNamespace(capabilities=lambda: [SimpleNamespace(
            provider_id="local", model_id="text-model", enabled=True, local_only=True,
            status="available", provider_kind="local")])
        self._idempotency = {}
        self.jobs = {}
        self.requests = []
        self.is_fake = True

    async def create_job(self, scope, request):
        key = (scope.principal_id, scope.workspace_id, scope.project_id, request.idempotency_key)
        if key in self._idempotency:
            return self.jobs[self._idempotency[key][0]]
        job_id = f"pgj_fixture_{len(self.jobs) + 1:08}"
        job = SimpleNamespace(job_id=job_id, status="queued", draft_id=None,
                              principal_id=scope.principal_id, request=request)
        self.jobs[job_id] = job
        self._idempotency[key] = (job_id, "digest")
        self.requests.append(request)
        return job

    async def get_job(self, scope, job_id):
        return self.jobs[job_id]

    async def get_draft(self, scope, draft_id):
        output = SimpleNamespace(positive="two people point at a sign", negative="blur")
        return SimpleNamespace(current_revision_id="prv_test", revisions=[SimpleNamespace(
            revision_id="prv_test", output=output)])

    def complete(self):
        for job in self.jobs.values():
            job.status, job.draft_id = "succeeded", "pdr_test"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["queued", "succeeded"])
async def test_old_scene_payload_job_is_not_resent_or_reused(status):
    from tests.backend.test_storyboard_automation_compiler import _sequence
    sequence, store = _sequence(), FakePromptStore()
    formatter = StoryboardScenePromptFormatter(scope=_scope(), store=store, lora_lookup=lambda: {})
    args = dict(sequence=sequence, item=sequence.items[0], request=_request(),
                positive="synthetic scene", negative="synthetic old private negative",
                trace={"model": {"renderer_target": "stable_diffusion"}})
    old = await formatter(**args)
    store.jobs[old["pending_job_id"]].status = status
    with pytest.raises(RuntimeError, match="do not match"):
        await formatter(**{**args, "negative": ""}, pending_job_ids=[old["pending_job_id"]])
    assert len(store.requests) == 1


@pytest.mark.asyncio
async def test_prompt_store_pending_completion_reuses_job_and_feeds_run():
    queued = []
    service, sequence_id = _service(queue_hook=lambda req: queued.append(req) or {
        "status": "succeeded", "output_version_ids": ["outv_fixture01"]})
    scope, store = _scope(), FakePromptStore()
    lora = SimpleNamespace(recommendation=SimpleNamespace(positive_prompt="special trigger",
        negative_prompt="", settings={}, revision="r1"))
    formatter = StoryboardScenePromptFormatter(scope=scope, store=store,
                                               lora_lookup=lambda: {"lora_existing": lora})
    async def model(selection_id):
        return {"image_model_selection_id": selection_id, "family_id": "sdxl",
                "model_id": "checkpoint", "provider_family": "stable_diffusion"}
    compiler = create_storyboard_automation_prompt_compiler(scope=scope,
        component_revision_store=_store(), image_selection_resolver=model,
        scene_prompt_formatter=formatter, shortcode_dictionary={"entries": {"accent": {"default_tags": "daylight"}}})
    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)
    request = _request().model_copy(update={"sequence_id": sequence_id,
        "image_model_selection_id": "ims_fixture", "postprocess_enabled": False})
    original = service.get(sequence_id).items[0].description
    pending = await automation.start(request)
    assert pending["stage"] == "waiting_dependency"
    assert not queued and len(store.requests) == 1
    assert "sdxl" in store.requests[0].request and "special trigger" not in store.requests[0].request
    assert store.requests[0].purpose == "image_prompt"
    coordinator = StoryboardAutomationCoordinator(scope=scope, sequence_service=service,
        prompt_store=store, prompt_compiler=compiler)
    assert not await coordinator._needs_reconcile(pending)
    store.complete()
    assert await coordinator._needs_reconcile(pending)
    completed = await automation.resume(sequence_id)
    assert completed["stage"] == "completed"
    assert len(store.requests) == 1 and len(queued) == 1
    assert "two people point at a sign" in queued[0].prompt
    assert "adult traveler" in queued[0].prompt
    assert "blur" in queued[0].negative_prompt
    assert queued[0].generation_settings["lora_1_id"] == "lora_existing"
    assert queued[0].generation_settings["cfg"] == 4.0
    assert service.get(sequence_id).items[0].description == original
    trace = completed["prompt_compilation"]["items"][0]["trace"]
    assert trace["scene_formatter"]["job_id"] == next(iter(store.jobs))
    assert trace["generation_settings"]["lora_1_id"] == "lora_existing"
    assert trace["generation_settings"]["cfg"] == 4.0
    await automation.resume(sequence_id)
    assert len(store.requests) == 1 and len(queued) == 1

@pytest.mark.asyncio
async def test_scope_changes_identity_and_completed_job_is_reused():
    from generation_studio.storyboard_automation_compiler import storyboard_automation_prompt_compiler
    from tests.backend.test_storyboard_automation_compiler import _context, _sequence
    sequence, request = _sequence(), _request()
    projection = await storyboard_automation_prompt_compiler(sequence, {}, request, _context(_store()))
    item = projection["items"][0]
    store = FakePromptStore()
    scope = _scope()
    other = scope.model_copy(update={"project_id": "prj_another_scope"})
    async def apply(current_scope):
        formatter = StoryboardScenePromptFormatter(scope=current_scope, store=store, lora_lookup=lambda: {})
        return await formatter(sequence=sequence, item=sequence.items[0], request=request,
            positive=item["visual_prompt"], negative=item["negative_prompt"], trace=item["trace"])
    first = await apply(scope)
    assert first["pending_job_id"]
    store.complete()
    assert (await apply(scope))["job_id"] == first["pending_job_id"]
    second = await apply(other)
    assert second["pending_job_id"] != first["pending_job_id"]
    assert len(store.requests) == 2
    assert store.requests[0].idempotency_key != store.requests[1].idempotency_key


@pytest.mark.asyncio
async def test_legacy_plain_pending_job_is_reused_after_catalog_target_fix():
    from generation_studio.storyboard_automation_compiler import storyboard_automation_prompt_compiler
    from tests.backend.test_storyboard_automation_compiler import _context, _sequence
    sequence, request = _sequence(), _request()
    projection = await storyboard_automation_prompt_compiler(sequence, {}, request, _context(_store()))
    item = projection["items"][0]
    item["trace"]["model"]["renderer_target"] = "plain"
    store = FakePromptStore()
    formatter = StoryboardScenePromptFormatter(scope=_scope(), store=store, lora_lookup=lambda: {})
    args = dict(sequence=sequence, item=sequence.items[0], request=request,
                positive=item["visual_prompt"], negative=item["negative_prompt"], trace=item["trace"])
    pending = await formatter(**args)
    store.complete()
    item["trace"]["model"]["renderer_target"] = "stable_diffusion"
    result = await formatter(**args, pending_job_ids=[pending["pending_job_id"]])
    assert result["job_id"] == pending["pending_job_id"]
    assert len(store.requests) == 1


@pytest.mark.asyncio
async def test_worker_principal_reuses_pending_api_owned_scene_job():
    from generation_studio.storyboard_automation_compiler import storyboard_automation_prompt_compiler
    from tests.backend.test_storyboard_automation_compiler import _context, _sequence
    sequence, request = _sequence(), _request()
    projection = await storyboard_automation_prompt_compiler(sequence, {}, request, _context(_store()))
    item = projection['items'][0]
    store, owner = FakePromptStore(), _scope()
    api = StoryboardScenePromptFormatter(scope=owner, store=store, lora_lookup=lambda: {})
    args = dict(sequence=sequence, item=sequence.items[0], request=request,
                positive=item['visual_prompt'], negative=item['negative_prompt'], trace=item['trace'])
    first = await api(**args)
    store.complete()
    worker_scope = owner.model_copy(update={'principal_id': 'prn_other_worker'})
    worker = StoryboardScenePromptFormatter(scope=worker_scope, store=store, lora_lookup=lambda: {})
    resumed = await worker(**args, pending_job_ids=[first['pending_job_id']])
    assert resumed['job_id'] == first['pending_job_id']
    assert len(store.requests) == 1

@pytest.mark.asyncio
async def test_ready_projection_recovers_after_scene_update_interruption():
    from generation_studio.sequence import SequenceConflict
    queued = []
    service, sequence_id = _service(queue_hook=lambda req: queued.append(req) or {
        "status": "succeeded", "output_version_ids": ["outv_fixture01"]})
    store, scope = FakePromptStore(), _scope()
    formatter = StoryboardScenePromptFormatter(scope=scope, store=store, lora_lookup=lambda: {})
    async def model(selection_id):
        return {"image_model_selection_id": selection_id, "family_id": "sdxl", "model_id": "checkpoint"}
    compiler = create_storyboard_automation_prompt_compiler(scope=scope,
        component_revision_store=_store(), image_selection_resolver=model,
        scene_prompt_formatter=formatter, shortcode_dictionary={"entries": {"accent": {"default_tags": "daylight"}}})
    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)
    request = _request().model_copy(update={"sequence_id": sequence_id,
        "image_model_selection_id": "ims_fixture", "postprocess_enabled": False})
    assert (await automation.start(request))["stage"] == "waiting_dependency"
    store.complete()
    original_update = service.update
    interrupted = False
    def update(current_id, payload):
        nonlocal interrupted
        result = original_update(current_id, payload)
        if payload.get("items") and not interrupted:
            interrupted = True
            raise SequenceConflict("simulated response loss")
        return result
    service.update = update
    first = await automation.resume(sequence_id)
    assert first["prompt_compilation"]["status"] == "ready"
    # The first owner died after writing the scene; recover the claim as a worker does.
    state = await automation.get(sequence_id)
    await automation._release_claim(sequence_id, state)
    completed = await automation.resume(sequence_id)
    assert completed["stage"] == "completed"
    assert len(store.requests) == 1 and len(queued) == 1
    assert "two people point at a sign" in queued[0].prompt
    assert "adult traveler" in queued[0].prompt


@pytest.mark.asyncio
async def test_failed_scene_formatter_retries_once_and_preserves_owner_handoff():
    from generation_studio.storyboard_automation_compiler import storyboard_automation_prompt_compiler
    from tests.backend.test_storyboard_automation_compiler import _context, _sequence
    sequence, request = _sequence(), _request()
    projection = await storyboard_automation_prompt_compiler(sequence, {}, request, _context(_store()))
    item = projection['items'][0]
    store, owner = FakePromptStore(), _scope()
    api = StoryboardScenePromptFormatter(scope=owner, store=store, lora_lookup=lambda: {})
    args = dict(sequence=sequence, item=sequence.items[0], request=request,
                positive=item['visual_prompt'], negative=item['negative_prompt'], trace=item['trace'])
    first = await api(**args)
    original_id = first['pending_job_id']
    store.jobs[original_id].status = 'failed'
    worker = StoryboardScenePromptFormatter(scope=owner.model_copy(update={'principal_id': 'prn_worker_123'}), store=store, lora_lookup=lambda: {})
    retried = await worker(**args, pending_job_ids=[original_id])
    retry_id = retried['pending_job_id']
    assert len(store.requests) == 2
    assert store.requests[-1].idempotency_key.endswith('-retry1')
    again = await worker(**args, pending_job_ids=[original_id, retry_id])
    assert again['pending_job_id'] == retry_id
    assert len(store.requests) == 2
    store.jobs[retry_id].status, store.jobs[retry_id].draft_id = 'succeeded', 'pdr_test'
    done = await worker(**args, pending_job_ids=[original_id, retry_id])
    assert done['job_id'] == retry_id
    assert len(store.requests) == 2


@pytest.mark.asyncio
async def test_serialized_scene_request_excludes_protected_synthetic_material():
    from generation_studio.storyboard_automation_compiler import storyboard_automation_prompt_compiler
    from generation_studio.storyboard_automation_runtime import StoryboardScenePromptPending
    from tests.backend.test_storyboard_automation_compiler import _context, _sequence, _revision

    revisions = _store()
    revisions.rows["vpcr_character_1"] = _revision(
        "character", "vpcr_character_1", "vpc_character_1",
        "(synthetic_private_character:1.35), synthetic_private_trigger",
        negative_source="synthetic_private_negative")
    store = FakePromptStore()
    context = _context(revisions)
    context["scene_prompt_formatter"] = StoryboardScenePromptFormatter(scope=_scope(), store=store)
    sequence = _sequence()
    sequence = sequence.model_copy(update={"items": (sequence.items[0].model_copy(
        update={"negative_prompt": "synthetic_private_base_negative"}),)})
    with pytest.raises(StoryboardScenePromptPending):
        await storyboard_automation_prompt_compiler(sequence, {}, _request(), context)
    serialized = store.requests[0].model_dump_json()
    assert "cinematic reunion" in serialized
    assert "stable_diffusion" in serialized
    for protected in ("synthetic_private_character", "synthetic_private_trigger",
                      "synthetic_private_negative", "synthetic_private_base_negative", "1.35", "lora_existing"):
        assert protected not in serialized


@pytest.mark.asyncio
async def test_fixed_character_story_end_to_end_regression_protects_registered_body_and_retains_local_fragments():
    import json
    from generation_studio.storyboard_planner import (
        PromptStoreStoryboardProvider,
        StoryboardPlanner,
        StoryboardMaterialSelection,
        planner_context_from_material_selection,
    )
    from tests.backend.test_storyboard_planner import _proposal
    from tests.backend.test_storyboard_automation_compiler import _revision, _RevisionStore

    queued = []
    service, sequence_id = _service(
        queue_hook=lambda req: queued.append(req)
        or {"status": "succeeded", "output_version_ids": ["outv_fixture01"]}
    )
    scope = _scope()

    class FakePromptStoreWithPlanner(FakePromptStore):
        async def process_job(self, scope, job_id, *, worker_id=None):
            job = self.jobs[job_id]
            job.status = "succeeded"
            job.draft_id = f"pdr_{job_id}"
            return job

        async def get_draft(self, scope, draft_id):
            job_id = draft_id.replace("pdr_", "")
            job = self.jobs.get(job_id)
            if job and "Create a whole Storyboard plan" in job.request.request:
                req_payload = json.loads(job.request.request.split("\n")[-1])
                base_rev = int(req_payload.get("base_revision", 1))
                seq_id = str(req_payload.get("storyboard_id", sequence_id))
                proposal = _proposal(seq_id, base_rev, count=1, proposal_id="sbp_synthetic_proposal")
                prop_data = proposal.model_dump(mode="json")
                prop_data["story_text"] = "Synthetic story text for sequence."
                prop_data["scenes"] = [
                    {
                        "ordinal": 1,
                        "title": "Ruins Gate",
                        "description": "Hero enters ancient ruins",
                        "dynamic_tags": ["synthetic_fresh_scene_tag"],
                        "pose_action": "walking forward",
                        "expression": "determined look",
                        "composition_camera": "dramatic wide angle",
                        "environment_background": "mossy stone pillars",
                        "clothing_reinforcement": [],
                        "negative_delta": ["synthetic_fresh_scene_negative"],
                        "constraints": [],
                    }
                ]
                output = SimpleNamespace(structured_content=prop_data, positive="", negative="")
            else:
                output = SimpleNamespace(
                    structured_content=None,
                    positive="synthetic_fresh_scene_tag, walking forward, determined look, dramatic wide angle, mossy stone pillars, high quality",
                    negative="lowres, synthetic_fresh_scene_negative",
                )
            rev = SimpleNamespace(
                revision_id="prv_test",
                draft_id=draft_id,
                output=output,
                canonical_checksum="a" * 64,
                input_checksum="b" * 64,
                revision=1,
            )
            return SimpleNamespace(
                draft_id=draft_id,
                current_revision_id="prv_test",
                input_checksum="b" * 64,
                revisions=[rev],
            )

    store = FakePromptStoreWithPlanner()

    revisions = {
        "vpcr_character_1": _revision(
            "character",
            "vpcr_character_1",
            "vpc_character_1",
            "(synthetic_private_character_core:1.25), synthetic_private_char_trigger",
            negative_source="synthetic_private_char_negative",
        ),
        "vpcr_background_1": _revision(
            "background",
            "vpcr_background_1",
            "vpc_background_1",
            "synthetic_location_ruins",
        ),
        "vpcr_outfit_1": _revision(
            "outfit",
            "vpcr_outfit_1",
            "vpc_outfit_1",
            "synthetic_outfit_armor",
        ),
        "vpcr_expression_1": _revision(
            "expression",
            "vpcr_expression_1",
            "vpc_expression_1",
            "synthetic_emotion_determined",
        ),
    }

    materials = {
        "location": {
            "candidate_id": "vpc_background_1",
            "component_revision_id": "vpcr_background_1",
            "label": "Ancient Ruins",
            "revision": 1,
        },
        "character": {
            "candidate_id": "vpc_character_1",
            "component_revision_id": "vpcr_character_1",
            "label": "Synthetic Hero",
            "revision": 1,
        },
        "outfit": {
            "candidate_id": "vpc_outfit_1",
            "component_revision_id": "vpcr_outfit_1",
            "label": "Adventurer Armor",
            "revision": 1,
        },
        "emotion": {
            "candidate_id": "vpc_expression_1",
            "component_revision_id": "vpcr_expression_1",
            "label": "Determined",
            "revision": 1,
        },
    }

    planner_ctx = planner_context_from_material_selection(materials).model_dump(mode="json")
    assert planner_ctx.get("character_id") is None
    assert planner_ctx.get("character_name") == "Synthetic Hero"
    assert not planner_ctx.get("base_positive")
    assert not planner_ctx.get("base_negative")

    lora = SimpleNamespace(
        recommendation=SimpleNamespace(
            positive_prompt="synthetic_lora_trigger",
            negative_prompt="synthetic_lora_negative",
            settings={},
            revision="r1",
        )
    )
    formatter = StoryboardScenePromptFormatter(
        scope=scope,
        store=store,
        lora_lookup=lambda: {"lora_existing": lora},
    )

    async def model(selection_id):
        return {
            "image_model_selection_id": selection_id,
            "family_id": "sdxl",
            "model_id": "checkpoint",
            "provider_family": "stable_diffusion",
        }

    compiler = create_storyboard_automation_prompt_compiler(
        scope=scope,
        component_revision_store=_RevisionStore(revisions),
        image_selection_resolver=model,
        scene_prompt_formatter=formatter,
    )
    planner = StoryboardPlanner(provider=PromptStoreStoryboardProvider(store, scope=scope))
    automation = StoryboardAutomationService(
        service,
        planner=planner,
        prompt_compiler=compiler,
        postprocessor=None,
    )

    request = _request().model_copy(
        update={
            "sequence_id": sequence_id,
            "planner_direction": "explore ancient ruins with hero",
            "planner_scene_count": 1,
            "planner_context": planner_ctx,
            "material_selection": StoryboardMaterialSelection.model_validate(materials),
            "generation_settings": {
                "cfg": 4.0,
                "lora_1_id": "lora_existing",
            },
            "postprocess_enabled": False,
        }
    )

    pending = await automation.start(request)
    assert pending["stage"] == "waiting_dependency", f"failed with last_error: {pending.get('last_error')}"
    assert pending.get("planning", {}).get("status") == "applied"
    assert len(store.requests) == 2  # 1 planner + 1 scene prompt formatter

    store.complete()
    completed = await automation.resume(sequence_id)
    assert completed["stage"] == "completed"

    # 1. External serialized PromptStore payloads must exclude all protected private fragments
    protected_fragments = [
        "synthetic_private_character_core",
        "synthetic_private_char_trigger",
        "synthetic_private_char_negative",
        "lora_existing",
        "1.25",
    ]
    for i, req in enumerate(store.requests):
        for frag in protected_fragments:
            assert frag not in req.request, f"Protected fragment {frag!r} leaked to external request {i}"

    # Planner payload carries only identity references, not character body or fabricated character_id
    planner_payload = store.requests[0].request
    assert "vpc_character_1" in planner_payload
    assert "vpcr_character_1" in planner_payload
    assert "Synthetic Hero" in planner_payload
    assert '"character_id":null' in planner_payload.replace(" ", "")

    # Formatter payload carries scene intent and model identity, with negative as empty string
    formatter_payload = store.requests[1].request
    assert "Ruins Gate" in formatter_payload
    assert "Hero enters ancient ruins" in formatter_payload
    assert '"negative":""' in formatter_payload.replace(" ", "")
    assert "sdxl" in formatter_payload

    # 2. Final queued request retains exact canonical fragments and settings
    assert len(queued) == 1
    final_req = queued[0]

    assert final_req.prompt.count("(synthetic_private_character_core:1.25)") == 1
    assert final_req.prompt.count("synthetic_private_char_trigger") == 1
    assert final_req.prompt.count("synthetic_location_ruins") == 1
    assert final_req.prompt.count("synthetic_outfit_armor") == 1
    assert final_req.prompt.count("synthetic_emotion_determined") == 1
    assert final_req.prompt.count("synthetic_fresh_scene_tag") == 1

    assert final_req.negative_prompt.count("synthetic_private_char_negative") == 1
    assert "synthetic_fresh_scene_negative" in final_req.negative_prompt

    # Scene intent from planner proposal was applied
    updated_item = service.get(sequence_id).items[0]
    assert updated_item.title == "Ruins Gate"
    assert updated_item.description == "Hero enters ancient ruins"

    # Settings retained
    assert final_req.generation_settings["lora_1_id"] == "lora_existing"
    assert final_req.generation_settings["cfg"] == 4.0

    # 3. Namespace preservation in local trace
    trace = completed["prompt_compilation"]["items"][0]["trace"]
    roles_in_trace = {m["role"]: m["namespace_path"] for m in trace["materials"]}
    assert roles_in_trace["character"] == "storyboard/character"
    assert roles_in_trace["location"] == "storyboard/background"
    assert roles_in_trace["outfit"] == "storyboard/outfit"
    assert roles_in_trace["emotion"] == "storyboard/expression"
