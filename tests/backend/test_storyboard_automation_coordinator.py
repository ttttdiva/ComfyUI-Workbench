from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.scenario import ModelUnavailableError
from generation_studio.scenario import ImageSelectionSnapshot, SceneRunRequest
from generation_studio.sequence import InMemorySequenceStore, SequenceService
from generation_studio.storyboard_automation import (
    StoryboardAutomationService,
    StoryboardAutomationUnavailable,
)
from generation_studio.storyboard_automation_coordinator import StoryboardAutomationCoordinator

import apps.worker.main as worker_main
from apps.worker.main import build_storyboard_automation_coordinator, build_worker_from_env


class _SelectionRegistry:
    def resolve(self, selection_id: str):
        return {
            "image_model_selection_id": selection_id,
            "executor_kind": "fake",
            "provider_id": "local",
            "provider_model_id": "fixture-image",
            "model_id": "fixture-image",
            "settings": {"steps": 4},
        }


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_storyboard_coord",
        session_id="ses_storyboard_coord",
        workspace_id="wsp_storyboard_coord",
        project_id="prj_storyboard_coord",
        role=MembershipRole.WORKER,
    )


@pytest.mark.asyncio
async def test_planning_reconcile_waits_for_terminal_job_or_absolute_deadline():
    from datetime import timedelta
    scope = _scope()
    service, sequence_id, _ = _sequence()
    job = SimpleNamespace(status="running")

    class Store:
        async def get_job(self, requested_scope, job_id):
            assert requested_scope == scope and job_id == "pgj_synthetic"
            return job

    coordinator = StoryboardAutomationCoordinator(scope=scope, sequence_service=service, prompt_store=Store())
    state = {"sequence_id": sequence_id, "stage": "waiting_dependency", "dependency": "storyboard_planning", "planning": {"job_id": "pgj_synthetic", "deadline": (datetime.now(UTC) + timedelta(hours=1)).isoformat()}}
    assert not await coordinator._needs_reconcile(state)
    job.status = "succeeded"
    assert await coordinator._needs_reconcile(state)
    job.status = "recovering"
    state["planning"]["deadline"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    assert await coordinator._needs_reconcile(state)


@pytest.mark.asyncio
async def test_compiler_reconcile_uses_owner_scope_and_waits_for_all_jobs():
    worker = _scope()
    owner = ScopeContext(principal_id="prn_owner_coord", session_id="ses_owner_coord", workspace_id=worker.workspace_id, project_id=worker.project_id, role=MembershipRole.OWNER)
    service, sequence_id, _ = _sequence()
    statuses = {"pgj_one": "succeeded", "pgj_two": "running", "pgj_three": "queued"}

    class Store:
        async def get_job(self, scope, job_id):
            assert scope == owner
            return SimpleNamespace(status=statuses[job_id])

    coordinator = StoryboardAutomationCoordinator(scope=worker, sequence_service=service, prompt_store=Store(), scope_resolver=lambda _: owner)
    state = {"sequence_id": sequence_id, "stage": "waiting_dependency", "dependency": "prompt_compiler", "prompt_compilation": {"status": "pending", "job_ids": list(statuses)}}
    assert not await coordinator._needs_reconcile(state)
    statuses.update(pgj_two="succeeded", pgj_three="succeeded")
    assert await coordinator._needs_reconcile(state)


@pytest.mark.asyncio
async def test_postprocess_reconcile_uses_sequence_owner_scope():
    from generation_studio.storyboard_automation import _state_size_guard
    worker_scope = _scope()
    owner = ScopeContext(principal_id="prn_owner_coord", session_id="ses_owner_coord", workspace_id=worker_scope.workspace_id, project_id=worker_scope.project_id, role=MembershipRole.OWNER)
    service, sequence_id, _ = _sequence()

    class Runs:
        async def get_run(self, scope, run_id):
            assert scope == owner
            assert run_id == "run_postprocess_coord"
            return SimpleNamespace(status="succeeded")

    coordinator = StoryboardAutomationCoordinator(scope=worker_scope, sequence_service=service, run_store=Runs(), scope_resolver=lambda _: owner)
    state = {"sequence_id": sequence_id, "stage": "waiting_dependency", "dependency": "image_postprocess_run", "scenes": [{"attempts": [{"postprocess": {"receipt": {"stages": [{"run_id": "run_postprocess_coord"}]}}}]}]}
    assert await coordinator._needs_reconcile(state)
    state["scenes"][0]["attempts"][0]["postprocess"]["receipt"]["stages"][0]["run_id"] = "[depth-limit]"
    assert await coordinator._needs_reconcile(state)
    state["scenes"][0]["attempts"][0]["postprocess"]["receipt"]["stages"][0]["run_id"] = "run_postprocess_coord"
    saved = _state_size_guard(state)
    assert saved["scenes"][0]["attempts"][0]["postprocess"]["receipt"]["stages"][0]["run_id"] == "run_postprocess_coord"


@pytest.mark.asyncio
async def test_background_resume_builds_hooks_from_saved_state():
    scope = _scope()
    sequence, sequence_id, _ = _sequence()
    saved = {"config": {"postprocess_enabled": True}}
    calls = []

    class Service:
        async def get(self, _id):
            return saved
        async def resume(self, _id):
            calls.append("resumed")

    def factory(_id, resolved, state):
        assert resolved == scope
        calls.append(state)
        return Service()

    coordinator = StoryboardAutomationCoordinator(scope=scope, sequence_service=sequence, service_factory=factory, postprocessor_factory=lambda *_: object())
    await coordinator._run_resume(sequence_id)
    assert calls == [{}, saved, "resumed"]
    assert await coordinator._needs_reconcile({"sequence_id": sequence_id, "stage": "waiting_dependency", "dependency": "image_postprocess_hook", "config": {"postprocess_enabled": True}})


def _sequence(*, queue_hook=None) -> tuple[SequenceService, str, str]:
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=_SelectionRegistry(),
        run_queue_hook=queue_hook or (lambda _request: {"status": "queued"}),
    )
    sequence = service.create(
        {
            "id": "seq_storyboard_coord",
            "title": "一般成人創作fixture",
            "image_model_selection_id": "ims_storyboard_coord",
            "items": [
                {
                    "item_id": "sqi_storyboard_coord",
                    "title": "夕方の作業机",
                    "description": "成人の創作者が静かな机で絵を仕上げる",
                    "visual_prompt": "an adult creator finishing a drawing at a quiet desk",
                }
            ],
        }
    )
    return service, sequence.id, sequence.items[0].item_id


@pytest.mark.asyncio
async def test_missing_live_selection_resolver_is_persisted_as_fail_closed_status():
    class MissingResolver:
        def resolve(self, _selection_id):
            raise ModelUnavailableError(
                "worker live image selection resolver is not configured",
                selection_id=_selection_id,
                issues=({"code": "worker_live_selection_unavailable"},),
            )

    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=_SelectionRegistry())
    sequence = service.create(
        {
            "id": "seq_storyboard_failclosed",
            "title": "一般成人創作fixture",
            "image_model_selection_id": "ims_storyboard_failclosed",
            "items": [
                {
                    "item_id": "sqi_storyboard_failclosed",
                    "title": "静かな午後",
                    "description": "成人の創作者が静かな午後を過ごす",
                    "visual_prompt": "an adult creator in a quiet afternoon",
                }
            ],
        }
    )
    service.selection_resolver = MissingResolver()
    result = await StoryboardAutomationService(service, postprocessor=None).start(
        {
            "sequence_id": sequence.id,
            "operation_idempotency_key": "coord-failclosed-01",
            "postprocess_enabled": False,
        }
    )

    assert result["stage"] == "failed"
    assert result["last_error"]["code"] == "worker_live_selection_unavailable"


@pytest.mark.asyncio
async def test_completion_reconcile_resumes_sequence_from_durable_run_identity():
    service, sequence_id, item_id = _sequence()
    automation = StoryboardAutomationService(service, postprocessor=None)
    initial = await automation.start(
        {
            "sequence_id": sequence_id,
            "operation_idempotency_key": "coord-completion-01",
            "postprocess_enabled": False,
        }
    )
    assert initial["stage"] == "generating"
    run_id = service.get(sequence_id).items[0].latest_run.run_id

    async def reconcile(_key):
        return {"run_id": run_id, "status": "succeeded", "output_version_ids": ["outv_coord0001"]}

    service.async_run_reconcile_hook = reconcile
    coordinator = StoryboardAutomationCoordinator(scope=_scope(), sequence_service=service)
    resumed = await coordinator.on_run_completed(
        scope=_scope(),
        completed=SimpleNamespace(
            run_id=run_id,
            request_json={"scenario_id": sequence_id, "scene_id": item_id},
        ),
    )

    assert resumed == [{"sequence_id": sequence_id, "stage": "completed"}]
    assert len(service.get(sequence_id).items[0].runs) == 1


@pytest.mark.asyncio
async def test_due_skips_inactive_snapshots_without_reloading_each_sequence():
    class Service:
        def __init__(self):
            self.get_calls = 0

        async def list_sequences(self, **_kwargs):
            return [SimpleNamespace(id=f"seq_{index}", provenance={"storyboard_automation": {"stage": "completed", "schedule": {"enabled": False}}}) for index in range(12)]

        async def get(self, _sequence_id):
            self.get_calls += 1
            raise AssertionError("inactive sequences must not trigger a full scope reload")

    service = Service()
    coordinator = StoryboardAutomationCoordinator(scope=_scope(), sequence_service=service)
    assert await coordinator.dispatch_due(scope=_scope()) == []
    assert service.get_calls == 0


@pytest.mark.asyncio
async def test_due_claim_without_selector_preserves_claim_without_reusing_materials():
    service, sequence_id, _item_id = _sequence()
    automation = StoryboardAutomationService(service, postprocessor=None)
    configured = await automation.configure_schedule(
        sequence_id,
        operation_idempotency_key="coord-due-01",
        enabled=True,
        interval_seconds=60,
    )
    configured["schedule"]["next_due_at"] = "2020-01-01T00:00:00+00:00"
    await automation._persist(sequence_id, configured)

    coordinator = StoryboardAutomationCoordinator(
        scope=_scope(), sequence_service=service, max_due_sequences=1
    )
    dispatched = await coordinator.dispatch_due(
        scope=_scope(), now=datetime(2026, 1, 1, tzinfo=UTC)
    )
    assert dispatched == [{"sequence_id": sequence_id, "stage": "scheduled_dispatching"}]
    await asyncio.sleep(0.05)

    state = await automation.get(sequence_id)
    assert state["stage"] == "waiting_dependency"
    assert state["dependency"] == "material_selector"
    assert state["claim_id"] and state["claim_released"] is False
    assert state["last_error"]["exception_type"] == "storyboardautomationunavailable"
    assert len(service.get(sequence_id).items[0].runs) == 0


@pytest.mark.asyncio
async def test_due_claim_starts_through_existing_sequence_queue_without_new_poll_loop():
    service, sequence_id, _item_id = _sequence()
    automation = StoryboardAutomationService(service, postprocessor=None)
    configured = await automation.configure_schedule(
        sequence_id,
        operation_idempotency_key="coord-due-01",
        enabled=True,
        interval_seconds=60,
    )
    configured["schedule"]["next_due_at"] = "2020-01-01T00:00:00+00:00"
    await automation._persist(sequence_id, configured)

    async def selector(**_kwargs):
        return {"material_selection": {
            role: {"candidate_id": f"cmp_{role}", "label": role, "revision": 1}
            for role in ("location", "character", "outfit", "emotion")
        }}

    async def compiler(*, sequence, **_kwargs):
        return {"items": [{"item_id": item.item_id, "visual_prompt": item.visual_prompt,
                            "negative_prompt": item.negative_prompt} for item in sequence.items]}

    coordinator = StoryboardAutomationCoordinator(
        scope=_scope(), sequence_service=service, max_due_sequences=1,
        material_selector=selector, prompt_compiler=compiler,
    )
    dispatched = await coordinator.dispatch_due(
        scope=_scope(), now=datetime(2026, 1, 1, tzinfo=UTC)
    )
    assert dispatched == [{"sequence_id": sequence_id, "stage": "scheduled_dispatching"}]
    await asyncio.sleep(0.05)

    state = await automation.get(sequence_id)
    assert state["stage"] == "scheduled"
    assert state["schedule"]["started"] is True
    child_id = state["schedule"]["child_sequence_id"]
    child = await automation.get(child_id)
    assert child["stage"] == "generating"
    assert len(service.get(child_id).items[0].runs) == 1



@pytest.mark.asyncio
async def test_due_tick_reconciles_lost_completion_event_from_sequence_run_state():
    service, sequence_id, _item_id = _sequence()
    automation = StoryboardAutomationService(service, postprocessor=None)
    initial = await automation.start(
        {
            "sequence_id": sequence_id,
            "operation_idempotency_key": "coord-reconcile-01",
            "postprocess_enabled": False,
        }
    )
    assert initial["stage"] == "generating"
    run_id = service.get(sequence_id).items[0].latest_run.run_id

    async def reconcile(_key):
        return {"run_id": run_id, "status": "succeeded", "output_version_ids": ["outv_coord0002"]}

    service.async_run_reconcile_hook = reconcile
    coordinator = StoryboardAutomationCoordinator(scope=_scope(), sequence_service=service)
    dispatched = await coordinator.dispatch_due(scope=_scope())
    assert dispatched == [
        {
            "sequence_id": sequence_id,
            "stage": "reconcile_dispatching",
            "reason": "completion_reconcile",
        }
    ]
    await asyncio.sleep(0.05)
    assert (await automation.get(sequence_id))["stage"] == "completed"


@pytest.mark.asyncio
async def test_expired_partial_enqueue_restarts_generate_all_with_same_keys():
    service, sequence_id, _item_id = _sequence()
    automation = StoryboardAutomationService(service, postprocessor=None)
    initial = await automation.start(
        {
            "sequence_id": sequence_id,
            "operation_idempotency_key": "coord-partial-enqueue-01",
            "postprocess_enabled": False,
        }
    )
    assert initial["stage"] == "generating"
    state = await automation.get(sequence_id)
    state["generation_started"] = False
    state["stage"] = "generating"
    state["claim_expires_at"] = "2020-01-01T00:00:00+00:00"
    await automation._persist(sequence_id, state)

    coordinator = StoryboardAutomationCoordinator(scope=_scope(), sequence_service=service)
    dispatched = await coordinator.dispatch_due(scope=_scope())
    assert dispatched[0]["reason"] == "completion_reconcile"
    await asyncio.sleep(0.05)

    recovered = await automation.get(sequence_id)
    assert recovered["generation_started"] is True
    assert recovered["stage"] == "generating"
    assert len(service.get(sequence_id).items[0].runs) == 1


def test_due_rotation_reaches_sequence_after_the_first_page():
    service, _sequence_id, _item_id = _sequence()
    coordinator = StoryboardAutomationCoordinator(
        scope=_scope(), sequence_service=service, max_due_sequences=16
    )
    rows = [SimpleNamespace(id=f"seq_rotation_{index:02d}") for index in range(17)]
    assert [row.id for row in coordinator._rotated_sequences(rows)] == [
        f"seq_rotation_{index:02d}" for index in range(16)
    ]
    assert [row.id for row in coordinator._rotated_sequences(rows)] == ["seq_rotation_16"] + [
        f"seq_rotation_{index:02d}" for index in range(15)
    ]


def test_worker_production_assembly_injects_durable_storyboard_hooks():
    source = __import__("inspect").getsource(build_worker_from_env)
    assert "build_storyboard_automation_coordinator" in source
    assert "storyboard_automation_completion_hook=storyboard_automation.on_run_completed" in source
    assert "storyboard_automation_due_hook=storyboard_automation.dispatch_due" in source


def test_worker_factory_builds_scoped_sequence_and_coordinator(monkeypatch):
    captured: dict[str, object] = {}

    class SequenceRoot:
        def __init__(self, factory, **kwargs):
            captured["factory"] = factory
            captured["sequence_kwargs"] = kwargs

        def for_scope(self, scope):
            captured["scope"] = scope
            return SimpleNamespace(get=lambda _sequence_id: None)

    class Coordinator:
        def __init__(self, **kwargs):
            captured["coordinator_kwargs"] = kwargs

    monkeypatch.setattr(worker_main, "PostgresSequenceService", SequenceRoot)
    monkeypatch.setattr(worker_main, "StoryboardAutomationCoordinator", Coordinator)

    coordinator, sequence_service = build_storyboard_automation_coordinator(
        factory="factory",
        scope=_scope(),
        run_store="run-store",
        core_store="core-store",
        prompt_store="prompt-store",
        storage="storage",
        moss_caption_service="caption",
        prompt_compiler="compiler",
    )

    assert isinstance(coordinator, Coordinator)
    assert sequence_service.get("seq_any") is None
    assert captured["factory"] == "factory"
    assert captured["scope"] == _scope()
    assert captured["sequence_kwargs"]["run_store"] == "run-store"
    assert captured["sequence_kwargs"]["core_store"] == "core-store"
    assert callable(captured["sequence_kwargs"]["selection_resolver"])
    with pytest.raises(ModelUnavailableError) as selection_unavailable:
        captured["sequence_kwargs"]["selection_resolver"]("ims_missing")
    assert selection_unavailable.value.issues[0]["code"] == "worker_live_selection_unavailable"
    assert callable(captured["sequence_kwargs"]["run_request_enricher"])
    with pytest.raises(StoryboardAutomationUnavailable) as unavailable:
        captured["sequence_kwargs"]["run_request_enricher"](None, None)
    assert unavailable.value.code == "worker_semantic_enricher_unavailable"
    assert captured["coordinator_kwargs"]["sequence_service"] is sequence_service
    assert callable(captured["coordinator_kwargs"]["material_selector"])
    assert captured["coordinator_kwargs"]["prompt_compiler"] == "compiler"


@pytest.mark.asyncio
async def test_due_reconcile_does_not_overlap_resume_for_the_same_sequence():
    service, sequence_id, _item_id = _sequence()
    automation = StoryboardAutomationService(service, postprocessor=None)
    await automation.start(
        {
            "sequence_id": sequence_id,
            "operation_idempotency_key": "coord-overlap-01",
            "postprocess_enabled": False,
        }
    )
    state = await automation.get(sequence_id)
    state["stage"] = "generating"
    state["generation_started"] = False
    state["claim_released"] = True
    state["claim_expires_at"] = "2020-01-01T00:00:00+00:00"
    await automation._persist(sequence_id, state)

    coordinator = StoryboardAutomationCoordinator(scope=_scope(), sequence_service=service)
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = {"n": 0}

    async def slow_resume(_sequence_id: str) -> None:
        calls["n"] += 1
        entered.set()
        await release.wait()

    coordinator._run_resume = slow_resume
    first = await coordinator.dispatch_due(scope=_scope())
    assert first == [
        {
            "sequence_id": sequence_id,
            "stage": "reconcile_dispatching",
            "reason": "completion_reconcile",
        }
    ]
    await asyncio.wait_for(entered.wait(), timeout=1)
    second = await coordinator.dispatch_due(scope=_scope())
    assert second == []
    assert calls["n"] == 1
    release.set()
    await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("production_reader", [False, True])
async def test_worker_factory_uses_shared_semantic_bridge_when_all_runtime_dependencies_exist(monkeypatch, production_reader):
    import apps.api.main as api_main
    import generation_studio.storyboard_automation_compiler as compiler_module
    from generation_studio.domain import body_digest
    from generation_studio.image_workflows import builtin_anima_workflow_definition
    from generation_studio.workflow import PostgresWorkflowRegistry as ImageWorkflowRegistry

    captured: dict[str, object] = {}

    class SequenceRoot:
        def __init__(self, _factory, **kwargs):
            captured["sequence_kwargs"] = kwargs

        def for_scope(self, _scope):
            return SimpleNamespace(get=lambda _sequence_id: None)

    class Coordinator:
        def __init__(self, **kwargs):
            captured["coordinator_kwargs"] = kwargs

    class Adapter:
        async def capabilities(self):
            return SimpleNamespace()

    class Catalog:
        def resolve(self, _request):
            return {
                "image_model_selection_id": "ims_bridge_runtime",
                "executor_kind": "remote_image",
                "provider_id": "novelai",
                "provider_model_id": "nai-diffusion-v4.5-full",
                "settings": {},
            }

    requester_scope = ScopeContext(
        principal_id="prn_requester_coord", session_id="ses_requester_coord",
        workspace_id=_scope().workspace_id, project_id=_scope().project_id,
        role=MembershipRole.OWNER,
    )
    receipt = {"workflow_version_id": "wfv_existing_anima", "immutable": True}
    receipt_digest = body_digest(builtin_anima_workflow_definition().model_dump(mode="json"))

    async def replay(_registry, scope, payload, *, idempotency_key, adapter=None):
        assert scope == requester_scope
        assert idempotency_key == "builtin-image-anima-v1"
        assert body_digest(payload) == receipt_digest
        captured["receipt_replayed"] = True
        return receipt

    monkeypatch.setattr(ImageWorkflowRegistry, "create_definition", replay)

    async def prepare(payload, app_state, scope):
        if production_reader:
            assert isinstance(app_state.workflow_registry, ImageWorkflowRegistry)
            refs = await api_main._ensure_image_workflow_refs(
                app_state, {"workflow_binding": {"workflow": "builtin_anima"},
                            "provider_model_id": "animaCatTower_v11.safetensors"}, scope=scope
            )
            assert refs["workflow_version_id"] == receipt["workflow_version_id"]
        else:
            assert app_state.workflow_registry == "workflow-registry"
        assert app_state.preset_store == "preset-store"
        assert app_state.variation_program_store is not None
        assert scope == requester_scope
        assert payload.preset_ids == ("pst_runtime_bridge",)
        assert payload.recommendation_preset_refs[0].preset_id == "pst_recommendation_bridge"
        assert payload.generation_settings["lora_1_id"] == "wad_runtime_bridge"
        return {
            "prompt": "canonical prepared prompt",
            "generation_settings": {"steps": 28},
            "image_selection": {
                "image_model_selection_id": "ims_bridge_runtime",
                "settings": {"steps": 28},
            },
            "provider_id": "novelai",
            "model_id": "nai-diffusion-v4.5-full",
        }

    async def fake_compiler(sequence, state, request, context):
        captured["compiler_call"] = (sequence, state, request, context)
        return {"items": []}

    def fake_create_compiler(**kwargs):
        captured["compiler_factory_kwargs"] = kwargs
        return fake_compiler

    monkeypatch.setattr(worker_main, "PostgresSequenceService", SequenceRoot)
    monkeypatch.setattr(worker_main, "StoryboardAutomationCoordinator", Coordinator)
    async def build_catalog(_state, *, scope):
        assert scope == _scope()
        return {"_registry": Catalog(), "selections": ()}

    monkeypatch.setattr(api_main, "_build_image_catalog", build_catalog)
    monkeypatch.setattr(api_main, "prepare_image_generation_payload", prepare)
    monkeypatch.setattr(
        compiler_module,
        "create_storyboard_automation_prompt_compiler",
        fake_create_compiler,
    )

    _coordinator, _sequence_service = build_storyboard_automation_coordinator(
        factory="factory",
        scope=_scope(),
        run_store="run-store",
        core_store="core-store",
        prompt_store="prompt-store",
        storage="storage",
        moss_caption_service="caption",
        adapter=Adapter(),
        workflow_registry=(worker_main.PostgresWorkflowRegistry("factory") if production_reader else "workflow-registry"),
        preset_store="preset-store",
    )

    selection = ImageSelectionSnapshot(
        image_model_selection_id="ims_bridge_runtime",
        engine_id="ien_bridge_runtime",
        family_id="ifm_bridge_runtime",
        model_id="imd_bridge_runtime",
        executor_kind="remote_image",
        provider_id="novelai",
        provider_model_id="nai-diffusion-v4.5-full",
        settings={},
    )
    request = SceneRunRequest(
        run_id="run_bridge_runtime",
        scenario_id="seq_bridge_runtime",
        scene_id="sqi_bridge_runtime",
        scene_ordinal=1,
        image_model_selection_id=selection.image_model_selection_id,
        selection=selection,
        executor_kind="remote_image",
        provider_id="novelai",
        provider_model_id="nai-diffusion-v4.5-full",
        prompt="authored prompt",
        generation_settings={
            "preset_ids": ["pst_runtime_bridge"],
            "recommendation_preset_refs": [{"preset_id": "pst_recommendation_bridge"}],
            "lora_1_id": "wad_runtime_bridge",
            "lora_1_strength": 0.75,
        },
        idempotency_key="runtime-bridge-01",
    )
    enricher = captured["sequence_kwargs"]["run_request_enricher"]
    enriched = await enricher(request, requester_scope)
    assert enriched["prompt"] == "canonical prepared prompt"
    if production_reader:
        assert captured["receipt_replayed"]
    assert enriched["semantic_image_selection"]["settings"]["steps"] == 28
    compiler = captured["coordinator_kwargs"]["prompt_compiler"]
    await compiler("sequence", "state", "request", {"scope": _scope()})
    assert captured["compiler_factory_kwargs"]["scope"] == _scope()
    assert captured["compiler_factory_kwargs"]["component_revision_store"] is not None
    assert callable(captured["compiler_factory_kwargs"]["image_selection_resolver"])
    assert captured["compiler_call"][3]["scope"] == _scope()


@pytest.mark.asyncio
async def test_shared_worker_prepare_runs_real_api_semantic_preflight_with_minimal_fakes():
    from apps.api.image_generation_contracts import ImageGenerationSemanticRequest
    from apps.api.main import prepare_image_generation_payload

    registry = ImageCatalogRegistry(
        novelai_credential_configured=True,
        include_comfy=False,
    )
    snapshot = registry.snapshot()
    selection = next(
        item for item in snapshot.selections if item.provider_family == "novelai"
    )

    class Adapter:
        async def capabilities(self):
            return SimpleNamespace()

    state = SimpleNamespace(
        run_store=SimpleNamespace(),
        core_store=SimpleNamespace(),
        llm_store=SimpleNamespace(),
        adapter=Adapter(),
        storage=SimpleNamespace(),
        workflow_registry=SimpleNamespace(),
        image_catalog=registry,
        preset_store=SimpleNamespace(),
        variation_program_store=SimpleNamespace(),
        image_generation_capabilities=(),
        browser_status={},
        companion_sessions=None,
        assistant_editing_service=None,
    )
    payload = ImageGenerationSemanticRequest(
        prompt="an adult creator in a quiet studio",
        image_model_selection_id=selection.image_model_selection_id,
        seed=42,
    )

    prepared = await prepare_image_generation_payload(payload, state, _scope())

    assert prepared["provider_id"] == "novelai"
    assert prepared["image_selection"]["image_model_selection_id"] == selection.image_model_selection_id
    assert prepared["seed"] == 42


@pytest.mark.asyncio
async def test_failed_initial_series_does_not_dispatch_scheduled_child():
    from datetime import datetime, timezone
    service, sequence_id, _item_id = _sequence()
    automation = StoryboardAutomationService(service, postprocessor=None)
    state = await automation.configure_schedule(sequence_id, operation_idempotency_key='failed-initial-schedule-01', enabled=True, interval_seconds=60)
    state['stage'] = 'failed'
    state['schedule']['next_due_at'] = '2020-01-01T00:00:00+00:00'
    await automation._persist(sequence_id, state)
    assert await automation.claim_schedule_due(sequence_id, now=datetime(2026, 1, 1, tzinfo=timezone.utc)) is None
    assert not service.get(sequence_id).items[0].runs


@pytest.mark.asyncio
async def test_scheduled_parent_with_incomplete_initial_generation_can_resume_without_replacing_child():
    service, sequence_id, _item_id = _sequence()
    automation = StoryboardAutomationService(service, postprocessor=None)
    state = await automation.configure_schedule(sequence_id, operation_idempotency_key='initial-recover-01', enabled=True, interval_seconds=60)
    state['planning'] = {'status': 'applied'}
    state['prompt_compilation'] = {'status': 'completed', 'items': []}
    state['generation_started'] = False
    state['schedule']['started'] = True
    state['schedule']['child_sequence_id'] = 'seq_existing_child_123'
    await automation._persist(sequence_id, state)
    seen = {}
    async def drive(claimed, *, request):
        seen['child'] = claimed['schedule']['child_sequence_id']
        return {'stage': 'recovered'}
    automation._drive = drive
    result = await automation.resume(sequence_id, 'initial-recover-01')
    assert result['stage'] == 'recovered'
    assert seen['child'] == 'seq_existing_child_123'



@pytest.mark.asyncio
async def test_coordinator_resolved_scope_propagated_to_compiler_formatter_materials_and_live_selection(monkeypatch):
    import apps.api.main as api_main
    import generation_studio.storyboard_automation_compiler as compiler_module
    import generation_studio.storyboard_materials as materials_module
    from generation_studio.domain import MembershipRole, ScopeContext

    worker_scope = ScopeContext(
        principal_id="prn_worker_4444",
        session_id="ses_worker_4444",
        workspace_id="wsp_test_unit",
        project_id="prj_test_unit",
        role=MembershipRole.WORKER,
    )
    actual_scope = ScopeContext(
        principal_id="prn_creator_actual",
        session_id="ses_creator_actual",
        workspace_id="wsp_test_unit",
        project_id="prj_test_unit",
        role=MembershipRole.EDITOR,
    )
    assert worker_scope.principal_id != actual_scope.principal_id
    assert actual_scope.can_write() is True

    captured: dict[str, Any] = {
        "compiler_factory_calls": [],
        "selection_resolver_scopes": [],
        "materials_scopes": [],
    }

    class Adapter:
        async def capabilities(self):
            return SimpleNamespace()

    class FakeStore:
        def __init__(self):
            self.providers = SimpleNamespace(resolve=lambda *_: None)

        def create_job(self, *_, **__):
            pass

        def get_draft(self, *_, **__):
            pass

        def list_components(self, *_, **__):
            return []

    fake_prompt_store = FakeStore()
    fake_component_store = fake_prompt_store
    fake_preset_store = SimpleNamespace()

    async def fake_resolve_selection(api_state, selection_id, overrides, *, scope):
        captured["selection_resolver_scopes"].append(scope)
        return {"image_model_selection_id": selection_id}, {"selections": ()}

    monkeypatch.setattr(api_main, "_resolve_image_selection", fake_resolve_selection)

    def spy_create_compiler(**kwargs):
        captured["compiler_factory_calls"].append(kwargs)

        async def dummy_compiler(sequence, state, request, context):
            return {"items": []}

        return dummy_compiler

    monkeypatch.setattr(compiler_module, "create_storyboard_automation_prompt_compiler", spy_create_compiler)

    class FakeSelection:
        selection_seed = 12345

        def __init__(self):
            self.materials = {
                "background": {"candidate_id": "cmp_bg", "label": "background", "revision": 1},
                "character": {"candidate_id": "cmp_char", "label": "character", "revision": 1},
                "outfit": {"candidate_id": "cmp_out", "label": "outfit", "revision": 1},
                "expression": {"candidate_id": "cmp_exp", "label": "expression", "revision": 1},
            }

        def model_dump(self, mode="json", **kwargs):
            return {"selection_seed": self.selection_seed, "materials": self.materials}

        def __iter__(self):
            yield "selection_seed", self.selection_seed
            yield "materials", self.materials

        def __getitem__(self, item):
            return getattr(self, item)

        def keys(self):
            return ["selection_seed", "materials"]

    async def fake_draw_materials(store, scope, **kwargs):
        captured["materials_scopes"].append(("default", scope))
        return FakeSelection()

    async def fake_draw_source_preset(store, scope, **kwargs):
        captured["materials_scopes"].append(("source_preset", scope))
        return FakeSelection()

    async def fake_draw_character_pin(store, scope, **kwargs):
        captured["materials_scopes"].append(("character_pin", scope))
        return FakeSelection()

    monkeypatch.setattr(materials_module, "draw_storyboard_materials", fake_draw_materials)
    monkeypatch.setattr(worker_main, "draw_storyboard_materials", fake_draw_materials)
    monkeypatch.setattr("generation_studio.storyboard_material_source_preset.draw_with_source_preset", fake_draw_source_preset)
    monkeypatch.setattr("generation_studio.storyboard_character_pin.draw_with_character_pin", fake_draw_character_pin)

    coordinator, _seq_service = build_storyboard_automation_coordinator(
        factory=lambda: None,
        scope=worker_scope,
        run_store=SimpleNamespace(),
        core_store=SimpleNamespace(),
        prompt_store=fake_prompt_store,
        storage=SimpleNamespace(),
        moss_caption_service=SimpleNamespace(),
        adapter=Adapter(),
        workflow_registry=SimpleNamespace(),
        preset_store=fake_preset_store,
    )
    coordinator.prompt_store = fake_prompt_store

    # 1. 解決された actual_scope で service を作成
    service = coordinator._service("seq_test", {}, scope=actual_scope)

    # a. planner の provider.scope が actual_scope であること
    assert service.planner is not None
    assert service.planner.provider.scope == actual_scope
    assert service.planner.provider.scope.principal_id == "prn_creator_actual"
    assert service.planner.provider.scope.can_write() is True

    # b. prompt_compiler / formatter が actual_scope で初期化されていること
    assert callable(service.prompt_compiler)
    compiler_call_kwargs = captured["compiler_factory_calls"][-1]
    assert compiler_call_kwargs["scope"] == actual_scope
    assert compiler_call_kwargs["scope"].principal_id == "prn_creator_actual"
    assert compiler_call_kwargs["scene_prompt_formatter"].scope == actual_scope
    assert compiler_call_kwargs["scene_prompt_formatter"].scope.principal_id == "prn_creator_actual"

    # c. image_selection_resolver を呼ぶと _resolve_image_selection に actual_scope が渡ること
    resolver = compiler_call_kwargs["image_selection_resolver"]
    await resolver("ims_test_123")
    assert captured["selection_resolver_scopes"][-1] == actual_scope
    assert captured["selection_resolver_scopes"][-1].principal_id == "prn_creator_actual"

    # d. material_selector を呼ぶと draw_storyboard_materials に actual_scope が渡ること
    await service.material_selector(
        sequence_id="seq_test",
        story_id="sty_test",
        operation_idempotency_key="op_test",
    )
    assert captured["materials_scopes"][-1] == ("default", actual_scope)
    assert captured["materials_scopes"][-1][1].principal_id == "prn_creator_actual"

    # e. preset / charpin 契約での material_selector 呼び出しでも actual_scope が渡ること
    from generation_studio.storyboard_material_source_preset import MaterialSourcePresetReference
    ref = MaterialSourcePresetReference(preset_id="pst_test_01")
    await service.material_selector(
        sequence_id="seq_test",
        story_id="sty_test",
        operation_idempotency_key="op_test_preset",
        source_preset=ref,
    )
    assert captured["materials_scopes"][-1] == ("source_preset", actual_scope)
    assert captured["materials_scopes"][-1][1].principal_id == "prn_creator_actual"

    await service.material_selector(
        sequence_id="seq_test",
        story_id="sty_test",
        operation_idempotency_key="op_test_char",
        character_pin={"candidate_id": "cmp_char_01"},
    )
    assert captured["materials_scopes"][-1] == ("character_pin", actual_scope)
    assert captured["materials_scopes"][-1][1].principal_id == "prn_creator_actual"

    # f. child factory 同 actor 継承
    assert callable(service.child_service_factory)
    child_service = service.child_service_factory("seq_child_99", {})
    assert child_service.planner.provider.scope == actual_scope
    assert child_service.planner.provider.scope.principal_id == "prn_creator_actual"
    child_compiler_kwargs = captured["compiler_factory_calls"][-1]
    assert child_compiler_kwargs["scope"] == actual_scope
    assert child_compiler_kwargs["scene_prompt_formatter"].scope == actual_scope
    await child_service.material_selector(
        sequence_id="seq_child_99",
        story_id="sty_child_99",
        operation_idempotency_key="op_child_99",
    )
    assert captured["materials_scopes"][-1] == ("default", actual_scope)
    assert captured["materials_scopes"][-1][1].principal_id == "prn_creator_actual"

    # g. 実 SequenceService の liveSelection 呼出時 actor が actual_scope であること
    assert service.sequence_service.async_selection_resolver is not None
    await service.sequence_service.async_selection_resolver("ims_from_seq_1")
    assert captured["selection_resolver_scopes"][-1] == actual_scope
    assert captured["selection_resolver_scopes"][-1].principal_id == "prn_creator_actual"

    if hasattr(service.sequence_service, "_service") and service.sequence_service._service is not None:
        assert service.sequence_service._service.async_selection_resolver is not None
        await service.sequence_service._service.async_selection_resolver("ims_from_seq_internal")
        assert captured["selection_resolver_scopes"][-1] == actual_scope
        assert captured["selection_resolver_scopes"][-1].principal_id == "prn_creator_actual"

    # child service の sequence_service でも actual_scope が継承されていること
    assert child_service.sequence_service.async_selection_resolver is not None
    await child_service.sequence_service.async_selection_resolver("ims_from_child_seq_1")
    assert captured["selection_resolver_scopes"][-1] == actual_scope
    assert captured["selection_resolver_scopes"][-1].principal_id == "prn_creator_actual"


@pytest.mark.asyncio
async def test_existing_completed_planning_and_compile_reopen_additional_llm_zero():
    from generation_studio.storyboard_automation import AUTOMATION_PROVENANCE_KEY
    from generation_studio.domain import MembershipRole, ScopeContext

    actual_scope = ScopeContext(
        principal_id="prn_creator_actual",
        session_id="ses_creator_actual",
        workspace_id="wsp_test_unit",
        project_id="prj_test_unit",
        role=MembershipRole.EDITOR,
    )

    llm_plan_calls = []
    compile_calls = []

    class MockPlanner:
        async def plan(self, *args, **kwargs):
            llm_plan_calls.append((args, kwargs))
            return {"scenes": [{"scene_id": "sc_1", "description": "scene 1"}]}

    async def mock_compiler(*args, **kwargs):
        compile_calls.append((args, kwargs))
        return {"items": [{"item_id": "sc_1", "visual_prompt": "prompt 1"}]}

    # 既に planning: applied, prompt_compilation: completed の状態
    completed_state = {
        "sequence_id": "seq_completed_01",
        "operation_idempotency_key": "completed-reopen-synthetic-operation",
        "stage": "generating",
        "generation_started": True,
        "planning": {
            "status": "applied",
            "result": {"scenes": [{"scene_id": "sc_1", "description": "scene 1"}]},
        },
        "prompt_compilation": {
            "status": "completed",
            "items": [{"item_id": "sc_1", "visual_prompt": "prompt 1"}],
        },
    }

    seq_obj = SimpleNamespace(
        id="seq_completed_01",
        provenance={AUTOMATION_PROVENANCE_KEY: completed_state},
        items=[SimpleNamespace(item_id="sc_1", latest_run=None, runs=[])],
    )

    class MemorySeqService:
        async def get(self, _id):
            return seq_obj

        async def _persist(self, _id, _state, **__):
            pass

        def for_scope(self, _scope):
            return self

    service = StoryboardAutomationService(
        MemorySeqService(),
        planner=MockPlanner(),
        prompt_compiler=mock_compiler,
    )

    resumed = await service.resume("seq_completed_01")
    # 旧Scopeの成功Jobやcompleted stateを再送せず、LLM計画およびコンパイルの追加呼び出しは0
    assert len(llm_plan_calls) == 0
    assert len(compile_calls) == 0
    assert resumed["stage"] == "generating"


@pytest.mark.asyncio
async def test_coordinator_legacy_di_compatibility():
    from generation_studio.domain import MembershipRole, ScopeContext

    worker_scope = ScopeContext(
        principal_id="prn_storyboard_coord",
        session_id="ses_storyboard_coord",
        workspace_id="wsp_storyboard_coord",
        project_id="prj_storyboard_coord",
        role=MembershipRole.WORKER,
    )
    actual_scope = ScopeContext(
        principal_id="prn_creator_actual",
        session_id="ses_creator_actual",
        workspace_id="wsp_storyboard_coord",
        project_id="prj_storyboard_coord",
        role=MembershipRole.EDITOR,
    )

    legacy_selector = object()
    legacy_compiler = object()

    coordinator = StoryboardAutomationCoordinator(
        scope=worker_scope,
        sequence_service=SimpleNamespace(get=lambda _: None),
        material_selector=legacy_selector,
        prompt_compiler=legacy_compiler,
    )

    # factory が渡されていない legacy な構成でも、_service(scope=actual_scope) は壊れず
    # 指定された legacy_selector と legacy_compiler をそのまま提供する
    svc = coordinator._service("seq_legacy", {}, scope=actual_scope)
    assert svc.material_selector is legacy_selector
    assert svc.prompt_compiler is legacy_compiler


@pytest.mark.asyncio
async def test_swallowed_resume_exception_is_logged_with_safe_fields_only(caplog):
    import logging

    from generation_studio.storyboard_planner import StoryboardPlannerValidationError

    scope = _scope()
    sequence, sequence_id, _ = _sequence()
    secret = "SECRET prompt body that must not be logged"

    class Service:
        async def get(self, _id):
            return {"stage": "waiting_dependency"}

        async def resume(self, _id):
            try:
                raise ValueError(secret)
            except ValueError as cause:
                raise StoryboardPlannerValidationError(secret) from cause

    coordinator = StoryboardAutomationCoordinator(scope=scope, sequence_service=sequence, service_factory=lambda *_: Service())
    with caplog.at_level(logging.WARNING, logger="generation_studio.storyboard_automation_coordinator"):
        await coordinator._run_resume(sequence_id)
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert "where=resume" in messages[0] and f"sequence_id={sequence_id}" in messages[0]
    assert "exception_type=StoryboardPlannerValidationError" in messages[0] and "cause_type=ValueError" in messages[0]
    assert "SECRET" not in messages[0]


@pytest.mark.asyncio
async def test_cancelled_resume_is_logged_and_still_propagates(caplog):
    import logging

    scope = _scope()
    sequence, sequence_id, _ = _sequence()

    class Service:
        async def get(self, _id):
            return {"stage": "planning"}

        async def resume(self, _id):
            raise asyncio.CancelledError()

    coordinator = StoryboardAutomationCoordinator(scope=scope, sequence_service=sequence, service_factory=lambda *_: Service())
    with caplog.at_level(logging.WARNING, logger="generation_studio.storyboard_automation_coordinator"), pytest.raises(asyncio.CancelledError):
        await coordinator._run_resume(sequence_id)
    assert any("resume cancelled" in record.getMessage() and sequence_id in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_long_running_resume_logs_await_frames_safely(caplog, monkeypatch):
    import logging

    from generation_studio import storyboard_automation_coordinator as module

    monkeypatch.setattr(module, "_RESUME_WATCH_SECONDS", 0.05)
    scope = _scope()
    sequence, sequence_id, _ = _sequence()
    gate = asyncio.Event()
    secret = "SECRET prompt body"

    async def deep_wait(text):
        await gate.wait()
        return text

    class Service:
        async def get(self, _id):
            return {"stage": "planning"}

        async def resume(self, _id):
            return await deep_wait(secret)

    coordinator = StoryboardAutomationCoordinator(scope=scope, sequence_service=sequence, service_factory=lambda *_: Service())
    with caplog.at_level(logging.WARNING, logger="generation_studio.storyboard_automation_coordinator"):
        runner = asyncio.create_task(coordinator._run_resume(sequence_id))
        await asyncio.sleep(0.18)
        gate.set()
        await asyncio.wait_for(runner, 2)
    messages = [record.getMessage() for record in caplog.records if "still running" in record.getMessage()]
    assert messages, "long resume must leave a trace"
    assert f"sequence_id={sequence_id}" in messages[0]
    assert ":resume" in messages[0] and ":deep_wait" in messages[0] and ":wait" in messages[0]
    assert "SECRET" not in " ".join(messages)


@pytest.mark.asyncio
async def test_cancelling_watched_resume_cancels_the_inner_task(monkeypatch):
    from generation_studio import storyboard_automation_coordinator as module

    monkeypatch.setattr(module, "_RESUME_WATCH_SECONDS", 0.05)
    inner_cancelled = asyncio.Event()

    async def forever():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            inner_cancelled.set()
            raise

    outer = asyncio.create_task(module.watch_long_running("resume", "seq_x", forever()))
    await asyncio.sleep(0.02)
    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer
    await asyncio.wait_for(inner_cancelled.wait(), 1)


def test_swallowed_exception_log_rejects_unsafe_identifiers(caplog):
    import logging

    from generation_studio.storyboard_automation_coordinator import log_swallowed_exception

    class Odd(Exception):
        reason = "has spaces and 本文"
        code = "invalid_storyboard_proposal"

    with caplog.at_level(logging.WARNING, logger="generation_studio.storyboard_automation_coordinator"):
        log_swallowed_exception("resume", "not a sequence id", Odd("body text"))
    message = caplog.records[-1].getMessage()
    assert "sequence_id=[invalid]" in message and "code=invalid_storyboard_proposal" in message
    assert "reason=" not in message and "body text" not in message and "本文" not in message


def test_swallowed_validation_error_logs_loc_type_and_frames_only(caplog) -> None:
    import logging

    from pydantic import BaseModel

    from generation_studio.storyboard_automation_coordinator import log_swallowed_exception

    class Model(BaseModel):
        title: int

    def boom():
        Model(title="SECRET 本文")

    try:
        boom()
    except Exception as exc:  # noqa: BLE001
        captured = exc
    with caplog.at_level(logging.WARNING, logger="generation_studio.storyboard_automation_coordinator"):
        log_swallowed_exception("resume", "seq_abc", captured)
    message = caplog.records[-1].getMessage()
    assert "validation=title:int_parsing" in message
    assert "frames=" in message and ":boom" in message
    assert "SECRET" not in message and "本文" not in message
