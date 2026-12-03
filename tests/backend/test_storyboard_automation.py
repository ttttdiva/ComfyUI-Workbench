from __future__ import annotations

from types import SimpleNamespace
import pytest

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from generation_studio.sequence import InMemorySequenceStore, SequenceService
from generation_studio.storyboard_automation import StoryboardAutomationService

from apps.api.sequence_routes import create_sequence_router
from tests.backend.test_storyboard_planner import _proposal


@pytest.mark.parametrize("crash_after_create", [False, True])
def test_planning_job_is_frozen_and_reused_after_pending(crash_after_create):
    import asyncio
    from generation_studio.storyboard_planner import PromptStoreStoryboardProvider, StoryboardPlanner
    from tests.backend.test_storyboard_planner import _FakeStoryboardPromptStore, _storyboard_scope

    async def exercise():
        service, sequence_id = _service()
        initial = service.get(sequence_id)
        store = _FakeStoryboardPromptStore(_proposal(sequence_id, initial.revision + 1, count=1))
        store.session_factory = object()
        store.job = None
        store.creates = 0
        store.cancels = 0

        async def create(_scope, request):
            store.creates += 1
            if store.job is None:
                store.job = SimpleNamespace(job_id=store.completed.job_id, status="queued", request=request)
                if crash_after_create:
                    raise asyncio.CancelledError()
            else:
                assert store.job.request.idempotency_key == request.idempotency_key
            return store.job

        async def get(_scope, job_id):
            assert job_id == store.job.job_id
            return store.job

        async def cancel(*_args):
            store.cancels += 1

        store.create_job, store.get_job, store.cancel_job = create, get, cancel
        provider = PromptStoreStoryboardProvider(store, scope=_storyboard_scope("pending"), wait_seconds=0.001, poll_seconds=0.001)
        automation = StoryboardAutomationService(service, planner=StoryboardPlanner(provider))
        start_request = {"sequence_id": sequence_id, "operation_idempotency_key": "automation-pending-fixture", "planner_direction": "synthetic story", "planner_scene_count": 1, "postprocess_enabled": False}
        if crash_after_create:
            with pytest.raises(asyncio.CancelledError):
                await automation.start(start_request)
            snapshot = service.get(sequence_id)
            provenance = dict(snapshot.provenance)
            durable = dict(provenance["storyboard_automation"])
            assert durable["planning"].get("job_id") is None
            durable["claim_expires_at"] = "2000-01-01T00:00:00+00:00"
            provenance["storyboard_automation"] = durable
            service.update(sequence_id, {"revision": snapshot.revision, "provenance": provenance})
            first = await automation.resume(sequence_id)
        else:
            first = await automation.start(start_request)
        assert first["stage"] == "waiting_dependency"
        assert first["planning"]["job_id"] == store.job.job_id
        frozen = first["planning"]["request"]
        assert frozen["base_revision"] < service.get(sequence_id).revision
        assert store.cancels == 0
        store.job.status = "recovering"
        again = await automation.resume(sequence_id)
        assert again["stage"] == "waiting_dependency"
        assert again["planning"]["deadline"] == first["planning"]["deadline"]
        assert again["planning"]["request"] == frozen
        store.job.status = "succeeded"
        store.job.draft_id = store.draft.draft_id
        store.job.request_digest = "a" * 64
        result = await automation.resume(sequence_id)
        assert result["stage"] == "completed", (result.get("last_error"), result.get("dependency"), result.get("planning", {}).get("status"))
        assert store.creates == (2 if crash_after_create else 1) and store.cancels == 0

    asyncio.run(exercise())


@pytest.mark.parametrize("poll_seconds", ["", "   ", None])
def test_empty_poll_seconds_still_freezes_planning_request(poll_seconds, monkeypatch):
    import asyncio
    import os
    from generation_studio.storyboard_planner import PromptStoreStoryboardProvider, StoryboardPlanner
    from tests.backend.test_storyboard_planner import _FakeStoryboardPromptStore, _storyboard_scope

    if poll_seconds is None:
        monkeypatch.delenv("GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS", raising=False)
    else:
        monkeypatch.setenv("GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS", poll_seconds)

    async def exercise():
        service, sequence_id = _service()
        store = _FakeStoryboardPromptStore(_proposal(sequence_id, service.get(sequence_id).revision + 1, count=1))
        store.session_factory = object()
        store.job = None

        async def create(_scope, request):
            store.job = SimpleNamespace(job_id="pgj_empty_poll", status="queued", request=request)
            return store.job

        async def get(_scope, job_id):
            return store.job

        store.create_job, store.get_job = create, get
        automation = StoryboardAutomationService(
            service,
            planner=StoryboardPlanner(
                PromptStoreStoryboardProvider(
                    store, scope=_storyboard_scope("empty-poll"), wait_seconds=0.001, poll_seconds=0.001
                )
            ),
        )
        result = await automation.start({
            "sequence_id": sequence_id,
            "operation_idempotency_key": "automation-empty-poll",
            "planner_direction": "synthetic story",
            "planner_scene_count": 1,
            "postprocess_enabled": False,
        })
        assert result["stage"] == "waiting_dependency"
        assert result["planning"]["status"] == "pending"
        assert result["planning"]["request"]["provider_id"]
        assert result["planning"]["deadline"]
        assert result.get("last_error") is None

    asyncio.run(exercise())
    if poll_seconds is None:
        assert "GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS" not in os.environ
    else:
        assert os.environ.get("GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS") == poll_seconds


@pytest.mark.parametrize("poll_seconds", ["abc", "NaN", "-1", "0"])
def test_invalid_poll_seconds_is_automation_error_not_valueerror(poll_seconds, monkeypatch):
    import asyncio
    from generation_studio.storyboard_planner import PromptStoreStoryboardProvider, StoryboardPlanner
    from tests.backend.test_storyboard_planner import _FakeStoryboardPromptStore, _storyboard_scope

    monkeypatch.setenv("GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS", poll_seconds)

    async def exercise():
        service, sequence_id = _service()
        store = _FakeStoryboardPromptStore(_proposal(sequence_id, service.get(sequence_id).revision + 1, count=1))
        store.session_factory = object()
        store.create_job = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("job must not start"))
        automation = StoryboardAutomationService(
            service,
            planner=StoryboardPlanner(
                PromptStoreStoryboardProvider(
                    store, scope=_storyboard_scope("bad-poll"), wait_seconds=0.001, poll_seconds=0.001
                )
            ),
        )
        result = await automation.start({
            "sequence_id": sequence_id,
            "operation_idempotency_key": "automation-bad-poll",
            "planner_direction": "synthetic story",
            "planner_scene_count": 1,
            "postprocess_enabled": False,
        })
        assert result["stage"] == "failed"
        assert result["last_error"]["code"] == "automation_error"
        assert result["last_error"]["exception_type"] == "storyboardautomationerror"
        assert result["planning"]["status"] == "pending"
        assert "request" not in result["planning"]

    asyncio.run(exercise())


@pytest.mark.parametrize("case", ["success", "mismatch", "late", "queued", "cancelled"])
def test_recovery_of_missing_frozen_provider_obeys_original_job_and_deadline(case):
    import asyncio
    from datetime import UTC, datetime, timedelta
    from generation_studio.storyboard_planner import PromptStoreStoryboardProvider, StoryboardPlanner
    from tests.backend.test_storyboard_planner import _FakeStoryboardPromptStore, _storyboard_scope

    async def exercise():
        service, sequence_id = _service()
        store = _FakeStoryboardPromptStore(_proposal(sequence_id, service.get(sequence_id).revision + 1, count=1))
        store.session_factory = object()
        calls = {"create": 0, "cancel": 0}
        async def create(scope, request):
            calls["create"] += 1
            store.job = SimpleNamespace(job_id=store.completed.job_id, status="queued", request=request,
                                        provider_id=request.provider_id, model_id=request.model_id)
            return store.job
        async def get(scope, job_id):
            assert job_id == store.job.job_id
            return store.job
        async def cancel(scope, job_id):
            calls["cancel"] += 1
        store.create_job, store.get_job, store.cancel_job = create, get, cancel
        automation = StoryboardAutomationService(service, planner=StoryboardPlanner(
            PromptStoreStoryboardProvider(store, scope=_storyboard_scope("recovery"))))
        first = await automation.start({"sequence_id": sequence_id, "operation_idempotency_key": "recovery-expired-fixture",
                                        "planner_direction": "synthetic", "planner_scene_count": 1, "postprocess_enabled": False})
        assert first["stage"] == "waiting_dependency"
        deadline = datetime.now(UTC) - timedelta(seconds=10)
        snapshot = service.get(sequence_id)
        provenance = dict(snapshot.provenance)
        state = provenance["storyboard_automation"]
        state["planning"]["request"].pop("provider_id")
        state["planning"]["deadline"] = deadline.isoformat()
        service.update(sequence_id, {"revision": snapshot.revision, "provenance": provenance})
        store.job.status = "queued" if case == "queued" else "succeeded"
        store.job.updated_at = deadline + timedelta(seconds=1) if case == "late" else deadline - timedelta(seconds=1)
        store.job.cancel_requested = case == "cancelled"
        store.job.draft_id = store.draft.draft_id
        store.job.request_digest = "b" * 64
        original_job_id = state["planning"]["job_id"]
        original_planning_digest = state["planning"].get("request_digest")
        if case == "mismatch":
            store.job.model_id = "different-model"
        result = await automation.resume(sequence_id)
        assert calls["create"] == 1
        if case == "success":
            assert result["stage"] == "completed", result.get("last_error")
            assert result["planning"]["request"]["provider_id"] == store.job.provider_id
            assert result["planning"]["job_id"] == original_job_id
            assert result["planning"].get("request_digest") == original_planning_digest
            assert store.job.request_digest == "b" * 64
            assert calls["cancel"] == 0
        else:
            assert result["stage"] == "failed"
            assert calls["cancel"] == (1 if case == "queued" else 0)
            assert "provider_id" not in result["planning"]["request"]
    asyncio.run(exercise())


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


def _service(*, queue_hook=None) -> tuple[SequenceService, str]:
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=_SelectionRegistry(),
        run_queue_hook=queue_hook
        or (lambda request: {"status": "succeeded", "output_version_ids": ["outv_fixture01"]}),
    )
    sequence = service.create(
        {
            "id": "seq_automation_fixture",
            "title": "一般成人創作fixture",
            "image_model_selection_id": "ims_fixture",
            "items": [
                {
                    "item_id": "sqi_automation_fixture",
                    "title": "朝の作業机",
                    "description": "成人の創作者が朝の作業机でスケッチする",
                    "visual_prompt": "an adult creator sketching at a bright desk",
                }
            ],
        }
    )
    return service, sequence.id


async def _review_accept(**kwargs):
    assert kwargs["output_version_ids"] == ("outv_fixture01",)
    assert kwargs["run"].request.prompt
    return {"accepted": True, "score": 0.9, "reason": "fixture passed"}


async def _postprocess(**kwargs):
    return {"status": "local_done", "output_version_id": kwargs["output_version_ids"][0]}


def test_disabling_schedule_preserves_last_child_receipt():
    import asyncio

    service, sequence_id = _service()
    automation = StoryboardAutomationService(service)
    asyncio.run(automation.configure_schedule(sequence_id, operation_idempotency_key="schedule-on-01", enabled=True, interval_seconds=1800))
    snapshot = service.get(sequence_id)
    provenance = dict(snapshot.provenance or {})
    state = dict(provenance["storyboard_automation"])
    state["schedule"] = {**state["schedule"], "run_number": 1, "child_sequence_id": "seq_child_fixture", "child_operation_idempotency_key": "schedule-child-01"}
    provenance["storyboard_automation"] = state
    service.update(sequence_id, {"revision": snapshot.revision, "provenance": provenance})
    result = asyncio.run(automation.configure_schedule(sequence_id, operation_idempotency_key="schedule-off-01", enabled=False, interval_seconds=None))
    assert result["schedule"]["child_sequence_id"] == "seq_child_fixture"
    assert result["schedule"]["child_operation_idempotency_key"] == "schedule-child-01"
    assert result["schedule"]["run_number"] == 1
    assert result["schedule"]["next_due_at"] is None


def test_automation_persists_prompt_review_postprocess_and_replays_idempotently():
    service, sequence_id = _service()
    automation = StoryboardAutomationService(
        service, reviewer=_review_accept, postprocessor=_postprocess
    )

    result = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-fixture-01",
                "seed": 42,
                "review_enabled": True,
                "review_provider_id": "local",
                "review_model_id": "fixture-review",
            }
        )
    )
    assert result["stage"] == "completed"
    scene = result["scenes"][0]
    attempt = scene["attempts"][0]
    assert attempt["seed"] == 42
    assert attempt["prompt"] == "an adult creator sketching at a bright desk"
    assert attempt["review"]["accepted"] is True
    assert attempt["postprocess"]["status"] == "completed"
    assert len(service.get(sequence_id).items[0].runs) == 1

    replay = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-fixture-01",
                "seed": 42,
                "review_enabled": True,
                "review_provider_id": "local",
                "review_model_id": "fixture-review",
            }
        )
    )
    assert replay["automation_id"] == result["automation_id"]
    assert len(service.get(sequence_id).items[0].runs) == 1


def test_review_rejection_uses_bounded_scene_retry_without_new_queue_system():
    service, sequence_id = _service()
    calls = 0

    async def reviewer(**_kwargs):
        nonlocal calls
        calls += 1
        return {"accepted": calls > 1, "reason": "retry once"}

    automation = StoryboardAutomationService(service, reviewer=reviewer, postprocessor=None)
    result = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-retry-01",
                "review_enabled": True,
                "review_provider_id": "local",
                "review_model_id": "fixture-review",
                "max_retries": 1,
                "postprocess_enabled": False,
            }
        )
    )
    assert result["stage"] == "completed"
    assert calls == 2
    assert len(service.get(sequence_id).items[0].runs) == 2
    assert [entry["attempt"] for entry in result["scenes"][0]["attempts"]] == [1, 2]


def test_postprocess_dependency_waits_and_resume_does_not_regenerate_completed_run():
    service, sequence_id = _service()
    automation = StoryboardAutomationService(service, postprocessor=None)
    initial = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-post-01",
            }
        )
    )
    assert initial["stage"] == "waiting_dependency"
    assert len(service.get(sequence_id).items[0].runs) == 1
    automation.postprocessor = _postprocess
    resumed = __import__("asyncio").run(automation.resume(sequence_id))
    assert resumed["stage"] == "completed"
    assert len(service.get(sequence_id).items[0].runs) == 1


def test_review_dependency_releases_claim_and_resume_completes_without_regenerating():
    """reviewer未設定のwaiting_dependencyはclaimを解放し、reviewer設定後のresumeで完了する。"""
    service, sequence_id = _service()
    automation = StoryboardAutomationService(service, reviewer=None, postprocessor=_postprocess)
    initial = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-review-wait-01",
                "review_enabled": True,
                "review_provider_id": "local",
                "review_model_id": "fixture-review",
            }
        )
    )
    assert initial["stage"] == "waiting_dependency"
    assert initial["dependency"] == "image_review_hook"
    stored = __import__("asyncio").run(automation.get(sequence_id))
    assert stored["claim_released"] is True
    assert stored["claim_expires_at"] is None
    assert len(service.get(sequence_id).items[0].runs) == 1
    automation.reviewer = _review_accept
    resumed = __import__("asyncio").run(automation.resume(sequence_id))
    assert resumed["stage"] == "completed"
    assert resumed["scenes"][0]["attempts"][0]["review"]["accepted"] is True
    assert len(service.get(sequence_id).items[0].runs) == 1


def test_schedule_route_only_persists_unstarted_due_metadata():
    service, sequence_id = _service()
    app = FastAPI()
    app.include_router(create_sequence_router(service))
    client = TestClient(app)
    response = client.put(
        f"/api/v1/sequences/{sequence_id}/automation/schedule",
        json={
            "operation_idempotency_key": "automation-schedule-01",
            "enabled": True,
            "interval_seconds": 3600,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["schedule"]["started"] is False
    assert body["schedule"]["status"] == "configured_unstarted"
    assert body["stage"] == "scheduled"


def test_planner_input_and_proposal_are_durable_for_restart_resume():
    service, sequence_id = _service()

    class _Planner:
        async def plan_async(self, sequence, **_kwargs):
            return _proposal(sequence.id, sequence.revision, proposal_id="sbp_automation_fixture")

    automation = StoryboardAutomationService(service, planner=_Planner(), postprocessor=None)
    result = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-planner-01",
                "planner_direction": "成人創作者の穏やかな朝",
                "planner_scene_count": 1,
                "postprocess_enabled": False,
            }
        )
    )
    assert result["stage"] == "completed"
    assert result["planning"]["status"] == "applied"
    assert result["config"]["planner_direction"] == "成人創作者の穏やかな朝"
    assert result["config"]["proposal"] is None
    assert result["planning"]["proposal"]["proposal_id"] == "sbp_automation_fixture"

    # planner hookがない再起動後でも、Apply済みのdurable stateを使える。
    restarted = StoryboardAutomationService(service, postprocessor=None)
    resumed = __import__("asyncio").run(restarted.resume(sequence_id))
    assert resumed["stage"] == "completed"


def test_generate_all_failure_keeps_generation_unconfirmed_and_resume_reuses_key():
    calls = 0

    def queue(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("fixture queue interruption")
        return {"status": "succeeded", "output_version_ids": ["outv_fixture01"]}

    service, sequence_id = _service(queue_hook=queue)
    automation = StoryboardAutomationService(service, postprocessor=None)
    first = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-crash-01",
                "postprocess_enabled": False,
            }
        )
    )
    assert first["stage"] == "failed"
    assert first["generation_started"] is False
    resumed = __import__("asyncio").run(automation.resume(sequence_id))
    assert resumed["stage"] == "completed"
    assert calls == 2
    assert len(service.get(sequence_id).items[0].runs) == 1


def test_failed_generation_with_no_retry_terminates_instead_of_waiting_forever():
    service, sequence_id = _service(queue_hook=lambda _request: {"status": "failed"})
    automation = StoryboardAutomationService(service, postprocessor=None)
    result = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-fail-01",
                "max_retries": 0,
                "postprocess_enabled": False,
            }
        )
    )
    assert result["stage"] == "failed"
    assert result["last_error"]["code"] == "generation_retry_limit"
    assert result["scenes"][0]["status"] == "generation_failed"


def test_schedule_write_guard_is_applied_and_state_does_not_cross_service_scope():
    service, sequence_id = _service()
    app = FastAPI()

    def deny(_service):
        raise HTTPException(status_code=403, detail="viewer")

    app.include_router(create_sequence_router(service, write_guard=deny))
    client = TestClient(app)
    denied = client.put(
        f"/api/v1/sequences/{sequence_id}/automation/schedule",
        json={
            "operation_idempotency_key": "automation-schedule-02",
            "enabled": True,
            "interval_seconds": 3600,
        },
    )
    assert denied.status_code == 403

    other_service, other_sequence_id = _service()
    automation = StoryboardAutomationService(service, postprocessor=None)
    __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-scope-01",
                "postprocess_enabled": False,
            }
        )
    )
    assert (
        __import__("asyncio").run(StoryboardAutomationService(other_service).get(other_sequence_id))
        is None
    )


def test_schedule_only_resume_never_starts_generation():
    service, sequence_id = _service()
    automation = StoryboardAutomationService(service)
    configured = __import__("asyncio").run(
        automation.configure_schedule(
            sequence_id,
            operation_idempotency_key="automation-schedule-03",
            enabled=True,
            interval_seconds=3600,
        )
    )
    resumed = __import__("asyncio").run(automation.resume(sequence_id))
    assert configured["stage"] == "scheduled"
    assert resumed["stage"] == "scheduled"
    assert service.get(sequence_id).items[0].runs == ()


def test_terminal_state_can_be_atomically_replaced_by_new_operation_key():
    service, sequence_id = _service()
    automation = StoryboardAutomationService(service, postprocessor=None)
    first = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-replace-01",
                "postprocess_enabled": False,
            }
        )
    )
    second = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-replace-02",
                "postprocess_enabled": False,
            }
        )
    )
    assert first["stage"] == "completed"
    assert second["stage"] == "completed"
    assert second["automation_id"] != first["automation_id"]
    assert len(service.get(sequence_id).items[0].runs) == 2


def test_schedule_then_start_same_key_replaces_schedule_without_starting_it_on_resume():
    service, sequence_id = _service()
    automation = StoryboardAutomationService(service, postprocessor=None)
    __import__("asyncio").run(
        automation.configure_schedule(
            sequence_id,
            operation_idempotency_key="automation-schedule-start-01",
            enabled=True,
            interval_seconds=3600,
        )
    )
    result = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-schedule-start-01",
                "postprocess_enabled": False,
            }
        )
    )
    assert result["stage"] == "completed"
    assert result["schedule"]["started"] is False
    assert result["schedule"]["enabled"] is True


def test_resume_cas_loser_returns_state_without_running_postprocess_hook():
    import asyncio

    service, sequence_id = _service()
    first = StoryboardAutomationService(service, postprocessor=None)
    initial = asyncio.run(
        first.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-claim-01",
            }
        )
    )
    assert initial["stage"] == "waiting_dependency"
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def postprocess(**_kwargs):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return {"status": "done"}

    owner = StoryboardAutomationService(service, postprocessor=postprocess)
    contender = StoryboardAutomationService(service, postprocessor=postprocess)

    async def exercise():
        owner_task = asyncio.create_task(owner.resume(sequence_id))
        await started.wait()
        contender_state = await contender.resume(sequence_id)
        assert contender_state["stage"] == "postprocessing"
        release.set()
        completed = await owner_task
        return completed

    completed = asyncio.run(exercise())
    assert completed["stage"] == "completed"
    assert calls == 1


def test_generating_claim_is_released_and_resume_reconciles_queue_completion():
    service, sequence_id = _service(
        queue_hook=lambda _request: {"status": "queued"},
    )
    automation = StoryboardAutomationService(service, postprocessor=None)
    waiting = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-queue-resume-01",
                "postprocess_enabled": False,
            }
        )
    )
    assert waiting["stage"] == "generating"
    assert waiting["claim_released"] is True
    assert waiting["claim_expires_at"] is None

    async def reconcile(_key):
        return {"status": "succeeded", "output_version_ids": ["outv_fixture01"]}

    service.async_run_reconcile_hook = reconcile
    resumed = __import__("asyncio").run(automation.resume(sequence_id))
    assert resumed["stage"] == "completed"


def test_four_material_selection_is_forwarded_to_planner_and_saved_with_seed_trace():
    service, sequence_id = _service()
    captured = {}

    class _Planner:
        async def plan_async(self, sequence, **kwargs):
            captured.update(kwargs)
            return _proposal(sequence.id, sequence.revision, proposal_id="sbp_material_fixture")

    async def compiler(*, sequence, **_kwargs):
        return {
            "items": [
                {
                    "item_id": item.item_id,
                    "visual_prompt": item.visual_prompt,
                    "negative_prompt": item.negative_prompt,
                }
                for item in sequence.items
            ]
        }

    automation = StoryboardAutomationService(
        service, planner=_Planner(), postprocessor=None, prompt_compiler=compiler
    )
    result = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-material-01",
                "planner_direction": "成人創作者が新しい展示を準備する朝",
                "planner_scene_count": 1,
                "material_selection": {
                    "background": {"component_id": "cmp_location", "label": "明るい作業室", "revision": 2},
                    "characters": {"component_id": "cmp_character", "label": "成人の創作者", "revision": 3},
                    "outfit": {"component_id": "cmp_outfit", "label": "作業用ジャケット", "revision": 1},
                    "expression": {"component_id": "cmp_emotion", "label": "穏やかな集中", "revision": 4},
                },
                "material_selection_seed": 1234,
                "material_selection_provenance": {
                    "selection_seed": 1234,
                    "contract_version": "storyboard-materials.v1",
                },
                "postprocess_enabled": False,
            }
        )
    )
    assert result["stage"] == "completed"
    assert captured["material_selection"].location.label == "明るい作業室"
    assert captured["material_selection"].emotion.label == "穏やかな集中"
    assert result["materials"]["selection_seed"] == 1234
    assert result["config"]["material_selection"]["character"]["candidate_id"] == "cmp_character"


def test_pending_postprocess_is_not_completed_and_resume_reuses_original_run():
    service, sequence_id = _service()
    calls = 0

    async def postprocess(**_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "status": "pending",
                "stages": [{"operation": "upscale", "run_id": "run_tool_01", "status": "queued"}],
            }
        return {
            "status": "succeeded",
            "final": {"output_version_id": "outv_upscaled01"},
            "stages": [{"operation": "upscale", "run_id": "run_tool_01", "status": "succeeded"}],
        }

    automation = StoryboardAutomationService(service, postprocessor=postprocess)
    first = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-post-pending-01",
            }
        )
    )
    assert first["stage"] == "waiting_dependency"
    assert first["scenes"][0]["attempts"][0]["postprocess"]["status"] == "pending"
    assert len(service.get(sequence_id).items[0].runs) == 1
    resumed = __import__("asyncio").run(automation.resume(sequence_id))
    assert resumed["stage"] == "completed"
    assert resumed["scenes"][0]["attempts"][0]["postprocess"]["status"] == "completed"
    assert resumed["scenes"][0]["attempts"][0]["postprocess"]["receipt"]["final"]["output_version_id"] == "outv_upscaled01"
    assert len(service.get(sequence_id).items[0].runs) == 1


def test_existing_prompt_compiler_projection_is_saved_before_sequence_generation():
    captured = {}

    def queue(request):
        captured["prompt"] = request.prompt
        return {"status": "succeeded", "output_version_ids": ["outv_compiled01"]}

    service, sequence_id = _service(queue_hook=queue)

    async def compiler(*, sequence, state, request, context):
        assert sequence.id == sequence_id
        assert request.sequence_id == sequence_id
        assert context["automation_id"].startswith("sba_")
        return {
            "items": [
                {
                    "item_id": sequence.items[0].item_id,
                    "visual_prompt": "expanded location, adult creator, calm emotion",
                    "negative_prompt": "blur",
                    "trace": {"dictionary_revision": "fixture@rev2"},
                }
            ]
        }

    automation = StoryboardAutomationService(
        service,
        prompt_compiler=compiler,
        postprocessor=None,
    )
    result = __import__("asyncio").run(
        automation.start(
            {
                "sequence_id": sequence_id,
                "operation_idempotency_key": "automation-compiler-01",
                "postprocess_enabled": False,
            }
        )
    )
    assert result["stage"] == "completed"
    assert captured["prompt"] == "expanded location, adult creator, calm emotion"
    assert result["prompt_compilation"]["items"][0]["trace"]["dictionary_revision"] == "fixture@rev2"


def test_scheduled_dispatch_claim_can_be_recovered_after_lease_expiry():
    from datetime import UTC, datetime, timedelta

    service, sequence_id = _service()
    automation = StoryboardAutomationService(service, postprocessor=None)
    configured = __import__("asyncio").run(
        automation.configure_schedule(
            sequence_id,
            operation_idempotency_key="automation-schedule-crash-01",
            enabled=True,
            interval_seconds=3600,
        )
    )
    state = __import__("asyncio").run(automation.get(sequence_id))
    state["stage"] = "scheduled_dispatching"
    state["claim_expires_at"] = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    prior_operation_key = "automation-schedule-crash-01-schedule-1"
    state["schedule"].update(
        {
            "run_number": 1,
            "next_operation_idempotency_key": prior_operation_key,
            "next_due_at": (datetime.now(UTC) - timedelta(minutes=2)).isoformat(),
        }
    )
    __import__("asyncio").run(
        automation._persist(
            sequence_id,
            state,
            expected_claim=str(configured["claim_id"]),
        )
    )
    # Simulate a dispatcher crash after its CAS write.  The direct store update
    # is only a fixture seam so _persist cannot refresh the lease timestamp.
    snapshot = service.get(sequence_id)
    durable = dict(snapshot.provenance or {})
    durable_state = dict(durable["storyboard_automation"])
    durable_state["claim_expires_at"] = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    durable["storyboard_automation"] = durable_state
    service.update(sequence_id, {"revision": snapshot.revision, "provenance": durable})
    claimed = __import__("asyncio").run(
        automation.claim_schedule_due(sequence_id, now=datetime.now(UTC))
    )
    assert claimed is not None
    assert claimed["stage"] == "scheduled_dispatching"
    assert claimed["claim_id"] != configured["claim_id"]
    assert claimed["schedule"]["run_number"] == 1
    assert claimed["schedule"]["next_operation_idempotency_key"] == prior_operation_key


def test_scheduled_start_uses_injected_material_selector_for_each_dispatch():
    from datetime import UTC, datetime, timedelta

    service, sequence_id = _service()
    calls = []

    async def select_materials(*, sequence_id, story_id, operation_idempotency_key, context):
        calls.append((sequence_id, story_id, operation_idempotency_key, context["automation_id"]))
        return {
            "material_selection": {
                "location": {"candidate_id": "cmp_location", "label": "作業室", "revision": 2},
                "character": {"candidate_id": "cmp_character", "label": "成人の創作者", "revision": 1},
                "outfit": {"candidate_id": "cmp_outfit", "label": "ジャケット", "revision": 1},
                "emotion": {"candidate_id": "cmp_emotion", "label": "集中", "revision": 1},
            },
            "material_selection_seed": 55,
            "material_selection_provenance": {"selection_seed": 55},
        }

    async def compiler(*, sequence, **_kwargs):
        return {
            "items": [
                {
                    "item_id": item.item_id,
                    "visual_prompt": item.visual_prompt,
                    "negative_prompt": item.negative_prompt,
                }
                for item in sequence.items
            ]
        }

    automation = StoryboardAutomationService(
        service,
        postprocessor=None,
        material_selector=select_materials,
        prompt_compiler=compiler,
    )
    configured = __import__("asyncio").run(
        automation.configure_schedule(
            sequence_id,
            operation_idempotency_key="automation-schedule-selector-01",
            enabled=True,
            interval_seconds=3600,
        )
    )
    snapshot = service.get(sequence_id)
    durable = dict(snapshot.provenance or {})
    state = dict(durable["storyboard_automation"])
    state["schedule"] = {
        **state["schedule"],
        "next_due_at": (datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
    }
    durable["storyboard_automation"] = state
    service.update(sequence_id, {"revision": snapshot.revision, "provenance": durable})
    claimed = __import__("asyncio").run(
        automation.claim_schedule_due(sequence_id, now=datetime.now(UTC))
    )
    result = __import__("asyncio").run(automation.start_scheduled(claimed))
    assert result["stage"] == "scheduled"
    child = __import__("asyncio").run(automation.get(result["schedule"]["child_sequence_id"]))
    assert child["stage"] == "completed"
    assert calls and calls[0][0] == sequence_id and calls[0][1] == sequence_id
    assert child["materials"]["selection_seed"] == 55
    assert child["config"]["material_selection"]["location"]["label"] == "作業室"


def test_story_start_without_four_material_store_fails_closed_before_generation():
    from apps.api.sequence_routes import create_sequence_router

    service, sequence_id = _service()
    app = FastAPI()
    app.state.studio = SimpleNamespace(variation_program_store=None)
    app.include_router(create_sequence_router(service))
    client = TestClient(app)
    response = client.post(
        f"/api/v1/sequences/{sequence_id}/automation/start",
        json={
            "operation_idempotency_key": "automation-material-missing-01",
            "planner_direction": "成人創作者が展示準備を進める朝",
            "planner_scene_count": 1,
            "postprocess_enabled": False,
        },
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "storyboard_automation_unavailable"
    assert service.get(sequence_id).items[0].runs == ()


def test_story_start_unresolved_direction_material_is_conflict():
    from apps.api.sequence_routes import create_sequence_router
    from tests.backend.test_storyboard_materials import _MaterialStore, _scope

    service, sequence_id = _service()
    scope = _scope()
    app = FastAPI()
    app.state.studio = SimpleNamespace(variation_program_store=_MaterialStore())
    app.include_router(create_sequence_router(service, auth_dependency=lambda _request: scope))
    client = TestClient(app)
    response = client.post(
        f"/api/v1/sequences/{sequence_id}/automation/start",
        json={
            "operation_idempotency_key": "automation-material-unresolved-01",
            "planner_direction": "キャラクター: 存在しない名前",
            "planner_scene_count": 1,
            "postprocess_enabled": False,
        },
    )
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == "storyboard_material_resolution_failed"
    assert detail["role_id"] == "character"
    assert detail["reason"] == "unresolved"
    assert service.get(sequence_id).items[0].runs == ()


def test_story_start_with_explicit_materials_but_no_shortcode_dictionary_fails_closed():
    from apps.api.sequence_routes import create_sequence_router

    service, sequence_id = _service()

    class _Planner:
        async def plan_async(self, sequence, **_kwargs):
            return _proposal(sequence.id, sequence.revision, proposal_id="sbp_missing_dictionary")

    class _RevisionStore:
        async def get_component_revision(self, _scope, _revision_id):
            return None

    app = FastAPI()
    app.state.studio = SimpleNamespace(variation_program_store=_RevisionStore())
    app.include_router(create_sequence_router(service, storyboard_planner=_Planner()))
    client = TestClient(app)
    response = client.post(
        f"/api/v1/sequences/{sequence_id}/automation/start",
        json={
            "operation_idempotency_key": "automation-dictionary-missing-01",
            "planner_direction": "成人創作者が展示準備を進める朝",
            "planner_scene_count": 1,
            "material_selection": {
                "location": {"candidate_id": "cmp_location", "component_revision_id": "cmpr_location", "label": "作業室", "revision": 1},
                "character": {"candidate_id": "cmp_character", "component_revision_id": "cmpr_character", "label": "成人の創作者", "revision": 1},
                "outfit": {"candidate_id": "cmp_outfit", "component_revision_id": "cmpr_outfit", "label": "ジャケット", "revision": 1},
                "emotion": {"candidate_id": "cmp_emotion", "component_revision_id": "cmpr_emotion", "label": "集中", "revision": 1},
            },
            "postprocess_enabled": False,
        },
    )
    assert response.status_code == 202
    assert response.json()["stage"] == "waiting_dependency"
    assert response.json()["dependency"] == "prompt_compiler"
    assert service.get(sequence_id).items[0].runs == ()
    resumed = client.post(
        f"/api/v1/sequences/{sequence_id}/automation/resume",
        json={"operation_idempotency_key": "automation-dictionary-missing-01"},
    )
    assert resumed.status_code == 202
    assert resumed.json()["stage"] == "waiting_dependency"
    assert resumed.json()["dependency"] == "prompt_compiler"
    assert service.get(sequence_id).items[0].runs == ()


def test_app_state_variation_store_derives_material_dictionary_and_compiles_before_fake_queue():
    from generation_studio.domain import MembershipRole, ScopeContext
    from tests.backend.test_storyboard_scene_prompt_link import FakePromptStore
    from generation_studio.variation_program import PromptComponentRevision

    captured = {}

    def queue(request):
        captured["prompt"] = request.prompt
        return {"status": "succeeded", "output_version_ids": ["outv_appstate_compiler01"]}

    service, sequence_id = _service(queue_hook=queue)
    scope = ScopeContext(
        principal_id="prn_appstate_compiler",
        session_id="ses_appstate_compiler",
        workspace_id="wsp_appstate_compiler",
        project_id="prj_appstate_compiler",
        role=MembershipRole.OWNER,
    )

    def revision(role, revision_id, component_id, source):
        return PromptComponentRevision.model_validate(
            {
                "component_revision_id": revision_id,
                "component_id": component_id,
                "revision": 1,
                "label": f"{role} fixture",
                "template_source": source,
                "default_category": "default",
                "namespace_path": f"storyboard/{role}",
                "role_id": role,
                "component_kind": "selectable",
                "status": "active",
                "metadata": {"kind": "generic"},
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
            }
        )

    class _VariationStore:
        def __init__(self):
            self.rows = {
                "cmpr_location": revision("background", "cmpr_location", "cmp_location", "station lights"),
                "cmpr_character": revision("character", "cmpr_character", "cmp_character", "adult traveler"),
                "cmpr_outfit": revision("outfit", "cmpr_outfit", "cmp_outfit", "blue coat"),
                "cmpr_emotion": revision("expression", "cmpr_emotion", "cmp_emotion", "quiet joy"),
            }

        async def get_component_revision(self, requested_scope, revision_id):
            assert requested_scope == scope
            return self.rows[revision_id]

    class _Planner:
        async def plan_async(self, sequence, **_kwargs):
            return _proposal(sequence.id, sequence.revision, proposal_id="sbp_appstate_compiler")

    prompt_store = FakePromptStore()
    app = FastAPI()
    app.state.studio = SimpleNamespace(
        llm_store=prompt_store,
        variation_program_store=_VariationStore(),
        image_catalog=None,
    )
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=lambda _request: scope,
            storyboard_planner=_Planner(),
        )
    )
    client = TestClient(app)
    response = client.post(
        f"/api/v1/sequences/{sequence_id}/automation/start",
        json={
            "operation_idempotency_key": "automation-appstate-compiler-01",
            "planner_direction": "成人の旅人が駅前で再会する朝",
            "planner_scene_count": 1,
            "material_selection": {
                "location": {"candidate_id": "cmp_location", "component_revision_id": "cmpr_location", "label": "駅前", "revision": 1},
                "character": {"candidate_id": "cmp_character", "component_revision_id": "cmpr_character", "label": "成人の旅人", "revision": 1},
                "outfit": {"candidate_id": "cmp_outfit", "component_revision_id": "cmpr_outfit", "label": "青いコート", "revision": 1},
                "emotion": {"candidate_id": "cmp_emotion", "component_revision_id": "cmpr_emotion", "label": "穏やかな喜び", "revision": 1},
            },
            "postprocess_enabled": False,
        },
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["stage"] == "waiting_dependency"
    assert "station lights" not in prompt_store.requests[0].request
    assert "adult traveler" not in prompt_store.requests[0].request
    prompt_store.complete()
    resumed = client.post(f"/api/v1/sequences/{sequence_id}/automation/resume", json={})
    assert resumed.status_code == 202, resumed.text
    body = resumed.json()
    assert body["stage"] == "completed"
    assert "station lights" in captured["prompt"]
    assert "adult traveler" in captured["prompt"]
    assert body["prompt_compilation"]["items"][0]["trace"]["shortcode"]["source"] == "variation_component_revisions"


def test_automation_state_survives_canvas_payload_validation():
    from generation_studio.canvas import CanvasNode
    service, sequence_id = _service()
    original_update = service.update
    def checked_update(sequence_id, payload):
        CanvasNode(kind='storyboard', title='Story', payload={'generation_sequence': {'provenance': payload['provenance']}})
        return original_update(sequence_id, payload)
    service.update = checked_update
    result = __import__('asyncio').run(StoryboardAutomationService(service).start({
        'sequence_id': sequence_id, 'operation_idempotency_key': 'canvas-persistence-01',
        'postprocess_enabled': False,
    }))
    assert result['stage'] == 'completed'


def test_schedule_update_preserves_recipe_and_dispatches_fresh_materials():
    import asyncio
    from datetime import UTC, datetime, timedelta

    import pytest
    from generation_studio.storyboard_automation import StoryboardAutomationConflict

    service, sequence_id = _service()
    planned = []
    selections = {
        role: {"candidate_id": f"cmp_new_{role}", "label": f"new {role}", "revision": 1}
        for role in ("location", "character", "outfit", "emotion")
    }

    class Planner:
        async def plan_async(self, sequence, **kwargs):
            planned.append(kwargs)
            return _proposal(sequence.id, sequence.revision, proposal_id=f"sbp_schedule_{len(planned)}")

    async def selector(**kwargs):
        assert "character" not in kwargs["context"]
        return {"material_selection": selections, "material_selection_seed": 7}

    async def compiler(*, sequence, **kwargs):
        return {"items": [{"item_id": item.item_id, "visual_prompt": item.visual_prompt,
                            "negative_prompt": item.negative_prompt} for item in sequence.items]}

    automation = StoryboardAutomationService(service, planner=Planner(), material_selector=selector,
                                               prompt_compiler=compiler)
    initial_materials = {
        role: {"candidate_id": f"cmp_old_{role}", "label": f"old {role}", "revision": 1}
        for role in selections
    }

    async def exercise():
        initial = await automation.start({
            "sequence_id": sequence_id, "operation_idempotency_key": "recipe-first-01",
            "planner_direction": "展示準備", "planner_scene_count": 1,
            "planner_provider_id": "remote", "planner_model_id": "model-a",
            "planner_external_egress_approved": True,
            "image_model_selection_id": "ims_fixture", "generation_settings": {"steps": 4},
            "material_selection": initial_materials, "postprocess_enabled": False,
        })
        assert initial["stage"] == "completed"
        saved = await automation.configure_schedule(sequence_id, operation_idempotency_key="schedule-save-01",
                                                    enabled=True, interval_seconds=3600)
        assert saved["config"] == {**initial["config"], "schedule_enabled": True,
                                    "schedule_interval_seconds": 3600}
        assert await automation.configure_schedule(sequence_id, operation_idempotency_key="schedule-save-01",
                                                   enabled=True, interval_seconds=3600) == saved
        with pytest.raises(StoryboardAutomationConflict):
            await automation.configure_schedule(sequence_id, operation_idempotency_key="schedule-save-01",
                                                enabled=True, interval_seconds=7200)
        due = datetime.fromisoformat(saved["schedule"]["next_due_at"]) + timedelta(seconds=1)
        claimed = await automation.claim_schedule_due(sequence_id, now=due)
        assert claimed is not None
        assert await automation.claim_schedule_due(sequence_id, now=due) is None
        result = await automation.start_scheduled(claimed)
        assert result["stage"] == "scheduled"
        child = await automation.get(result["schedule"]["child_sequence_id"])
        assert child["stage"] == "completed"
        assert child["config"]["generation_settings"] == {"steps": 4}
        assert planned[-1]["provider_id"] == "remote"
        assert planned[-1]["model_id"] == "model-a"
        assert planned[-1]["external_egress_approved"] is True
        assert planned[-1]["material_selection"].model_dump(exclude_none=True) == selections
        assert len(planned) == 2
        runs_before = sum(len(item.runs) for item in service.get(sequence_id).items)
        await automation.start_scheduled(claimed)
        assert sum(len(item.runs) for item in service.get(sequence_id).items) == runs_before
        assert len(planned) == 2
        assert await automation.claim_schedule_due(sequence_id, now=datetime.now(UTC)) is None

    asyncio.run(exercise())


def test_recurring_children_preserve_each_story_and_recover_creation():
    import asyncio
    from datetime import UTC, datetime, timedelta

    service, parent_id = _service()
    calls = []
    draws = []

    class Planner:
        async def plan_async(self, sequence, **kwargs):
            calls.append(kwargs)
            number = len(calls)
            proposal = _proposal(sequence.id, sequence.revision, proposal_id=f"sbp_recurring_{number}")
            scene = proposal.scenes[0].model_copy(update={"description": f"scene {number}"})
            return proposal.model_copy(update={"story_text": f"story {number}", "scenes": (scene,)})

    async def selector(**kwargs):
        draws.append(kwargs)
        return {"material_selection": {
            role: {"candidate_id": f"cmp_{role}_{len(draws)}", "label": f"{role} {len(draws)}", "revision": 1}
            for role in ("location", "character", "outfit", "emotion")
        }}

    async def compiler(*, sequence, **_kwargs):
        return {"items": [{"item_id": item.item_id, "visual_prompt": item.visual_prompt,
                            "negative_prompt": item.negative_prompt} for item in sequence.items]}

    automation = StoryboardAutomationService(service, planner=Planner(), material_selector=selector,
                                               prompt_compiler=compiler, postprocessor=_postprocess)

    async def exercise():
        initial = await automation.start({"sequence_id": parent_id, "operation_idempotency_key": "lineage-initial-01",
            "planner_direction": "A morning", "planner_provider_id": "remote", "planner_model_id": "model-a",
            "planner_external_egress_approved": True, "postprocess_enabled": True,
            "postprocess_stages": [{"operation": "upscale"}],
            "generation_settings": {"steps": 4}, "planner_context": {"characterName": "manual pin", "characterAlias": "pinned alias"}})
        assert initial["stage"] == "completed"
        saved = await automation.configure_schedule(parent_id, operation_idempotency_key="lineage-config-01",
                                                     enabled=True, interval_seconds=60)
        due = datetime.fromisoformat(saved["schedule"]["next_due_at"]) + timedelta(seconds=1)
        claim = await automation.claim_schedule_due(parent_id, now=due)
        original_create = service.create
        crashed = False

        def create_then_crash(*args, **kwargs):
            nonlocal crashed
            result = original_create(*args, **kwargs)
            if not crashed:
                crashed = True
                raise RuntimeError("simulated crash after durable create")
            return result

        service.create = create_then_crash
        try:
            try:
                await automation.start_scheduled(claim)
                assert False, "expected crash"
            except RuntimeError:
                pass
        finally:
            service.create = original_create
        stranded = await automation.get(parent_id)
        assert stranded["schedule"]["pending_selection"]
        stranded["claim_released"] = True
        stranded["claim_expires_at"] = "2000-01-01T00:00:00+00:00"
        await automation._persist(parent_id, stranded)
        recovered = await automation.claim_schedule_due(parent_id, now=due)
        assert recovered["schedule"]["next_operation_idempotency_key"] == claim["schedule"]["next_operation_idempotency_key"]
        original_persist = automation._persist
        async def crash_before_parent_finish(sequence_id, state, **kwargs):
            if sequence_id == parent_id and state.get("stage") == "scheduled":
                raise RuntimeError("simulated crash after child completion")
            return await original_persist(sequence_id, state, **kwargs)
        automation._persist = crash_before_parent_finish
        try:
            try:
                await automation.start_scheduled(recovered)
                assert False, "expected crash after completion"
            except RuntimeError:
                pass
        finally:
            automation._persist = original_persist
        stranded = await automation.get(parent_id)
        child_id_before_recovery = stranded["schedule"]["child_sequence_id"]
        assert (await automation.get(child_id_before_recovery))["stage"] == "completed"
        stranded["claim_released"] = True
        await automation._persist(parent_id, stranded)
        recovered = await automation.claim_schedule_due(parent_id, now=due)
        first = await automation.start_scheduled(recovered)
        child1_id = first["schedule"]["child_sequence_id"]
        assert child1_id == child_id_before_recovery
        child1 = service.get(child1_id)
        state1 = await automation.get(child1_id)
        assert state1["stage"] == "completed"
        assert state1["schedule"]["enabled"] is False
        assert child1.provenance["storyboard_planner"]["story_text"] == "story 2"
        assert any(item.description == "scene 2" for item in child1.items)
        assert any(run.outputs for item in child1.items for run in item.runs)
        assert state1["config"]["postprocess_stages"] == [{"operation": "upscale"}]
        assert len(draws) == 1
        await automation.start_scheduled(recovered)
        assert len(service.list()) == 2
        due2 = datetime.fromisoformat(first["schedule"]["next_due_at"]) + timedelta(seconds=1)
        claim2 = await automation.claim_schedule_due(parent_id, now=due2)
        second = await automation.start_scheduled(claim2)
        child2_id = second["schedule"]["child_sequence_id"]
        child2 = service.get(child2_id)
        assert child1_id != child2_id
        assert child2.provenance["storyboard_planner"]["story_text"] == "story 3"
        assert service.get(child1_id).provenance["storyboard_planner"]["story_text"] == "story 2"
        assert any(item.description == "scene 3" for item in child2.items)
        assert any(run.outputs for item in child2.items for run in item.runs)
        assert len(draws) == 2
        assert calls[-1]["provider_id"] == "remote" and calls[-1]["model_id"] == "model-a"
        assert calls[-1]["external_egress_approved"] is True
        assert not calls[-1]["context"] or not ({"characterName", "characterAlias"} & calls[-1]["context"].keys())
        assert calls[-1]["material_selection"].character.label == "character 2"
        assert (await automation.get(child2_id))["config"]["generation_settings"] == {"steps": 4}
        assert await automation.claim_schedule_due(child2_id, now=due2 + timedelta(days=1)) is None

    asyncio.run(exercise())


def test_recurring_child_in_progress_blocks_next_due():
    import asyncio
    from datetime import datetime, timedelta

    service, parent_id = _service(queue_hook=lambda _request: {"status": "queued"})
    async def selector(**_kwargs):
        return {"material_selection": {role: {"candidate_id": f"cmp_{role}", "label": role, "revision": 1}
            for role in ("location", "character", "outfit", "emotion")}}
    async def compiler(*, sequence, **_kwargs):
        return {"items": [{"item_id": item.item_id, "visual_prompt": item.visual_prompt,
                            "negative_prompt": item.negative_prompt} for item in sequence.items]}
    automation = StoryboardAutomationService(service, material_selector=selector, prompt_compiler=compiler)

    async def exercise():
        saved = await automation.configure_schedule(parent_id, operation_idempotency_key="overlap-config-01",
                                                     enabled=True, interval_seconds=60)
        due = datetime.fromisoformat(saved["schedule"]["next_due_at"]) + timedelta(seconds=1)
        claimed = await automation.claim_schedule_due(parent_id, now=due)
        parent = await automation.start_scheduled(claimed)
        child = await automation.get(parent["schedule"]["child_sequence_id"])
        assert child["stage"] == "generating"
        assert await automation.claim_schedule_due(parent_id, now=due + timedelta(days=1)) is None
        assert len(service.list()) == 2

    asyncio.run(exercise())


def test_schedule_saves_explicit_provider_and_model_recipe_without_replacing_story():
    import asyncio
    service, sequence_id = _service()
    automation = StoryboardAutomationService(service)
    original = service.get(sequence_id)
    recipe = {'planner_provider_id': 'llp_grok_build_cli', 'planner_model_id': 'lmd_grok_build_cli_default',
              'planner_external_egress_approved': True, 'planner_scene_count': 3,
              'image_model_selection_id': 'ims_fixture'}
    state = asyncio.run(automation.configure_schedule(sequence_id, operation_idempotency_key='schedule-recipe-01',
        enabled=True, interval_seconds=300, recipe_updates=recipe))
    assert all(state['config'][key] == value for key, value in recipe.items())
    replay = asyncio.run(automation.configure_schedule(sequence_id, operation_idempotency_key='schedule-recipe-01',
        enabled=True, interval_seconds=300, recipe_updates=recipe))
    assert replay['schedule']['next_due_at'] == state['schedule']['next_due_at']
    assert service.get(sequence_id).items[0].description == original.items[0].description


def test_safe_error_extracts_validation_loc_and_type_without_leaking_secrets():
    import json
    from pydantic import BaseModel, Field, ValidationError
    from generation_studio.storyboard_automation import _safe_error, StoryboardAutomationError

    synthetic_secret = "SENTINEL_PROMPT_SECRET_ABC999_DO_NOT_LEAK"

    class _SyntheticModel(BaseModel):
        scene_count: int = Field(ge=1, le=4)
        direction: str = Field(max_length=8)
        scenes: list[str]

    raw_data = {
        "scene_count": 99,
        "direction": synthetic_secret,
        "scenes": "not-a-list",
    }

    try:
        _SyntheticModel.model_validate(raw_data)
    except ValidationError as exc:
        safe = _safe_error(exc)
    else:
        pytest.fail("expected ValidationError")

    assert safe["code"] == "automation_stage_failed"
    assert safe["exception_type"] == "validationerror"
    assert "validation_errors" in safe
    errors = safe["validation_errors"]
    assert len(errors) == 3

    error_map = {tuple(err["loc"]): err["type"] for err in errors}
    assert ("scene_count",) in error_map
    assert ("direction",) in error_map
    assert ("scenes",) in error_map
    assert error_map[("direction",)] == "string_too_long"

    serialized = json.dumps(safe, ensure_ascii=False)
    assert synthetic_secret not in serialized
    for err in errors:
        assert set(err.keys()) == {"loc", "type"}
        assert "msg" not in err
        assert "message" not in err
        assert "input" not in err
        assert "ctx" not in err

    # Normal non-validation exception must not have validation_errors
    normal_error = _safe_error(RuntimeError("database disconnected"))
    assert normal_error == {"code": "automation_stage_failed", "exception_type": "runtimeerror"}
    assert "validation_errors" not in normal_error
    assert "validation_issues" not in normal_error

    # Custom default_code support for StoryboardAutomationError compatibility
    custom_error = _safe_error(StoryboardAutomationError("something"), default_code="automation_error")
    assert custom_error == {"code": "automation_error", "exception_type": "storyboardautomationerror"}


def test_safe_error_extracts_validation_diagnostics_from_chained_cause():
    import json
    from pydantic import BaseModel, Field, ValidationError
    from generation_studio.sequence import SequenceError
    from generation_studio.storyboard_automation import _safe_error

    secret_body = "SYNTHETIC_CHAINED_PROMPT_SECRET_xyz123"

    class _InnerModel(BaseModel):
        direction: str = Field(max_length=5)

    try:
        try:
            _InnerModel.model_validate({"direction": secret_body})
        except ValidationError as val_err:
            raise SequenceError(f"wrap: {val_err}") from val_err
    except SequenceError as exc:
        safe = _safe_error(exc)

    assert safe["code"] == "automation_stage_failed"
    assert safe["exception_type"] == "sequenceerror"
    assert safe["cause_type"] == "validationerror"
    assert "validation_errors" in safe
    assert safe["validation_errors"] == [{"loc": ["direction"], "type": "string_too_long"}]

    serialized = json.dumps(safe)
    assert secret_body not in serialized


def test_safe_error_redacts_dynamic_keys_numeric_strings_and_custom_types():
    import json
    from generation_studio.storyboard_automation import _safe_error

    secret = "SyntheticPrivatePromptIdentifier987654"
    numeric_secret = "1234567"
    type_secret = "SyntheticPrivateErrorToken987654"

    class SyntheticError(Exception):
        issues = [
            {"loc": ("variables", secret), "type": type_secret},
            {"loc": ("variables", numeric_secret), "type": "missing"},
            {"loc": ("variables", "direction"), "type": "missing"},
            {"loc": ("scenes", 0, "dialogue"), "type": "string_too_long"},
        ]

    safe = _safe_error(SyntheticError())
    assert safe["validation_errors"] == [
        {"loc": ["variables", "[redacted]"], "type": "validation_error"},
        {"loc": ["variables", "[redacted]"], "type": "missing"},
        {"loc": ["variables", "[redacted]"], "type": "missing"},
        {"loc": ["scenes", 0, "dialogue"], "type": "string_too_long"},
    ]
    serialized = json.dumps(safe)
    for value in (secret, numeric_secret, type_secret):
        assert value[:8] not in serialized


def test_storyboard_automation_resume_failure_captures_validation_loc_and_preserves_privacy():
    import asyncio
    import json
    from generation_studio.storyboard_planner import (
        PromptStoreStoryboardProvider,
        StoryboardPlanner,
    )
    from tests.backend.test_storyboard_planner import (
        _FakeStoryboardPromptStore,
        _storyboard_scope,
    )

    async def exercise():
        service, sequence_id = _service()
        initial = service.get(sequence_id)
        synthetic_secret = "SENTINEL_LEAK_TARGET_SECRET_VAL_888"
        proposal = _proposal(sequence_id, initial.revision + 1, count=1)
        store = _FakeStoryboardPromptStore(proposal)
        # Exceed max_length=2_000 on dialogue to trigger validation error with embedded secret
        store.revision.output.structured_content["scenes"][0]["dialogue"] = synthetic_secret * 100
        store.session_factory = object()
        store.completed.job_id = "pgj_synthetic_test_diag"
        store.job = SimpleNamespace(
            job_id="pgj_synthetic_test_diag",
            status="queued",
            draft_id=store.draft.draft_id,
            request_digest="b" * 64,
        )

        async def create_job(_scope, request):
            store.job.request = request
            return store.job

        async def get_job(_scope, job_id):
            return store.job

        store.create_job = create_job
        store.get_job = get_job
        provider = PromptStoreStoryboardProvider(
            store,
            scope=_storyboard_scope("diag"),
            wait_seconds=0.001,
            poll_seconds=0.001,
        )
        automation = StoryboardAutomationService(service, planner=StoryboardPlanner(provider))

        first = await automation.start({
            "sequence_id": sequence_id,
            "operation_idempotency_key": "automation-diag-test",
            "planner_direction": "synthetic direction",
            "planner_scene_count": 1,
            "postprocess_enabled": False,
        })
        assert first["stage"] == "waiting_dependency"
        assert first["planning"]["job_id"] == "pgj_synthetic_test_diag"

        # PromptJob succeeds in worker
        store.job.status = "succeeded"

        # Resume processes the saved successful planner job, encountering proposal validation failure
        state = await automation.resume(sequence_id)

        assert state["stage"] == "failed"
        assert state.get("last_error") is not None
        last_error = state["last_error"]
        assert "validation_errors" in last_error
        diag = last_error["validation_errors"]
        assert any(
            err["loc"] == ["scenes", 0, "dialogue"] and err["type"] == "string_too_long"
            for err in diag
        )

        dumped_state = json.dumps(state, ensure_ascii=False)
        assert synthetic_secret not in dumped_state
        for err in diag:
            assert set(err.keys()) == {"loc", "type"}

        # Normal second resume replay of the same saved result retains the same failure and diagnostics
        resumed = await automation.resume(sequence_id)
        assert resumed["stage"] == "failed"
        assert resumed["last_error"]["validation_errors"] == last_error["validation_errors"]

    asyncio.run(exercise())

@pytest.mark.parametrize(
    ("branch", "expected_code"),
    [
        ("count", "storyboard_scene_count_invalid"),
        ("ordinals", "storyboard_scene_ordinals_invalid"),
        ("duplicate_ids", "storyboard_scene_item_ids_duplicate"),
    ],
)
def test_safe_error_distinguishes_proposal_root_validation(branch, expected_code):
    import json
    from generation_studio.storyboard_automation import _safe_error
    from generation_studio.storyboard_planner import (
        StoryboardPlannerValidationError,
        validate_storyboard_planner_proposal,
    )

    secret = "SYNTHETIC_PRIVATE_BODY_731234"
    raw = _proposal("seq_test", 1, count=2).model_dump(mode="json")
    raw["story_text"] = secret
    if branch == "count":
        raw["requested_scene_count"] = 1
    elif branch == "ordinals":
        raw["scenes"][1]["ordinal"] = 1
    else:
        raw["scenes"][0]["item_id"] = "sqi_duplicate"
        raw["scenes"][1]["item_id"] = "sqi_duplicate"
    with pytest.raises(StoryboardPlannerValidationError) as captured:
        validate_storyboard_planner_proposal(raw)
    safe = _safe_error(captured.value)
    assert safe["validation_errors"] == [{"loc": [], "type": expected_code}]
    assert secret not in json.dumps(safe)

    raw = _proposal("seq_test", 1, count=2).model_dump(mode="json")
    assert len(validate_storyboard_planner_proposal(raw).scenes) == 2


def test_compiler_prompt_request_validation_origin_is_source_safe():
    from generation_studio.llm import PromptRequest
    from generation_studio.storyboard_automation import _safe_error

    try:
        PromptRequest(media="image", purpose="image_prompt", request="synthetic_private_fixture", provider_id="INVALID", model_id="fixture-model")
    except Exception as exc:
        safe = _safe_error(exc)
    assert safe["validation_origin"]["schema_title"] == "PromptRequest"
    assert "synthetic_private_fixture" not in str(safe)
    assert "INVALID" not in str(safe)
    assert "msg" not in str(safe) and "ctx" not in str(safe)


def test_safe_validation_origin_bounds_and_redacts_synthetic_metadata():
    import json
    from pydantic import ValidationError
    from generation_studio.storyboard_automation import _safe_error
    from generation_studio.storyboard_planner import validate_storyboard_planner_proposal, StoryboardPlannerValidationError

    secret = "SYNTHETIC_PRIVATE_ORIGIN_987654"
    synthetic = ValidationError.from_exception_data(secret, [{
        "type": "value_error", "loc": (secret,), "input": secret,
        "ctx": {"error": ValueError(secret)},
    }])
    try:
        raise synthetic
    except ValidationError as exc:
        safe = _safe_error(exc)
    assert safe["validation_origin"] == {"schema_title": "unknown", "code_positions": []}
    assert secret not in json.dumps(safe)

    try:
        validate_storyboard_planner_proposal({"storyboard_id": "bad id"})
    except StoryboardPlannerValidationError as exc:
        safe = _safe_error(exc)
    else:
        pytest.fail("expected validation failure")
    origin = safe["validation_origin"]
    assert origin["schema_title"] == "StoryboardPlannerProposal"
    assert origin["code_positions"]
    assert all(position["file"] == "packages/generation_studio/storyboard_planner.py"
               and position["function"] == "validate_storyboard_planner_proposal"
               and type(position["line"]) is int for position in origin["code_positions"])
    assert len(origin["code_positions"]) <= 16


@pytest.mark.parametrize("planning_job_id", [None, "pgj_synthetic123"])
def test_invalid_saved_metadata_resume_is_safe_and_does_not_claim(planning_job_id, monkeypatch):
    import asyncio
    import json

    service, sequence_id = _service()
    automation = StoryboardAutomationService(service)
    first = asyncio.run(automation.start({
        "sequence_id": sequence_id,
        "operation_idempotency_key": "saved-invalid-fixture",
        "planner_direction": "synthetic story",
        "postprocess_enabled": False,
    }))
    assert first["stage"] == "failed"
    snapshot = service.get(sequence_id)
    provenance = dict(snapshot.provenance)
    state = provenance["storyboard_automation"]
    state["config"]["variables"] = {"token": "PRIVATE_SENTINEL_8274"}
    service.update(sequence_id, {"revision": snapshot.revision, "provenance": provenance})
    before = service.get(sequence_id)
    sends = []

    class Planner:
        async def plan_async(self, *args, **kwargs):
            sends.append(args)
            raise AssertionError("invalid configuration must not send a planner job")

    import apps.api.storyboard_automation_routes as routes

    resolver_calls = []
    original_attach = routes.attach_storyboard_automation_routes

    def attach_with_resolver_spy(*args, **kwargs):
        resolver = kwargs["planner_resolver"]

        def spy(*resolver_args, **resolver_kwargs):
            resolver_calls.append(True)
            return resolver(*resolver_args, **resolver_kwargs)

        kwargs["planner_resolver"] = spy
        return original_attach(*args, **kwargs)

    monkeypatch.setattr(routes, "attach_storyboard_automation_routes", attach_with_resolver_spy)
    app = FastAPI()
    app.include_router(create_sequence_router(service, storyboard_planner=Planner()))
    body = {} if planning_job_id is None else {"planning_job_id": planning_job_id}
    response = TestClient(app).post(f"/api/v1/sequences/{sequence_id}/automation/resume", json=body)
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "invalid_storyboard_automation",
        "message": "stored automation request is invalid",
        "validation_errors": [{"loc": [], "type": "automation_metadata_variables_invalid"}],
    }
    assert "PRIVATE_SENTINEL_8274" not in json.dumps(response.json())
    after = service.get(sequence_id)
    assert after.revision == before.revision
    assert after.provenance == before.provenance
    assert resolver_calls == []
    assert sends == []


@pytest.mark.parametrize("field", [
    "generation_settings", "variables", "planner_context", "proposal",
    "material_selection_provenance", "postprocess_stages",
])
def test_metadata_guard_reports_only_source_owned_field_code(field):
    from pydantic import ValidationError
    from generation_studio.storyboard_automation import StoryboardAutomationRequest, _safe_validation_errors

    value = {"token": "PRIVATE_SENTINEL_8274"}
    if field == "postprocess_stages":
        value = [{"operation": "upscale", "parameters": value}]
    with pytest.raises(ValidationError) as caught:
        StoryboardAutomationRequest(sequence_id="seq_fixture", operation_idempotency_key="fixture-key-01", **{field: value})
    assert _safe_validation_errors(caught.value) == [{
        "loc": [], "type": f"automation_metadata_{field}_invalid",
    }]


@pytest.mark.asyncio
async def test_waiting_dependency_claim_is_fenced_until_it_goes_stale():
    from datetime import UTC, datetime, timedelta

    service, sequence_id = _service()
    automation = StoryboardAutomationService(service, postprocessor=None)
    await automation.start(
        {
            "sequence_id": sequence_id,
            "operation_idempotency_key": "claim-fence-01",
            "postprocess_enabled": False,
        }
    )

    async def waiting(*, updated_at: str) -> dict:
        state = await automation.get(sequence_id)
        previous_claim = str(state.get("claim_id") or "")
        state["stage"] = "waiting_dependency"
        state["dependency"] = "storyboard_planning"
        state["claim_id"] = "claim_holder"
        state["claim_released"] = False
        state["claim_generation"] = 4
        state["updated_at"] = updated_at
        state["generation_started"] = False
        state["planning"] = {"status": "pending"}
        state["scenes"] = []
        await automation._persist(sequence_id, state, expected_claim=previous_claim)
        return await automation.get(sequence_id)

    recent = await waiting(updated_at=datetime.now(UTC).isoformat())
    claimed, owns = await automation._claim_resume(recent)
    assert owns is False
    assert claimed["claim_id"] == recent["claim_id"]
    assert claimed["claim_generation"] == recent["claim_generation"]

    stale = await waiting(updated_at=(datetime.now(UTC) - timedelta(seconds=120)).isoformat())
    reclaimed, owns_stale = await automation._claim_resume(stale)
    assert owns_stale is True
    assert reclaimed["claim_id"] != stale["claim_id"]
    assert reclaimed["claim_generation"] == stale["claim_generation"] + 1

    winner = await automation.get(sequence_id)
    loser = dict(winner)
    loser["claim_id"] = "claim_loser_not_stored"
    loser["claim_released"] = False
    await automation._release_owned_claim(sequence_id, loser)
    still = await automation.get(sequence_id)
    assert still["claim_id"] == winner["claim_id"]
    assert still["claim_released"] is False

    await automation._release_owned_claim(sequence_id, dict(winner))
    released = await automation.get(sequence_id)
    assert released["claim_released"] is True
    assert released["claim_id"] == ""


@pytest.mark.asyncio
async def test_owned_claim_released_after_updater_conflict():
    from datetime import UTC, datetime

    from generation_studio.sequence import SequenceConflict

    service, sequence_id = _service()
    automation = StoryboardAutomationService(service, postprocessor=None)
    await automation.start(
        {
            "sequence_id": sequence_id,
            "operation_idempotency_key": "claim-release-conflict-01",
            "postprocess_enabled": False,
        }
    )
    owned = await automation.get(sequence_id)
    previous_claim = str(owned.get("claim_id") or "")
    owned["stage"] = "generating"
    owned["claim_id"] = "claim_mine"
    owned["claim_released"] = False
    owned["updated_at"] = datetime.now(UTC).isoformat()
    await automation._persist(sequence_id, owned, expected_claim=previous_claim)
    stored_before = await automation.get(sequence_id)
    assert stored_before["claim_id"] == "claim_mine"

    # updater 自身が CAS 競合を返す。未保存の state_revision / lease を
    # 呼出し元の state へ残してはいけない。
    local = dict(stored_before)
    local["stage"] = "reviewing"
    local["last_error"] = {"code": "unsaved_marker"}
    real_update = service.update
    calls = {"n": 0}

    def conflicting_update(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise SequenceConflict("simulated revision race")
        return real_update(*args, **kwargs)

    service.update = conflicting_update
    with pytest.raises(SequenceConflict):
        await automation._persist(sequence_id, local)
    assert local["state_revision"] == stored_before["state_revision"]
    assert local["claim_expires_at"] == stored_before["claim_expires_at"]

    # 自分の claim は解放されるが、未保存の local 変更は書き込まない。
    await automation._release_owned_claim(sequence_id, local)
    released = await automation.get(sequence_id)
    assert released["claim_released"] is True
    assert released["claim_id"] == ""
    assert released["claim_expires_at"] is None
    assert released["stage"] == "generating"
    assert released.get("last_error") != {"code": "unsaved_marker"}
