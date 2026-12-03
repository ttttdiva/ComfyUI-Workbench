"""通常Video UI向けH3 LoRAの独立選択とimmutable実行契約。GPU不要。"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import ComfyAdapterError, FakeComfyAdapter, comfy_lora_adapter_id
from generation_studio.domain import IdempotencyConflict, MembershipRole, ScopeContext
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from generation_studio.video import (
    InMemoryVideoStore,
    InMemoryVideoWorkflowRegistry,
    PostgresVideoStore,
    VideoH3Lora,
    VideoWorkflowSelector,
    VideoWorkflowUnavailable,
)
from pydantic import ValidationError

from apps.api.main import create_app
from apps.worker.runner import StudioWorker, WorkerConfig

AGE = "MM-H3 - Age Slider v4.safetensors"
AGE_ID = comfy_lora_adapter_id(AGE)
RUNTIME = "wad_h3_native_20260906"


def fixture(*, native=True, installed=True):
    scope = ScopeContext(principal_id="prn_h3video_test", session_id="ses_h3video_test", workspace_id="wsp_h3video_test", project_id="prj_h3video_test", role=MembershipRole.OWNER)
    adapter = FakeComfyAdapter(lora_names=(AGE,) if installed else (), h3_lora_folder_names=(AGE,) if installed else ())
    queue = InMemoryRunQueue()
    registry = InMemoryVideoWorkflowRegistry()
    selector = VideoWorkflowSelector(selector_id="wsl_h3video_test", workflow_version_id="wfv_h3video_test", render_profile_id="rpf_h3video_test", model_id="gmd_h3video_test", adapter_id=RUNTIME, verified=True, capabilities=("text_to_video",), evidence={"native_h3": native, "profile_id": "vpf_h3video_test", "supported_binding_roles": []})
    registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id)
    store = InMemoryVideoStore(queue, workflow_registry=registry, h3_runtime_adapter=adapter)
    body = {"workspace_id": scope.workspace_id, "project_id": scope.project_id, "mode": "manual", "prompt": "A quiet garden", "workflow_selection": selector.as_selection().model_dump(mode="json"), "asset_bindings": [], "media_settings": {"duration_ms": 1625, "fps": 24, "codec": "h264", "audio": {"enabled": False, "codec": "none"}, "poster": {"enabled": False, "mode": "first_frame"}}, "idempotency_key": "h3-video-plan-01"}
    profile = {"video_profile_id": "vpf_h3video_test", "workspace_id": scope.workspace_id, "project_id": scope.project_id, "workflow_selector_id": selector.selector_id, "workflow_version_id": selector.workflow_version_id, "render_profile_id": selector.render_profile_id, "label": "H3 T2VA", "generation_model_ids": [selector.model_id], "adapter_ids": [RUNTIME], "enabled": True, "verification": "verified", "native_h3": native}
    return SimpleNamespace(scope=scope, adapter=adapter, queue=queue, registry=registry, selector=selector, store=store, body=body, profile=profile)


def selected(f, strength=0.65):
    body = copy.deepcopy(f.body)
    body["workflow_selection"]["h3_lora"] = {"adapter_id": AGE_ID, "strength": strength}
    return body


@pytest.mark.parametrize("strength", [-1, 2.01, float("inf"), float("nan"), True, "1", None])
def test_lora_strength_is_finite_numeric_in_existing_worker_range(strength):
    with pytest.raises(ValidationError):
        VideoH3Lora(adapter_id=AGE_ID, strength=strength)


@pytest.mark.asyncio
async def test_profile_projection_preserves_runtime_allowlist_and_exposes_live_lora():
    f = fixture()
    row = (await f.store.project_profile_options(f.scope, [f.profile]))[0]
    assert row["adapter_ids"] == [RUNTIME]
    assert row["h3_lora_options"] == [{"id": AGE_ID, "label": AGE}]
    assert row["h3_lora_default_strength"] == 1.0
    assert row["generation_model_ids"] == [f.selector.model_id]
    assert row["generation_model_options"] == [{"id": f.selector.model_id, "label": "H3 T2VA · model 1"}]
    assert "verified" not in row["h3_lora_options"][0]
    assert "recommended_strength" not in row
    f.adapter.lora_names = ()
    assert (await f.store.project_profile_options(f.scope, [f.profile]))[0]["h3_lora_options"] == []


@pytest.mark.asyncio
async def test_slow_runtime_inventory_does_not_block_verified_profiles(monkeypatch):
    import asyncio
    import generation_studio.video as video

    f = fixture()
    monkeypatch.setattr(video, "_VIDEO_RUNTIME_OPTIONS_TIMEOUT_SECONDS", 0.05)
    async def stalled_capabilities():
        await asyncio.Event().wait()
    f.adapter.capabilities = stalled_capabilities
    row = (await f.store.project_profile_options(f.scope, [f.profile]))[0]
    assert row["verification"] == "verified"
    assert row["generation_model_ids"] == [f.selector.model_id]
    assert row["h3_lora_options"] == []


@pytest.mark.asyncio
async def test_slow_filesystem_projection_does_not_block_profile_or_event_loop(monkeypatch):
    import asyncio
    import time
    import generation_studio.comfy as comfy
    import generation_studio.video as video

    f = fixture()
    monkeypatch.setattr(video, "_VIDEO_RUNTIME_OPTIONS_TIMEOUT_SECONDS", 0.05)
    def slow_projection(*_args, **_kwargs):
        time.sleep(0.3)
        return ()
    monkeypatch.setattr(comfy, "comfy_h3_lora_options", slow_projection)
    ticks = []
    async def tick():
        await asyncio.sleep(0.02)
        ticks.append(True)
    ticker = asyncio.create_task(tick())
    row = (await f.store.project_profile_options(f.scope, [f.profile]))[0]
    await ticker
    assert ticks == [True]
    assert row["generation_model_ids"] == [f.selector.model_id]
    assert row["h3_lora_options"] == []


@pytest.mark.asyncio
async def test_turbo_catalog_pending_is_unavailable_and_shares_one_verification():
    import asyncio

    f = fixture()
    gate = asyncio.Event()
    calls = []
    class SlowVerifier:
        async def verify_h3_turbo(self, selector):
            calls.append(selector.selector_id)
            await gate.wait()
            return True
    f.store.h3_turbo_verifier = SlowVerifier()
    assert not await f.store._turbo_catalog_ready(f.scope, f.selector)
    assert not await f.store._turbo_catalog_ready(f.scope, f.selector)
    assert calls == [f.selector.selector_id]
    gate.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert await f.store._turbo_catalog_ready(f.scope, f.selector)


@pytest.mark.parametrize("change", ["foreign_scope", "foreign_profile", "foreign_render", "disabled", "unverified", "non_native"])
@pytest.mark.asyncio
async def test_lora_projection_cannot_expand_scope_or_profile(change):
    f = fixture(native=change != "non_native")
    if change == "foreign_scope":
        f.profile["project_id"] = "prj_other_scope"
    if change == "foreign_profile":
        f.profile["video_profile_id"] = "vpf_other_profile"
    if change == "foreign_render":
        f.profile["render_profile_id"] = "rpf_other_profile"
    if change == "disabled":
        f.profile["enabled"] = False
    if change == "unverified":
        f.profile["verification"] = "unverified"
    assert (await f.store.project_profile_options(f.scope, [f.profile]))[0]["h3_lora_options"] == []


@pytest.mark.parametrize("native,installed", [(False, True), (True, False)])
@pytest.mark.asyncio
async def test_selected_lora_requires_native_profile_and_live_inventory(native, installed):
    f = fixture(native=native, installed=installed)
    with pytest.raises(VideoWorkflowUnavailable):
        await f.store.create_plan(f.scope, selected(f))


@pytest.mark.asyncio
async def test_wrong_model_runtime_adapter_and_render_are_rejected():
    f = fixture()
    for field, value in [("generation_model_id", "gmd_other_model"), ("adapter_id", AGE_ID), ("render_profile_id", "rpf_other_profile")]:
        body = selected(f)
        body["workflow_selection"][field] = value
        with pytest.raises(VideoWorkflowUnavailable):
            await f.store.create_plan(f.scope, body)


@pytest.mark.parametrize("phase", ["preview", "apply", "run"])
@pytest.mark.asyncio
async def test_removed_lora_is_rechecked_at_each_mutation(phase):
    f = fixture()
    plan = await f.store.create_plan(f.scope, selected(f))
    preview = await f.store.preview_plan(f.scope, plan.video_plan_id)
    application = await f.store.apply_preview(f.scope, preview.video_preview_id, idempotency_key="h3-lora-apply-01", expected_preview_checksum=preview.preview_checksum)
    f.adapter.lora_names = ()
    with pytest.raises(VideoWorkflowUnavailable):
        if phase == "preview":
            await f.store.preview_plan(f.scope, plan.video_plan_id, idempotency_key="h3-lora-preview-new")
        elif phase == "apply":
            await f.store.apply_preview(f.scope, preview.video_preview_id, idempotency_key="h3-lora-apply-new", expected_preview_checksum=preview.preview_checksum)
        else:
            await f.store.run_application(f.scope, application.video_application_id, proposal_checksum=application.proposal_checksum, idempotency_key="h3-lora-run-new")
    assert not f.queue._runs


@pytest.mark.asyncio
async def test_selection_and_strength_are_immutable_and_idempotent():
    f = fixture()
    body = selected(f)
    plan = await f.store.create_plan(f.scope, body, idempotency_key=body["idempotency_key"])
    assert (await f.store.create_plan(f.scope, body, idempotency_key=body["idempotency_key"])).video_plan_id == plan.video_plan_id
    changed = selected(f, 0.8)
    with pytest.raises(IdempotencyConflict):
        await f.store.create_plan(f.scope, changed, idempotency_key=body["idempotency_key"])
    preview = await f.store.preview_plan(f.scope, plan.video_plan_id)
    application = await f.store.apply_preview(f.scope, preview.video_preview_id, idempotency_key="h3-lora-apply-01", expected_preview_checksum=preview.preview_checksum)
    assert application.workflow_selection.h3_lora == plan.workflow_selection.h3_lora
    job = await f.store.run_application(f.scope, application.video_application_id, proposal_checksum=application.proposal_checksum, idempotency_key="h3-lora-run-01")
    f.adapter.lora_names = ()
    replay = await f.store.run_application(f.scope, application.video_application_id, proposal_checksum=application.proposal_checksum, idempotency_key="h3-lora-run-01")
    assert replay.run_id == job.run_id and len(f.queue._runs) == 1
    with pytest.raises(IdempotencyConflict):
        await f.store.run_application(f.scope, application.video_application_id, proposal_checksum="a" * 64, idempotency_key="h3-lora-run-01")
    with pytest.raises(IdempotencyConflict):
        await f.store.run_application(f.scope, application.video_application_id, proposal_checksum=application.proposal_checksum, idempotency_key="h3-lora-run-new")


@pytest.mark.parametrize("choose_lora", [False, True])
def test_http_plan_preview_apply_run_pins_controls_for_worker(tmp_path, choose_lora):
    import asyncio

    f = fixture()
    body = selected(f) if choose_lora else f.body
    with TestClient(create_app(scope=f.scope, adapter=f.adapter, queue=f.queue, video_store=f.store)) as client:
        response = client.post("/api/v1/video/plans/manual", json=body)
        assert response.status_code == 201, response.text
        plan = response.json()
        response = client.post(f"/api/v1/video/plans/{plan['video_plan_id']}/preview", json={"idempotency_key": "h3-lora-preview-01", "expected_plan_checksum": plan["plan_checksum"]})
        assert response.status_code == 200, response.text
        preview = response.json()
        response = client.post(f"/api/v1/video/previews/{preview['video_preview_id']}/apply", json={"idempotency_key": "h3-lora-apply-01", "expected_preview_checksum": preview["preview_checksum"], "confirmed": True})
        assert response.status_code == 202, response.text
        application = response.json()
        response = client.post(f"/api/v1/video/applications/{application['video_application_id']}/run", json={"idempotency_key": "h3-lora-run-01", "proposal_checksum": application["proposal_checksum"]})
        assert response.status_code == 202, response.text
        run = asyncio.run(f.queue.get_run(f.scope, response.json()["run_id"]))
    assert run.request_json["adapter_id"] == RUNTIME
    assert run.request_json["model_id"] == f.selector.model_id
    assert ("workflow_controls" in run.request_json) == choose_lora
    worker = StudioWorker(f.queue, f.adapter, CasStorage(tmp_path), f.scope.model_copy(update={"role": MembershipRole.WORKER}), WorkerConfig("video-lora-test"))
    graph = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "fixture.safetensors"}}, "2": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}}}
    transformed = asyncio.run(worker._apply_h3_lora(graph, run.request_json.get("workflow_controls")))
    if choose_lora:
        assert transformed["__studio_h3_lora"]["inputs"]["strength_model"] == 0.65
        assert transformed["__studio_h3_lora"]["inputs"]["lora_name"] == AGE
        f.adapter.lora_names = ()
        with pytest.raises(ComfyAdapterError):
            asyncio.run(worker._apply_h3_lora(graph, run.request_json["workflow_controls"]))
    else:
        assert transformed == graph


def test_http_profiles_use_same_live_resolver_without_mutating_capability_allowlist():
    f = fixture()
    async def list_profiles(scope, **kwargs):
        return [f.profile], None
    f.registry.list_profiles = list_profiles
    store = PostgresVideoStore(None, f.queue, workflow_registry=f.registry)
    with TestClient(create_app(scope=f.scope, adapter=f.adapter, queue=f.queue, video_store=store)) as client:
        response = client.get("/api/v1/video/profiles")
    assert response.status_code == 200, response.text
    profile = response.json()["items"][0]
    assert profile["adapter_ids"] == [RUNTIME]
    assert profile["h3_lora_options"] == [{"id": AGE_ID, "label": AGE}]


@pytest.mark.asyncio
async def test_postgres_plan_json_keeps_lora_across_restart_and_exact_replay():
    """Postgres書込み/読戻し契約のsession double。実DB再起動の証拠ではない。"""
    f = fixture()
    class Session:
        row = None
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False
        async def scalar(self, query):
            return self.row
        def add(self, row):
            self.row = row
        async def commit(self):
            pass
    session = Session()
    store = PostgresVideoStore(lambda: session, f.queue, workflow_registry=f.registry, h3_runtime_adapter=f.adapter)
    body = selected(f)
    body["workflow_selection"]["h3_lora"].pop("strength")
    plan = await store.create_plan(f.scope, body, idempotency_key=body["idempotency_key"])
    assert session.row.adapter_id == RUNTIME
    assert session.row.workflow_selection_json["h3_lora"] == {"adapter_id": AGE_ID, "strength": 1.0}
    assert PostgresVideoStore._plan_from_row(session.row) == plan
    f.adapter.lora_names = ()
    restarted = PostgresVideoStore(lambda: session, f.queue, workflow_registry=f.registry, h3_runtime_adapter=f.adapter)
    assert await restarted.create_plan(f.scope, body, idempotency_key=body["idempotency_key"]) == plan
    changed = copy.deepcopy(body)
    changed["workflow_selection"]["h3_lora"]["strength"] = 0.6
    with pytest.raises(IdempotencyConflict):
        await restarted.create_plan(f.scope, changed, idempotency_key=body["idempotency_key"])
    with pytest.raises(VideoWorkflowUnavailable):
        await restarted.preview_plan(f.scope, plan.video_plan_id)


@pytest.mark.asyncio
async def test_scope_and_profile_changes_reject_previously_selected_lora():
    f = fixture()
    plan = await f.store.create_plan(f.scope, selected(f))
    from generation_studio.video import VideoNotFound
    with pytest.raises(VideoNotFound):
        await f.store.preview_plan(f.scope.model_copy(update={"project_id": "prj_other_scope"}), plan.video_plan_id)
    f.registry.register(f.selector.model_copy(update={"evidence": {"native_h3": False}}), workspace_id=f.scope.workspace_id, project_id=f.scope.project_id)
    with pytest.raises(VideoWorkflowUnavailable):
        await f.store.preview_plan(f.scope, plan.video_plan_id)


def test_lora_json_contract_rejects_unknown_fields_and_pins_default():
    from tests.video_contract.test_video_contract import _plan, _validate
    plan = _plan()
    plan["workflow_selection"]["h3_lora"] = {"adapter_id": AGE_ID, "strength": 1.0}
    assert _validate("video-plan.schema.json", plan) == []
    assert VideoH3Lora(adapter_id=AGE_ID).strength == 1.0
    plan["workflow_selection"]["h3_lora"]["model_path"] = "untrusted"
    assert _validate("video-plan.schema.json", plan)


@pytest.mark.asyncio
async def test_native_postgres_profile_projection_matches_public_json_contract():
    from tests.video_contract.test_video_contract import _validate
    from tests.video_contract.test_video_registry_matrix import _registry_fixture
    f = fixture()
    registry, workflow, profile, _capability = _registry_fixture(f.scope)
    workflow.compiled_graph_json = {"1": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"width": 768, "height": 768, "length": 39}}}
    store = PostgresVideoStore(None, f.queue, workflow_registry=registry, h3_runtime_adapter=f.adapter)
    profiles, _ = await registry.list_profiles(f.scope)
    row = (await store.project_profile_options(f.scope, profiles))[0]
    assert row["h3_lora_options"] == [{"id": AGE_ID, "label": AGE}]
    assert row["adapter_ids"] == profile.adapter_ids_json
    assert _validate("video-profile.schema.json", row) == []


@pytest.mark.asyncio
async def test_concurrent_run_confirmation_has_one_receipt_and_explicit_retry_still_works():
    import asyncio
    f = fixture()
    original_capabilities = f.adapter.capabilities
    async def interleaved_capabilities():
        await asyncio.sleep(0)
        return await original_capabilities()
    f.adapter.capabilities = interleaved_capabilities
    plan = await f.store.create_plan(f.scope, selected(f))
    preview = await f.store.preview_plan(f.scope, plan.video_plan_id)
    application = await f.store.apply_preview(f.scope, preview.video_preview_id, idempotency_key="h3-lora-apply-01", expected_preview_checksum=preview.preview_checksum)
    results = await asyncio.gather(*[
        f.store.run_application(f.scope, application.video_application_id, proposal_checksum=application.proposal_checksum, idempotency_key=key)
        for key in ["h3-lora-run-01", "h3-lora-run-01", "h3-lora-run-other"]
    ], return_exceptions=True)
    assert results[0].run_id == results[1].run_id
    assert isinstance(results[2], IdempotencyConflict)
    assert len(f.queue._runs) == 1
    await f.store.cancel_job(f.scope, results[0].video_job_id)
    retry = await f.store.retry_job(f.scope, results[0].video_job_id, idempotency_key="h3-lora-retry-01")
    assert retry.run_id != results[0].run_id and retry.retry_of_video_job_id == results[0].video_job_id
    assert len(f.queue._runs) == 2


@pytest.mark.parametrize("locked_status", ["confirmed", "rejected"])
@pytest.mark.asyncio
async def test_postgres_locked_application_rejects_a_racing_second_run_before_creation(locked_status):
    """transaction外snapshotが古くても、lock後の紐付けを正本にする。"""
    f = fixture()
    plan = await f.store.create_plan(f.scope, selected(f))
    preview = await f.store.preview_plan(f.scope, plan.video_plan_id)
    app = await f.store.apply_preview(f.scope, preview.video_preview_id, idempotency_key="h3-lora-apply-01", expected_preview_checksum=preview.preview_checksum)
    from generation_studio.models import VideoApplicationRecord, VideoJobRecord
    class Session:
        added = False
        locked = False
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False
        async def scalar(self, query):
            entity = query.column_descriptions[0]["entity"]
            if entity is VideoJobRecord:
                return None
            assert entity is VideoApplicationRecord
            assert query._for_update_arg is not None
            self.locked = True
            return SimpleNamespace(status=locked_status, run_id="run_prior_submission" if locked_status == "confirmed" else None, job_id="vjob_prior_submission" if locked_status == "confirmed" else None)
        def add(self, row):
            self.added = True
    session = Session()
    store = PostgresVideoStore(lambda: session, f.queue, workflow_registry=f.registry, h3_runtime_adapter=f.adapter)
    async def get_plan(scope, plan_id):
        return plan
    async def get_app(scope, app_id):
        return app
    store.get_plan = get_plan
    store.get_application = get_app
    from generation_studio.video import VideoValidationError
    expected_error = IdempotencyConflict if locked_status == "confirmed" else VideoValidationError
    with pytest.raises(expected_error):
        await store.run_application(f.scope, app.video_application_id, proposal_checksum=app.proposal_checksum, idempotency_key="h3-lora-racing-run")
    assert session.locked and not session.added
    assert not f.queue._runs


def test_legacy_saved_selection_serialization_keeps_checksums_and_has_no_null_lora():
    from generation_studio.domain import body_digest
    from generation_studio.video import VideoWorkflowSelection

    from tests.video_contract.test_video_contract import _plan
    legacy = _plan()
    selection = legacy["workflow_selection"]
    assert "h3_lora" not in selection
    typed = VideoWorkflowSelection.model_validate(selection)
    assert typed.h3_lora is None
    assert typed.model_dump(mode="json") == selection
    assert body_digest(typed.model_dump(mode="json")) == body_digest(selection)
    hydrated = PostgresVideoStore._plan_from_row(SimpleNamespace(plan_json=legacy))
    assert hydrated.workflow_selection.model_dump(mode="json") == selection
    assert hydrated.plan_checksum == legacy["plan_checksum"]
    assert "h3_lora" not in hydrated.model_dump(mode="json")["workflow_selection"]


@pytest.mark.asyncio
async def test_explicit_null_lora_and_legacy_omission_have_same_plan_checksum():
    f = fixture()
    assert "h3_lora" not in f.body["workflow_selection"]
    original = await f.store.create_plan(f.scope, f.body, idempotency_key=f.body["idempotency_key"])
    # 変更前video.pyの_coerce_planで計算した固定fixtureのchecksum。
    assert original.plan_checksum == "9464d0d65cf0c24eb15763f47ac4df951c7a457c8565b9474f018d25ed2721fa"
    replay_body = copy.deepcopy(f.body)
    replay_body["workflow_selection"]["h3_lora"] = None
    replay = await f.store.create_plan(f.scope, replay_body, idempotency_key=f.body["idempotency_key"])
    assert replay == original
    assert "h3_lora" not in replay.workflow_selection.model_dump(mode="json")


@pytest.mark.asyncio
async def test_legacy_postgres_request_digest_replays_after_restart_without_new_lora_field():
    from generation_studio.domain import body_digest
    f = fixture(installed=False)
    plan = await f.store.create_plan(f.scope, f.body, idempotency_key=f.body["idempotency_key"])
    request = {key: value for key, value in f.body.items() if key != "idempotency_key"}
    row = SimpleNamespace(request_digest=body_digest(request), plan_json=plan.model_dump(mode="json"))
    assert "h3_lora" not in row.plan_json["workflow_selection"]
    class Session:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False
        async def scalar(self, query):
            return row
    store = PostgresVideoStore(Session, f.queue, workflow_registry=f.registry)
    for request_body in [f.body, {**f.body, "workflow_selection": {**f.body["workflow_selection"], "h3_lora": None}}]:
        replay = await store.create_plan(f.scope, request_body, idempotency_key=f.body["idempotency_key"])
        assert replay == plan
