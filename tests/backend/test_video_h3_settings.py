"""通常Videoの申告設定とH3実行graphの一致。GPUなしの契約回帰。"""
from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole
from generation_studio.h3_execution import (
    H3ExecutionError,
    bind_h3_execution_graph,
    validate_h3_video_settings,
)
from generation_studio.storage import CasStorage
from generation_studio.video import VideoValidationError

from apps.api.main import create_app
from apps.worker.runner import StudioWorker, WorkerConfig
from tests.backend.test_video_h3_lora import AGE, fixture, selected
from tests.h3_contract.h3_graph_fixtures import h3_native_rf2va_graph, h3_native_t2va_graph


def settings():
    return {"width": 1344, "height": 768, "fps": 24, "duration_ms": 1625, "codec": "h264", "audio": {"enabled": False, "codec": "none"}}


def body_with_controls(f):
    body = selected(f, 1.0)
    body["media_settings"].update(settings())
    body["workflow_selection"]["named_parameters"] = [
        {"name": key, "value": value} for key, value in
        {"width": 1344, "height": 768, "fps": 24, "duration_ms": 1625, "audio": False, "denoise": 1.0, "seed": 7301011}.items()
    ]
    return body


@pytest.mark.parametrize("field,value,match", [
    ("width", 1279, "canvas"), ("height", 720, "canvas"),
    ("fps", 30, "24 fps"), ("duration_ms", 5000, "17k\\+5"),
    ("codec", "h265", "H.264"),
    ("audio", {"enabled": True, "codec": "opus"}, "AAC"),
    ("audio", {"enabled": True}, "AAC"),
    ("audio", {"enabled": True, "codec": "aac", "sample_rate_hz": 44100}, "decoder-owned"),
])
def test_unbound_or_resized_media_settings_fail_before_execution(field, value, match):
    media = settings()
    media[field] = value
    with pytest.raises(H3ExecutionError, match=match):
        validate_h3_video_settings(media, {})


@pytest.mark.parametrize("named,match", [
    ({"strength": 0.65}, "strength"), ({"variation": 0.2}, "variation"),
    ({"denoise": float("nan")}, "denoise"), ({"denoise": True}, "denoise"),
    ({"seed": 1.5}, "seed"), ({"width": 768}, "conflicts"),
    ({"audio": True}, "conflicts"),
])
def test_unsupported_or_conflicting_named_controls_fail(named, match):
    with pytest.raises(H3ExecutionError, match=match):
        validate_h3_video_settings(settings(), named)


def test_stage_settings_cannot_claim_unbound_native_controls():
    with pytest.raises(H3ExecutionError, match="stage"):
        validate_h3_video_settings(settings(), {}, stage_settings=[{"stage": "composition", "strength": 0.7}])
    with pytest.raises(H3ExecutionError, match="canvas"):
        validate_h3_video_settings({}, {"width": 1280, "height": 720})


@pytest.mark.parametrize("duration", [208, 917, 1625, 2333, 5167])
def test_exact_frame_grid_rounding_is_accepted(duration):
    validate_h3_video_settings({**settings(), "duration_ms": duration}, {"denoise": 1})


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_enabled", [False, True])
async def test_plan_to_graph_binds_denoise_audio_seed_and_preserves_lora_and_template(tmp_path, audio_enabled):
    f = fixture()
    body = body_with_controls(f)
    body["media_settings"]["audio"] = {"enabled": audio_enabled, "codec": "aac" if audio_enabled else "none"}
    next(item for item in body["workflow_selection"]["named_parameters"] if item["name"] == "audio")["value"] = audio_enabled
    plan = await f.store.create_plan(f.scope, body)
    preview = await f.store.preview_plan(f.scope, plan.video_plan_id)
    application = await f.store.apply_preview(f.scope, preview.video_preview_id, idempotency_key="h3-settings-apply", expected_preview_checksum=preview.preview_checksum)
    job = await f.store.run_application(f.scope, application.video_application_id, idempotency_key="h3-settings-run", proposal_checksum=application.proposal_checksum)
    replay = await f.store.run_application(f.scope, application.video_application_id, idempotency_key="h3-settings-run", proposal_checksum=application.proposal_checksum)
    assert replay.run_id == job.run_id and len(f.queue._runs) == 1
    run = await f.queue.get_run(f.scope, job.run_id)
    graph = h3_native_t2va_graph()
    original = copy.deepcopy(graph)
    async def no_assets(*args, **kwargs):
        raise AssertionError("T2VA has no inputs")
    bound = await bind_h3_execution_graph(graph, run.request_json, scope=f.scope, adapter=f.adapter, resolve_asset_bytes=no_assets)
    worker = StudioWorker(f.queue, f.adapter, CasStorage(tmp_path), f.scope.model_copy(update={"role": MembershipRole.WORKER}), WorkerConfig("settings-test"))
    bound = await worker._apply_h3_lora(bound, run.request_json["workflow_controls"])
    assert graph == original
    assert bound["6"]["inputs"]["width"] == plan.media_settings.width == 1344
    assert bound["6"]["inputs"]["height"] == plan.media_settings.height == 768
    assert bound["6"]["inputs"]["length"] == 39
    assert bound["7"]["inputs"]["noise_seed"] == 7301011
    assert bound["9"]["inputs"]["denoise"] == 1.0
    assert ("audio" in bound["14"]["inputs"]) == audio_enabled
    assert bound["14"]["inputs"]["frame_rate"] == plan.media_settings.fps
    assert bound["__studio_h3_lora"]["inputs"]["lora_name"] == AGE
    assert bound["__studio_h3_lora"]["inputs"]["strength_model"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("named", [{}, {"denoise": 1.0}])
async def test_worker_rejects_ambiguous_denoise_target_before_staging(named):
    f = fixture()
    graph = h3_native_t2va_graph()
    graph["9"]["class_type"] = "OtherScheduler"
    async def no_assets(*args, **kwargs):
        raise AssertionError("No staging for unsupported controls")
    with pytest.raises(H3ExecutionError, match="BasicScheduler"):
        await bind_h3_execution_graph(graph, {"purpose": "video_prompt", "h3_mode": "T2VA", "prompt": "Quiet garden", "media_settings": settings(), "named_inputs": named}, scope=f.scope, adapter=f.adapter, resolve_asset_bytes=no_assets)


def test_actual_rejected_shape_is_a_client_error_before_queue_or_llm():
    f = fixture()
    body = body_with_controls(f)
    body["media_settings"].update(width=1280, height=720)
    for item in body["workflow_selection"]["named_parameters"]:
        if item["name"] in {"width", "height"}:
            item["value"] = body["media_settings"][item["name"]]
    with TestClient(create_app(scope=f.scope, adapter=f.adapter, queue=f.queue, video_store=f.store)) as client:
        response = client.post("/api/v1/video/plans/manual", json=body)
    assert response.status_code == 422, response.text
    assert "1344x768" in response.text
    assert not f.queue._runs and not f.store.plans


@pytest.mark.asyncio
async def test_persisted_settings_are_rechecked_without_rewriting_the_old_plan():
    f = fixture()
    plan = await f.store.create_plan(f.scope, body_with_controls(f))
    bad_media = plan.media_settings.model_copy(update={"fps": 30})
    with pytest.raises(VideoValidationError, match="fps"):
        await f.store._validate_workflow_selection(f.scope, plan.workflow_selection, [], bad_media)
    assert plan.media_settings.fps == 24


@pytest.mark.asyncio
async def test_non_native_profile_retains_generic_controls():
    f = fixture(native=False)
    body = copy.deepcopy(f.body)
    body["workflow_selection"]["named_parameters"] = [{"name": "strength", "value": 0.65}, {"name": "denoise", "value": 0.35}]
    body["media_settings"].update(width=1280, height=720, duration_ms=5000)
    plan = await f.store.create_plan(f.scope, body)
    assert plan.named_inputs["strength"] == 0.65
    assert plan.named_inputs["denoise"] == 0.35

@pytest.mark.asyncio
async def test_natural_settings_rejection_precedes_external_llm_call():
    f = fixture()
    calls = []
    class Generator:
        async def generate_video_prompt(self, *args, **kwargs):
            calls.append(True)
            raise AssertionError("Unsupported controls must not spend an LLM request")
    f.store.prompt_generator = Generator()
    body = body_with_controls(f)
    body["mode"] = "natural"
    body["natural_request"] = "Animate the quiet garden"
    body["workflow_selection"]["named_parameters"].append({"name": "strength", "value": 0.65})
    with pytest.raises(VideoValidationError, match="strength"):
        await f.store.create_plan(f.scope, body)
    assert calls == []


def test_wide_profile_default_canvas_is_a_fixed_point_and_valid():
    from generation_studio.h3_execution import normalize_h3_canvas, normalize_h3_video_canvas

    width, height = normalize_h3_video_canvas(2560, 1080)
    assert (width, height) == normalize_h3_canvas(width, height)
    validate_h3_video_settings({**settings(), "width": width, "height": height}, {})


@pytest.mark.parametrize("denoise", [0, 0.35, 0.99, -0.1, 1.01, True, "1", float("nan"), float("inf")])
def test_native_video_rejects_every_non_full_denoise(denoise):
    with pytest.raises(H3ExecutionError, match="denoise is fixed at 1"):
        validate_h3_video_settings(settings(), {"denoise": denoise})


@pytest.mark.parametrize("mode", ["T2VA", "I2VA", "L2VA", "FL2VA", "RF2VA"])
def test_all_native_modes_reject_partial_denoise_at_http_boundary(mode):
    f = fixture()
    f.registry.register(
        f.selector.model_copy(update={"evidence": {**f.selector.evidence, "h3_mode": mode}}),
        workspace_id=f.scope.workspace_id, project_id=f.scope.project_id,
    )
    body = body_with_controls(f)
    next(item for item in body["workflow_selection"]["named_parameters"] if item["name"] == "denoise")["value"] = 0.35
    original = copy.deepcopy(body)
    with TestClient(create_app(scope=f.scope, adapter=f.adapter, queue=f.queue, video_store=f.store)) as client:
        response = client.post("/api/v1/video/plans/manual", json=body)
    assert response.status_code == 422, response.text
    assert "denoise is fixed at 1" in response.text
    assert body == original
    assert not f.queue._runs and not f.store.plans


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["T2VA", "I2VA", "L2VA", "RF2VA"])
@pytest.mark.parametrize("denoise", [0, 0.35, 0.99])
async def test_worker_rejects_persisted_partial_denoise_before_media_staging(mode, denoise):
    f = fixture()
    graph = h3_native_rf2va_graph() if mode == "RF2VA" else h3_native_t2va_graph()
    request = {"purpose": "video_prompt", "h3_mode": mode, "prompt": "Quiet garden", "named_inputs": {"denoise": denoise}, "asset_bindings": [{"role": "first_frame", "source_id": "ast_h3fixture"}]}
    original = copy.deepcopy((graph, request))
    async def no_assets(*args, **kwargs):
        raise AssertionError("不正なDenoiseではassetを読み込まない")
    with pytest.raises(H3ExecutionError, match="denoise is fixed at 1"):
        await bind_h3_execution_graph(graph, request, scope=f.scope, adapter=f.adapter, resolve_asset_bytes=no_assets)
    assert (graph, request) == original
    assert not f.adapter.staged_inputs


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["T2VA", "I2VA", "L2VA", "RF2VA"])
@pytest.mark.parametrize("named", [{}, {"denoise": 1}, {"denoise": 1.0}])
@pytest.mark.parametrize("old_denoise", [None, 0.35, 1.0])
async def test_full_schedule_is_bound_for_new_and_legacy_graphs(mode, named, old_denoise):
    f = fixture()
    graph = h3_native_rf2va_graph() if mode == "RF2VA" else h3_native_t2va_graph()
    if old_denoise is None:
        graph["9"]["inputs"].pop("denoise")
    else:
        graph["9"]["inputs"]["denoise"] = old_denoise
    bindings = [{"role": "first_frame" if mode == "I2VA" else "last_frame", "source_type": "asset", "source_id": "ast_h3fixture"}] if mode in {"I2VA", "L2VA"} else []
    request = {"purpose": "video_prompt", "h3_mode": mode, "prompt": "Quiet garden", "named_inputs": named, "asset_bindings": bindings}
    original = copy.deepcopy((graph, request))
    async def assets(*args, **kwargs):
        return b"fixture-image", "image/png"
    bound = await bind_h3_execution_graph(graph, request, scope=f.scope, adapter=f.adapter, resolve_asset_bytes=assets)
    assert bound["9"]["inputs"]["denoise"] == 1.0
    assert bound["9"]["inputs"]["steps"] == graph["9"]["inputs"]["steps"]
    assert bound["9"]["inputs"]["scheduler"] == graph["9"]["inputs"]["scheduler"]
    assert bound["8"] == graph["8"] and bound["11"] == graph["11"]
    assert (graph, request) == original


@pytest.mark.asyncio
@pytest.mark.parametrize("denoise", [None, 0.35, 1.0])
async def test_fixed_denoise_does_not_enable_unverified_fl2va(denoise):
    f = fixture()
    async def no_assets(*args, **kwargs):
        raise AssertionError("未検証modeではassetを読み込まない")
    with pytest.raises(H3ExecutionError, match="FL2VA is not verified"):
        await bind_h3_execution_graph(h3_native_t2va_graph(), {"purpose": "video_prompt", "h3_mode": "FL2VA", "prompt": "Quiet garden", "named_inputs": {"denoise": denoise}}, scope=f.scope, adapter=f.adapter, resolve_asset_bytes=no_assets)


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose,mode", [("h3_base", "T2VA"), ("h3_base", "I2VA"), ("h3_base", "FL2VA"), ("h3_reference", "RF2VA")])
async def test_direct_h3_contract_does_not_inherit_video_schedule_fix(purpose, mode):
    f = fixture()
    graph = h3_native_rf2va_graph() if purpose == "h3_reference" else h3_native_t2va_graph()
    graph["9"]["inputs"]["denoise"] = 0.42
    async def no_assets(*args, **kwargs):
        raise AssertionError("このfixtureにassetはない")
    bound = await bind_h3_execution_graph(graph, {"purpose": purpose, "h3_mode": mode, "prompt": "Quiet garden", "named_inputs": {"denoise": 0.35}}, scope=f.scope, adapter=f.adapter, resolve_asset_bytes=no_assets)
    assert bound["9"] == graph["9"]


@pytest.mark.asyncio
async def test_old_saved_plan_partial_denoise_is_rejected_without_rewriting_it():
    f = fixture()
    plan = await f.store.create_plan(f.scope, body_with_controls(f))
    params = tuple(item.model_copy(update={"value": 0.35}) if item.name == "denoise" else item for item in plan.workflow_selection.named_parameters)
    legacy = plan.workflow_selection.model_copy(update={"named_parameters": params})
    original = legacy.model_dump(mode="json")
    with pytest.raises(VideoValidationError, match="denoise is fixed at 1"):
        await f.store._validate_workflow_selection(f.scope, legacy, [], plan.media_settings)
    assert legacy.model_dump(mode="json") == original
    assert not f.queue._runs


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [True, False])
async def test_fixed_denoise_projection_preserves_profile_and_generic_defaults(native):
    f = fixture(native=native)
    f.profile["defaults"] = {"denoise": 0.35, "width": 1344}
    original = copy.deepcopy(f.profile)
    projected = (await f.store.project_profile_options(f.scope, [f.profile]))[0]
    assert f.profile == original
    assert projected["defaults"]["width"] == 1344
    assert projected["defaults"]["denoise"] == (1.0 if native else 0.35)
    if native:
        assert projected["h3_denoise_fixed"] == 1.0
    else:
        assert "h3_denoise_fixed" not in projected


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [h3_native_t2va_graph, h3_native_rf2va_graph])
async def test_postgres_profiles_publish_fixed_denoise_for_both_native_nodes(factory):
    from generation_studio.video import PostgresVideoStore

    from tests.video_contract.test_video_contract import _validate
    from tests.video_contract.test_video_registry_matrix import _registry_fixture
    f = fixture()
    registry, workflow, _, _ = _registry_fixture(f.scope)
    workflow.compiled_graph_json = factory()
    workflow.compiled_graph_json["9"]["inputs"]["denoise"] = 0.35
    original = copy.deepcopy(workflow.compiled_graph_json)
    profiles, _ = await registry.list_profiles(f.scope)
    store = PostgresVideoStore(None, f.queue, workflow_registry=registry, h3_runtime_adapter=f.adapter)
    row = (await store.project_profile_options(f.scope, profiles))[0]
    assert profiles[0]["h3_denoise_fixed"] == row["h3_denoise_fixed"] == 1.0
    assert profiles[0]["defaults"]["denoise"] == row["defaults"]["denoise"] == 1.0
    assert workflow.compiled_graph_json == original
    assert _validate("video-profile.schema.json", row) == []
    row["h3_denoise_fixed"] = 0.35
    assert _validate("video-profile.schema.json", row)
