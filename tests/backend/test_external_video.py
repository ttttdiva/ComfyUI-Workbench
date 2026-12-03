"""動画専用HTTPでCAS pin、固定workflow、二重投入防止、取消を確認する。"""

import asyncio
import copy
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from generation_studio.domain import IdempotencyConflict, ScopeViolation
from generation_studio.storage import CasStorage
from generation_studio.video import VideoWorkflowSelector

from apps.api.external_video import create_external_video_router, digest
from tests.backend.test_external_image_operations import asset
from tests.backend.test_video_h3_lora import fixture


@pytest.fixture
def api(tmp_path):
    f = fixture()
    storage = CasStorage(tmp_path)
    source = asyncio.run(asset(f.queue, storage, f.scope, width=768, height=768))
    selector = VideoWorkflowSelector(
        **{
            **f.selector.model_dump(),
            "capabilities": ("image_to_video",),
            "evidence": {
                "native_h3": True,
                "h3_mode": "I2VA",
                "supported_binding_roles": ["first_frame"],
                "workflow_hash": "a" * 64,
                "compiled_graph_hash": "b" * 64,
            },
        }
    )
    f.registry.register(selector, workspace_id=f.scope.workspace_id, project_id=f.scope.project_id)

    async def metadata(current, bindings):
        return {source.asset_id: {"checksum": source.checksum, "mime_type": "image/png"}}

    f.store.asset_metadata_resolver = metadata
    pin = {
        "workflow_selector_id": selector.selector_id,
        "workflow_version_id": selector.workflow_version_id,
        "render_profile_id": selector.render_profile_id,
        "generation_model_id": selector.model_id,
        "adapter_id": selector.adapter_id,
        "workflow_hash": "a" * 64,
        "compiled_graph_hash": "b" * 64,
    }
    grant = SimpleNamespace(
        contract_version="cinegraph-workbench-session/3",
        principal_id=f.scope.principal_id,
        connection_id="cnx_synthetic_video",
        video_pins={selector.selector_id: pin},
    )
    state = SimpleNamespace(video_store=f.store, run_store=f.queue, storage=storage)

    def current(request: Request):
        request.state.companion_grant = grant
        return f.scope

    app = FastAPI()

    @app.exception_handler(ScopeViolation)
    async def scope_error(request, error):
        from fastapi.responses import JSONResponse

        return JSONResponse({"error": "outside scope"}, status_code=403)

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        from fastapi.responses import JSONResponse

        return JSONResponse({"error": "invalid operation"}, status_code=422)

    @app.exception_handler(IdempotencyConflict)
    async def conflict(request, error):
        from fastapi.responses import JSONResponse

        return JSONResponse({"error": "idempotency conflict"}, status_code=409)

    app.include_router(create_external_video_router(lambda: state, current))
    payload = {
        "pin": pin,
        "operation": {
            "input_asset_ids": [source.asset_id],
            "reference_frames": [
                {
                    "input_asset_id": source.asset_id,
                    "role": "source",
                    "provenance": {
                        "project_id": "cinegraph-video",
                        "asset_version_id": "original-frame",
                        "checksum": source.checksum,
                        "source_frame": 12,
                        "fps_num": 24,
                        "fps_den": 1,
                    },
                }
            ],
            "width": 768,
            "height": 768,
            "seed": 12345,
            "temporal": {
                "kind": "range",
                "start_frame": 12,
                "end_frame": 48,
                "fps_num": 24,
                "fps_den": 1,
            },
        },
        "prompt": "[Shot 1] A blue sphere slowly turns in a quiet room.",
        "idempotency_key": "cinegraph:synthetic-video",
        "correlation_id": "synthetic-video",
    }
    return SimpleNamespace(client=TestClient(app), payload=payload, queue=f.queue, grant=grant,
                           fixture=f, selector=selector, source=source)


def test_preflight_never_enqueues_and_confirms_native_frame_grid(api):
    result = api.client.post("/api/v1/external/video-generations/preflight", json=api.payload)
    assert result.status_code == 200, result.text
    assert result.json()["generated_frames"] == 39
    assert result.json()["media_settings"]["duration_ms"] == 1625
    assert len(api.queue._runs) == 0


def test_saved_refmod_contract_preserves_legacy_serialization():
    from pydantic import ValidationError
    from apps.api.external_video import FeiHouOperation

    pin = {"refmod_id": "h3mod_" + "a" * 32, "revision": 1,
           "sha256": "b" * 64, "source_checksum": "c" * 64}
    assert "saved_refmod" not in FeiHouOperation().model_dump(mode="json")
    assert FeiHouOperation(saved_refmod=pin).model_dump(mode="json")["saved_refmod"] == pin
    for invalid in ({**pin, "path": "secret"}, {**pin, "revision": 0}, {**pin, "sha256": "wrong"}):
        with pytest.raises(ValidationError):
            FeiHouOperation(saved_refmod=invalid)
    with pytest.raises(ValidationError):
        FeiHouOperation(model="v0.6-bf16", saved_refmod=pin)
    with pytest.raises(ValidationError):
        FeiHouOperation(inline_refmod=True, saved_refmod=pin)


def test_saved_refmod_preflight_resolves_explicit_share_without_exposing_source(api, monkeypatch):
    from generation_studio.h3_production import ProductionError
    pin = {"refmod_id": "h3mod_" + "a" * 32, "revision": 1,
           "sha256": "b" * 64, "source_checksum": "c" * 64}
    seen = []
    async def shared(scope, received, connection):
        seen.append((scope, received, connection))
        if received["sha256"] != pin["sha256"]:
            raise ProductionError("not_found", "not shared", 404)
        return {"source_asset_id": "ast_private_source", "runtime_logical_name": "private.safetensors"}
    api.fixture.store.saved_refmod_service = SimpleNamespace(shared_video_refmod=shared)
    async def controls(selector, selection):
        assert selection["saved_refmod"] == pin
    monkeypatch.setattr(api.fixture.store, "_validate_selection_controls", controls)
    selector = api.selector.model_copy(update={"evidence": {
        "feihou": True, "feihou_model": "v0.6-int8-convrot-v2", "supported_binding_roles": [],
        "workflow_hash": "a" * 64, "compiled_graph_hash": "b" * 64,
    }})
    api.fixture.registry.register(selector, workspace_id=api.fixture.scope.workspace_id,
                                  project_id=api.fixture.scope.project_id)
    operation = api.payload["operation"]
    operation.update(input_asset_ids=[], reference_frames=[], feihou={"saved_refmod": pin})
    operation["temporal"].update(start_frame=0, end_frame=288)
    result = api.client.post("/api/v1/external/video-generations/preflight", json=api.payload)
    assert result.status_code == 200, result.text
    assert seen == [(api.fixture.scope, pin, api.grant.connection_id)]
    assert "ast_private_source" not in result.text and "private.safetensors" not in result.text
    assert result.json()["operation"]["feihou"]["saved_refmod"] == pin
    operation["feihou"]["saved_refmod"] = {**pin, "sha256": "d" * 64}
    assert api.client.post("/api/v1/external/video-generations/preflight", json=api.payload).status_code == 409
    assert not api.queue._runs


def test_share_route_requires_active_connection_and_returns_safe_handoff(api):
    from apps.api.h3_production_routes import create_h3_production_router
    from generation_studio.security import AuthenticationError

    pin = {"refmod_id": "h3mod_" + "a" * 32, "revision": 1,
           "sha256": "b" * 64, "source_checksum": "c" * 64}
    called = []
    async def active(scope, connection):
        assert scope == api.fixture.scope
        if connection != "cnx_synthetic_video":
            raise AuthenticationError("rejected")
    async def share(scope, received, connection):
        called.append((scope, received, connection))
        return {**received, "connection_id": connection, "variant": "full", "label": "sample"}
    async def connections(scope):
        return [SimpleNamespace(connection_id="cnx_synthetic_video", video_pins={"one": api.payload["pin"]})]
    async def selector(scope, *args, **kwargs):
        return api.selector.model_copy(update={"evidence": {"feihou": True,
            "feihou_model": "v0.6-int8-convrot-v2", "workflow_hash": "a" * 64, "compiled_graph_hash": "b" * 64}})
    state = SimpleNamespace(
        companion_sessions=SimpleNamespace(active_video_connection_for_scope=active, video_connections_for_scope=connections),
        video_store=SimpleNamespace(workflow_registry=SimpleNamespace(resolve_video_selector=selector)),
        workflow_registry=SimpleNamespace(),
        preset_store=None,
    )
    app = FastAPI()
    app.include_router(create_h3_production_router(state=state, scope_dependency=lambda: api.fixture.scope,
                                                   service=SimpleNamespace(share_saved_video_refmod=share)))
    client = TestClient(app)
    path = "/api/v1/h3-productions/refmods/share"
    payload = {"connection_id": "cnx_synthetic_video", "saved_refmod": pin}
    result = client.post(path, json=payload)
    assert result.status_code == 200, result.text
    assert result.json() == {**pin, "connection_id": payload["connection_id"], "variant": "full", "label": "sample"}
    assert len(called) == 1
    payload["connection_id"] = "cnx_other_connection"
    assert client.post(path, json=payload).status_code == 409
    assert len(called) == 1
    del payload["connection_id"]
    assert client.post(path, json=payload).status_code == 200
    assert client.get("/api/v1/h3-productions/refmods/share-connections").json()["connections"][0]["connection_id"] == "cnx_synthetic_video"


def test_feihou_is_explicitly_unavailable_without_enqueue(api):
    operation = api.payload["operation"]
    operation["input_asset_ids"] = []
    operation["reference_frames"] = []
    operation["temporal"]["start_frame"] = 0
    operation["temporal"]["end_frame"] = 288
    operation["feihou"] = {"references": [{"asset_id": "ast_reference01", "checksum": "a" * 64,
                                             "media": "image", "role": "character"}]}
    for path in ("/preflight", ""):
        result = api.client.post("/api/v1/external/video-generations" + path, json=api.payload)
        assert result.status_code == 409
        assert result.json()["detail"] == "pinned video workflow is unavailable or changed"
    assert len(api.queue._runs) == 0


def test_feihou_rejects_mixed_keyframe_and_reference_modes(api):
    operation = api.payload["operation"]
    operation["input_asset_ids"] = []
    operation["reference_frames"] = []
    operation["temporal"]["start_frame"] = 0
    operation["feihou"] = {"references": [
        {"asset_id": "ast_reference01", "checksum": "a" * 64, "media": "image", "role": "first_frame"},
        {"asset_id": "ast_reference02", "checksum": "b" * 64, "media": "image", "role": "character"},
    ]}
    result = api.client.post("/api/v1/external/video-generations/preflight", json=api.payload)
    assert result.status_code == 422
    assert len(api.queue._runs) == 0


def test_feihou_preflight_requires_verified_model_and_checks_reference_pin(api, monkeypatch):
    from apps.api import external_video
    from fastapi import HTTPException
    captured = []
    available = False
    async def live_controls(selector, selection):
        if not available and any(p["name"] == "inline_refmod" for p in selection["named_parameters"]):
            raise HTTPException(409, "inline RefMod unavailable")
    monkeypatch.setattr(api.fixture.store, "_validate_selection_controls", live_controls)
    original = external_video._validate_selector_capability
    def capture(selector, body):
        captured.append(body)
        return original(selector, body)
    monkeypatch.setattr(external_video, "_validate_selector_capability", capture)
    selector = api.selector.model_copy(update={"evidence": {
        "feihou": True, "feihou_model": "v0.6-int8-convrot-v2",
        "supported_binding_roles": [{"role": "reference_picture_1", "media": "image"}],
        "workflow_hash": "a" * 64, "compiled_graph_hash": "b" * 64,
    }})
    api.fixture.registry.register(selector, workspace_id=api.fixture.scope.workspace_id,
                                  project_id=api.fixture.scope.project_id)
    operation = api.payload["operation"]
    operation["input_asset_ids"] = []
    operation["reference_frames"] = []
    operation["temporal"]["start_frame"] = 0
    operation["temporal"]["end_frame"] = 288
    operation["feihou"] = {"references": [{"asset_id": api.source.asset_id,
        "checksum": api.source.checksum, "media": "image", "role": "character"}]}
    response = api.client.post("/api/v1/external/video-generations/preflight", json=api.payload)
    assert response.status_code == 200, response.text
    assert response.json()["generated_frames"] >= 288
    assert response.json()["recipe_digest"] == digest({"pin": api.payload["pin"],
        "operation": response.json()["operation"], "prompt": api.payload["prompt"]})
    assert "inline_refmod" not in response.json()["operation"]["feihou"]
    operation["feihou"]["inline_refmod"] = False
    assert api.client.post("/api/v1/external/video-generations/preflight", json=api.payload).json()["recipe_digest"] == response.json()["recipe_digest"]
    operation["feihou"]["inline_refmod"] = True
    assert api.client.post("/api/v1/external/video-generations/preflight", json=api.payload).status_code == 409
    available = True
    enabled = api.client.post("/api/v1/external/video-generations/preflight", json=api.payload)
    assert enabled.status_code == 200, enabled.text
    assert enabled.json()["operation"]["feihou"]["inline_refmod"] is True
    assert {p["name"]: p["value"] for p in captured[-1]["workflow_selection"]["named_parameters"]}["inline_refmod"] is True
    operation["feihou"]["references"][0]["checksum"] = "c" * 64
    assert api.client.post("/api/v1/external/video-generations/preflight", json=api.payload).status_code == 409
    assert len(api.queue._runs) == 0


@pytest.mark.parametrize("change", ["interval", "projection", "duration", "audio_only", "refmod", "inline_empty", "inline_bf16", "inline_keyframe", "inline_string"])
def test_feihou_rejects_unexecutable_operations(api, change):
    operation = api.payload["operation"]
    operation.update(input_asset_ids=[], reference_frames=[], feihou={"references": []})
    operation["temporal"].update(start_frame=0, end_frame=288)
    if change == "interval":
        operation["temporal"]["start_frame"] = 1
    elif change == "projection":
        operation["projection"] = {"schema_version": "cinegraph-video-correction/1",
            "owner": "cinegraph", "tracking": "motion", "boundary": True, "transition": True}
    elif change == "duration":
        operation["temporal"]["end_frame"] = 720
    elif change.startswith("inline_"):
        operation["feihou"]["inline_refmod"] = "true" if change == "inline_string" else True
        if change != "inline_empty":
            operation["feihou"]["references"] = [{"asset_id": "ast_reference01", "checksum": "a" * 64,
                "media": "image", "role": "first_frame" if change == "inline_keyframe" else "character"}]
        if change == "inline_bf16":
            operation["feihou"]["model"] = "v0.6-bf16"
    else:
        operation["feihou"]["references"] = [{"asset_id": "ast_reference01", "checksum": "a" * 64,
            "media": "audio" if change == "audio_only" else "image",
            "role": "reference_audio" if change == "audio_only" else "refmod"}]
    assert api.client.post("/api/v1/external/video-generations/preflight", json=api.payload).status_code == 422
    assert len(api.queue._runs) == 0


def test_pair_entropy_preserves_legacy_and_pins_both_models():
    path = Path(__file__).resolve().parents[2] / "scripts" / "pair-cinegraph-video.py"
    spec = importlib.util.spec_from_file_location("pair_cinegraph_video", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = ("url", "connection_id", "workspace_id", "project_id", "preset_id",
             "preset_revision_id", "image_contract_sha", "session_contract")
    config = {name: name for name in names}
    legacy = hashlib.sha256("\n".join(names).encode()).digest()
    assert module.entropy(config) == legacy
    pin_a = {key: "a-" + key for key in module.PIN_KEYS}
    pin_b = {key: "b-" + key for key in module.PIN_KEYS}
    config["feihou_video_pins"] = {"v0.6-int8-convrot-v2": pin_b, "v0.6-bf16": pin_a}
    values = [*names, "v0.6-bf16", *(pin_a[k] for k in module.PIN_KEYS),
              "v0.6-int8-convrot-v2", *(pin_b[k] for k in module.PIN_KEYS)]
    assert module.entropy(config) == hashlib.sha256("\n".join(values).encode()).digest()


def test_projection_contract_is_pinned_across_preflight_submit_and_replay(api):
    policy = {
        "schema_version": "cinegraph-video-correction/1",
        "owner": "cinegraph",
        "tracking": "motion",
        "boundary": True,
        "transition": True,
    }
    api.payload["operation"]["projection"] = policy
    preflight = api.client.post("/api/v1/external/video-generations/preflight", json=api.payload)
    assert preflight.status_code == 200, preflight.text
    assert preflight.json()["operation"]["projection"] == policy
    first = api.client.post("/api/v1/external/video-generations", json=api.payload)
    assert first.status_code == 202, first.text
    path = "/api/v1/external/video-generations/" + first.json()["video_job_id"]
    assert api.client.get(path).json()["operation"]["projection"] == policy
    api.payload["operation"]["projection"]["tracking"] = "fixed"
    assert (
        api.client.post("/api/v1/external/video-generations", json=api.payload).status_code == 409
    )
    assert len(api.queue._runs) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", "unknown/2"),
        ("owner", "workbench"),
        ("tracking", "unchecked"),
        ("boundary", "true"),
    ],
)
def test_unknown_projection_is_rejected_before_enqueue(api, field, value):
    policy = {
        "schema_version": "cinegraph-video-correction/1",
        "owner": "cinegraph",
        "tracking": "motion",
        "boundary": True,
        "transition": True,
    }
    policy[field] = value
    api.payload["operation"]["projection"] = policy
    assert (
        api.client.post("/api/v1/external/video-generations", json=api.payload).status_code == 422
    )
    assert len(api.queue._runs) == 0


def test_submit_replay_observe_cancel_keep_one_run(api):
    first = api.client.post("/api/v1/external/video-generations", json=api.payload)
    assert first.status_code == 202, first.text
    second = api.client.post("/api/v1/external/video-generations", json=api.payload)
    assert second.status_code == 202, second.text
    assert first.json()["video_job_id"] == second.json()["video_job_id"]
    assert len(api.queue._runs) == 1
    changed = copy.deepcopy(api.payload)
    changed["prompt"] = "Different motion with the same submission key"
    assert api.client.post("/api/v1/external/video-generations", json=changed).status_code == 409
    assert len(api.queue._runs) == 1
    path = "/api/v1/external/video-generations/" + first.json()["video_job_id"]
    assert api.client.get(path).json()["operation"]["temporal"]["start_frame"] == 12
    cancelled = api.client.post(path + "/cancel", json={})
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["status"] == "cancelled"
    assert api.client.post(path + "/cancel", json={}).json()["status"] == "cancelled"
    api.grant.connection_id = "cnx_other_connection"
    assert api.client.get(path).status_code == 403


@pytest.mark.parametrize("change", ["pin", "fps", "frame", "count", "bbox", "checksum"])
def test_invalid_inputs_never_enqueue(api, change):
    body = copy.deepcopy(api.payload)
    if change == "pin":
        body["pin"]["generation_model_id"] = "gmd_other_model"
    if change == "fps":
        body["operation"]["temporal"]["fps_num"] = 30
    if change == "frame":
        body["operation"]["temporal"]["end_frame"] = 13
    if change == "count":
        body["operation"]["batch_size"] = 2
    if change == "checksum":
        body["operation"]["reference_frames"][0]["provenance"]["checksum"] = "c" * 64
    if change == "bbox":
        body["operation"]["spatial"] = {
            "kind": "bbox",
            "reference_input_asset_id": body["operation"]["input_asset_ids"][0],
            "coordinate_space": "source_pixels",
            "x": 760,
            "y": 0,
            "width": 30,
            "height": 30,
        }
    result = api.client.post("/api/v1/external/video-generations/preflight", json=body)
    assert result.status_code >= 400
    assert len(api.queue._runs) == 0
