from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import (
    BFL_IMAGE_DEFAULTS,
    ImageCatalogRegistry,
)
from generation_studio.image_semantics import ImageGenerationSemantics
from generation_studio.queue import InMemoryRunQueue
from generation_studio.scenario import SceneRunRequest, build_scene_run_request
from generation_studio.security import FakeScopeResolver
from generation_studio.sequence import _scene_request_digest
from generation_studio.sequence_postgres import PostgresSequenceService
from generation_studio.storage import CasStorage
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from apps.api.image_generation_contracts import ImageGenerationRequest
from apps.api.main import (
    ProviderCredentialUpdate,
    _validate_canonical_image_run_semantics,
    create_app,
    prepare_canonical_image_run,
)
from apps.worker.runner import StudioWorker, WorkerConfig


def _scope():
    return ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.OWNER)


def _registry(configured=True):
    return ImageCatalogRegistry(include_comfy=False, bfl_credential_configured=configured)


def _selection(registry=None):
    registry = registry or _registry()
    public = next(item for item in registry.snapshot().selections if item.provider_family == "bfl")
    return registry.resolve(public.image_model_selection_id).model_dump(mode="json")


def _plan():
    return {"schema_version": 1, "kind": "layout", "target_aspect_ratio": "16:9", "regions": [{"region_id": "flower", "operation": "create", "description": "赤い花", "target_box": {"x": 0, "y": 0, "width": 0.5, "height": 1}}]}


def _payload(**changes):
    return {"executor_kind": "remote_image", "provider_id": "bfl", "model_id": "flux-3-image", "prompt": "赤い花", "input_asset_ids": [], "accept_metered_generation": True, "generation_settings": {}, "image_selection": _selection(), **changes}


def _client():
    scope = _scope()
    queue = InMemoryRunQueue()
    registry = _registry()
    return TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope), image_catalog=registry)), queue, _selection(registry)


def test_bfl_catalog_is_exact_opaque_paid_and_fail_closed():
    registry = _registry(False)
    row = next(item for item in registry.snapshot().selections if item.provider_family == "bfl")
    assert not row.available and row.issues[0].code == "credential_missing"
    assert row.requires_metered_confirmation
    assert row.max_input_assets == row.max_reference_assets == 10
    assert row.defaults == BFL_IMAGE_DEFAULTS
    assert row.structured_capabilities.region_layout and row.structured_capabilities.region_edit
    assert row.structured_capabilities.inpaint_mode == "unsupported"
    assert not row.structured_capabilities.image_to_image
    controls = {control.control_id: control for control in row.controls}
    assert set(controls) == {"resolution", "aspect_ratio", "grounding", "safety_tolerance", "auto_mosaic_enabled"}
    assert len(controls["aspect_ratio"].options) == 15
    assert "1.5k" not in [option.option_id for option in controls["resolution"].options]
    selection = _selection()
    assert (selection["provider_id"], selection["provider_model_id"]) == ("bfl", "flux-3-image")
    for other in registry.snapshot().selections:
        if other.provider_family != "bfl":
            assert not other.structured_capabilities.region_edit
    with pytest.raises(TypeError):
        ImageCatalogRegistry(bfl_credential_configured="must-not-be-a-key")


@pytest.mark.asyncio
async def test_shared_boundary_pins_defaults_and_region_frame():
    payload = _payload(image_semantics={"region_plan": _plan()})
    result = await prepare_canonical_image_run(SimpleNamespace(), _scope(), payload)
    expected = {**BFL_IMAGE_DEFAULTS, "aspect_ratio": "16:9"}
    assert result["generation_settings"] == expected
    assert result["image_selection"]["settings"] == expected
    assert result["aspect_ratio"] == "16:9"
    assert result["accept_metered_generation"] is True
    assert result["image_semantics"] == payload["image_semantics"]
    assert not {"seed", "negative_prompt", "width", "height", "size_preset_id"}.intersection(result)


@pytest.mark.parametrize("settings", [
    {"seed": 1}, {"seed": None}, {"negative_prompt": "bad"}, {"negative_prompt": ""},
    {"width": 1024}, {"height": 1024}, {"output_format": "png"}, {"steps": 20},
    {"mask": "ast_mask_12345678"}, {"quality": "high"}, {"image_size": "1K"},
    {"version": "2026-10-01"}, {"resolution": "1.5k"}, {"resolution": "8k"},
    {"grounding": 0}, {"grounding": "false"}, {"safety_tolerance": True},
    {"safety_tolerance": 5}, {"safety_tolerance": 1.5}, {"aspect_ratio": "auto"},
])
def test_shared_boundary_rejects_unsupported_controls(settings):
    payload = _payload(generation_settings=settings)
    with pytest.raises(ValueError):
        _validate_canonical_image_run_semantics(payload, payload["image_selection"])


@pytest.mark.parametrize("changes", [
    {"accept_metered_generation": False}, {"accept_metered_generation": None},
    {"seed": 1}, {"negative_prompt": "bad"}, {"width": 1024},
    {"model_id": "flux-2-pro"}, {"provider_id": "google"},
    {"size_preset_id": "custom"},
    {"input_asset_ids": [f"ast_reference_{i:08}" for i in range(11)]},
    {"input_asset_ids": ["ast_reference_123", "ast_reference_123"]},
    {"image_semantics": {"region_plan": _plan()}, "aspect_ratio": "1:1"},
])
def test_shared_boundary_rejects_unsafe_payloads(changes):
    payload = _payload(**changes)
    with pytest.raises(ValueError):
        _validate_canonical_image_run_semantics(payload, payload["image_selection"])


def test_inherited_consent_is_not_current_consent():
    payload = _payload()
    payload.pop("accept_metered_generation")
    payload["image_selection"]["settings"] = {"accept_metered_generation": True}
    with pytest.raises(ValueError, match="confirmation"):
        _validate_canonical_image_run_semantics(payload, payload["image_selection"])


@pytest.mark.parametrize("provider,model,executor", [("openai", "gpt-image-2", "remote_image"), ("google", "gemini-3.1-flash-image", "remote_image"), ("", "", "comfy")])
def test_shared_boundary_rejects_region_on_other_providers(provider, model, executor):
    payload = _payload(provider_id=provider, model_id=model, executor_kind=executor, image_selection={}, image_semantics={"region_plan": _plan()})
    with pytest.raises(ValueError, match="does not support"):
        _validate_canonical_image_run_semantics(payload, {})


def test_api_layout_pins_default_settings_to_run(tmp_path):
    client, queue, selection = _client()
    response = client.post("/api/v1/image-generations", json={
        "prompt": "赤い花", "idempotency_key": "flux-region-defaults", "accept_metered_generation": True,
        "image_model_selection_id": selection["image_model_selection_id"], "image_semantics": {"region_plan": _plan()},
    })
    assert response.status_code == 202, response.text
    run = queue._runs[response.json()["run_id"]]
    expected = {**BFL_IMAGE_DEFAULTS, "aspect_ratio": "16:9"}
    assert run.request_json["generation_settings"] == expected
    assert run.request_json["image_selection"]["settings"] == expected
    assert run.request_json["image_semantics"] == ImageGenerationSemantics(region_plan=_plan()).model_dump(mode="json")
    assert run.request_json["accept_metered_generation"] is True
    worker_scope = ScopeContext(session_id=opaque_id("ses"), principal_id=run.principal_id, workspace_id=run.workspace_id, project_id=run.project_id, role=MembershipRole.WORKER)
    worker = StudioWorker(queue, FakeComfyAdapter(), CasStorage(tmp_path), worker_scope, WorkerConfig("bfl-manifest-test"))
    manifest = worker._manifest(run)
    assert manifest.image_selection.settings == expected
    assert manifest.image_semantics == ImageGenerationSemantics(region_plan=_plan())
    assert manifest.metered is True
    assert manifest.provider_id == "bfl" and manifest.model_id == "flux-3-image"


def test_api_auto_mosaic_is_pinned_for_postprocess_but_not_bfl_wire_settings():
    client, queue, selection = _client()
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "赤い花",
            "idempotency_key": "flux-auto-mosaic-01",
            "image_model_selection_id": selection["image_model_selection_id"],
            "generation_settings": {"auto_mosaic_enabled": True},
            "accept_metered_generation": True,
        },
    )
    assert response.status_code == 202, response.text
    run = queue._runs[response.json()["run_id"]]
    assert run.request_json["auto_mosaic_enabled"] is True
    assert "auto_mosaic_enabled" not in run.request_json["generation_settings"]
    assert "auto_mosaic_enabled" not in run.request_json["image_selection"]["settings"]


@pytest.mark.parametrize("settings", [{"seed": 3}, {"width": 1024}, {"resolution": "1.5k"}, {"safety_tolerance": 5}])
def test_api_invalid_controls_do_not_enqueue(settings):
    client, queue, selection = _client()
    response = client.post("/api/v1/image-generations", json={"prompt": "flower", "idempotency_key": "flux-invalid-control", "image_model_selection_id": selection["image_model_selection_id"], "generation_settings": settings, "accept_metered_generation": True})
    assert response.status_code == 422, response.text
    assert not queue._runs


def test_credential_status_is_boolean_and_input_is_write_only():
    client, _, _ = _client()
    response = client.get("/api/v1/settings/llm/providers")
    assert response.status_code == 200
    bfl = next(item for item in response.json()["providers"] if item["provider_id"] == "bfl")
    assert isinstance(bfl["configured"], bool)
    assert "credential" not in bfl and "api_key" not in bfl
    assert ProviderCredentialUpdate.model_json_schema()["properties"]["credential"]["writeOnly"]


def test_request_missing_region_source_is_rejected():
    region = _plan()["regions"][0]
    region.update(operation="replace", source_asset_id="ast_source_12345678", source_box=region["target_box"])
    edit = {**_plan(), "kind": "edit", "regions": [region]}
    with pytest.raises(ValidationError, match="source asset"):
        ImageGenerationRequest(prompt="replace", idempotency_key="flux-missing-source", image_semantics={"region_plan": edit})


@pytest.mark.parametrize("aspect_ratio", ["21:9", "2:1", "16:9", "3:2", "7:5", "4:3", "5:4", "1:1", "4:5", "3:4", "5:7", "2:3", "9:16", "1:2", "9:21"])
def test_all_fixed_ratios_and_four_k_are_supported(aspect_ratio):
    payload = _payload(aspect_ratio=aspect_ratio, generation_settings={"resolution": "4k", "grounding": True, "safety_tolerance": 4})
    _validate_canonical_image_run_semantics(payload, payload["image_selection"])


def test_api_missing_consent_and_wrong_scope_asset_never_enqueue():
    client, queue, selection = _client()
    base = {"prompt": "flower", "idempotency_key": "flux-no-consent-001", "image_model_selection_id": selection["image_model_selection_id"]}
    assert client.post("/api/v1/image-generations", json=base).status_code == 422
    asset = "ast_unavailable_12345678"
    region = {**_plan()["regions"][0], "operation": "replace", "source_asset_id": asset, "source_box": _plan()["regions"][0]["target_box"]}
    edit = {**_plan(), "kind": "edit", "regions": [region]}
    result = client.post("/api/v1/image-generations", json={**base, "accept_metered_generation": True, "input_asset_ids": [asset], "image_semantics": {"region_plan": edit}})
    assert result.status_code in {403, 404}, result.text
    assert not queue._runs


@pytest.mark.asyncio
async def test_sequence_enricher_keeps_canonical_execution_settings_and_semantic_replay_digest():
    scope = _scope()
    queue = InMemoryRunQueue()
    service = PostgresSequenceService(lambda: None, run_store=queue)
    create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope), image_catalog=_registry(), sequence_store=service)
    selection = _selection()
    selection["settings"] = dict(BFL_IMAGE_DEFAULTS)
    request = build_scene_run_request(
        scenario_id="scn_bfl_sequence", scene_id="scn_bfl_scene_001",
        scene={"ordinal": 1, "title": "花", "visual_prompt": "赤い花", "description": "花", "speaker": "案内役", "dialogue": "花が咲いた", "placement": "bottom"},
        image_model_selection_id=selection["image_model_selection_id"],
        resolved_selection=selection,
        generation_settings={"accept_metered_generation": True, "aspect_ratio": "16:9", "resolution": "2k"},
        image_semantics={"region_plan": _plan()},
    )
    _validate_canonical_image_run_semantics(request.to_request_dict(), request.selection.model_dump())
    result = await service.for_scope(scope)._queue_existing_run(request)
    run = queue._runs[result["run_id"]]
    expected = {**BFL_IMAGE_DEFAULTS, "aspect_ratio": "16:9", "resolution": "2k"}
    assert run.request_json["image_selection"]["settings"] == expected
    assert run.request_json["semantic_image_selection"]["settings"] == expected
    assert run.request_json["generation_settings"] == request.generation_settings
    assert run.request_json["accept_metered_generation"] is True
    fields = (set(SceneRunRequest.model_fields) - {"workflow_definition_id", "workflow_version_id"}) | {"selection"}
    restored = SceneRunRequest.model_validate({**{key: value for key, value in run.request_json.items() if key in fields}, "run_id": run.run_id})
    assert _scene_request_digest(restored) == _scene_request_digest(request)


def test_bfl_retry_requires_new_explicit_submit():
    client, queue, selection = _client()
    result = client.post("/api/v1/image-generations", json={"prompt": "flower", "idempotency_key": "flux-retry-001", "image_model_selection_id": selection["image_model_selection_id"], "accept_metered_generation": True})
    assert result.status_code == 202
    retry = client.post(f"/api/v1/jobs/{result.json()['run_id']}/retry")
    assert retry.status_code == 422
    assert len(queue._runs) == 1


@pytest.mark.parametrize("name", ["image-generation-catalog.schema.json", "image-generation-capabilities.schema.json"])
def test_public_schema_accepts_bfl_region_capabilities(name):
    root = Path(__file__).resolve().parents[2] / "packages/contracts/json-schema"
    schema = json.loads((root / name).read_text())
    Draft202012Validator.check_schema(schema)
    projection = {"$ref": "#/$defs/structuredCapabilities", "$defs": schema["$defs"]}
    Draft202012Validator(projection).validate(_selection()["structured_capabilities"])
