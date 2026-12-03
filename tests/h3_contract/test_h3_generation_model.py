from __future__ import annotations

from fastapi.testclient import TestClient

from apps.api.main import _assistant_model_id, _assistant_provider_id, create_app
from generation_studio.comfy import FakeComfyAdapter, comfy_unet_model_id
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3 import H3Store
from generation_studio.llm import InMemoryPromptStore
from tests.h3_contract.test_h3_semantic_contract import _schema_errors

H3_FL2VA = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
H3_REF2VA = "minimax_h3_ref2va_pruned_nvfp4.safetensors"
H3_EROS = "10erosMaxInt8Ref2va_v10Beta.safetensors"
WAN_UNET = "wan22_high_noise.safetensors"
LTX_UNET = "ltx2_video.safetensors"
ANIMA_UNET = "animaCatTower_v01.safetensors"


def _h3_adapter(*folder_names: str, extra_live: tuple[str, ...] = ()) -> FakeComfyAdapter:
    return FakeComfyAdapter(unet_names=(*folder_names, *extra_live), h3_folder_names=folder_names)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"), role=MembershipRole.OWNER,
    )


def _job_request(scope: ScopeContext, guide_id: str, *, kind: str, key: str) -> dict:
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
        },
        "provider_id": _assistant_provider_id("fake"),
        "model_id": _assistant_model_id("fake-v1", "fake"),
        "h3_guide_revision_id": guide_id,
        "idempotency_key": key,
    }
    if kind == "h3_base":
        value["mode"] = "T2VA"
    return value


def _app(adapter: FakeComfyAdapter):
    scope = _scope()
    prompt_store = InMemoryPromptStore(
        verified_workflow_ids={"wfv_aaaaaaaaaaaa"},
        verified_profile_ids={"rpf_aaaaaaaaaaaa"},
    )
    h3_store = H3Store(
        prompt_store,
        verified_selectors={
            "wsl_aaaaaaaaaaaa": ("wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa"),
            "wsl_bbbbbbbbbbbb": ("wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa"),
        },
    )
    return scope, create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store, adapter=adapter)


def test_h3_capabilities_project_only_h3_inventory_for_base_and_reference() -> None:
    names = (H3_FL2VA, H3_REF2VA, H3_EROS)
    extra_live = (WAN_UNET, LTX_UNET, ANIMA_UNET)
    _scope_obj, app = _app(_h3_adapter(*names, extra_live=extra_live))
    with TestClient(app) as client:
        response = client.get("/api/v1/h3/capabilities")
        assert response.status_code == 200
        payload = response.json()
        assert _schema_errors("h3-capabilities.schema.json", payload) == []
        assert "D:/" not in response.text
        assert "D:\\" not in response.text
        assert payload["verified_selectors"]
        expected_ids = {comfy_unet_model_id(name) for name in names}
        for selector in payload["verified_selectors"]:
            registry = selector["control_registry"]
            assert "model" in registry["supported_controls"]
            assert {item["label"] for item in registry["model_options"]} == set(names)
            assert set(registry["model_ids"]) == expected_ids
            assert WAN_UNET not in {item["label"] for item in registry["model_options"]}
            assert LTX_UNET not in {item["label"] for item in registry["model_options"]}
            assert ANIMA_UNET not in {item["label"] for item in registry["model_options"]}
            for item in registry["model_options"]:
                assert item["id"].startswith("gmd_")
                assert not item["label"].startswith(("/", "\\"))
                assert ":" not in item["label"]


def test_h3_job_keeps_unselected_generation_model() -> None:
    scope, app = _app(_h3_adapter(H3_FL2VA))
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-model-unset")
        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 202, response.text
        assert response.json()["workflow_controls"]["generation_model_id"] is None


def test_h3_job_keeps_selected_generation_model_id() -> None:
    model_id = comfy_unet_model_id(H3_FL2VA)
    scope, app = _app(_h3_adapter(H3_FL2VA))
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-model-set")
        request["workflow_controls"]["generation_model_id"] = model_id
        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 202, response.text
        assert response.json()["workflow_controls"]["generation_model_id"] == model_id


def test_h3_job_rejects_stale_or_unknown_generation_model() -> None:
    scope, app = _app(_h3_adapter(H3_FL2VA))
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-model-stale")
        request["workflow_controls"]["generation_model_id"] = comfy_unet_model_id("deleted_model.safetensors")
        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 422


def test_h3_job_rejects_non_h3_live_unet_model() -> None:
    scope, app = _app(_h3_adapter(H3_FL2VA, extra_live=(WAN_UNET, LTX_UNET)))
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-model-wan")
        request["workflow_controls"]["generation_model_id"] = comfy_unet_model_id(WAN_UNET)
        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 422


def test_h3_capabilities_and_job_reject_search_order_collision(tmp_path) -> None:
    from pathlib import Path

    wan = Path(tmp_path) / "wan"
    h3 = Path(tmp_path) / "h3"
    wan.mkdir()
    h3.mkdir()
    (wan / "same.safetensors").write_bytes(b"wan")
    (h3 / "same.safetensors").write_bytes(b"h3")
    adapter = FakeComfyAdapter(
        unet_names=("same.safetensors",),
        h3_folder_names=("same.safetensors",),
        h3_diffusion_model_root=h3,
        diffusion_search_roots=(wan, h3),
    )
    scope, app = _app(adapter)
    with TestClient(app) as client:
        payload = client.get("/api/v1/h3/capabilities").json()
        for selector in payload["verified_selectors"]:
            assert selector["control_registry"]["model_ids"] == []
            assert selector["control_registry"]["model_options"] == []
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-model-collision")
        request["workflow_controls"]["generation_model_id"] = comfy_unet_model_id("same.safetensors")
        assert client.post("/api/v1/h3/jobs", json=request).status_code == 422


def test_h3_job_rejects_folder_only_stale_h3_model() -> None:
    scope, app = _app(FakeComfyAdapter(unet_names=(H3_FL2VA,), h3_folder_names=(H3_FL2VA, H3_EROS)))
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-model-folder-only")
        request["workflow_controls"]["generation_model_id"] = comfy_unet_model_id(H3_EROS)
        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 422
