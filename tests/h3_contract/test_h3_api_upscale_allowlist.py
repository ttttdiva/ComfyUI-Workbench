from __future__ import annotations

import asyncio
from dataclasses import replace

from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.comfy import (
    ComfyCapabilities,
    FakeComfyAdapter,
    MMH3UpscaleAttestation,
    MMH3_COMFY_CORE_GIT_COMMIT,
    MMH3_UPSCALE_CERTIFIED_PROFILE,
    MMH3_UPSCALE_MODEL_NAME,
    MMH3_UPSCALE_MODEL_SHA256,
    MMH3_UPSCALE_MODEL_SIZE,
    MMH3_UPSCALE_NODE_GIT_COMMIT,
    MMH3_UPSCALE_REQUIRED_INPUTS,
)
from generation_studio.h3 import H3Store
from generation_studio.llm import InMemoryPromptStore
from tests.h3_contract.test_h3_http_e2e import _job_request, _schema_errors, _scope, _worker_scope


class _ReadyMMH3Adapter(FakeComfyAdapter):
    """Fake adapter exposing the complete server-side MMH3 object-info contract."""

    runtime_enabled = True

    async def capabilities(self) -> ComfyCapabilities:
        if not self.runtime_enabled:
            return ComfyCapabilities(
                server_version="0.33.0",
                object_info_hash="mmh3-object-info-unavailable",
                available=False,
            )
        return ComfyCapabilities(
            server_version="0.33.0",
            object_info_hash="mmh3-object-info",
            node_classes=tuple(MMH3_UPSCALE_REQUIRED_INPUTS),
            available=True,
            node_inputs={
                class_name: tuple(sorted(inputs))
                for class_name, inputs in MMH3_UPSCALE_REQUIRED_INPUTS.items()
            },
            node_input_enums={
                "MMH3LatentUpscaleWithModelParams": {
                    "model_name": (MMH3_UPSCALE_MODEL_NAME,),
                },
            },
            mmh3_attestation=MMH3UpscaleAttestation(
                node_git_commit=MMH3_UPSCALE_NODE_GIT_COMMIT,
                comfy_core_git_commit=MMH3_COMFY_CORE_GIT_COMMIT,
                model_sha256=MMH3_UPSCALE_MODEL_SHA256,
                model_size=MMH3_UPSCALE_MODEL_SIZE,
                quality_certified=True,
                quality_profile=MMH3_UPSCALE_CERTIFIED_PROFILE,
            ),
        )


def _h3_app(*, adapter: FakeComfyAdapter):
    scope = _scope()
    prompt_store = InMemoryPromptStore(
        verified_workflow_ids={"wfv_aaaaaaaaaaaa"},
        verified_profile_ids={"rpf_aaaaaaaaaaaa"},
    )
    h3_store = H3Store(
        prompt_store,
        verified_selectors={
            "wsl_aaaaaaaaaaaa": ("wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa"),
        },
    )
    return scope, create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store, adapter=adapter)


def test_h3_capabilities_advertise_upscale_only_with_live_mmh3_contract() -> None:
    _, ready_app = _h3_app(adapter=_ReadyMMH3Adapter())
    with TestClient(ready_app) as client:
        response = client.get("/api/v1/h3/capabilities")
        payload = response.json()
        assert _schema_errors("h3-capabilities.schema.json", payload) == []
        selectors = payload["verified_selectors"]
        assert "h3_upscale" in selectors[0]["control_registry"]["supported_controls"]

    _, unavailable_app = _h3_app(adapter=FakeComfyAdapter())
    with TestClient(unavailable_app) as client:
        selectors = client.get("/api/v1/h3/capabilities").json()["verified_selectors"]
        assert "h3_upscale" not in selectors[0]["control_registry"]["supported_controls"]


def test_h3_capabilities_require_certified_assets_and_quality_marker() -> None:
    class _SchemaOnlyAdapter(_ReadyMMH3Adapter):
        async def capabilities(self) -> ComfyCapabilities:
            return replace(await super().capabilities(), mmh3_attestation=None)

    _, app = _h3_app(adapter=_SchemaOnlyAdapter())
    with TestClient(app) as client:
        selectors = client.get("/api/v1/h3/capabilities").json()["verified_selectors"]
        assert "h3_upscale" not in selectors[0]["control_registry"]["supported_controls"]


def test_h3_capabilities_project_canonical_production_native_contract_key() -> None:
    _, app = _h3_app(adapter=_ReadyMMH3Adapter())

    class _ProductionSelectorCore:
        async def list_verified_h3_selectors(self, scope):
            del scope
            return [
                {
                    "workflow_selector_id": "wsl_aaaaaaaaaaaa",
                    "workflow_version_id": "wfv_aaaaaaaaaaaa",
                    "render_profile_id": "rpf_aaaaaaaaaaaa",
                    "supported_purposes": ["h3_base"],
                    "native_graph_contract": "generation_studio.h3.native.v1",
                    "control_registry": {"supported_controls": []},
                }
            ]

    app.state.studio.core_store = _ProductionSelectorCore()
    with TestClient(app) as client:
        selectors = client.get("/api/v1/h3/capabilities").json()["verified_selectors"]
        assert "h3_upscale" in selectors[0]["control_registry"]["supported_controls"]


def test_h3_reference_only_selector_does_not_advertise_v2_upscale() -> None:
    _, app = _h3_app(adapter=_ReadyMMH3Adapter())

    class _ReferenceOnlyCore:
        async def list_verified_h3_selectors(self, scope):
            del scope
            return [
                {
                    "workflow_selector_id": "wsl_aaaaaaaaaaaa",
                    "workflow_version_id": "wfv_aaaaaaaaaaaa",
                    "render_profile_id": "rpf_aaaaaaaaaaaa",
                    "supported_purposes": ["h3_reference"],
                    "native_graph_contract": "generation_studio.h3.native.v1",
                    "control_registry": {"supported_controls": []},
                }
            ]

    app.state.studio.core_store = _ReferenceOnlyCore()
    with TestClient(app) as client:
        selectors = client.get("/api/v1/h3/capabilities").json()["verified_selectors"]
        assert "h3_upscale" not in selectors[0]["control_registry"]["supported_controls"]


def test_h3_job_rejects_upscale_intent_when_live_runtime_is_unavailable() -> None:
    scope, app = _h3_app(adapter=FakeComfyAdapter())
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        request = _job_request(
            scope,
            guide["h3_guide_revision_id"],
            kind="h3_base",
            key="h3-upscale-runtime-off",
        )
        request["workflow_controls"]["h3_upscale"] = {"enabled": True}
        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 409


def test_h3_job_rejects_uncertified_v2_mode_before_persistence() -> None:
    scope, app = _h3_app(adapter=_ReadyMMH3Adapter())
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        request = _job_request(
            scope,
            guide["h3_guide_revision_id"],
            kind="h3_base",
            key="h3-upscale-unsupported-mode",
        )
        request["mode"] = "FL2VA"
        request["workflow_controls"]["h3_upscale"] = {"enabled": True}
        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 409


def test_h3_reference_upscale_is_rejected_before_persistence() -> None:
    scope, app = _h3_app(adapter=_ReadyMMH3Adapter())
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "reference")
        request = _job_request(
            scope,
            guide["h3_guide_revision_id"],
            kind="h3_reference",
            key="h3-upscale-reference-rejected",
        )
        request["workflow_controls"]["h3_upscale"] = {"enabled": True}
        response = client.post("/api/v1/h3/jobs", json=request)
        assert response.status_code == 409


def test_h3_apply_and_confirm_repeat_selector_and_runtime_gates() -> None:
    adapter = _ReadyMMH3Adapter()
    scope, app = _h3_app(adapter=adapter)
    h3_store = app.state.studio.h3_store
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        request = _job_request(scope, guide["h3_guide_revision_id"], kind="h3_base", key="h3-upscale-lifecycle")
        request["workflow_controls"]["h3_upscale"] = {"enabled": True}
        created = client.post("/api/v1/h3/jobs", json=request)
        assert created.status_code == 202, created.text
        job = created.json()
        asyncio.run(h3_store.process_job(_worker_scope(scope), job["h3_job_id"]))
        preview = client.post(
            f"/api/v1/h3/plans/{job['h3_plan_id']}/preview",
            json={"idempotency_key": "h3-upscale-preview"},
        ).json()
        validated = client.post(
            f"/api/v1/h3/previews/{preview['h3_preview_id']}/validate",
            json={"idempotency_key": "h3-upscale-validate"},
        )
        assert validated.status_code == 200, validated.text
        revision = client.get("/api/v1/h3/history", params={"plan_id": job["h3_plan_id"]}).json()["items"][-1]

        unsupported = client.post(
            f"/api/v1/h3/revisions/{revision['h3_revision_id']}/apply",
            json={"workflow_selector_id": "wsl_bbbbbbbbbbbb", "idempotency_key": "h3-upscale-apply-bad"},
        )
        assert unsupported.status_code == 409

        applied = client.post(
            f"/api/v1/h3/revisions/{revision['h3_revision_id']}/apply",
            json={"workflow_selector_id": "wsl_aaaaaaaaaaaa", "idempotency_key": "h3-upscale-apply-good"},
        )
        assert applied.status_code == 202, applied.text
        application = applied.json()
        adapter.runtime_enabled = False
        stale = client.post(
            f"/api/v1/h3/applications/{application['h3_application_id']}/confirm",
            json={
                "proposal_checksum": application["proposal_checksum"],
                "idempotency_key": "h3-upscale-confirm-stale",
            },
        )
        assert stale.status_code == 409
