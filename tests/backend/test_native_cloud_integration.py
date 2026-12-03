from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass

from fastapi.testclient import TestClient
from PIL import Image

from apps.api.main import _build_image_catalog, create_app
from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_provider import ImageGenerationProviderRequest, ImageGenerationProviderResult
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _cloud_registry() -> ImageCatalogRegistry:
    return ImageCatalogRegistry(
        include_comfy=False,
        novelai_credential_configured=False,
        openai_credential_configured=True,
        gemini_credential_configured=True,
    )


def test_native_cloud_catalog_is_opaque_and_fail_closed_without_credentials() -> None:
    missing = ImageCatalogRegistry(include_comfy=False, novelai_credential_configured=False).snapshot()
    rows = {(item.provider_family, item.transport): item for item in missing.selections}
    assert rows[("chatgpt", "api")].available is False
    assert rows[("chatgpt", "api")].issues[0].code == "credential_missing"
    assert rows[("gemini", "api")].available is False
    assert rows[("gemini", "api")].issues[0].code == "credential_missing"

    configured = _cloud_registry()
    snapshot = configured.snapshot()
    openai = next(item for item in snapshot.selections if item.provider_family == "chatgpt" and item.transport == "api")
    gemini = next(item for item in snapshot.selections if item.provider_family == "gemini" and item.transport == "api")
    assert openai.available and gemini.available
    assert openai.model_id.startswith("imd_") and openai.image_model_selection_id.startswith("ims_")
    assert openai.max_input_assets == 4 and openai.max_reference_assets == 3
    assert openai.structured_capabilities.inpaint_mode == "native"
    assert openai.structured_capabilities.image_to_image is False
    assert gemini.max_input_assets == 3 and gemini.max_reference_assets == 3
    assert gemini.structured_capabilities.inpaint_mode == "unsupported"
    assert gemini.structured_capabilities.image_to_image is False
    assert configured.resolve(openai.image_model_selection_id).provider_model_id == "gpt-image-2"
    assert configured.resolve(gemini.image_model_selection_id).provider_model_id == "gemini-3.1-flash-image"
    assert "provider_id" not in openai.model_dump(mode="json")


def test_api_catalog_uses_environment_presence_only(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    state = type("State", (), {"adapter": None})()
    catalog = asyncio.run(_build_image_catalog(state))
    selections = {(item["provider_family"], item["transport"]): item for item in catalog["selections"]}
    assert selections[("chatgpt", "api")]["available"] is False
    assert selections[("gemini", "api")]["available"] is False



def test_api_native_cloud_ack_and_controls_are_canonical() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    registry = _cloud_registry()
    selection_id = next(item.image_model_selection_id for item in registry.snapshot().selections if item.provider_family == "chatgpt" and item.transport == "api")
    client = TestClient(
        create_app(
            queue=queue,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            image_catalog=registry,
        )
    )

    rejected = client.post(
        "/api/v1/image-generations",
        json={"prompt": "cloud", "image_model_selection_id": selection_id, "idempotency_key": "cloud-noack-test"},
    )
    assert rejected.status_code == 422
    assert not queue._runs

    rejected_seed = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "cloud",
            "seed": 7,
            "image_model_selection_id": selection_id,
            "accept_metered_generation": True,
            "idempotency_key": "cloud-seed-test",
        },
    )
    assert rejected_seed.status_code == 422

    accepted = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "cloud",
            "image_model_selection_id": selection_id,
            "accept_metered_generation": True,
            "generation_settings": {"quality": "low", "output_format": "png"},
            "idempotency_key": "cloud-ack-test",
        },
    )
    assert accepted.status_code == 202
    run = queue._runs[accepted.json()["run_id"]]
    assert (run.provider_id, run.model_id) == ("openai", "gpt-image-2")
    assert run.request_json["accept_metered_generation"] is True
    assert run.request_json["seed"] is None
    assert run.request_json["negative_prompt"] == ""

    gemini_selection_id = next(item.image_model_selection_id for item in registry.snapshot().selections if item.provider_family == "gemini" and item.transport == "api")
    gemini = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "cloud",
            "image_model_selection_id": gemini_selection_id,
            "accept_metered_generation": True,
            "generation_settings": {"image_size": "1K", "aspect_ratio": "21:9", "output_format": "png"},
            "idempotency_key": "cloud-gemini-test",
        },
    )
    assert gemini.status_code == 202
    gemini_run = queue._runs[gemini.json()["run_id"]]
    assert (gemini_run.provider_id, gemini_run.model_id) == ("google", "gemini-3.1-flash-image")


def test_worker_native_cloud_png_reaches_canonical_gallery(tmp_path, monkeypatch, caplog) -> None:
    sentinels = []
    for variable in ("NOVELAI_PERSISTENT_API_TOKEN", "OPENAI_API_KEY", "GEMINI_API_KEY",
                     "DEEPINFRA_API_KEY", "MINIMAX_H3_V2_API_KEY", "AI_GATEWAY_API_KEY"):
        sentinel = "pst-private-environment-" + variable.lower()
        monkeypatch.setenv(variable, sentinel)
        sentinels.append(sentinel)
    scope = _scope()
    queue = InMemoryRunQueue()
    app = create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope))

    @dataclass
    class MockCloudProvider:
        provider_id: str = "openai"
        model_id: str = "gpt-image-2"

        async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
            assert request.metered is True
            assert request.seed is None
            assert request.negative_prompt == ""
            output = io.BytesIO()
            Image.new("RGB", (8, 8), (32, 64, 96)).save(output, format="PNG")
            return ImageGenerationProviderResult(
                image_bytes=output.getvalue(),
                mime_type="image/png",
                width=8,
                height=8,
            )

        async def cancel(self, generation_id: str | None) -> None:
            del generation_id

    created = asyncio.run(
        queue.create_run(
            scope,
            {
                "purpose": "image_generation",
                "output_kind": "image",
                "executor_kind": "remote_image",
                "provider_id": "openai",
                "model_id": "gpt-image-2",
                "prompt": "cloud",
                "negative_prompt": "",
                "seed": None,
                "input_asset_ids": [],
                "accept_metered_generation": True,
                "metered": True,
                "image_selection": {
                    "image_model_selection_id": "ims_" + "a" * 8,
                    "engine_id": "ien_" + "a" * 8,
                    "family_id": "ifm_" + "a" * 8,
                    "model_id": "imd_" + "a" * 8,
                    "max_input_assets": 4,
                    "max_reference_assets": 3,
                    "settings": {},
                },
            },
            idempotency_key="cloud-worker-test",
        )
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        worker_scope,
        WorkerConfig("worker-cloud-test"),
        image_provider=MockCloudProvider(),
        core_store=app.state.studio.core_store,
    )
    assert asyncio.run(worker.run_once()) == created.run.run_id
    completed = asyncio.run(queue.get_run(scope, created.run.run_id))
    assert completed.status.value == "succeeded"
    assert completed.output_version_id is not None
    assert len(asyncio.run(app.state.studio.core_store.list_gallery(scope))) == 1
    # These are the same durable run/manifest DTOs written by repository adapters.
    # The provider key belongs to Authorization, never a persisted run snapshot.
    manifest_json = worker._manifest(completed).model_dump_json()
    snapshot = completed.model_dump_json()
    for sentinel in sentinels:
        assert sentinel not in manifest_json + snapshot + caplog.text
        for path in tmp_path.rglob("*"):
            if path.is_file():
                assert sentinel.encode() not in path.read_bytes()



def test_gemini_worker_reads_environment_without_persistence(monkeypatch) -> None:
    from apps.worker.main import _build_image_provider_registry
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-worker-key")
    registry, _ = _build_image_provider_registry()
    assert registry.resolve("google", "gemini-3.1-flash-image").status is True
