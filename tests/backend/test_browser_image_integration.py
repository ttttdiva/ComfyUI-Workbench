from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from apps.api.main import _build_image_catalog, _effective_browser_status, create_app, prepare_canonical_image_run
from apps.worker.runner import StudioWorker, WorkerConfig, _browser_failure_reason
from apps.worker.main import _build_image_provider_registry
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import InvalidTransition, MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import (
    CHATGPT_BROWSER_PROVIDER_ID,
    GEMINI_BROWSER_PROVIDER_ID,
    ImageCatalogRegistry,
)
from generation_studio.image_provider import (
    ImageGenerationProviderRequest,
    ImageGenerationProviderResult,
)
from generation_studio.browser_image_provider import BrowserImageGenerationError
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


def _registry(*, chatgpt: bool = True, gemini: bool = True) -> ImageCatalogRegistry:
    return ImageCatalogRegistry(
        include_comfy=False,
        browser_status={
            CHATGPT_BROWSER_PROVIDER_ID: {"available": chatgpt},
            GEMINI_BROWSER_PROVIDER_ID: {"available": gemini},
        },
    )


def _browser_selection(registry: ImageCatalogRegistry, provider_family: str = "chatgpt") -> str:
    return next(
        item.image_model_selection_id
        for item in registry.snapshot().selections
        if item.transport == "browser" and item.provider_family == provider_family
    )


def test_browser_catalog_failure_is_provider_specific_and_does_not_use_api_credentials() -> None:
    registry = _registry(chatgpt=False, gemini=True)
    chatgpt = next(
        item
        for item in registry.snapshot().selections
        if item.transport == "browser" and item.provider_family == "chatgpt"
    )
    assert chatgpt.issues[0].code == "browser_connection_required"
    assert chatgpt.default_for_provider is True
    assert next(
        item
        for item in registry.snapshot().selections
        if item.transport == "api" and item.provider_family == "chatgpt"
    ).issues[0].code == "credential_missing"


def test_browser_status_marker_alone_does_not_advertise_ready_and_probe_is_singleflight(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    async def server_only_probe() -> dict[str, dict[str, object]]:
        nonlocal calls
        calls += 1
        return {
            CHATGPT_BROWSER_PROVIDER_ID: {"available": True, "server_ready": True, "tools_ready": True},
            GEMINI_BROWSER_PROVIDER_ID: {"available": True, "server_ready": True, "tools_ready": True},
        }

    from apps.api import main as api_main

    monkeypatch.setattr(api_main, "_browser_mcp_runtime_status", server_only_probe)
    state = type("State", (), {"browser_status": {CHATGPT_BROWSER_PROVIDER_ID: {"available": True}, GEMINI_BROWSER_PROVIDER_ID: {"available": True}}})()

    async def gather_status() -> list[dict[str, dict[str, object]]]:
        return list(await asyncio.gather(_effective_browser_status(state), _effective_browser_status(state), _effective_browser_status(state)))

    statuses = asyncio.run(gather_status())
    assert calls == 1
    assert all(value[CHATGPT_BROWSER_PROVIDER_ID]["available"] is False for value in statuses)
    assert all(value[CHATGPT_BROWSER_PROVIDER_ID]["reason_code"] == "browser_connection_required" for value in statuses)


def test_explicit_browser_negative_keeps_catalog_unavailable_even_when_mcp_is_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api import main as api_main

    async def ready_probe() -> dict[str, dict[str, object]]:
        return {CHATGPT_BROWSER_PROVIDER_ID: {"available": True, "browser_ready": True}}

    monkeypatch.setattr(api_main, "_browser_mcp_runtime_status", ready_probe)
    state = type("State", (), {"browser_status": {CHATGPT_BROWSER_PROVIDER_ID: {"available": False}}})()
    result = asyncio.run(_effective_browser_status(state))
    assert result[CHATGPT_BROWSER_PROVIDER_ID]["available"] is False
    assert result[CHATGPT_BROWSER_PROVIDER_ID]["reason_code"] == "browser_unavailable"

    monkeypatch.setenv("GENERATION_STUDIO_CHATGPT_BROWSER_AVAILABLE", "false")
    state = type("State", (), {"browser_status": {}})()
    result = asyncio.run(_effective_browser_status(state))
    assert result[CHATGPT_BROWSER_PROVIDER_ID]["available"] is False
    assert result[CHATGPT_BROWSER_PROVIDER_ID]["reason_code"] == "browser_unavailable"


def test_explicit_browser_env_default_points_to_browser_selection_even_when_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api import main as api_main

    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "chatgpt")

    async def unavailable_probe() -> dict[str, dict[str, object]]:
        return {CHATGPT_BROWSER_PROVIDER_ID: {"available": False, "browser_ready": False, "reason_code": "browser_unavailable"}}

    monkeypatch.setattr(api_main, "_browser_mcp_runtime_status", unavailable_probe)
    scope = _scope()
    registry = _registry()
    app = create_app(
        queue=InMemoryRunQueue(),
        scope=scope,
        auth_resolver=FakeScopeResolver(scope),
        image_catalog=registry,
        browser_status={CHATGPT_BROWSER_PROVIDER_ID: {"available": True}},
    )
    catalog = asyncio.run(_build_image_catalog(app.state.studio))
    browser_id = next(
        item["image_model_selection_id"]
        for item in catalog["selections"]
        if item.get("provider_family") == "chatgpt" and item.get("transport") == "browser"
    )
    assert catalog["defaults"]["image_model_selection_id"] == browser_id
    browser = next(item for item in catalog["selections"] if item.get("image_model_selection_id") == browser_id)
    assert browser["available"] is False
    assert browser["issues"][0]["code"] == "browser_unavailable"


def test_api_browser_run_persists_browser_pair_without_api_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api import main as api_main

    async def ready_probe() -> dict[str, dict[str, object]]:
        return {
            CHATGPT_BROWSER_PROVIDER_ID: {"available": True, "server_ready": True, "tools_ready": True, "browser_ready": True},
            GEMINI_BROWSER_PROVIDER_ID: {"available": True, "server_ready": True, "tools_ready": True, "browser_ready": True},
        }

    monkeypatch.setattr(api_main, "_browser_mcp_runtime_status", ready_probe)
    scope = _scope()
    queue = InMemoryRunQueue()
    registry = _registry()
    client = TestClient(
        create_app(
            queue=queue,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            image_catalog=registry,
            browser_status={
                CHATGPT_BROWSER_PROVIDER_ID: {"available": True},
                GEMINI_BROWSER_PROVIDER_ID: {"available": True},
            },
        )
    )
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "browser image",
            "image_model_selection_id": _browser_selection(registry),
            "generation_settings": {"aspect_ratio": "3:2"},
            "idempotency_key": "browser-api-contract-01",
        },
    )
    assert response.status_code == 202
    run = queue._runs[response.json()["run_id"]]
    assert (run.provider_id, run.model_id) == (CHATGPT_BROWSER_PROVIDER_ID, "chatgpt-web-images")
    assert run.request_json["aspect_ratio"] == "3:2"
    assert "negative_prompt" not in run.request_json
    assert "seed" not in run.request_json
    assert "width" not in run.request_json and "height" not in run.request_json
    assert "accept_metered_generation" not in run.request_json
    assert run.request_json["image_selection"]["settings"] == {"aspect_ratio": "3:2"}


def test_api_browser_rejects_native_controls_before_queueing(monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api import main as api_main

    async def ready_probe() -> dict[str, dict[str, object]]:
        return {CHATGPT_BROWSER_PROVIDER_ID: {"available": True, "browser_ready": True}}

    monkeypatch.setattr(api_main, "_browser_mcp_runtime_status", ready_probe)
    scope = _scope()
    queue = InMemoryRunQueue()
    registry = _registry()
    client = TestClient(
        create_app(
            queue=queue,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            image_catalog=registry,
            browser_status={CHATGPT_BROWSER_PROVIDER_ID: {"available": True}},
        )
    )
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "browser image",
            "image_model_selection_id": _browser_selection(registry),
            "generation_settings": {"quality": "high"},
            "idempotency_key": "browser-api-reject-01",
        },
    )
    assert response.status_code == 422
    assert not queue._runs


def test_selectorless_chatgpt_operator_default_resolves_to_browser_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api import main as api_main

    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "chatgpt")

    async def ready_probe() -> dict[str, dict[str, object]]:
        return {CHATGPT_BROWSER_PROVIDER_ID: {"available": True, "browser_ready": True}}

    monkeypatch.setattr(api_main, "_browser_mcp_runtime_status", ready_probe)
    scope = _scope()
    queue = InMemoryRunQueue()
    registry = _registry()
    client = TestClient(
        create_app(
            queue=queue,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            image_catalog=registry,
            browser_status={CHATGPT_BROWSER_PROVIDER_ID: {"available": True}},
        )
    )
    response = client.post(
        "/api/v1/image-generations",
        json={"prompt": "browser default", "idempotency_key": "browser-default-01"},
    )
    assert response.status_code == 202
    run = queue._runs[response.json()["run_id"]]
    assert (run.provider_id, run.model_id) == (CHATGPT_BROWSER_PROVIDER_ID, "chatgpt-web-images")


def test_shared_prepare_rejects_inherited_browser_api_controls() -> None:
    selection = {
        "image_model_selection_id": "ims_browser_shared_01",
        "engine_id": "ien_browser_shared_01",
        "family_id": "ifm_browser_shared_01",
        "model_id": "imd_browser_shared_01",
        "provider_id": CHATGPT_BROWSER_PROVIDER_ID,
        "provider_model_id": "chatgpt-web-images",
        "transport": "browser",
        "max_input_assets": 3,
        "max_reference_assets": 3,
        "settings": {"quality": "high"},
    }
    with pytest.raises(ValueError, match="unsupported control"):
        asyncio.run(
            prepare_canonical_image_run(
                object(),
                _scope(),
                {
                    "purpose": "image_generation",
                    "output_kind": "image",
                    "executor_kind": "remote_image",
                    "provider_id": CHATGPT_BROWSER_PROVIDER_ID,
                    "model_id": "chatgpt-web-images",
                    "prompt": "browser shared",
                    "input_asset_ids": [],
                    "image_selection": selection,
                },
            )
        )


def test_worker_registry_keeps_browser_pairs_exact_when_global_image_provider_is_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "chatgpt_browser")
    registry, selected = _build_image_provider_registry()
    assert (selected.provider_id, selected.model_id) == (CHATGPT_BROWSER_PROVIDER_ID, "chatgpt-web-images")
    assert registry.resolve(CHATGPT_BROWSER_PROVIDER_ID, "chatgpt-web-images") is selected
    assert registry.resolve(GEMINI_BROWSER_PROVIDER_ID, "nano-banana-web").provider_id == GEMINI_BROWSER_PROVIDER_ID


def test_browser_failure_reason_reuses_transport_allowlist_only() -> None:
    rate_limited = BrowserImageGenerationError("opaque", code="browser_rate_limited", cause="driver", phase="polling")
    unsafe = BrowserImageGenerationError("opaque", code="api_key", cause="provider", phase="submit")
    assert _browser_failure_reason(rate_limited, browser_image=True) == "browser_rate_limited"
    assert _browser_failure_reason(unsafe, browser_image=True) == "unknown_failure"
    assert _browser_failure_reason(rate_limited, browser_image=False) == "BrowserImageGenerationError"


def test_worker_persists_browser_safe_failure_reason_in_run_event(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api import main as api_main

    async def ready_probe() -> dict[str, dict[str, object]]:
        return {CHATGPT_BROWSER_PROVIDER_ID: {"available": True, "browser_ready": True}}

    monkeypatch.setattr(api_main, "_browser_mcp_runtime_status", ready_probe)
    scope = _scope()
    queue = InMemoryRunQueue()
    registry = _registry()
    app = create_app(
        queue=queue,
        scope=scope,
        auth_resolver=FakeScopeResolver(scope),
        image_catalog=registry,
        browser_status={CHATGPT_BROWSER_PROVIDER_ID: {"available": True}},
    )
    client = TestClient(app)
    response = client.post(
        "/api/v1/image-generations",
        json={"prompt": "browser failure", "image_model_selection_id": _browser_selection(registry), "idempotency_key": "browser-safe-error-01"},
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]

    @dataclass
    class FailingBrowserProvider:
        provider_id: str = CHATGPT_BROWSER_PROVIDER_ID
        model_id: str = "chatgpt-web-images"

        async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
            del request
            raise BrowserImageGenerationError("opaque", code="browser_rate_limited", cause="driver", phase="polling")

        async def cancel(self, generation_id: str | None) -> None:
            del generation_id

    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("worker-browser-error"),
        image_provider=FailingBrowserProvider(),
        core_store=app.state.studio.core_store,
    )
    assert asyncio.run(worker.run_once()) == run_id
    failed = asyncio.run(queue.get_run(scope, run_id))
    assert failed.status.value == "quarantined"
    events = asyncio.run(queue.events(scope, run_id))
    assert any(event["event_type"] == "run.quarantined" and event["payload"].get("reason") == "browser_rate_limited" for event in events)


def test_browser_uncertain_quarantine_blocks_api_and_direct_generic_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api import main as api_main

    async def ready_probe() -> dict[str, dict[str, object]]:
        return {CHATGPT_BROWSER_PROVIDER_ID: {"available": True, "browser_ready": True}}

    monkeypatch.setattr(api_main, "_browser_mcp_runtime_status", ready_probe)
    scope = _scope()
    queue = InMemoryRunQueue()
    registry = _registry()
    app = create_app(
        queue=queue,
        scope=scope,
        auth_resolver=FakeScopeResolver(scope),
        image_catalog=registry,
        browser_status={CHATGPT_BROWSER_PROVIDER_ID: {"available": True}},
    )
    client = TestClient(app)
    response = client.post(
        "/api/v1/image-generations",
        json={"prompt": "uncertain browser", "image_model_selection_id": _browser_selection(registry), "idempotency_key": "browser-retry-guard-01"},
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    lease = asyncio.run(queue.claim_next(scope.model_copy(update={"role": MembershipRole.WORKER}), "worker-browser-retry"))
    assert lease is not None
    asyncio.run(queue.start(scope.model_copy(update={"role": MembershipRole.WORKER}), lease))
    asyncio.run(queue.fail(scope.model_copy(update={"role": MembershipRole.WORKER}), lease, "browser_rate_limited", quarantine=True))

    retry = client.post(f"/api/v1/jobs/{run_id}/retry")
    assert retry.status_code == 422
    assert retry.json()["error"]["code"] == "browser_reconciliation_required"
    with pytest.raises(InvalidTransition, match="reconciliation"):
        asyncio.run(queue.retry(scope, run_id))


def test_browser_failed_run_without_submission_safe_reason_remains_generic_retryable() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    created = asyncio.run(
        queue.create_run(
            scope,
            {
                "purpose": "image_generation",
                "output_kind": "image",
                "executor_kind": "remote_image",
                "provider_id": CHATGPT_BROWSER_PROVIDER_ID,
                "model_id": "chatgpt-web-images",
                "prompt": "pre-submit failure",
                "input_asset_ids": [],
                "image_selection": {
                    "image_model_selection_id": "ims_browser_retry_01",
                    "engine_id": "ien_browser_retry_01",
                    "family_id": "ifm_browser_retry_01",
                    "model_id": "imd_browser_retry_01",
                    "max_input_assets": 3,
                    "max_reference_assets": 3,
                    "settings": {},
                },
            },
            idempotency_key="browser-retry-safe-01",
        )
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    lease = asyncio.run(queue.claim_next(worker_scope, "worker-browser-safe"))
    assert lease is not None
    asyncio.run(queue.start(worker_scope, lease))
    asyncio.run(queue.fail(worker_scope, lease, "browser_composer_unavailable", quarantine=False))
    retried = asyncio.run(queue.retry(scope, created.run.run_id))
    assert retried.status.value == "queued"


def test_browser_cached_journal_disposition_allows_generic_retry_for_worker_digest_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    import generation_studio.browser_image_provider as browser_provider
    from apps.api.main import _browser_retry_requires_reconciliation as api_retry_guard
    from generation_studio.queue import _browser_retry_requires_reconciliation as queue_retry_guard

    monkeypatch.setattr(
        browser_provider,
        "read_browser_generation_retry_status",
        lambda run_id, provider_id, model_id: {"disposition": "replayable", "run_id": run_id, "provider_id": provider_id, "model_id": model_id},
        raising=False,
    )
    stale_journal = type("Run", (), {"run_id": "run_browser_cache_guard", "status": "quarantined", "quarantine_reason": "journal_invalid", "provider_generation_state": None})()
    browser_request = {"executor_kind": "remote_image", "provider_id": CHATGPT_BROWSER_PROVIDER_ID, "model_id": "chatgpt-web-images"}
    assert api_retry_guard(stale_journal, browser_request) is True
    assert queue_retry_guard(stale_journal, browser_request) is True
    scope = _scope()
    queue = InMemoryRunQueue()
    created = asyncio.run(
        queue.create_run(
            scope,
            {
                "purpose": "image_generation",
                "output_kind": "image",
                "executor_kind": "remote_image",
                "provider_id": CHATGPT_BROWSER_PROVIDER_ID,
                "model_id": "chatgpt-web-images",
                "prompt": "cached browser output",
                "input_asset_ids": [],
                "image_selection": {
                    "image_model_selection_id": "ims_browser_cache_01",
                    "engine_id": "ien_browser_cache_01",
                    "family_id": "ifm_browser_cache_01",
                    "model_id": "imd_browser_cache_01",
                    "max_input_assets": 3,
                    "max_reference_assets": 3,
                    "settings": {},
                },
            },
            idempotency_key="browser-cache-retry-01",
        )
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    lease = asyncio.run(queue.claim_next(worker_scope, "worker-browser-cache"))
    assert lease is not None
    asyncio.run(queue.start(worker_scope, lease))
    asyncio.run(queue.fail(worker_scope, lease, "remote_generation_uncertain", quarantine=True))
    retried = asyncio.run(queue.retry(scope, created.run.run_id))
    assert retried.status.value == "queued"


def test_worker_browser_run_uses_run_id_and_accepts_download_dimensions(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from apps.api import main as api_main

    async def ready_probe() -> dict[str, dict[str, object]]:
        return {CHATGPT_BROWSER_PROVIDER_ID: {"available": True, "browser_ready": True}}

    monkeypatch.setattr(api_main, "_browser_mcp_runtime_status", ready_probe)
    scope = _scope()
    queue = InMemoryRunQueue()
    registry = _registry()
    app = create_app(
        queue=queue,
        scope=scope,
        auth_resolver=FakeScopeResolver(scope),
        image_catalog=registry,
        browser_status={CHATGPT_BROWSER_PROVIDER_ID: {"available": True}},
    )
    client = TestClient(app)
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "browser image",
            "image_model_selection_id": _browser_selection(registry),
            "idempotency_key": "browser-worker-cas-01",
        },
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]

    @dataclass
    class FakeBrowserProvider:
        provider_id: str = CHATGPT_BROWSER_PROVIDER_ID
        model_id: str = "chatgpt-web-images"

        def __post_init__(self) -> None:
            self.requests: list[ImageGenerationProviderRequest] = []

        async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
            self.requests.append(request)
            assert request.run_id == run_id
            assert request.negative_prompt == ""
            assert request.seed is None
            assert request.width is None and request.height is None
            assert request.metered is False
            output = io.BytesIO()
            Image.new("RGB", (123, 77), (32, 64, 96)).save(output, format="PNG")
            return ImageGenerationProviderResult(
                image_bytes=output.getvalue(),
                mime_type="image/png",
                width=123,
                height=77,
            )

        async def cancel(self, generation_id: str | None) -> None:
            del generation_id

    provider = FakeBrowserProvider()
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("worker-browser-cas"),
        image_provider=provider,
        core_store=app.state.studio.core_store,
    )
    assert asyncio.run(worker.run_once()) == run_id
    completed = asyncio.run(queue.get_run(scope, run_id))
    assert completed.status.value == "succeeded"
    assert completed.output_version_id is not None
    assert len(asyncio.run(app.state.studio.core_store.list_gallery(scope))) == 1
    assert provider.requests[0].run_id == run_id
