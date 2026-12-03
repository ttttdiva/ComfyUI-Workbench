from __future__ import annotations

import pytest
import httpx

from generation_studio.comfy import (
    ComfyAdapterError,
    ComfyCapabilities,
    FakeComfyAdapter,
    HttpComfyAdapter,
    OutputReference,
    comfy_h3_unet_options,
    list_h3_diffusion_model_relatives,
)
from generation_studio.domain import ExecutionManifest, MembershipRole, ScopeContext, opaque_id


def _manifest() -> ExecutionManifest:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    zero = "0" * 64
    return ExecutionManifest(
        run_id=opaque_id("run"),
        scope=scope,
        workflow_definition_id=opaque_id("wfd"),
        workflow_version_id=opaque_id("wfv"),
        workflow_hash=zero,
        compiled_graph_hash=zero,
        compiler_version="test",
    )


def test_http_adapter_rejects_non_loopback_without_allowlist() -> None:
    with pytest.raises(ValueError):
        HttpComfyAdapter("https://example.invalid:8188")


def test_http_adapter_requires_literal_ip_and_literal_allowlist() -> None:
    assert isinstance(HttpComfyAdapter("http://127.0.0.1:8188"), HttpComfyAdapter)
    assert isinstance(HttpComfyAdapter("http://[::1]:8188"), HttpComfyAdapter)
    with pytest.raises(ValueError):
        HttpComfyAdapter("http://localhost:8188")
    with pytest.raises(ValueError):
        HttpComfyAdapter("http://comfy.internal:8188", allowed_hosts={"comfy.internal"})
    assert isinstance(HttpComfyAdapter("http://10.0.0.5:8188", allowed_hosts={"10.0.0.5"}), HttpComfyAdapter)
    with pytest.raises(ValueError):
        HttpComfyAdapter("http://10.0.0.5:8188", allowed_hosts={"10.0.0.0/8"})


@pytest.mark.asyncio
async def test_injected_client_redirect_is_rejected() -> None:
    async def redirect(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(307, headers={"location": "http://127.0.0.1:8188/object_info"})

    client = httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(redirect), follow_redirects=True)
    try:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        with pytest.raises(ComfyAdapterError):
            await adapter.queue()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_prompt_rejection_keeps_only_bounded_comfy_acceptance_facts() -> None:
    async def rejected(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/prompt"
        return httpx.Response(
            400,
            request=request,
            json={
                "error": {
                    "type": "prompt_outputs_failed",
                    "message": "private prompt text",
                    "details": r"C:\private\weights\secret.safetensors",
                },
                "node_errors": {
                    "7": {
                        "class_type": "KSampler",
                        "errors": [
                            {
                                "type": "value_not_in_list",
                                "message": "private input value",
                                "details": "provider-secret",
                            }
                        ],
                    }
                },
            },
        )

    client = httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(rejected))
    manifest = _manifest()
    try:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        with pytest.raises(ComfyAdapterError) as raised:
            await adapter.submit({"7": {"class_type": "KSampler", "inputs": {}}}, manifest)
    finally:
        await client.aclose()

    error = raised.value
    assert error.status_code == 400
    assert error.retryable is False
    assert error.diagnostic is not None
    diagnostic = error.diagnostic.as_dict()
    assert diagnostic == {
        "stage": "submit",
        "code": "comfy_node_value_not_in_list",
        "error_class": "HTTPStatusError",
        "http_status": 400,
        "node_class": "KSampler",
        "requestor_run_id": manifest.run_id,
        "sanitized_reason": "node_error",
    }
    assert "private" not in repr(diagnostic)
    assert "secret" not in repr(diagnostic)
    assert "prompt_outputs_failed" not in repr(diagnostic)


@pytest.mark.asyncio
async def test_prompt_unknown_provider_error_types_are_projected_to_generic_facts() -> None:
    async def rejected(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            request=request,
            json={
                "error": {"type": "private_provider_error"},
                "node_errors": {
                    "7": {
                        "class_type": "PrivateNode",
                        "errors": [{"type": "private_node_error"}],
                    }
                },
            },
        )

    client = httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(rejected))
    manifest = _manifest()
    try:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        with pytest.raises(ComfyAdapterError) as raised:
            await adapter.submit({"7": {"class_type": "KSampler", "inputs": {}}}, manifest)
    finally:
        await client.aclose()

    diagnostic = raised.value.diagnostic
    assert diagnostic is not None
    assert diagnostic.code == "comfy_http_400"
    assert diagnostic.node_class is None
    assert diagnostic.sanitized_reason == "http_status"


@pytest.mark.asyncio
async def test_malformed_submit_recursion_is_sanitized() -> None:
    from generation_studio.comfy import _decode_comfy_json

    class RecursiveResponse:
        status_code = 200
        content = b"{}"

        def json(self):
            raise RecursionError("private parser detail")

    with pytest.raises(ComfyAdapterError) as raised:
        _decode_comfy_json(RecursiveResponse(), "/prompt", stage="submit", requestor_run_id=_manifest().run_id)
    assert raised.value.code == "comfy_invalid_response"
    assert raised.value.diagnostic is not None
    assert raised.value.diagnostic.sanitized_reason == "invalid_response"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "path", "endpoint"),
    [
        ("capabilities", "/object_info", "/object_info"),
        ("submit", "/prompt", "/prompt"),
        ("queue", "/api/queue", "/api/queue"),
        ("history", "/api/history/prompt-1", "/api/history"),
        ("stage_image_input", "/upload/image", "/upload/image"),
    ],
)
async def test_http_adapter_normalizes_malformed_json_without_provider_details(operation: str, path: str, endpoint: str) -> None:
    async def malformed(request: httpx.Request) -> httpx.Response:
        assert request.url.path == path
        # The sentinel verifies that parser details and provider content never
        # become part of the adapter exception string.
        return httpx.Response(200, content=b'{"secret":"provider-secret"')

    client = httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(malformed))
    try:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        if operation == "capabilities":
            call = adapter.capabilities()
        elif operation == "submit":
            call = adapter.submit({}, _manifest())
        elif operation == "queue":
            call = adapter.queue()
        elif operation == "history":
            call = adapter.history("prompt-1")
        else:
            call = adapter.stage_image_input("input.png", b"png", "image/png")
        with pytest.raises(ComfyAdapterError) as raised:
            await call
        assert str(raised.value) == f"invalid {endpoint} response"
        assert "provider-secret" not in str(raised.value)
        assert "JSONDecodeError" not in str(raised.value)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_http_adapter_rejects_non_list_queue_fields() -> None:
    async def malformed(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"queue_pending": "not-a-list", "queue_running": []})

    client = httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(malformed))
    try:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        with pytest.raises(ComfyAdapterError, match="^invalid /api/queue response$"):
            await adapter.queue()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_http_adapter_read_paths_use_canonical_api_prefix() -> None:
    requests: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if request.url.path == "/api/queue":
            return httpx.Response(200, json={"queue_pending": [], "queue_running": []})
        if request.url.path == "/api/history/prompt-1":
            return httpx.Response(200, json={"prompt-1": {"status": {"completed": True}, "outputs": {"0": {"images": [{"filename": "result.png", "subfolder": "", "type": "output"}]}}}})
        if request.url.path == "/api/view":
            return httpx.Response(200, content=b"png-bytes")
        return httpx.Response(404, json={"error": "unexpected endpoint"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://127.0.0.1:8188",
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        await adapter.queue()
        history = await adapter.history("prompt-1")
        assert history["status"]["completed"] is True
        assert await adapter.fetch_output(OutputReference("prompt-1", "0", "result.png")) == b"png-bytes"

    assert requests == [
        "/api/queue",
        "/api/history/prompt-1",
        "/api/history/prompt-1",
        "/api/view",
    ]


@pytest.mark.asyncio
async def test_http_adapter_cancel_uses_pinned_targeted_endpoint_and_bool_schema() -> None:
    requests: list[httpx.Request] = []

    async def cancel(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.method == "POST"
        assert request.url.path == "/api/jobs/prompt-1/cancel"
        assert request.content == b""
        return httpx.Response(200, json={"prompt_id": "prompt-1", "cancelled": False})

    client = httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(cancel))
    try:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        # ``false`` is a valid idempotent acknowledgement when the provider
        # has already reached a terminal state.
        await adapter.cancel("prompt-1")
        assert len(requests) == 1
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{}, {"cancelled": None}, {"cancelled": 1}, {"cancelled": "true"}, []])
async def test_http_adapter_cancel_rejects_missing_or_non_boolean_ack(payload: object) -> None:
    async def malformed(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/jobs/prompt-1/cancel"
        return httpx.Response(200, json=payload)

    client = httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(malformed))
    try:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        with pytest.raises(ComfyAdapterError, match=r"^invalid /api/jobs/prompt-1/cancel response$"):
            await adapter.cancel("prompt-1")
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_fake_output_is_bound_to_prompt_id() -> None:
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.OWNER)
    zero = "0" * 64
    adapter = FakeComfyAdapter()
    manifest = ExecutionManifest(run_id=opaque_id("run"), scope=scope, workflow_definition_id=opaque_id("wfd"), workflow_version_id=opaque_id("wfv"), workflow_hash=zero, compiled_graph_hash=zero, compiler_version="test")
    submitted = await adapter.submit({}, manifest)
    history = await adapter.history(submitted.prompt_id)
    filename = history["outputs"]["0"]["images"][0]["filename"]
    assert await adapter.fetch_output(OutputReference(submitted.prompt_id, "0", filename)) == adapter.output
    with pytest.raises(ComfyAdapterError):
        await adapter.fetch_output(OutputReference("fake-other-prompt", "0", filename))
    with pytest.raises(ComfyAdapterError):
        await adapter.fetch_output(OutputReference(submitted.prompt_id, "0", "another.png"))


def test_h3_inventory_never_returns_absolute_or_traversal_names() -> None:
    capabilities = ComfyCapabilities(
        server_version="test",
        object_info_hash="hash",
        node_classes=("UNETLoader",),
        node_input_enums={
            "UNETLoader": {
                "unet_name": (
                    "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                    r"D:\AI\models\secret.safetensors",
                    "../escape.safetensors",
                    "wan22_high_noise.safetensors",
                )
            }
        },
    )
    options = comfy_h3_unet_options(
        capabilities,
        (
            "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            r"D:\AI\models\secret.safetensors",
            "../escape.safetensors",
        ),
    )
    assert [item.label for item in options] == ["minimax_h3_fl2va_pruned_int8_convrot.safetensors"]
    assert all(item.model_id.startswith("gmd_") for item in options)
    assert list_h3_diffusion_model_relatives(environ={}) == ()
