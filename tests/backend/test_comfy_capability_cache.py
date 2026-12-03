from __future__ import annotations

import asyncio
import hashlib
import json
import queue
import threading

import generation_studio.comfy as comfy_module
import httpx
import pytest
from generation_studio.comfy import ComfyAdapterError, ComfyCapabilities, HttpComfyAdapter

PROMPT_ID = "48e3a08f-2d6a-4d48-b8a1-9cabdbe3d628"


def test_explicit_combo_keeps_choices_that_match_type_markers() -> None:
    assert comfy_module.comfy_combo_values([["image", "reference"], {}]) == ("image", "reference")
    assert comfy_module.comfy_combo_values(["COMBO", {"options": ["image", "reference"]}]) == ("image", "reference")
    assert comfy_module.comfy_combo_values(["IMAGE", "reference"]) == ("reference",)


def _object_info(label: str) -> dict[str, object]:
    return {
        "TextGenerate": {
            "input": {
                "required": {
                    "prompt": ["STRING", {"default": label}],
                },
            },
        },
    }


@pytest.mark.asyncio
async def test_capabilities_singleflight_preserves_hash_and_isolates_nested_mappings() -> None:
    object_info = _object_info("first")
    calls: list[str] = []
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/object_info":
            entered.set()
            await release.wait()
            return httpx.Response(200, request=request, json=object_info)
        if request.url.path == "/system_stats":
            return httpx.Response(404, request=request)
        return httpx.Response(404, request=request)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        first_task = asyncio.create_task(adapter.capabilities())
        await entered.wait()
        second_task = asyncio.create_task(adapter.capabilities())
        await asyncio.sleep(0)
        assert calls.count("/object_info") == 1

        release.set()
        first, second = await asyncio.gather(first_task, second_task)

        expected_hash = hashlib.sha256(
            json.dumps(object_info, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        assert first.object_info_hash == expected_hash
        assert second.object_info_hash == expected_hash
        assert first.node_inputs == second.node_inputs
        assert calls.count("/object_info") == 1

        first.node_inputs["CallerMutation"] = ("input",)
        first.node_input_enums["CallerMutation"] = {"choice": ("value",)}
        cached = await adapter.capabilities()

    assert "CallerMutation" not in cached.node_inputs
    assert "CallerMutation" not in cached.node_input_enums
    assert calls.count("/object_info") == 1


@pytest.mark.asyncio
async def test_capabilities_success_expires_without_using_stale_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(comfy_module.time, "monotonic", lambda: clock[0])
    payloads = [_object_info("first"), _object_info("second")]
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/object_info":
            payload = payloads[min(calls, len(payloads) - 1)]
            calls += 1
            return httpx.Response(200, request=request, json=payload)
        return httpx.Response(404, request=request)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        first = await adapter.capabilities()
        clock[0] += 299.0
        cached = await adapter.capabilities()
        assert cached.object_info_hash == first.object_info_hash
        assert calls == 1

        clock[0] += 1.0
        refreshed = await adapter.capabilities()

    assert calls == 2
    assert refreshed.object_info_hash != first.object_info_hash


@pytest.mark.asyncio
async def test_expired_success_fails_closed_when_refresh_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(comfy_module.time, "monotonic", lambda: clock[0])
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/object_info":
            calls += 1
            if calls == 1:
                return httpx.Response(200, request=request, json=_object_info("first"))
            return httpx.Response(503, request=request, json={"error": "temporary"})
        return httpx.Response(404, request=request)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        await adapter.capabilities()
        clock[0] += 300.0
        with pytest.raises(ComfyAdapterError) as refresh_error:
            await adapter.capabilities()
        assert refresh_error.value.status_code == 503
        with pytest.raises(ComfyAdapterError) as cooldown_error:
            await adapter.capabilities()

    assert cooldown_error.value.status_code == 503
    assert calls == 2
    assert adapter._capabilities_cache is None


@pytest.mark.asyncio
async def test_capabilities_failure_cooldown_prevents_timeout_storm(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(comfy_module.time, "monotonic", lambda: clock[0])
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/object_info":
            calls += 1
            return httpx.Response(503, request=request, json={"error": "temporary"})
        return httpx.Response(404, request=request)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        with pytest.raises(ComfyAdapterError) as first_error:
            await adapter.capabilities()
        clock[0] += 4.9
        with pytest.raises(ComfyAdapterError) as cooldown_error:
            await adapter.capabilities()
        assert first_error.value.status_code == 503
        assert cooldown_error.value.status_code == 503
        assert calls == 1

        clock[0] += 0.1
        with pytest.raises(ComfyAdapterError):
            await adapter.capabilities()

    assert calls == 2


@pytest.mark.asyncio
async def test_capabilities_canceled_waiter_keeps_one_upstream_request() -> None:
    calls = 0
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/object_info":
            calls += 1
            entered.set()
            await release.wait()
            return httpx.Response(200, request=request, json=_object_info("one"))
        return httpx.Response(404, request=request)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        canceled = asyncio.create_task(adapter.capabilities())
        await entered.wait()
        canceled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await canceled

        next_waiter = asyncio.create_task(adapter.capabilities())
        await asyncio.sleep(0)
        assert calls == 1
        release.set()
        capabilities = await next_waiter

    assert capabilities.server_version == "unknown"
    assert calls == 1


@pytest.mark.asyncio
async def test_canceled_only_refresh_failure_is_observed_and_cooled_down() -> None:
    calls = 0
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/object_info":
            calls += 1
            entered.set()
            await release.wait()
            return httpx.Response(503, request=request, json={"error": "temporary"})
        return httpx.Response(404, request=request)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        canceled = asyncio.create_task(adapter.capabilities())
        await entered.wait()
        canceled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await canceled

        release.set()
        # Let the shielded refresh finish without an active public waiter.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        with pytest.raises(ComfyAdapterError) as cooldown_error:
            await adapter.capabilities()

    assert cooldown_error.value.status_code == 503
    assert calls == 1


@pytest.mark.asyncio
async def test_refresh_cancellation_is_not_cached_as_a_failure() -> None:
    calls = 0

    async def canceled_refresh() -> object:
        nonlocal calls
        calls += 1
        raise asyncio.CancelledError

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(lambda _: httpx.Response(404)),
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        adapter._fetch_capabilities = canceled_refresh  # type: ignore[method-assign]
        with pytest.raises(asyncio.CancelledError):
            await adapter.capabilities()
        with pytest.raises(asyncio.CancelledError):
            await adapter.capabilities()

    assert calls == 2


@pytest.mark.asyncio
async def test_closed_injected_client_uses_failure_cooldown() -> None:
    requests = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, json=_object_info("unused"))

    client = httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    )
    adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
    try:
        await client.aclose()
        with pytest.raises(ComfyAdapterError) as first_error:
            await adapter.capabilities()
        with pytest.raises(ComfyAdapterError) as cooldown_error:
            await adapter.capabilities()
    finally:
        await client.aclose()

    assert first_error.value.transport_kind == "client_closed"
    assert cooldown_error.value.transport_kind == "client_closed"
    assert requests == 0


@pytest.mark.asyncio
async def test_client_close_between_object_info_and_system_stats_is_cooled_down() -> None:
    requests: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        if request.url.path == "/object_info":
            return httpx.Response(200, request=request, json=_object_info("one"))
        return httpx.Response(200, request=request, json={"system": {"comfyui_version": "0.41.3"}})

    client = httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    )
    adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
    original_request = adapter._request

    async def close_after_object_info(method: str, path: str, *args: object, **kwargs: object) -> httpx.Response:
        response = await original_request(method, path, *args, **kwargs)
        if path == "/object_info":
            await client.aclose()
        return response

    adapter._request = close_after_object_info  # type: ignore[method-assign]
    try:
        with pytest.raises(ComfyAdapterError) as refresh_error:
            await adapter.capabilities()
        with pytest.raises(ComfyAdapterError) as cooldown_error:
            await adapter.capabilities()
    finally:
        await client.aclose()

    assert refresh_error.value.transport_kind == "client_closed"
    assert cooldown_error.value.transport_kind == "client_closed"
    assert requests == ["/object_info"]


@pytest.mark.asyncio
async def test_closed_client_runtime_race_is_normalized_without_hiding_other_runtime_errors() -> None:
    class CloseRaceClient(httpx.AsyncClient):
        request_count = 0

        async def request(self, *args: object, **kwargs: object) -> httpx.Response:
            self.request_count += 1
            await self.aclose()
            raise RuntimeError("Cannot send a request, as the client has been closed.")

    class BrokenClient(httpx.AsyncClient):
        request_count = 0

        async def request(self, *args: object, **kwargs: object) -> httpx.Response:
            self.request_count += 1
            raise RuntimeError("unrelated runtime failure")

    closed_client = CloseRaceClient(base_url="http://127.0.0.1:8188")
    closed_adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=closed_client)
    with pytest.raises(ComfyAdapterError) as race_error:
        await closed_adapter.capabilities()
    with pytest.raises(ComfyAdapterError):
        await closed_adapter.capabilities()
    assert race_error.value.transport_kind == "client_closed"
    assert closed_client.request_count == 1

    broken_client = BrokenClient(base_url="http://127.0.0.1:8188")
    broken_adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=broken_client)
    with pytest.raises(RuntimeError, match="unrelated runtime failure"):
        await broken_adapter.capabilities()
    with pytest.raises(RuntimeError, match="unrelated runtime failure"):
        await broken_adapter.capabilities()
    assert broken_client.request_count == 2
    await closed_client.aclose()
    await broken_client.aclose()


@pytest.mark.asyncio
async def test_history_and_queue_do_not_wait_for_capability_refresh() -> None:
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/object_info":
            entered.set()
            await release.wait()
            return httpx.Response(200, request=request, json=_object_info("one"))
        if request.url.path == f"/api/history/{PROMPT_ID}":
            return httpx.Response(200, request=request, json={})
        if request.url.path == "/api/queue":
            return httpx.Response(200, request=request, json={"queue_pending": [], "queue_running": []})
        return httpx.Response(404, request=request)

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        capability_task = asyncio.create_task(adapter.capabilities())
        await entered.wait()
        history_task = asyncio.create_task(adapter.history(PROMPT_ID))
        queue_task = asyncio.create_task(adapter.queue())
        await asyncio.sleep(0)
        assert history_task.done()
        assert queue_task.done()
        assert await history_task == {}
        assert await queue_task == {"queue_pending": [], "queue_running": []}

        release.set()
        await capability_task


def test_capabilities_cache_reuses_completed_snapshot_across_event_loops() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/object_info":
            calls += 1
            return httpx.Response(200, request=request, json=_object_info("one"))
        return httpx.Response(404, request=request)

    async def invoke(adapter: HttpComfyAdapter) -> str:
        capabilities = await adapter.capabilities()
        return capabilities.object_info_hash

    client = httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(handler),
    )
    adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
    try:
        first_hash = asyncio.run(invoke(adapter))
        second_hash = asyncio.run(invoke(adapter))
    finally:
        asyncio.run(client.aclose())

    assert first_hash == second_hash
    assert calls == 1


def test_cross_loop_refresh_generation_rejects_stale_failure_publish() -> None:
    started = (threading.Event(), threading.Event())
    release = (threading.Event(), threading.Event())
    outcomes = (
        ComfyAdapterError("old refresh", retryable=True),
        ComfyCapabilities(server_version="new", object_info_hash="new-hash"),
    )
    call_count = 0
    call_lock = threading.Lock()

    async def refresh() -> ComfyCapabilities:
        nonlocal call_count
        with call_lock:
            index = call_count
            call_count += 1
        started[index].set()
        while not release[index].is_set():
            await asyncio.sleep(0.001)
        outcome = outcomes[index]
        if isinstance(outcome, ComfyAdapterError):
            raise outcome
        return outcome

    adapter = HttpComfyAdapter("http://127.0.0.1:8188")
    adapter._fetch_capabilities = refresh  # type: ignore[method-assign]
    results: queue.Queue[tuple[str, object]] = queue.Queue()

    def run_capabilities() -> None:
        try:
            results.put(("ok", asyncio.run(adapter.capabilities())))
        except (ComfyAdapterError, RuntimeError) as error:
            results.put(("error", error))

    first_thread = threading.Thread(target=run_capabilities)
    first_thread.start()
    assert started[0].wait(5)
    second_thread = threading.Thread(target=run_capabilities)
    second_thread.start()
    assert started[1].wait(5)

    release[1].set()
    second_kind, second_result = results.get(timeout=5)
    assert second_kind == "ok"
    assert isinstance(second_result, ComfyCapabilities)
    assert second_result.object_info_hash == "new-hash"

    release[0].set()
    first_kind, first_result = results.get(timeout=5)
    first_thread.join(timeout=5)
    second_thread.join(timeout=5)
    assert not first_thread.is_alive()
    assert not second_thread.is_alive()
    assert first_kind == "error"
    assert isinstance(first_result, ComfyAdapterError)
    assert call_count == 2

    cached = asyncio.run(adapter.capabilities())
    assert cached.object_info_hash == "new-hash"
    assert adapter._capabilities_failure is None


@pytest.mark.asyncio
async def test_invalidate_capabilities_refetches_and_discards_inflight():
    calls = 0
    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(request):
        nonlocal calls
        if request.url.path == "/object_info":
            calls += 1
            number = calls
            if number == 1:
                entered.set()
                await release.wait()
            return httpx.Response(200, request=request, json=_object_info(str(number)))
        return httpx.Response(404, request=request)

    async with httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(handler)) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        old = asyncio.create_task(adapter.capabilities())
        await entered.wait()
        adapter.invalidate_capabilities()
        fresh = await adapter.capabilities()
        release.set()
        assert (await old).object_info_hash != fresh.object_info_hash
        assert (await adapter.capabilities()).object_info_hash == fresh.object_info_hash
        assert calls == 2
