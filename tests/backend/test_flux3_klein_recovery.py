from __future__ import annotations

import asyncio
import io
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import ComfyAdapterError, ComfyCapabilities, FakeComfyAdapter
from generation_studio.domain import (
    ExecutionManifest,
    FencingError,
    MembershipRole,
    ScopeContext,
    opaque_id,
)
from generation_studio.flux3_klein_profiles import (
    FLUX3_KLEIN_BASE_MODEL_ID,
    FLUX3_KLEIN_CLIP_TYPE,
    FLUX3_KLEIN_REQUIRED_NODES,
    FLUX3_KLEIN_UPSAMPLER_FILENAME,
)
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from PIL import Image

import apps.worker.runner as worker_runner
from apps.api.main import create_app
from apps.worker.runner import StudioWorker, WorkerConfig


def _png_payload(seed: int = 0) -> bytes:
    image = Image.new("RGB", (1, 1), (seed % 256, (seed * 17) % 256, (seed * 31) % 256))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class KleinRecoveryAdapter(FakeComfyAdapter):
    def __init__(
        self,
        *,
        slow_stage: float = 0.0,
        slow_progress: float = 0.0,
        crash_progress_once: bool = False,
        auto_complete: bool = True,
        transient_progress_failures: int = 0,
        transient_history_failures: int = 0,
        transient_fetch_failures: int = 0,
        nonretryable_progress_failures: int = 0,
    ) -> None:
        super().__init__(auto_complete=auto_complete)
        self.slow_stage = slow_stage
        self.slow_progress = slow_progress
        self.crash_progress_once = crash_progress_once
        self.transient_progress_failures = transient_progress_failures
        self.transient_history_failures = transient_history_failures
        self.transient_fetch_failures = transient_fetch_failures
        self.nonretryable_progress_failures = nonretryable_progress_failures
        self.stage_calls = 0
        self.history_calls = 0
        self.fetch_calls = 0
        self.stage_started = asyncio.Event()
        self.progress_started = asyncio.Event()
        self.events: list[str] = []
        self.current_phase = ""

    @staticmethod
    def _expanded_output(prompt: Any) -> dict[str, str]:
        graph = getattr(prompt, "graph", {})
        text = ((graph.get("12") or {}).get("inputs") or {}).get("prompt", "")
        return {"text": f"Expanded caption: {text}"}

    async def capabilities(self) -> ComfyCapabilities:
        self.events.append(f"capabilities:{self.current_phase}")
        return _klein_capabilities()

    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str:
        self.events.append(f"stage:{self.current_phase}")
        self.stage_calls += 1
        self.stage_started.set()
        if self.slow_stage:
            await asyncio.sleep(self.slow_stage)
        return await super().stage_image_input(filename, data, mime)

    async def submit(self, compiled_graph: dict[str, Any], manifest: Any) -> Any:
        self.events.append(f"submit:{self.current_phase}")
        result = await super().submit(compiled_graph, manifest)
        self.current_phase = "progress"
        return result

    async def progress(self, prompt_id: str):
        self.events.append(f"progress:{self.current_phase}")
        self.progress_started.set()
        if self.crash_progress_once:
            self.crash_progress_once = False
            raise asyncio.CancelledError()
        if self.nonretryable_progress_failures:
            self.nonretryable_progress_failures -= 1
            raise ComfyAdapterError("invalid Comfy progress response")
        if self.transient_progress_failures:
            self.transient_progress_failures -= 1
            raise ComfyAdapterError(
                "ComfyUI request failed: timeout",
                retryable=True,
                transport_kind="timeout",
            )
        if self.slow_progress:
            await asyncio.sleep(self.slow_progress)
        return await super().progress(prompt_id)

    async def history(self, prompt_id: str):
        self.history_calls += 1
        if self.transient_history_failures:
            self.transient_history_failures -= 1
            raise ComfyAdapterError(
                "ComfyUI request failed: timeout",
                retryable=True,
                transport_kind="timeout",
            )
        history = await super().history(prompt_id)
        prompt = self.prompts[prompt_id]
        history.setdefault("outputs", {})["80"] = self._expanded_output(prompt)
        return history

    async def fetch_output(self, reference: Any) -> bytes:
        self.fetch_calls += 1
        if self.transient_fetch_failures:
            self.transient_fetch_failures -= 1
            raise ComfyAdapterError(
                "ComfyUI request failed: timeout",
                retryable=True,
                transport_kind="timeout",
            )
        return await super().fetch_output(reference)


class SubmitBoundaryAdapter(KleinRecoveryAdapter):
    def __init__(self) -> None:
        super().__init__(auto_complete=False)
        self.submit_started = asyncio.Event()
        self.submit_release = asyncio.Event()

    async def submit(self, compiled_graph: dict[str, Any], manifest: Any) -> Any:
        self.submit_started.set()
        await self.submit_release.wait()
        return await super().submit(compiled_graph, manifest)


def _klein_capabilities() -> ComfyCapabilities:
    return ComfyCapabilities(
        server_version="0.41.3",
        object_info_hash="k" * 64,
        node_classes=tuple(sorted(FLUX3_KLEIN_REQUIRED_NODES | {"CLIPTextEncode", "KSampler", "VAEDecode", "SaveImage"})),
        available=True,
        node_input_enums={
            "UNETLoader": {
                "unet_name": (
                    "FLUX3/diffusion_models/flux3_image_klein_sd_int8_convrot.safetensors",
                    r"FLUX3\diffusion_models\flux3_image_klein_int8_convrot.safetensors",
                )
            },
            "CLIPLoader": {
                "clip_name": (
                    "FLUX3/text_encoders/qwen3vl_4b_int8_convrot.safetensors",
                    f"FLUX3/text_encoders/{FLUX3_KLEIN_UPSAMPLER_FILENAME}",
                ),
                "type": (FLUX3_KLEIN_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": (r"FLUX3\vae\flux2-vae.safetensors",)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
        },
        frontend_version="1.55.17",
        workflow_templates_version="0.11.87",
    )


@dataclass
class RuntimeFixture:
    scope: ScopeContext
    adapter: KleinRecoveryAdapter
    queue: InMemoryRunQueue
    storage: CasStorage
    registry: ImageCatalogRegistry
    app: Any


def _runtime(tmp_path: Path, *, adapter: KleinRecoveryAdapter, lease_seconds: int = 30) -> RuntimeFixture:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    capabilities = _klein_capabilities()
    registry = ImageCatalogRegistry(capabilities=capabilities)
    queue = InMemoryRunQueue(lease_seconds=lease_seconds)
    storage = CasStorage(tmp_path / "cas")
    app = create_app(queue=queue, adapter=adapter, scope=scope, storage=storage, image_catalog=registry)
    return RuntimeFixture(scope, adapter, queue, storage, registry, app)


def _selection_id(registry: ImageCatalogRegistry) -> str:
    return next(
        item.image_model_selection_id
        for item in registry.snapshot().selections
        if item.model_id == FLUX3_KLEIN_BASE_MODEL_ID
    )


def _upload(client: TestClient, seed: int) -> str:
    response = client.post(
        "/api/v1/assets",
        content=_png_payload(seed),
        headers={"content-type": "image/png"},
    )
    assert response.status_code == 201, response.text
    return response.json()["asset_id"]


def _worker(
    runtime: RuntimeFixture,
    worker_id: str,
    *,
    canvas_store: Any = None,
    config: WorkerConfig | None = None,
) -> StudioWorker:
    worker_config = config or WorkerConfig(worker_id, poll_seconds=0.001, max_poll_seconds=2.0)
    return StudioWorker(
        runtime.queue,
        runtime.adapter,
        runtime.storage,
        runtime.scope.model_copy(update={"role": MembershipRole.WORKER}),
        worker_config,
        core_store=runtime.app.state.studio.core_store,
        workflow_registry=runtime.app.state.studio.workflow_registry,
        canvas_store=canvas_store,
    )


def _create_reference_run(runtime: RuntimeFixture, client: TestClient) -> tuple[str, str]:
    asset_id = _upload(client, 73)
    catalog = client.get("/api/v1/image-generation/catalog")
    assert catalog.status_code == 200, catalog.text
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "recover the durable Klein prompt",
            "image_model_selection_id": _selection_id(runtime.registry),
            "input_asset_ids": [asset_id],
            "seed": 7304073,
            "generation_settings": {"steps": 32, "cfg": 4.0, "width": 512, "height": 512},
            "idempotency_key": "flux3-klein-recovery-reference-01",
        },
    )
    assert response.status_code == 202, response.text
    return response.json()["image_generation_id"], asset_id


async def _recover_prompt(runtime: RuntimeFixture, client: TestClient, worker_suffix: str) -> tuple[str, str]:
    runtime.adapter.crash_progress_once = True
    run_id, _asset_id = _create_reference_run(runtime, client)
    first_worker = _worker(runtime, f"wrk_klein_retry_first_{worker_suffix}")
    with pytest.raises(asyncio.CancelledError):
        await first_worker.run_once()
    crashed = await runtime.queue.get_run(runtime.scope, run_id)
    assert crashed.prompt_id is not None
    prompt_id = crashed.prompt_id
    runtime.queue._runs[run_id].lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
    assert await runtime.queue.recover_expired() == [run_id]
    return run_id, prompt_id


@pytest.mark.asyncio
async def test_recovered_klein_prompt_is_query_only_and_publishes_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = KleinRecoveryAdapter(crash_progress_once=True)
    runtime = _runtime(tmp_path, adapter=adapter, lease_seconds=1)
    canvas_calls: list[str] = []
    canvas_store = object()

    async def reconcile(_scope: ScopeContext, *, run_id: str, store: Any) -> None:
        assert store is canvas_store
        canvas_calls.append(run_id)

    monkeypatch.setattr(worker_runner, "reconcile_canvas_bindings", reconcile)
    with TestClient(runtime.app) as client:
        run_id, asset_id = _create_reference_run(runtime, client)
        first_worker = _worker(runtime, "wrk_klein_recovery_first")
        with pytest.raises(asyncio.CancelledError):
            await first_worker.run_once()

        crashed = await runtime.queue.get_run(runtime.scope, run_id)
        assert crashed.prompt_id is not None
        assert crashed.status.value == "running"
        assert adapter.stage_calls == 1
        assert adapter.submit_count == 1
        prompt_id = crashed.prompt_id
        runtime.queue._runs[run_id].lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        assert await runtime.queue.recover_expired() == [run_id]

        async def forbidden_stage(*_args: Any, **_kwargs: Any) -> str:
            raise AssertionError("query-only recovery must not stage Klein inputs")

        adapter.stage_image_input = forbidden_stage  # type: ignore[method-assign]
        recovered_worker = _worker(runtime, "wrk_klein_recovery_second", canvas_store=canvas_store)
        assert await recovered_worker.run_once() == run_id

        completed = await runtime.queue.get_run(runtime.scope, run_id)
        assert completed.status.value == "succeeded"
        assert completed.prompt_id == prompt_id
        assert completed.input_asset_ids == (asset_id,)
        assert adapter.submit_count == 1
        assert len(runtime.queue._assets) == 2
        assert len(runtime.queue._output_versions) == 1
        assert canvas_calls == [run_id]


@pytest.mark.asyncio
async def test_klein_staging_heartbeat_prevents_reclaim_and_duplicate_submit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = KleinRecoveryAdapter(slow_stage=1.2)
    runtime = _runtime(tmp_path, adapter=adapter, lease_seconds=1)
    with TestClient(runtime.app) as client:
        run_id, _asset_id = _create_reference_run(runtime, client)
        worker = _worker(runtime, "wrk_klein_slow_stage")
        worker._remote_heartbeat_interval = lambda: 0.05  # type: ignore[method-assign]
        adapter.events.clear()
        original_heartbeat = worker._heartbeat

        async def heartbeat(lease: Any) -> Any:
            adapter.events.append("heartbeat")
            return await original_heartbeat(lease)

        monkeypatch.setattr(worker, "_heartbeat", heartbeat)
        original_stage = worker._stage_flux3_klein_inputs

        async def stage(run: Any) -> Any:
            result = await original_stage(run)
            adapter.current_phase = "bind"
            return result

        monkeypatch.setattr(worker, "_stage_flux3_klein_inputs", stage)
        original_bind = worker._bind_image_graph

        async def bind(*args: Any, **kwargs: Any) -> Any:
            result = await original_bind(*args, **kwargs)
            adapter.current_phase = "submit"
            return result

        monkeypatch.setattr(worker, "_bind_image_graph", bind)
        adapter.current_phase = "stage"
        task = asyncio.create_task(worker.run_once())
        await asyncio.wait_for(adapter.stage_started.wait(), 1.0)
        while not task.done():
            await asyncio.sleep(0.08)
            assert await runtime.queue.recover_expired() == []
            assert await worker._claim() is None
        assert await task == run_id

        completed = await runtime.queue.get_run(runtime.scope, run_id)
        assert completed.status.value == "succeeded"
        assert completed.fencing_token == 1
        assert adapter.stage_calls == 1
        assert adapter.submit_count == 1
        for phase in ("stage:stage", "capabilities:bind", "submit:submit", "progress:progress"):
            phase_index = adapter.events.index(phase)
            assert "heartbeat" in adapter.events[:phase_index], (phase, adapter.events)


@pytest.mark.asyncio
async def test_klein_slow_staging_cancel_stops_before_submit(tmp_path: Path) -> None:
    adapter = KleinRecoveryAdapter(slow_stage=3.0)
    runtime = _runtime(tmp_path, adapter=adapter, lease_seconds=1)
    with TestClient(runtime.app) as client:
        run_id, _asset_id = _create_reference_run(runtime, client)
        worker = _worker(runtime, "wrk_klein_cancel_stage")
        worker._remote_heartbeat_interval = lambda: 0.05  # type: ignore[method-assign]
        task = asyncio.create_task(worker.run_once())
        await asyncio.wait_for(adapter.stage_started.wait(), 1.0)
        await runtime.queue.cancel(runtime.scope, run_id)
        assert await task == run_id

        cancelled = await runtime.queue.get_run(runtime.scope, run_id)
        assert cancelled.status.value == "cancelled"
        assert adapter.submit_count == 0


@pytest.mark.asyncio
async def test_known_klein_prompt_cancel_during_slow_progress_cancels_exact_handle(tmp_path: Path) -> None:
    adapter = KleinRecoveryAdapter(
        slow_progress=1.0,
        crash_progress_once=True,
        auto_complete=False,
    )
    runtime = _runtime(tmp_path, adapter=adapter, lease_seconds=1)
    with TestClient(runtime.app) as client:
        run_id, _asset_id = _create_reference_run(runtime, client)
        first_worker = _worker(runtime, "wrk_klein_known_cancel_first")
        with pytest.raises(asyncio.CancelledError):
            await first_worker.run_once()
        crashed = await runtime.queue.get_run(runtime.scope, run_id)
        assert crashed.prompt_id is not None
        prompt_id = crashed.prompt_id
        runtime.queue._runs[run_id].lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        assert await runtime.queue.recover_expired() == [run_id]
        adapter.progress_started.clear()

        recovered_worker = _worker(runtime, "wrk_klein_known_cancel_second")
        task = asyncio.create_task(recovered_worker.run_once())
        await asyncio.wait_for(adapter.progress_started.wait(), 1.0)
        await runtime.queue.cancel(runtime.scope, run_id)
        assert await task == run_id

        cancelled = await runtime.queue.get_run(runtime.scope, run_id)
        assert cancelled.status.value == "cancelled"
        assert cancelled.prompt_id == prompt_id
        assert adapter.submit_count == 1
        assert adapter.cancel_count == 1
        assert adapter.prompts[prompt_id].canceled is True


@pytest.mark.asyncio
async def test_klein_submit_retains_accepted_handle_before_cancel(tmp_path: Path) -> None:
    adapter = SubmitBoundaryAdapter()
    runtime = _runtime(tmp_path, adapter=adapter)
    with TestClient(runtime.app) as client:
        run_id, _asset_id = _create_reference_run(runtime, client)
        worker = _worker(runtime, "wrk_klein_submit_cancel_boundary")
        task = asyncio.create_task(worker.run_once())
        await asyncio.wait_for(adapter.submit_started.wait(), 1.0)
        await runtime.queue.cancel(runtime.scope, run_id)
        adapter.submit_release.set()
        assert await task == run_id

        cancelled = await runtime.queue.get_run(runtime.scope, run_id)
        assert cancelled.status.value == "cancelled"
        assert cancelled.prompt_id is not None
        assert adapter.submit_count == 1
        assert adapter.cancel_count == 1
        assert len(adapter.prompts) == 1
        assert adapter.prompts[cancelled.prompt_id].canceled is True


@pytest.mark.asyncio
async def test_klein_known_prompt_transient_progress_retries_same_handle_with_live_lease(tmp_path: Path) -> None:
    adapter = KleinRecoveryAdapter(transient_progress_failures=1)
    runtime = _runtime(tmp_path, adapter=adapter, lease_seconds=1)
    with TestClient(runtime.app) as client:
        run_id, prompt_id = await _recover_prompt(runtime, client, "progress")
        worker = _worker(runtime, "wrk_klein_retry_progress", config=WorkerConfig(
            "wrk_klein_retry_progress",
            poll_seconds=0.01,
            max_poll_seconds=2.0,
        ))
        worker._remote_heartbeat_interval = lambda: 0.02  # type: ignore[method-assign]
        task = asyncio.create_task(worker.run_once())
        while not task.done():
            await asyncio.sleep(0.01)
            assert await runtime.queue.recover_expired() == []
        assert await task == run_id

        completed = await runtime.queue.get_run(runtime.scope, run_id)
        assert completed.status.value == "succeeded"
        assert completed.prompt_id == prompt_id
        assert adapter.submit_count == 1


@pytest.mark.asyncio
async def test_fresh_klein_submit_then_transient_progress_retries_and_reconciles_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = KleinRecoveryAdapter(transient_progress_failures=1)
    runtime = _runtime(tmp_path, adapter=adapter)
    canvas_store = object()
    canvas_calls: list[str] = []

    async def reconcile(_scope: ScopeContext, *, run_id: str, store: Any) -> None:
        assert store is canvas_store
        canvas_calls.append(run_id)

    monkeypatch.setattr(worker_runner, "reconcile_canvas_bindings", reconcile)
    with TestClient(runtime.app) as client:
        run_id, _asset_id = _create_reference_run(runtime, client)
        worker = _worker(runtime, "wrk_klein_fresh_retry_progress", canvas_store=canvas_store)
        assert await worker.run_once() == run_id

        completed = await runtime.queue.get_run(runtime.scope, run_id)
        assert completed.status.value == "succeeded"
        assert completed.prompt_id is not None
        assert adapter.submit_count == 1
        assert len(runtime.queue._output_versions) == 1
        assert canvas_calls == [run_id]


@pytest.mark.asyncio
async def test_fresh_klein_immediate_success_with_one_poll_attempt_still_ingests(tmp_path: Path) -> None:
    adapter = KleinRecoveryAdapter()
    runtime = _runtime(tmp_path, adapter=adapter)
    with TestClient(runtime.app) as client:
        run_id, _asset_id = _create_reference_run(runtime, client)
        worker = _worker(runtime, "wrk_klein_one_poll", config=WorkerConfig(
            "wrk_klein_one_poll",
            poll_seconds=0.01,
            max_poll_seconds=2.0,
            max_poll_attempts=1,
        ))
        assert await worker.run_once() == run_id
        completed = await runtime.queue.get_run(runtime.scope, run_id)
        assert completed.status.value == "succeeded"
        assert len(runtime.queue._output_versions) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("read_kind", ("history", "fetch"))
async def test_fresh_klein_transient_history_or_fetch_retries_after_prompt_bind(
    tmp_path: Path,
    read_kind: str,
) -> None:
    adapter = KleinRecoveryAdapter()
    runtime = _runtime(tmp_path, adapter=adapter)
    if read_kind == "history":
        adapter.transient_history_failures = 1
    else:
        adapter.transient_fetch_failures = 1
    with TestClient(runtime.app) as client:
        run_id, _asset_id = _create_reference_run(runtime, client)
        worker = _worker(runtime, f"wrk_klein_fresh_retry_{read_kind}")
        assert await worker.run_once() == run_id

        completed = await runtime.queue.get_run(runtime.scope, run_id)
        assert completed.status.value == "succeeded"
        assert completed.prompt_id is not None
        assert adapter.submit_count == 1
        if read_kind == "history":
            assert adapter.history_calls >= 2
        else:
            assert adapter.fetch_calls >= 2


@pytest.mark.asyncio
@pytest.mark.parametrize("read_kind", ("history", "fetch"))
async def test_klein_known_prompt_transient_history_or_fetch_retries_within_bounds(
    tmp_path: Path,
    read_kind: str,
) -> None:
    adapter = KleinRecoveryAdapter()
    runtime = _runtime(tmp_path, adapter=adapter, lease_seconds=1)
    with TestClient(runtime.app) as client:
        run_id, prompt_id = await _recover_prompt(runtime, client, read_kind)
        if read_kind == "history":
            adapter.transient_history_failures = 1
        else:
            adapter.transient_fetch_failures = 1
        worker = _worker(runtime, f"wrk_klein_retry_{read_kind}", config=WorkerConfig(
            f"wrk_klein_retry_{read_kind}",
            poll_seconds=0.01,
            max_poll_seconds=2.0,
        ))
        worker._remote_heartbeat_interval = lambda: 0.02  # type: ignore[method-assign]
        assert await worker.run_once() == run_id

        completed = await runtime.queue.get_run(runtime.scope, run_id)
        assert completed.status.value == "succeeded"
        assert completed.prompt_id == prompt_id
        assert adapter.submit_count == 1
        if read_kind == "history":
            assert adapter.history_calls >= 2
        else:
            assert adapter.fetch_calls >= 2


@pytest.mark.asyncio
async def test_klein_known_prompt_nonretryable_read_fails_without_retry(tmp_path: Path) -> None:
    adapter = KleinRecoveryAdapter(nonretryable_progress_failures=1)
    runtime = _runtime(tmp_path, adapter=adapter, lease_seconds=1)
    with TestClient(runtime.app) as client:
        run_id, prompt_id = await _recover_prompt(runtime, client, "nonretryable")
        worker = _worker(runtime, "wrk_klein_nonretryable_read", config=WorkerConfig(
            "wrk_klein_nonretryable_read",
            poll_seconds=0.01,
            max_poll_seconds=2.0,
        ))
        assert await worker.run_once() == run_id

        failed = await runtime.queue.get_run(runtime.scope, run_id)
        assert failed.status.value == "failed"
        assert failed.prompt_id == prompt_id
        assert adapter.submit_count == 1


@pytest.mark.asyncio
async def test_klein_transient_read_attempt_exhaustion_is_bounded(tmp_path: Path) -> None:
    adapter = KleinRecoveryAdapter(transient_progress_failures=20)
    runtime = _runtime(tmp_path, adapter=adapter, lease_seconds=1)
    with TestClient(runtime.app) as client:
        run_id, prompt_id = await _recover_prompt(runtime, client, "bounded")
        worker = _worker(runtime, "wrk_klein_retry_bounded", config=WorkerConfig(
            "wrk_klein_retry_bounded",
            poll_seconds=0.001,
            max_poll_seconds=0.2,
            max_poll_attempts=2,
        ))
        assert await worker.run_once() == run_id

        failed = await runtime.queue.get_run(runtime.scope, run_id)
        assert failed.status.value == "failed"
        assert failed.prompt_id == prompt_id
        assert adapter.submit_count == 1
        assert adapter.transient_progress_failures == 18


@pytest.mark.asyncio
async def test_klein_known_prompt_long_read_is_cancelled_at_total_deadline(tmp_path: Path) -> None:
    adapter = KleinRecoveryAdapter(slow_progress=1.0)
    runtime = _runtime(tmp_path, adapter=adapter, lease_seconds=1)
    with TestClient(runtime.app) as client:
        run_id, prompt_id = await _recover_prompt(runtime, client, "long-read")
        worker = _worker(runtime, "wrk_klein_long_read", config=WorkerConfig(
            "wrk_klein_long_read",
            poll_seconds=0.01,
            max_poll_seconds=0.05,
            max_poll_attempts=3,
        ))
        started = time.monotonic()
        assert await worker.run_once() == run_id
        assert time.monotonic() - started < 0.5

        failed = await runtime.queue.get_run(runtime.scope, run_id)
        assert failed.status.value == "failed"
        assert failed.prompt_id == prompt_id
        assert adapter.submit_count == 1


@pytest.mark.asyncio
async def test_klein_preflight_fences_stale_lease_before_submit(tmp_path: Path) -> None:
    adapter = KleinRecoveryAdapter()
    runtime = _runtime(tmp_path, adapter=adapter)
    worker_scope = runtime.scope.model_copy(update={"role": MembershipRole.WORKER})
    created = await runtime.queue.create_run(
        runtime.scope,
        {"prompt": "stale lease must not submit"},
        idempotency_key="flux3-klein-stale-preflight-01",
    )
    lease = await runtime.queue.claim_next(worker_scope, "wrk_klein_stale_preflight")
    assert lease is not None
    await runtime.queue.start(worker_scope, lease)
    runtime.queue._runs[created.run.run_id].lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
    worker = _worker(runtime, "wrk_klein_stale_preflight")
    manifest = ExecutionManifest(
        run_id=created.run.run_id,
        scope=runtime.scope,
        workflow_definition_id=opaque_id("wfd"),
        workflow_version_id=opaque_id("wfv"),
        workflow_hash="a" * 64,
        compiled_graph_hash="b" * 64,
        compiler_version="stale-preflight-test",
    )

    with pytest.raises(FencingError):
        await worker._comfy_call_with_lease(
            created.run.run_id,
            lease,
            lambda: adapter.submit({"0": {"class_type": "SaveImage", "inputs": {}}}, manifest),
        )
    assert adapter.submit_count == 0
