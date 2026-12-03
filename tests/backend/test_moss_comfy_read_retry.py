"""MOSS known-prompt Comfy read retry coverage (CPU-only)."""

from __future__ import annotations

import asyncio
import io
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import ComfyAdapterError, ComfyCapabilities, FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.moss_image_profiles import (
    MOSS_IMAGE_CLIP_TYPE,
    MOSS_IMAGE_DMD_PROFILE,
    MOSS_IMAGE_DMD_SELECTION_ID,
    MOSS_IMAGE_ENCODER_FILENAME,
    MOSS_IMAGE_FILENAME,
    MOSS_IMAGE_REQUIRED_NODES,
    MOSS_IMAGE_VAE_FILENAME,
)
from generation_studio.moss_image_workflows import (
    BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID,
    builtin_moss_image_workflow_definition,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from generation_studio.workflow import WorkflowRegistry
from PIL import Image

from apps.api.main import create_app
from apps.worker.runner import StudioWorker, WorkerConfig


class MossDmdCatalog(ImageCatalogRegistry):
    def __init__(self, *, dmd_refs: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._dmd_refs = dict(dmd_refs)

    def resolve(self, selection: Any, *, capabilities: Any = None) -> Any:
        resolved = super().resolve(selection, capabilities=capabilities)
        if resolved.image_model_selection_id != MOSS_IMAGE_DMD_SELECTION_ID:
            return resolved
        return {**resolved.model_dump(mode="python"), **self._dmd_refs}


def _png_payload() -> bytes:
    image = Image.new("RGB", (1, 1), (17, 34, 51))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class MossReadRetryAdapter(FakeComfyAdapter):
    def __init__(
        self,
        *,
        transient_progress_failures: int = 0,
        transient_history_failures: int = 0,
        transient_fetch_failures: int = 0,
        nonretryable_progress_failures: int = 0,
        crash_progress_once: bool = False,
    ) -> None:
        super().__init__(
            lora_names=tuple(item.filename for item in MOSS_IMAGE_DMD_PROFILE.dmd_loras),
            unet_names=(MOSS_IMAGE_FILENAME,),
            sampler_names=("euler",),
            scheduler_names=("sgm_uniform",),
            extra_node_classes=tuple(MOSS_IMAGE_REQUIRED_NODES),
            extra_node_input_enums={
                "CLIPLoader": {
                    "clip_name": (MOSS_IMAGE_ENCODER_FILENAME,),
                    "type": (MOSS_IMAGE_CLIP_TYPE,),
                },
                "VAELoader": {"vae_name": (MOSS_IMAGE_VAE_FILENAME,)},
            },
        )
        self.transient_progress_failures = transient_progress_failures
        self.transient_history_failures = transient_history_failures
        self.transient_fetch_failures = transient_fetch_failures
        self.nonretryable_progress_failures = nonretryable_progress_failures
        self.crash_progress_once = crash_progress_once
        self.progress_calls = 0
        self.history_calls = 0
        self.fetch_calls = 0

    async def progress(self, prompt_id: str):
        self.progress_calls += 1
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
        return await super().history(prompt_id)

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


class RuntimeFixture:
    def __init__(self, tmp_path: Path, adapter: MossReadRetryAdapter, *, lease_seconds: int = 30) -> None:
        self.scope = ScopeContext(
            principal_id=opaque_id("prn"),
            session_id=opaque_id("ses"),
            workspace_id=opaque_id("wsp"),
            project_id=opaque_id("prj"),
            role=MembershipRole.OWNER,
        )
        self.adapter = adapter
        self.queue = InMemoryRunQueue(lease_seconds=lease_seconds)
        self.storage = CasStorage(tmp_path / "cas")
        capabilities = ComfyCapabilities(
            server_version="0.41.0",
            object_info_hash="m" * 64,
            node_classes=tuple(sorted(MOSS_IMAGE_REQUIRED_NODES)),
            available=True,
            node_input_enums={
                "UNETLoader": {"unet_name": (MOSS_IMAGE_FILENAME,)},
                "CLIPLoader": {
                    "clip_name": (MOSS_IMAGE_ENCODER_FILENAME,),
                    "type": (MOSS_IMAGE_CLIP_TYPE,),
                },
                "VAELoader": {"vae_name": (MOSS_IMAGE_VAE_FILENAME,)},
                "KSampler": {"sampler_name": ("euler",), "scheduler": ("sgm_uniform",)},
                "LoraLoaderModelOnly": {
                    "lora_name": tuple(item.filename for item in MOSS_IMAGE_DMD_PROFILE.dmd_loras),
                },
            },
        )
        self.workflow_registry = WorkflowRegistry()
        dmd_record = self.workflow_registry.register(
            builtin_moss_image_workflow_definition(MOSS_IMAGE_DMD_PROFILE),
            definition_id=BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID,
        )
        self.registry = MossDmdCatalog(
            capabilities=capabilities,
            dmd_refs={
                "workflow_definition_id": dmd_record.definition_id,
                "workflow_version_id": dmd_record.version_id,
                "workflow_definition_hash": dmd_record.definition_hash,
                "workflow_hash": dmd_record.compiled_graph_hash,
                "compiled_graph_hash": dmd_record.compiled_graph_hash,
                "compiler_version": dmd_record.compiler_version,
            },
        )
        self.app = create_app(
            queue=self.queue,
            adapter=adapter,
            scope=self.scope,
            storage=self.storage,
            image_catalog=self.registry,
            workflow_registry=self.workflow_registry,
        )


def _worker(runtime: RuntimeFixture, worker_id: str, *, config: WorkerConfig | None = None) -> StudioWorker:
    return StudioWorker(
        runtime.queue,
        runtime.adapter,
        runtime.storage,
        runtime.scope.model_copy(update={"role": MembershipRole.WORKER}),
        config or WorkerConfig(worker_id, poll_seconds=0.001, max_poll_seconds=2.0),
        core_store=runtime.app.state.studio.core_store,
        workflow_registry=runtime.app.state.studio.workflow_registry,
    )


def _selection_id(runtime: RuntimeFixture) -> str:
    return next(
        item.image_model_selection_id
        for item in runtime.registry.snapshot().selections
        if item.image_model_selection_id == MOSS_IMAGE_DMD_SELECTION_ID
    )


def _create_run(runtime: RuntimeFixture, client: TestClient, *, key: str) -> str:
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "a warm lantern in a quiet studio",
            "image_model_selection_id": _selection_id(runtime),
            "seed": 0,
            "generation_settings": {
                "steps": 8,
                "cfg": 1.0,
                "width": 1024,
                "height": 1024,
                "lora_1_id": MOSS_IMAGE_DMD_PROFILE.dmd_loras[0].adapter_id,
                "lora_1_strength": MOSS_IMAGE_DMD_PROFILE.dmd_loras[0].default_strength,
                "lora_1_enabled": True,
            },
            "idempotency_key": key,
        },
    )
    assert response.status_code == 202, response.text
    return response.json()["image_generation_id"]


@pytest.mark.asyncio
async def test_moss_fresh_progress_transport_timeout_retries_and_publishes_once(tmp_path: Path) -> None:
    adapter = MossReadRetryAdapter(transient_progress_failures=1)
    runtime = RuntimeFixture(tmp_path, adapter)
    with TestClient(runtime.app) as client:
        run_id = _create_run(runtime, client, key="moss-read-retry-progress-01")
        worker = _worker(runtime, "wrk_moss_retry_progress")
        assert await worker.run_once() == run_id

        completed = await runtime.queue.get_run(runtime.scope, run_id)
        assert completed.status.value == "succeeded"
        assert completed.prompt_id is not None
        assert adapter.submit_count == 1
        assert adapter.progress_calls >= 2
        assert len(runtime.queue._output_versions) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("read_kind", ("history", "fetch"))
async def test_moss_known_prompt_transient_history_or_fetch_retries_and_publishes_once(
    tmp_path: Path,
    read_kind: str,
) -> None:
    adapter = MossReadRetryAdapter(
        transient_history_failures=1 if read_kind == "history" else 0,
        transient_fetch_failures=1 if read_kind == "fetch" else 0,
    )
    runtime = RuntimeFixture(tmp_path, adapter)
    with TestClient(runtime.app) as client:
        run_id = _create_run(runtime, client, key=f"moss-read-retry-{read_kind}-01")
        worker = _worker(runtime, f"wrk_moss_retry_{read_kind}")
        assert await worker.run_once() == run_id

        completed = await runtime.queue.get_run(runtime.scope, run_id)
        assert completed.status.value == "succeeded"
        assert completed.prompt_id is not None
        assert adapter.submit_count == 1
        assert len(runtime.queue._output_versions) == 1
        if read_kind == "history":
            assert adapter.history_calls >= 2
        else:
            assert adapter.fetch_calls >= 2


@pytest.mark.asyncio
async def test_moss_known_prompt_persistent_retryable_read_is_bounded_and_keeps_prompt(
    tmp_path: Path,
) -> None:
    adapter = MossReadRetryAdapter(transient_progress_failures=20)
    runtime = RuntimeFixture(tmp_path, adapter, lease_seconds=1)
    with TestClient(runtime.app) as client:
        run_id = _create_run(runtime, client, key="moss-read-retry-bounded-01")
        worker = _worker(
            runtime,
            "wrk_moss_retry_bounded",
            config=WorkerConfig(
                "wrk_moss_retry_bounded",
                poll_seconds=0.001,
                max_poll_seconds=0.2,
                max_poll_attempts=2,
            ),
        )
        assert await worker.run_once() == run_id

        failed = await runtime.queue.get_run(runtime.scope, run_id)
        assert failed.status.value == "failed"
        assert failed.prompt_id is not None
        assert adapter.submit_count == 1
        assert adapter.transient_progress_failures == 18
        assert len(runtime.queue._output_versions) == 0


@pytest.mark.asyncio
async def test_moss_known_prompt_nonretryable_read_fails_without_retry(tmp_path: Path) -> None:
    adapter = MossReadRetryAdapter(nonretryable_progress_failures=1)
    runtime = RuntimeFixture(tmp_path, adapter)
    with TestClient(runtime.app) as client:
        run_id = _create_run(runtime, client, key="moss-read-retry-nonretryable-01")
        worker = _worker(runtime, "wrk_moss_nonretryable")
        assert await worker.run_once() == run_id

        failed = await runtime.queue.get_run(runtime.scope, run_id)
        assert failed.status.value == "failed"
        assert failed.prompt_id is not None
        assert adapter.progress_calls == 1
        assert adapter.submit_count == 1


@pytest.mark.asyncio
async def test_moss_existing_prompt_recovery_retries_reads_without_resubmit(tmp_path: Path) -> None:
    adapter = MossReadRetryAdapter(crash_progress_once=True)
    runtime = RuntimeFixture(tmp_path, adapter, lease_seconds=1)
    with TestClient(runtime.app) as client:
        run_id = _create_run(runtime, client, key="moss-read-retry-recovery-01")
        first_worker = _worker(runtime, "wrk_moss_recovery_first")
        with pytest.raises(asyncio.CancelledError):
            await first_worker.run_once()

        crashed = await runtime.queue.get_run(runtime.scope, run_id)
        assert crashed.status.value == "running"
        assert crashed.prompt_id is not None
        prompt_id = crashed.prompt_id
        runtime.queue._runs[run_id].lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        assert await runtime.queue.recover_expired() == [run_id]

        adapter.unet_names = ()
        adapter.lora_names = ()
        adapter.sampler_names = ()
        adapter.scheduler_names = ()
        adapter.extra_node_classes = ()
        adapter.extra_node_input_enums = {}
        second_worker = _worker(runtime, "wrk_moss_recovery_second")

        async def forbidden_bind(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("MOSS existing-prompt recovery must not bind against live inventory")

        second_worker._bind_image_graph = forbidden_bind  # type: ignore[method-assign]
        assert await second_worker.run_once() == run_id

        completed = await runtime.queue.get_run(runtime.scope, run_id)
        assert completed.status.value == "succeeded"
        assert completed.prompt_id == prompt_id
        assert adapter.submit_count == 1
        assert len(runtime.queue._output_versions) == 1
