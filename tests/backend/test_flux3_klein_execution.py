from __future__ import annotations

import asyncio
import copy
import io
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import ComfyAdapterError, ComfyCapabilities, FakeComfyAdapter
from generation_studio.domain import FencingError, MembershipRole, ScopeContext, opaque_id
from generation_studio.flux3_klein_profiles import (
    FLUX3_KLEIN_BASE_MODEL_ID,
    FLUX3_KLEIN_BASE_SELECTION_ID,
    FLUX3_KLEIN_CLIP_TYPE,
    FLUX3_KLEIN_ENGINE_ID,
    FLUX3_KLEIN_FAMILY_ID,
    FLUX3_KLEIN_REQUIRED_NODES,
    FLUX3_KLEIN_SD_MODEL_ID,
    FLUX3_KLEIN_SD_SELECTION_ID,
    FLUX3_KLEIN_UPSAMPLER_FILENAME,
)
from generation_studio.flux3_klein_readiness import expectation_for_selection
from generation_studio.flux3_klein_refine import Flux3KleinEditRequest
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from PIL import Image

import apps.api.main as api_main
import apps.worker.runner as worker_runner
from apps.api.main import _safe_image_generation_snapshot, create_app
from apps.worker.runner import StudioWorker, WorkerConfig


def _png_payload(seed: int = 0) -> bytes:
    """Return a valid, checksum-distinct 1x1 PNG for one reference slot."""

    image = Image.new(
        "RGB",
        (1, 1),
        (seed % 256, (seed * 17) % 256, (seed * 31) % 256),
    )
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class KleinFakeComfyAdapter(FakeComfyAdapter):
    """CPU-only Comfy boundary with a 0.41 Klein object-info fixture."""

    async def capabilities(self) -> ComfyCapabilities:
        node_classes = tuple(
            sorted(
                FLUX3_KLEIN_REQUIRED_NODES
                | {"CLIPTextEncode", "KSampler", "VAEDecode", "SaveImage"}
            )
        )
        return ComfyCapabilities(
            server_version="0.41.3",
            object_info_hash="k" * 64,
            node_classes=node_classes,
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
                "KSampler": {
                    "sampler_name": ("euler",),
                    "scheduler": ("simple",),
                },
            },
            frontend_version="1.55.17",
            workflow_templates_version="0.11.87",
        )

    async def history(self, prompt_id: str) -> dict[str, Any]:
        history = await super().history(prompt_id)
        # The official graph's TextGenerate output is a typed text receipt;
        # keep it in fake history so CPU runs exercise the same fail-closed
        # capture path as production Comfy history.
        prompt = self.prompts.get(prompt_id)
        original = ""
        if prompt is not None:
            node = prompt.graph.get("12")
            if isinstance(node, dict):
                inputs = node.get("inputs")
                value = inputs.get("prompt") if isinstance(inputs, dict) else None
                if isinstance(value, str):
                    original = value
        outputs = history.setdefault("outputs", {})
        expanded = f"expanded: {original}" if original else "expanded prompt"
        outputs["12"] = {"text": [expanded]}
        outputs["16"] = {"text": [expanded]}
        return history


class RetryKleinFakeComfyAdapter(KleinFakeComfyAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.submit_attempts = 0

    async def submit(self, compiled_graph: dict[str, Any], manifest: Any) -> Any:
        self.submit_attempts += 1
        if self.submit_attempts == 1:
            raise ComfyAdapterError("synthetic transient submit failure")
        return await super().submit(compiled_graph, manifest)


class UnverifiedKleinWorkflowRegistry:
    """Durable-reader-shaped fixture with live model inventory but no verify."""

    is_fake = False

    def __init__(self, record: dict[str, Any]) -> None:
        self.record = record

    async def list_definitions(self, _scope: ScopeContext) -> list[dict[str, Any]]:
        return [{
            "versions": [{
                "workflow_version_id": self.record["workflow_version_id"],
                "definition_hash": self.record["definition_hash"],
            }]
        }]

    async def get_version(self, _scope: ScopeContext, version_id: str) -> dict[str, Any]:
        assert version_id == self.record["workflow_version_id"]
        return dict(self.record)


@dataclass
class RuntimeFixture:
    scope: ScopeContext
    adapter: KleinFakeComfyAdapter
    queue: InMemoryRunQueue
    storage: CasStorage
    registry: ImageCatalogRegistry
    app: Any


def _runtime(tmp_path: Path, *, adapter: KleinFakeComfyAdapter | None = None) -> RuntimeFixture:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    adapter = adapter or KleinFakeComfyAdapter()
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(capabilities=capabilities)
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path / "cas")
    app = create_app(
        queue=queue,
        adapter=adapter,
        scope=scope,
        storage=storage,
        image_catalog=registry,
    )
    return RuntimeFixture(scope, adapter, queue, storage, registry, app)


def _selection_id(registry: ImageCatalogRegistry, model_id: str) -> str:
    return next(
        item.image_model_selection_id
        for item in registry.snapshot().selections
        if item.model_id == model_id
    )


def _upload(client: TestClient, suffix: int = 0) -> str:
    payload = _png_payload(suffix)
    response = client.post(
        "/api/v1/assets",
        content=payload,
        headers={"content-type": "image/png"},
    )
    assert response.status_code == 201, response.text
    return response.json()["asset_id"]


def _worker(runtime: RuntimeFixture, *, worker_id: str, canvas_store: Any = None) -> StudioWorker:
    worker_scope = runtime.scope.model_copy(update={"role": MembershipRole.WORKER})
    return StudioWorker(
        runtime.queue,
        runtime.adapter,
        runtime.storage,
        worker_scope,
        WorkerConfig(worker_id, poll_seconds=0.001, max_poll_seconds=2.0),
        core_store=runtime.app.state.studio.core_store,
        workflow_registry=runtime.app.state.studio.workflow_registry,
        canvas_store=canvas_store,
    )


def test_flux3_klein_unverified_durable_workflow_is_rejected_before_run_store_or_comfy(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path)
    selection = {
        "image_model_selection_id": FLUX3_KLEIN_BASE_SELECTION_ID,
        "engine_id": FLUX3_KLEIN_ENGINE_ID,
        "family_id": FLUX3_KLEIN_FAMILY_ID,
        "model_id": FLUX3_KLEIN_BASE_MODEL_ID,
        "workflow_binding": {"workflow": "builtin_flux3_klein"},
    }
    expectation = expectation_for_selection(selection, "t2i")
    assert expectation is not None
    runtime.app.state.studio.workflow_registry = UnverifiedKleinWorkflowRegistry({
        "workflow_definition_id": "wfd_unverified_klein",
        "workflow_version_id": "wfv_unverified_klein",
        "definition_hash": expectation.definition_hash,
        "compiled_graph_hash": expectation.compiled_graph_hash,
        "compiler_version": "studio-compiler/1",
        "immutable": True,
        "active": False,
        "verification": "unverified",
    })
    selected_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
    with TestClient(runtime.app) as client:
        response = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "must fail before enqueue",
                "image_model_selection_id": selected_id,
                "generation_settings": {"steps": 32, "cfg": 4.0, "width": 1024, "height": 768},
                "idempotency_key": "flux3-klein-unverified-durable-01",
            },
        )
    assert response.status_code == 503, response.text
    assert response.json()["error"]["code"] == "workflow_unavailable"
    assert len(runtime.queue._runs) == 0
    assert runtime.adapter.submit_count == 0


def test_flux3_klein_worker_official_edit_callback_uses_crop_and_fetches_child(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path)
    with TestClient(runtime.app) as client:
        selected_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
        submit = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "base image",
                "image_model_selection_id": selected_id,
                "generation_settings": {
                    "steps": 32,
                    "cfg": 4.0,
                    "width": 1024,
                    "height": 768,
                },
                "idempotency_key": "flux3-klein-edit-callback-01",
            },
        )
        assert submit.status_code == 202, submit.text
        run_id = submit.json()["image_generation_id"]
    worker = _worker(runtime, worker_id="wrk_flux3_edit_callback")
    run = asyncio.run(runtime.queue.get_run(runtime.scope, run_id))
    manifest = worker._manifest(run)
    child_prompt_ids: list[str] = []
    child_receipts: list[dict[str, Any]] = []
    request = Flux3KleinEditRequest(
        kind="face",
        bbox=(8.0, 8.0, 40.0, 40.0),
        crop_box=(4, 4, 44, 44),
        crop_bytes=_png_payload(91),
        mask_png=_png_payload(92),
        prompt="Refine the face while preserving identity.",
        confidence=0.9,
    )
    output = asyncio.run(
        worker._execute_flux3_klein_edit(
            run,
            manifest,
            request,
            child_prompt_ids=child_prompt_ids,
            child_receipts=child_receipts,
        )
    )
    assert output.startswith(b"\x89PNG")
    assert child_receipts
    child = runtime.adapter.prompts[child_receipts[0]["prompt_id"]]
    assert child.graph["17"]["inputs"]["images.image0"]


@pytest.mark.asyncio
async def test_flux3_klein_edit_callback_reenters_parent_event_loop_without_cross_loop_pool(
    tmp_path: Path,
) -> None:
    runtime = await asyncio.to_thread(_runtime, tmp_path)
    worker = _worker(runtime, worker_id="wrk_flux3_edit_loop")
    selection_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
    selection = runtime.registry.resolve(
        {
            "image_model_selection_id": selection_id,
            "generation_settings": {"steps": 32, "cfg": 4.0},
        }
    ).model_dump(mode="json")
    selection = {
        key: selection[key]
        for key in api_main.ImageExecutionSelection.model_fields
        if key in selection
    }
    run = (
        await runtime.queue.create_run(
            runtime.scope,
            {
                "purpose": "image_generation",
                "output_kind": "image",
                "executor_kind": "comfy",
                "prompt": "loop",
                "input_asset_ids": [],
                "image_selection": selection,
            },
            idempotency_key="flux3-klein-edit-loop-01",
            enqueue=False,
        )
    ).run
    manifest = worker._manifest(run)
    calls: list[str] = []

    async def fake_edit(*_args: Any, **_kwargs: Any) -> bytes:
        calls.append("same-loop")
        return b"child"

    worker._execute_flux3_klein_edit = fake_edit  # type: ignore[method-assign]
    child_ids: list[str] = []
    callback = worker._flux3_klein_edit_callback(
        run,
        manifest,
        child_prompt_ids=child_ids,
        parent_loop=asyncio.get_running_loop(),
    )
    # The callback is intentionally sync for the refine thread, while the
    # actual adapter work re-enters the worker's existing event loop.
    result = await asyncio.to_thread(callback, object())
    assert result == b"child"
    assert calls == ["same-loop"]


@pytest.mark.asyncio
async def test_flux3_klein_child_edit_cancellation_cancels_provider_prompt(
    tmp_path: Path,
) -> None:
    class SlowAdapter(KleinFakeComfyAdapter):
        def __init__(self) -> None:
            super().__init__(auto_complete=False)

        async def progress(self, prompt_id: str):
            await asyncio.sleep(10.0)
            return await super().progress(prompt_id)

    adapter = SlowAdapter()
    runtime = await asyncio.to_thread(_runtime, tmp_path, adapter=adapter)
    selection_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
    selection = runtime.registry.resolve(
        {
            "image_model_selection_id": selection_id,
            "generation_settings": {"steps": 32, "cfg": 4.0},
        }
    ).model_dump(mode="json")
    selection = {
        key: selection[key]
        for key in api_main.ImageExecutionSelection.model_fields
        if key in selection
    }
    created = await runtime.queue.create_run(
        runtime.scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "comfy",
            "prompt": "cancel child edit",
            "input_asset_ids": [],
            "image_selection": selection,
            "generation_settings": dict(selection.get("settings") or {}),
            "workflow_key": "builtin_flux3_klein",
        },
        idempotency_key="flux3-klein-edit-cancel-01",
        enqueue=False,
    )
    run = created.run
    worker = _worker(runtime, worker_id="wrk_flux3_edit_cancel")
    manifest = worker._manifest(run)
    request = Flux3KleinEditRequest(
        kind="face",
        bbox=(8.0, 8.0, 40.0, 40.0),
        crop_box=(4, 4, 44, 44),
        crop_bytes=_png_payload(171),
        mask_png=_png_payload(172),
        prompt="Refine the face.",
        confidence=0.9,
    )
    task = asyncio.create_task(worker._execute_flux3_klein_edit(run, manifest, request))
    for _ in range(100):
        if adapter.prompts:
            break
        await asyncio.sleep(0.01)
    assert adapter.prompts
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adapter.cancel_count == 1


@pytest.mark.asyncio
async def test_flux3_klein_postprocess_fence_cancels_only_active_child_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FenceAwareAdapter(KleinFakeComfyAdapter):
        def __init__(self) -> None:
            super().__init__(auto_complete=False)
            self.child_prompt_id: str | None = None
            self.child_progress_started = asyncio.Event()
            self.child_progress_cancelled = asyncio.Event()
            self.cancelled_prompt_ids: list[str] = []

        async def submit(self, compiled_graph: dict[str, Any], manifest: Any) -> Any:
            submission = await super().submit(compiled_graph, manifest)
            self.child_prompt_id = submission.prompt_id
            return submission

        async def progress(self, prompt_id: str) -> Any:
            if prompt_id == self.child_prompt_id:
                self.child_progress_started.set()
                try:
                    await asyncio.sleep(10.0)
                except asyncio.CancelledError:
                    self.child_progress_cancelled.set()
                    raise
            return await super().progress(prompt_id)

        async def cancel(self, prompt_id: str) -> None:
            self.cancelled_prompt_ids.append(prompt_id)
            await super().cancel(prompt_id)

    adapter = FenceAwareAdapter()
    runtime = await asyncio.to_thread(_runtime, tmp_path, adapter=adapter)
    worker = _worker(runtime, worker_id="wrk_flux3_postprocess_fence")
    selection_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
    selection = runtime.registry.resolve(
        {
            "image_model_selection_id": selection_id,
            "generation_settings": {"steps": 32, "cfg": 4.0, "width": 64, "height": 64},
        }
    ).model_dump(mode="json")
    selection = {
        key: selection[key]
        for key in api_main.ImageExecutionSelection.model_fields
        if key in selection
    }
    created = await runtime.queue.create_run(
        runtime.scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "comfy",
            "prompt": "fence active child",
            "input_asset_ids": [],
            "image_selection": selection,
            "generation_settings": dict(selection.get("settings") or {}),
            "face_refine_enabled": True,
            "workflow_key": "builtin_flux3_klein",
        },
        idempotency_key="flux3-klein-postprocess-fence-01",
        enqueue=True,
    )
    lease = await worker._claim()
    assert lease is not None
    run = await worker._start(lease)
    manifest = worker._manifest(run)

    unrelated = await adapter._submit_graph({})
    adapter.prompts[unrelated.prompt_id].status = "running"

    async def lose_fence(_lease: Any) -> Any:
        await adapter.child_progress_started.wait()
        raise FencingError("synthetic postprocess fence loss")

    monkeypatch.setattr(worker, "_remote_heartbeat_interval", lambda: 0.001)
    monkeypatch.setattr(worker, "_heartbeat", lose_fence)
    detector = lambda _source, kind: [
        {"kind": kind, "bbox": (16.0, 16.0, 48.0, 48.0), "confidence": 0.99}
    ]
    monkeypatch.setattr(
        worker,
        "config",
        replace(worker.config, flux3_klein_detector=detector),
    )
    source_buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (211, 17, 31)).save(source_buffer, format="PNG")

    operation = asyncio.create_task(
        worker._postprocess_generated_image(
            run,
            lease,
            source_buffer.getvalue(),
            "image/png",
            (64, 64),
            manifest=manifest,
        )
    )
    with pytest.raises(FencingError, match="fence"):
        await asyncio.wait_for(operation, timeout=2.0)

    assert adapter.child_prompt_id is not None
    assert adapter.child_progress_cancelled.is_set()
    assert adapter.child_prompt_id in adapter.cancelled_prompt_ids
    assert unrelated.prompt_id not in adapter.cancelled_prompt_ids
    assert adapter.prompts[adapter.child_prompt_id].canceled is True
    assert adapter.prompts[unrelated.prompt_id].canceled is False
    assert runtime.queue._output_versions == {}
    assert runtime.queue._assets == {}


def test_flux3_klein_refine_keeps_private_original_asset_and_receipt(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path)
    with TestClient(runtime.app) as client:
        selected_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
        submit = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "refine face",
                "image_model_selection_id": selected_id,
                "generation_settings": {
                    "steps": 32,
                    "cfg": 4.0,
                    "width": 1024,
                    "height": 768,
                    "face_refine_enabled": True,
                },
                "idempotency_key": "flux3-klein-refine-private-01",
            },
        )
        assert submit.status_code == 202, submit.text
        run_id = submit.json()["image_generation_id"]

    def detect(_source: bytes, kind: str) -> list[dict[str, object]]:
        del kind
        return []

    def edit(request: Flux3KleinEditRequest) -> bytes:
        raise AssertionError("edit must not run for zero detections")

    worker_scope = runtime.scope.model_copy(update={"role": MembershipRole.WORKER})
    worker = StudioWorker(
        runtime.queue,
        runtime.adapter,
        runtime.storage,
        worker_scope,
        WorkerConfig(
            "wrk_flux3_refine_private",
            poll_seconds=0.001,
            max_poll_seconds=2.0,
            flux3_klein_detector=detect,
            flux3_klein_edit_callback=edit,
        ),
        core_store=runtime.app.state.studio.core_store,
        workflow_registry=runtime.app.state.studio.workflow_registry,
    )
    assert asyncio.run(worker.run_once()) == run_id
    completed = asyncio.run(runtime.queue.get_run(runtime.scope, run_id))
    assert completed.status.value == "succeeded"
    output = runtime.queue._output_versions[completed.output_version_id]
    receipt = output.provenance_json["flux3_klein"]
    assert receipt["original_asset_id"].startswith("ast_")
    assert len(receipt["original_checksum"]) == 64
    assert receipt["refine"]["original_source_retained"] is True
    related = output.provenance_json.get("related_assets", [])
    assert related == []
    original = next(
        asset
        for asset in runtime.queue._assets.values()
        if asset.asset_id == receipt["original_asset_id"]
    )
    assert original.metadata["visibility"] == "public"


@pytest.mark.parametrize(
    ("model_id", "selection_id", "variant", "steps", "cfg", "width", "height", "seed"),
    (
        (
            FLUX3_KLEIN_SD_MODEL_ID,
            FLUX3_KLEIN_SD_SELECTION_ID,
            "distilled",
            20,
            1.2,
            768,
            512,
            7301001,
        ),
        (
            FLUX3_KLEIN_BASE_MODEL_ID,
            FLUX3_KLEIN_BASE_SELECTION_ID,
            "base",
            32,
            4.0,
            1024,
            768,
            7301002,
        ),
    ),
)
def test_flux3_klein_cpu_api_worker_history_and_canvas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    selection_id: str,
    variant: str,
    steps: int,
    cfg: float,
    width: int,
    height: int,
    seed: int,
) -> None:
    runtime = _runtime(tmp_path)
    canvas_calls: list[tuple[str, str | None]] = []
    canvas_store = object()

    async def reconcile(scope: ScopeContext, *, run_id: str, store: Any) -> None:
        assert store is canvas_store
        committed = await runtime.queue.get_run(scope, run_id)
        canvas_calls.append((committed.status.value, committed.output_version_id))

    monkeypatch.setattr(worker_runner, "reconcile_canvas_bindings", reconcile)
    with TestClient(runtime.app) as client:
        catalog = client.get("/api/v1/image-generation/catalog")
        assert catalog.status_code == 200
        catalog_payload = catalog.json()
        klein = [
            item
            for item in catalog_payload["selections"]
            if item["model_id"] in {FLUX3_KLEIN_SD_MODEL_ID, FLUX3_KLEIN_BASE_MODEL_ID}
        ]
        assert {item["model_id"] for item in klein} == {
            FLUX3_KLEIN_SD_MODEL_ID,
            FLUX3_KLEIN_BASE_MODEL_ID,
        }
        assert all(item["available"] for item in klein)
        selected_id = _selection_id(runtime.registry, model_id)
        assert selected_id == selection_id
        submit = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": f"synthetic {variant} fox",
                "negative_prompt": "",
                "seed": seed,
                "image_model_selection_id": selected_id,
                "generation_settings": {
                    "steps": steps,
                    "cfg": cfg,
                    "width": width,
                    "height": height,
                },
                "idempotency_key": f"flux3-klein-cpu-{variant}-t2i-01",
            },
        )
        assert submit.status_code == 202, submit.text
        run_id = submit.json()["image_generation_id"]
        queued = asyncio.run(runtime.queue.get_run(runtime.scope, run_id))
        assert queued.status.value == "queued"
        assert queued.executor_kind == "comfy"
        assert queued.input_asset_ids == ()

        worker = _worker(runtime, worker_id=f"wrk_flux3_{variant}", canvas_store=canvas_store)
        assert asyncio.run(worker.run_once()) == run_id
        completed = asyncio.run(runtime.queue.get_run(runtime.scope, run_id))
        assert completed.status.value == "succeeded"
        assert completed.output_version_id is not None
        assert completed.output_asset_ids
        assert runtime.adapter.submit_count == 1
        assert len(runtime.queue._manifests) == 1
        assert len(runtime.queue._output_versions) == 1
        assert len(runtime.queue._assets) == 1
        assert canvas_calls == [("succeeded", completed.output_version_id)]

        assert completed.prompt_id is not None
        graph = runtime.adapter.prompts[completed.prompt_id].graph
        assert graph["1"]["class_type"] == "UNETLoader"
        expected_unet = (
            "FLUX3/diffusion_models/flux3_image_klein_sd_int8_convrot.safetensors"
            if variant == "distilled"
            else r"FLUX3\diffusion_models\flux3_image_klein_int8_convrot.safetensors"
        )
        assert graph["1"]["inputs"]["unet_name"] == expected_unet
        assert graph["2"]["inputs"]["clip_name"] == (
            "FLUX3/text_encoders/qwen3vl_4b_int8_convrot.safetensors"
        )
        assert graph["3"]["inputs"]["vae_name"] == r"FLUX3\vae\flux2-vae.safetensors"
        assert graph["6"]["class_type"] == "EmptyFlux2LatentImage"
        assert graph["6"]["inputs"] == {"width": width, "height": height, "batch_size": 1}
        assert graph["7"]["inputs"]["steps"] == steps
        assert graph["7"]["inputs"]["cfg"] == cfg
        assert graph["7"]["inputs"]["seed"] == seed
        assert graph["7"]["inputs"]["latent_image"] == ["6", 0]
        assert "17" not in graph

        output_asset = next(
            metadata
            for metadata in runtime.queue._assets.values()
            if metadata.asset_id == completed.output_asset_ids[0]
        )
        with runtime.storage.open(output_asset.storage_key) as stream:
            assert stream.read() == runtime.adapter.output
        history = asyncio.run(runtime.adapter.history(completed.prompt_id))
        assert history["status"]["completed"] is True
        assert history["outputs"]

        job = client.get(f"/api/v1/jobs/{run_id}")
        assert job.status_code == 200, job.text
        # The in-memory API fixture keeps the queue's immutable manifest and
        # the Core projection as separate stores.  Exercise the same safe
        # History serializer directly against the durable queue manifest.
        snapshot = _safe_image_generation_snapshot(
            completed,
            runtime.queue._manifests[run_id],
            catalog=catalog_payload,
        )
        assert snapshot is not None
        assert snapshot.model_selection_id == selected_id
        assert snapshot.model_variant == variant.title()
        assert snapshot.prompt == f"synthetic {variant} fox"
        assert snapshot.settings["steps"] == steps
        assert snapshot.settings["cfg"] == cfg
        assert snapshot.settings["width"] == width
        assert snapshot.settings["height"] == height
        assert snapshot.settings["seed"] == seed
        assert all("/" not in str(value) for value in snapshot.settings.values())


@pytest.mark.parametrize("reference_count", (1, 10))
def test_flux3_klein_cpu_edit_preserves_reference_order_and_parent_assets(
    tmp_path: Path,
    reference_count: int,
) -> None:
    runtime = _runtime(tmp_path)
    with TestClient(runtime.app) as client:
        asset_ids = [_upload(client, index + 1) for index in range(reference_count)]
        parent_before = {
            asset_id: copy.deepcopy(
                next(
                    metadata.model_dump(mode="json")
                    for metadata in runtime.queue._assets.values()
                    if metadata.asset_id == asset_id
                )
            )
            for asset_id in asset_ids
        }
        selection_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
        submit = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "edit the reference sequence",
                "negative_prompt": "keep the subject clean",
                "seed": 7301010 + reference_count,
                "image_model_selection_id": selection_id,
                "input_asset_ids": asset_ids,
                "generation_settings": {
                    "steps": 32,
                    "cfg": 4.0,
                    "width": 1024,
                    "height": 768,
                },
                "idempotency_key": f"flux3-klein-cpu-edit-{reference_count:02d}",
            },
        )
        assert submit.status_code == 202, submit.text
        run_id = submit.json()["image_generation_id"]
        worker = _worker(runtime, worker_id=f"wrk_flux3_edit_{reference_count}")
        assert asyncio.run(worker.run_once()) == run_id
        completed = asyncio.run(runtime.queue.get_run(runtime.scope, run_id))
        assert completed.status.value == "succeeded"
        assert completed.input_asset_ids == tuple(asset_ids)
        assert completed.output_asset_ids[0] not in asset_ids
        assert len(runtime.queue._assets) == reference_count + 1

        assert completed.prompt_id is not None
        graph = runtime.adapter.prompts[completed.prompt_id].graph
        assert graph["17"]["class_type"] == "ReferenceMultiLatent"
        assert graph["7"]["inputs"]["positive"] == ["17", 0]
        assert graph["7"]["inputs"]["negative"] == ["17", 1]
        assert graph["7"]["inputs"]["latent_image"] == ["6", 0]
        assert graph["6"]["inputs"] == {"width": 1024, "height": 768, "batch_size": 1}
        staged_names = [
            graph["17"]["inputs"][f"images.image{index}"][0] for index in range(reference_count)
        ]
        assert staged_names == [str(18 + index) for index in range(reference_count)]
        # The dynamic graph names are paired with the adapter's safe staged
        # input map in insertion order; none is a caller filesystem path.
        staged_graph_names = [
            graph[str(18 + index)]["inputs"]["image"] for index in range(reference_count)
        ]
        assert list(runtime.adapter.staged_inputs) == staged_graph_names
        assert all(
            ".." not in name and not name.startswith(("/", "\\")) for name in staged_graph_names
        )
        assert [runtime.adapter.staged_inputs[name] for name in staged_graph_names] == [
            _png_payload(index + 1) for index in range(reference_count)
        ]

        for asset_id, before in parent_before.items():
            after = next(
                metadata.model_dump(mode="json")
                for metadata in runtime.queue._assets.values()
                if metadata.asset_id == asset_id
            )
            assert after == before


def test_flux3_klein_cpu_region_prompt_keeps_source_index_bbox_ratio_and_parent(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path)
    with TestClient(runtime.app) as client:
        generic_id = _upload(client, 41)
        source_id = _upload(client, 42)
        parent_before = copy.deepcopy(
            next(
                metadata.model_dump(mode="json")
                for metadata in runtime.queue._assets.values()
                if metadata.asset_id == source_id
            )
        )
        selection_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
        semantics = {
            "region_plan": {
                "schema_version": 1,
                "kind": "edit",
                "target_aspect_ratio": "4:3",
                "regions": [
                    {
                        "region_id": "subject",
                        "operation": "move",
                        "description": "red flower",
                        "source_asset_id": source_id,
                        "source_box": {"x": 0.1005, "y": 0.2005, "width": 0.3, "height": 0.4},
                        "target_box": {"x": 0.3005, "y": 0.1005, "width": 0.2, "height": 0.5},
                    }
                ],
            }
        }
        submit = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "move one region",
                "image_model_selection_id": selection_id,
                "input_asset_ids": [generic_id, source_id],
                "image_semantics": semantics,
                "seed": 7301042,
                "generation_settings": {
                    "steps": 32,
                    "cfg": 4.0,
                    "width": 1024,
                    "height": 768,
                },
                "idempotency_key": "flux3-klein-cpu-region-01",
            },
        )
        assert submit.status_code == 202, submit.text
        run_id = submit.json()["image_generation_id"]
        worker = _worker(runtime, worker_id="wrk_flux3_region")
        assert asyncio.run(worker.run_once()) == run_id
        completed = asyncio.run(runtime.queue.get_run(runtime.scope, run_id))
        assert completed.status.value == "succeeded"
        manifest = runtime.queue._manifests[run_id]
        assert manifest.image_semantics is not None
        assert manifest.image_semantics.region_plan is not None
        assert manifest.image_semantics.region_plan.target_aspect_ratio == "4:3"

        assert completed.prompt_id is not None
        graph = runtime.adapter.prompts[completed.prompt_id].graph
        # The official graph keeps the region suffix in the server-owned
        # string joiner so TextGenerate sees the same ordered JSON rows.
        rendered_prompt = graph["16"]["inputs"]["string_b"]
        rows = json.loads(rendered_prompt.rsplit("\n", 1)[1])
        assert rows == [
            {
                "id": "subject",
                "desc": "red flower",
                "from": "ref_image_1",
                "src_bbox": [201, 101, 601, 401],
                "tgt_bbox": [101, 301, 601, 501],
            }
        ]
        assert "target_aspect_ratio" not in rendered_prompt
        assert source_id in completed.input_asset_ids
        after = next(
            metadata.model_dump(mode="json")
            for metadata in runtime.queue._assets.values()
            if metadata.asset_id == source_id
        )
        assert after == parent_before


def test_flux3_klein_canvas_region_postprocess_flag_reaches_run_and_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canvas uses the same quality-flag split and Klein worker contract."""

    runtime = _runtime(tmp_path)
    canvas_store = runtime.app.state.studio.canvas_store
    studio = runtime.app.state.studio
    canvas_reconciled: list[str] = []
    original_reconcile = worker_runner.reconcile_canvas_bindings

    async def dispatch(_scope: ScopeContext, node: Any, *, regenerate: bool = False, payload: Any = None) -> dict[str, str]:
        del regenerate
        values = dict(payload or {})
        selection_id = node.execution.model_id
        raw_settings = values.get("generation_settings")
        generation_settings = dict(raw_settings) if isinstance(raw_settings, dict) else {}
        resolved, _catalog = await api_main._resolve_image_selection(
            studio,
            selection_id,
            generation_settings,
            scope=_scope,
        )
        selection = {
            key: resolved[key]
            for key in api_main.ImageExecutionSelection.model_fields
            if key in resolved
        }
        selection["settings"] = dict(resolved.get("settings") or {})
        input_asset_ids = tuple(values.get("input_asset_ids") or ())
        request_payload: dict[str, Any] = {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "comfy",
            "prompt": values.get("request") or node.instruction or node.title,
            "input_asset_ids": list(input_asset_ids),
            "attachment_roles": dict(values.get("attachment_roles") or {}),
            "image_model_selection_id": selection_id,
            "generation_settings": generation_settings,
            "image_semantics": values.get("image_semantics") or {},
            "image_selection": selection,
            "provider_model_id": resolved.get("provider_model_id"),
        }
        for key in ("seed", "negative_prompt", "width", "height"):
            if key in values:
                request_payload[key] = values[key]
        if "auto_mosaic_enabled" in generation_settings:
            request_payload["auto_mosaic_enabled"] = generation_settings["auto_mosaic_enabled"]
        prepared = await api_main.prepare_canonical_image_run(
            studio,
            _scope,
            request_payload,
            generic_input_asset_ids=input_asset_ids,
        )
        created_run = await runtime.queue.create_run(
            _scope,
            prepared,
            idempotency_key=values["idempotency_key"],
            enqueue=True,
        )
        run = created_run.run if hasattr(created_run, "run") else created_run
        return {"run_id": run.run_id}

    # Explicit fake runtimes intentionally keep an injected image seam.  This
    # adapter uses the same canonical Run prepare boundary as production so the
    # HTTP Canvas action still exercises the Klein flag split without changing
    # fake/dev composition globally.
    canvas_store.dispatcher.image_dispatcher = dispatch

    async def reconcile(scope: ScopeContext, *, run_id: str, store: Any) -> None:
        assert store is canvas_store
        await original_reconcile(scope, run_id=run_id, store=store)
        canvas_reconciled.append(run_id)

    monkeypatch.setattr(worker_runner, "reconcile_canvas_bindings", reconcile)
    with TestClient(runtime.app) as client:
        selection_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
        source_id = _upload(client, 73)
        created = client.post("/api/v1/canvases", json={"title": "Klein Canvas quality flag"})
        assert created.status_code == 201, created.text
        canvas_id = created.json()["canvas_id"]
        revision = created.json()

        parent = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": revision["current_revision_id"],
                "expected_revision_checksum": revision["current_revision_checksum"],
                "idempotency_key": "klein-canvas-region-parent-add",
                "payload": {"node": {"kind": "image", "title": "Source"}},
            },
        )
        assert parent.status_code == 201, parent.text
        revision = parent.json()["revision"]
        parent_id = revision["graph"]["nodes"][0]["node_id"]

        bound = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "bind_existing_output",
                "expected_revision_id": revision["revision_id"],
                "expected_revision_checksum": revision["checksum"],
                "idempotency_key": "klein-canvas-region-parent-bind",
                "payload": {
                    "node_id": parent_id,
                    "binding": {"source_type": "asset", "source_id": source_id},
                },
            },
        )
        assert bound.status_code == 201, bound.text
        revision = bound.json()["revision"]

        region_plan = {
            "schema_version": 1,
            "kind": "edit",
            "target_aspect_ratio": "1:1",
            "regions": [
                {
                    "region_id": "subject",
                    "operation": "replace",
                    "description": "a blue cup",
                    "source_box": {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4},
                    "target_box": {"x": 0.3, "y": 0.1, "width": 0.2, "height": 0.5},
                }
            ],
        }
        child = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": revision["revision_id"],
                "expected_revision_checksum": revision["checksum"],
                "idempotency_key": "klein-canvas-region-child-add",
                "payload": {
                    "node": {
                        "kind": "image",
                        "title": "Region child",
                        "instruction": "Replace the cup",
                        "execution": {"kind": "image", "model_id": selection_id},
                    },
                    "branch_source": {
                        "source_node_id": parent_id,
                        "operation": "region_edit",
                        "region_plan": region_plan,
                    },
                },
            },
        )
        assert child.status_code == 201, child.text
        revision = child.json()["revision"]
        child_id = next(
            node["node_id"]
            for node in revision["graph"]["nodes"]
            if node["node_id"] != parent_id
        )

        bad_flag = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "generate",
                "expected_revision_id": revision["revision_id"],
                "expected_revision_checksum": revision["checksum"],
                "idempotency_key": "klein-canvas-region-bad-flag",
                "payload": {
                    "node_id": child_id,
                    "request": "invalid boolean must fail",
                    "generation_settings": {"auto_mosaic_enabled": "false"},
                },
            },
        )
        assert bad_flag.status_code == 422, bad_flag.text

        unknown = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "generate",
                "expected_revision_id": revision["revision_id"],
                "expected_revision_checksum": revision["checksum"],
                "idempotency_key": "klein-canvas-region-unknown-control",
                "payload": {
                    "node_id": child_id,
                    "request": "unknown control must fail",
                    "generation_settings": {"unknown_klein_control": False},
                },
            },
        )
        # Catalog resolution rejects the unknown Klein setting before the
        # shared API boundary; the live Comfy catalog projects that fail-closed
        # ValueError as its existing 503 model-missing envelope.
        assert unknown.status_code in {422, 503}, unknown.text
        assert not runtime.queue._runs

        generated = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "generate",
                "expected_revision_id": revision["revision_id"],
                "expected_revision_checksum": revision["checksum"],
                "idempotency_key": "klein-canvas-region-generate",
                "payload": {
                    "node_id": child_id,
                    "request": "Replace the cup with a blue cup",
                    "seed": 7301073,
                    "generation_settings": {
                        "steps": 32,
                        "cfg": 4.0,
                        "width": 1024,
                        "height": 768,
                        "auto_mosaic_enabled": False,
                    },
                },
            },
        )
        assert generated.status_code == 201, generated.text
        generated_revision = generated.json()["revision"]
        generated_node = next(
            node for node in generated_revision["graph"]["nodes"] if node["node_id"] == child_id
        )
        run_id = generated_node["payload"]["run_id"]
        queued = asyncio.run(runtime.queue.get_run(runtime.scope, run_id))
        assert queued.status.value == "queued"
        request_json = queued.request_json
        assert request_json["auto_mosaic_enabled"] is False
        assert "auto_mosaic_enabled" not in request_json["generation_settings"]
        assert "auto_mosaic_enabled" not in request_json["image_selection"]["settings"]
        assert request_json["generation_settings"]["steps"] == 32
        assert request_json["generation_settings"]["cfg"] == 4.0
        assert request_json["generation_settings"]["width"] == 1024
        assert request_json["generation_settings"]["height"] == 768
        assert request_json["input_asset_ids"] == [source_id]
        assert request_json["image_semantics"]["region_plan"]["regions"][0]["source_asset_id"] == source_id

        worker = _worker(runtime, worker_id="wrk_flux3_canvas_region", canvas_store=canvas_store)
        assert asyncio.run(worker.run_once()) == run_id
        completed = asyncio.run(runtime.queue.get_run(runtime.scope, run_id))
        assert completed.status.value == "succeeded"
        manifest = runtime.queue._manifests[run_id]
        assert manifest.image_selection.settings["steps"] == 32
        assert manifest.image_selection.settings["cfg"] == 4.0
        assert manifest.image_selection.settings["width"] == 1024
        assert manifest.image_selection.settings["height"] == 768
        assert "auto_mosaic_enabled" not in manifest.image_selection.settings
        assert manifest.image_semantics.region_plan is not None
        assert manifest.input_asset_ids == (source_id,)
        assert canvas_reconciled == [run_id]

        current = client.get(f"/api/v1/canvases/{canvas_id}")
        assert current.status_code == 200, current.text
        current_revision = current.json()["revision"]
        regenerated = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "regenerate",
                "expected_revision_id": current_revision["revision_id"],
                "expected_revision_checksum": current_revision["checksum"],
                "idempotency_key": "klein-canvas-region-generate-true",
                "payload": {
                    "node_id": child_id,
                    "request": "retain the enabled postprocess intent",
                    "generation_settings": {
                        "steps": 32,
                        "cfg": 4.0,
                        "width": 1024,
                        "height": 768,
                        "auto_mosaic_enabled": True,
                    },
                },
            },
        )
        assert regenerated.status_code == 201, regenerated.text
        regenerated_node = next(
            node for node in regenerated.json()["revision"]["graph"]["nodes"] if node["node_id"] == child_id
        )
        true_run = asyncio.run(runtime.queue.get_run(runtime.scope, regenerated_node["payload"]["run_id"]))
        assert true_run.request_json["auto_mosaic_enabled"] is True
        assert "auto_mosaic_enabled" not in true_run.request_json["generation_settings"]
        assert "auto_mosaic_enabled" not in true_run.request_json["image_selection"]["settings"]


@pytest.mark.parametrize("flag", (False, True, None))
def test_flux3_klein_prepare_promotes_only_explicit_generation_quality_flag(
    tmp_path: Path,
    flag: bool | None,
) -> None:
    runtime = _runtime(tmp_path)
    selection_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
    resolved = runtime.registry.resolve(
        {
            "image_model_selection_id": selection_id,
            "generation_settings": {"steps": 32, "cfg": 4.0, "width": 1024, "height": 768},
        }
    )
    generation_settings: dict[str, Any] = {
        "steps": 32,
        "cfg": 4.0,
        "width": 1024,
        "height": 768,
    }
    if flag is not None:
        generation_settings["auto_mosaic_enabled"] = flag
    selection_payload = resolved.model_dump(mode="python")
    if flag is None:
        # A catalog echo/default is not caller intent and must not be promoted
        # into the immutable postprocess envelope.
        selection_payload["settings"]["auto_mosaic_enabled"] = True
    prepared = asyncio.run(
        api_main.prepare_canonical_image_run(
            runtime.app.state.studio,
            runtime.scope,
            {
                "purpose": "image_generation",
                "output_kind": "image",
                "executor_kind": "comfy",
                "prompt": "direct prepare quality flag",
                "input_asset_ids": [],
                "image_model_selection_id": selection_id,
                "provider_model_id": resolved.provider_model_id,
                "generation_settings": generation_settings,
                "image_selection": selection_payload,
                "image_semantics": {},
            },
        )
    )
    if flag is None:
        assert "auto_mosaic_enabled" not in prepared
    else:
        assert prepared["auto_mosaic_enabled"] is flag
    assert "auto_mosaic_enabled" not in prepared["generation_settings"]
    assert "auto_mosaic_enabled" not in prepared["image_selection"]["settings"]


def test_flux3_klein_prepare_rejects_quality_flag_type_and_conflict(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    selection_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
    resolved = runtime.registry.resolve(
        {
            "image_model_selection_id": selection_id,
            "generation_settings": {"steps": 32, "cfg": 4.0, "width": 1024, "height": 768},
        }
    )

    def payload(settings: dict[str, Any], **extra: Any) -> dict[str, Any]:
        return {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "comfy",
            "prompt": "direct prepare quality flag",
            "input_asset_ids": [],
            "image_model_selection_id": selection_id,
            "provider_model_id": resolved.provider_model_id,
            "generation_settings": settings,
            "image_selection": resolved.model_dump(mode="python"),
            "image_semantics": {},
            **extra,
        }

    with pytest.raises(ValueError, match="auto_mosaic_enabled must be a boolean"):
        asyncio.run(
            api_main.prepare_canonical_image_run(
                runtime.app.state.studio,
                runtime.scope,
                payload({"auto_mosaic_enabled": "false"}),
            )
        )
    with pytest.raises(ValueError, match="auto_mosaic_enabled controls conflict"):
        asyncio.run(
            api_main.prepare_canonical_image_run(
                runtime.app.state.studio,
                runtime.scope,
                payload({"auto_mosaic_enabled": True}, auto_mosaic_enabled=False),
            )
        )


def test_flux3_klein_cpu_rejects_invalid_selection_typed_i2i_11_refs_and_bad_dimension(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path)
    with TestClient(runtime.app) as client:
        selection_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
        invalid_selection = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "invalid selection",
                "image_model_selection_id": "ims_" + "f" * 32,
                "idempotency_key": "flux3-klein-invalid-selection",
            },
        )
        assert invalid_selection.status_code == 422

        eleven_ids = [_upload(client, index + 60) for index in range(11)]
        too_many = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "too many refs",
                "image_model_selection_id": selection_id,
                "input_asset_ids": eleven_ids,
                "idempotency_key": "flux3-klein-too-many-refs",
            },
        )
        assert too_many.status_code == 422

        typed_i2i = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "typed i2i is not declared",
                "image_model_selection_id": selection_id,
                "input_asset_ids": [eleven_ids[0]],
                "image_semantics": {
                    "image_to_image": {
                        "asset_id": eleven_ids[0],
                        "strength": 0.7,
                        "noise": 0.1,
                    }
                },
                "idempotency_key": "flux3-klein-typed-i2i",
            },
        )
        assert typed_i2i.status_code == 422

        bad_dimension = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "bad dimension",
                "image_model_selection_id": selection_id,
                "generation_settings": {"width": 65, "height": 512},
                "idempotency_key": "flux3-klein-bad-dimension",
            },
        )
        assert bad_dimension.status_code == 422
        assert runtime.adapter.submit_count == 0
        assert runtime.queue._runs == {}


def test_flux3_klein_cpu_retry_reuses_durable_request_and_cas(
    tmp_path: Path,
) -> None:
    adapter = RetryKleinFakeComfyAdapter()
    runtime = _runtime(tmp_path, adapter=adapter)
    with TestClient(runtime.app) as client:
        selection_id = _selection_id(runtime.registry, FLUX3_KLEIN_BASE_MODEL_ID)
        submit = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "retry me",
                "image_model_selection_id": selection_id,
                "seed": 7301099,
                "generation_settings": {"steps": 32, "cfg": 4.0},
                "idempotency_key": "flux3-klein-cpu-retry-01",
            },
        )
        assert submit.status_code == 202, submit.text
        run_id = submit.json()["image_generation_id"]
        worker = _worker(runtime, worker_id="wrk_flux3_retry")
        assert asyncio.run(worker.run_once()) == run_id
        failed = asyncio.run(runtime.queue.get_run(runtime.scope, run_id))
        assert failed.status.value == "failed"
        assert failed.output_version_id is None
        assert adapter.submit_attempts == 1

        retry = client.post(f"/api/v1/jobs/{run_id}/retry")
        assert retry.status_code == 202, retry.text
        assert asyncio.run(worker.run_once()) == run_id
        completed = asyncio.run(runtime.queue.get_run(runtime.scope, run_id))
        assert completed.status.value == "succeeded"
        assert completed.output_version_id is not None
        assert adapter.submit_attempts == 2
        assert len(runtime.queue._assets) == 1
        assert len(runtime.queue._manifests) == 1
        assert len(runtime.queue._output_versions) == 1
