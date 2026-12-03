from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from typing import Any

import pytest

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import (
    ComfyCapabilities,
    ComfyAdapterError,
    FakeComfyAdapter,
    MMH3UpscaleAttestation,
    MMH3_COMFY_CORE_GIT_COMMIT,
    MMH3_UPSCALE_CERTIFIED_PROFILE,
    MMH3_UPSCALE_MODEL_SHA256,
    MMH3_UPSCALE_MODEL_SIZE,
    MMH3_UPSCALE_NODE_GIT_COMMIT,
    comfy_lora_adapter_id,
)
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3_execution import H3_UPSCALE_PROFILE_V2
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph


_MODEL = "minimax_h3_latent_upscaler_3d_fp16.safetensors"
_CERTIFIED_ATTESTATION = MMH3UpscaleAttestation(
    node_git_commit=MMH3_UPSCALE_NODE_GIT_COMMIT,
    comfy_core_git_commit=MMH3_COMFY_CORE_GIT_COMMIT,
    model_sha256=MMH3_UPSCALE_MODEL_SHA256,
    model_size=MMH3_UPSCALE_MODEL_SIZE,
    quality_certified=True,
    quality_profile=MMH3_UPSCALE_CERTIFIED_PROFILE,
)
_MMH3_INPUTS = {
    "MMH3UltimateUpscale": (
        "model",
        "cfg",
        "conditioning",
        "latent",
        "noise",
        "sampler",
        "sigmas",
        "latent_upscale_param",
        "temporal_split_param",
        "spatial_split_param",
    ),
    "MMH3LatentUpscaleWithModelParams": ("model_name", "width", "height", "device", "precision"),
    "MMH3TemporalSplitParams": ("chunk_length", "temporal_overlap", "anchor_strength"),
    "MMH3SpatialSplitParams": (
        "tile_width",
        "tile_height",
        "spatial_w_overlap",
        "spatial_h_overlap",
        "fade_width",
        "fade_height",
        "min_tile_size",
        "overlap_mode",
        "overlap_blend",
    ),
}


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _native_graph() -> dict[str, Any]:
    """A small native H3 graph with the canonical latent/decode topology."""

    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "h3.safetensors"}},
        "2": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5", 0]}},
        "3": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1}},
        "4": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "5": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {"prompt": "", "width": 768, "height": 768, "length": 124},
        },
        "6": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "steps": 4, "denoise": 1.0}},
        "7": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["3", 0],
                "guider": ["2", 0],
                "sampler": ["4", 0],
                "sigmas": ["6", 0],
                "latent_image": ["5", 1],
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["9", 0]}},
        "9": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["7", 0], "vae": ["10", 0]}},
        "10": {"class_type": "VAE", "inputs": {}},
        "11": {"class_type": "CreateVideo", "inputs": {"images": ["8", 0], "audio": ["9", 0]}},
    }


def _capabilities(
    *,
    available: bool = True,
    lora_name: str | None = None,
    mmh3_attestation: MMH3UpscaleAttestation | None = _CERTIFIED_ATTESTATION,
) -> ComfyCapabilities:
    classes = tuple(_MMH3_INPUTS) + (("LoraLoaderModelOnly",) if lora_name else ())
    enums = {"MMH3LatentUpscaleWithModelParams": {"model_name": (_MODEL,)}}
    if lora_name:
        enums["LoraLoaderModelOnly"] = {"lora_name": (lora_name,)}
    return ComfyCapabilities(
        server_version="test",
        object_info_hash=sha256(b"h3-upscale-test").hexdigest(),
        node_classes=classes,
        available=available,
        node_inputs=_MMH3_INPUTS,
        node_input_enums=enums,
        mmh3_attestation=mmh3_attestation,
    )


class _UpscaleAdapter(FakeComfyAdapter):
    def __init__(
        self,
        *,
        available: bool = True,
        lora_name: str | None = None,
        mmh3_attestation: MMH3UpscaleAttestation | None = _CERTIFIED_ATTESTATION,
    ) -> None:
        # Keep the hand-authored capability snapshot in sync with the
        # server-owned H3 LoRA inventory resolver.  The LoRA execution test
        # uses a name-only fake, so no real Comfy model tree is scanned.
        super().__init__(
            h3_lora_folder_names=(lora_name,) if lora_name is not None else (),
        )
        self._upscale_capabilities = _capabilities(
            available=available,
            lora_name=lora_name,
            mmh3_attestation=mmh3_attestation,
        )

    async def capabilities(self) -> ComfyCapabilities:
        return self._upscale_capabilities


class _CaptureSubmitAdapter(_UpscaleAdapter):
    def __init__(self) -> None:
        super().__init__()
        self.submitted_graph: dict[str, Any] | None = None

    async def submit(self, compiled_graph, manifest):
        del manifest
        self.submitted_graph = deepcopy(dict(compiled_graph))
        raise ComfyAdapterError("capture submitted graph")


def _worker(tmp_path, adapter: _UpscaleAdapter) -> StudioWorker:
    return StudioWorker(
        store=object(),
        adapter=adapter,
        storage=CasStorage(tmp_path),
        scope=_scope(),
        config=WorkerConfig("worker-h3-upscale"),
    )


def _node_ids(graph: dict[str, Any], class_type: str) -> list[str]:
    return [str(node_id) for node_id, node in graph.items() if node.get("class_type") == class_type]


@pytest.mark.asyncio
async def test_worker_upscale_off_preserves_graph_and_does_not_need_runtime(tmp_path) -> None:
    adapter = _UpscaleAdapter(available=False)
    worker = _worker(tmp_path, adapter)
    graph = _native_graph()
    before = deepcopy(graph)

    assert await worker._apply_h3_upscale(graph, {"h3_upscale": {"enabled": False}}) == before
    assert await worker._apply_h3_upscale(graph, {}) == before
    assert not _node_ids(graph, "MMH3UltimateUpscale")


@pytest.mark.asyncio
async def test_worker_upscale_on_rechecks_runtime_and_injects_fixed_profile(tmp_path) -> None:
    adapter = _UpscaleAdapter()
    worker = _worker(tmp_path, adapter)
    graph = _native_graph()
    before = deepcopy(graph)

    transformed = await worker._apply_h3_upscale(graph, {"h3_upscale": {"enabled": True}})

    assert graph == before
    assert H3_UPSCALE_PROFILE_V2 == "mmh3_2x_whole_frame_v2"
    assert len(_node_ids(transformed, "MMH3UltimateUpscale")) == 1
    latent_params = transformed[_node_ids(transformed, "MMH3LatentUpscaleWithModelParams")[0]]
    assert latent_params["inputs"] == {
        "model_name": _MODEL,
        "width": 1536,
        "height": 1536,
        "device": "cuda",
        "precision": "fp16",
    }


@pytest.mark.asyncio
async def test_worker_upscale_rejects_mismatched_immutable_profile_pin(tmp_path) -> None:
    worker = _worker(tmp_path, _UpscaleAdapter())
    with pytest.raises(ComfyAdapterError, match="profile pin"):
        await worker._apply_h3_upscale(
            _native_graph(),
            {"h3_upscale": {"enabled": True}},
            upscale_pin={
                "profile_id": "mmh3_2x_balanced_v1",
                "base_dimensions": {"width": 768, "height": 768},
                "target_dimensions": {"width": 1536, "height": 1536},
            },
        )


@pytest.mark.asyncio
async def test_worker_upscale_fails_closed_when_runtime_capability_is_stale(tmp_path) -> None:
    worker = _worker(tmp_path, _UpscaleAdapter(available=False))

    with pytest.raises(ComfyAdapterError, match="runtime capability"):
        await worker._apply_h3_upscale(_native_graph(), {"h3_upscale": {"enabled": True}})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "attestation",
    [
        None,
        MMH3UpscaleAttestation(
            node_git_commit=MMH3_UPSCALE_NODE_GIT_COMMIT,
            comfy_core_git_commit=MMH3_COMFY_CORE_GIT_COMMIT,
            model_sha256=MMH3_UPSCALE_MODEL_SHA256,
            model_size=MMH3_UPSCALE_MODEL_SIZE,
            quality_certified=False,
            quality_profile=MMH3_UPSCALE_CERTIFIED_PROFILE,
        ),
        MMH3UpscaleAttestation(
            node_git_commit="stale-node-revision",
            comfy_core_git_commit=MMH3_COMFY_CORE_GIT_COMMIT,
            model_sha256=MMH3_UPSCALE_MODEL_SHA256,
            model_size=MMH3_UPSCALE_MODEL_SIZE,
            quality_certified=True,
            quality_profile=MMH3_UPSCALE_CERTIFIED_PROFILE,
        ),
    ],
)
async def test_worker_upscale_fails_closed_without_quality_certification(tmp_path, attestation) -> None:
    worker = _worker(tmp_path, _UpscaleAdapter(mmh3_attestation=attestation))

    with pytest.raises(ComfyAdapterError, match="runtime capability"):
        await worker._apply_h3_upscale(_native_graph(), {"h3_upscale": {"enabled": True}})


@pytest.mark.asyncio
async def test_worker_upscale_uses_final_lora_model_edge(tmp_path) -> None:
    lora_name = "style.safetensors"
    adapter = _UpscaleAdapter(lora_name=lora_name)
    worker = _worker(tmp_path, adapter)
    graph = _native_graph()
    controls = {"h3_upscale": {"enabled": True}, "adapter_id": comfy_lora_adapter_id(lora_name), "adapter_strength": 0.4}

    graph = await worker._apply_h3_lora(graph, controls)
    transformed = await worker._apply_h3_upscale(graph, controls)
    ultimate = transformed[_node_ids(transformed, "MMH3UltimateUpscale")[0]]
    guider = transformed["2"]

    assert guider["inputs"]["model"][0].startswith("__studio_h3_lora")
    assert ultimate["inputs"]["model"] == guider["inputs"]["model"]


@pytest.mark.asyncio
async def test_worker_run_submits_upscaled_graph_after_h3_hydration(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    adapter = _CaptureSubmitAdapter()

    class _Registry:
        def get(self, workflow_version_id, *, scope=None):
            assert workflow_version_id == "wfv_upscale_fixture"
            assert scope is not None
            return {"compiled_graph": h3_native_t2va_graph(width=768, height=768)}

    request = {
        "purpose": "h3_base",
        "workflow_version_id": "wfv_upscale_fixture",
        "h3_mode": "T2VA",
        "h3_application_id": opaque_id("h3a"),
        "h3_revision_id": opaque_id("h3r"),
        "h3_plan_id": opaque_id("h3p"),
        "named_inputs": {
            "prompt": "A safe cinematic test scene.",
            "width": 768,
            "height": 768,
        },
        "workflow_controls": {"h3_upscale": {"enabled": True}},
        "h3_upscale_profile_id": "mmh3_2x_whole_frame_v2",
        "h3_upscale_base_dimensions": {"width": 768, "height": 768},
        "h3_upscale_target_dimensions": {"width": 1536, "height": 1536},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    created = await queue.create_run(scope, request, idempotency_key="h3-worker-upscale-submit")
    worker = StudioWorker(
        queue,
        adapter,
        CasStorage(tmp_path),
        scope,
        WorkerConfig("worker-h3-upscale-submit"),
        workflow_registry=_Registry(),
    )

    assert await worker.run_once() == created.run.run_id
    assert adapter.submitted_graph is not None
    assert len(_node_ids(adapter.submitted_graph, "MMH3UltimateUpscale")) == 1
    run = await queue.get_run(scope, created.run.run_id)
    assert run.status.value == "failed"
