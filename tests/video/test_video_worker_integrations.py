"""73_03 worker統合境界の回帰。

このファイルはGPUや実ComfyUIを起動せず、FakeComfyAdapterをprovider境界に
置く。動画後処理だけは、adapterが返す実際のMP4/AAC bytesに対してserver-owned
FFmpeg/ffprobeを実行する。
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from generation_studio import video_postprocess
from generation_studio.comfy import (
    ComfyAdapterError,
    FakeComfyAdapter,
    comfy_lora_adapter_id,
    comfy_unet_model_id,
)
from generation_studio.core import InMemoryCoreStore
from generation_studio.domain import (
    FencingError,
    MembershipRole,
    RunStatus,
    ScopeContext,
    opaque_id,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from generation_studio.video_media import VideoOutputReference, VideoProbePolicy
from generation_studio.video_postprocess import (
    VideoPostProcessRuntime,
    resolve_ffmpeg_path,
    resolve_ffprobe_path,
)
from PIL import Image

from apps.worker.runner import StudioWorker, WorkerConfig
from tests.backend.test_video_h3_lora import fixture
from tests.video.test_video_worker_h3_routing import _Registry

LORA_A_NAME = "MM-H3 - Integration Motion v1.safetensors"
LORA_B_NAME = "MM-H3 - Integration Detail v2.safetensors"
LORA_A_ID = comfy_lora_adapter_id(LORA_A_NAME)
LORA_B_ID = comfy_lora_adapter_id(LORA_B_NAME)


class _GalleryCoreStore(InMemoryCoreStore):
    """Core projection fake without a durable manifest registry."""

    async def get_manifest(self, scope: ScopeContext, manifest_id: str) -> None:
        del scope, manifest_id


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _worker(
    tmp_path: Path,
    *,
    queue: InMemoryRunQueue | None = None,
    adapter: FakeComfyAdapter | None = None,
    scope: ScopeContext | None = None,
    core_store: InMemoryCoreStore | None = None,
    worker_id: str = "wrk_73_03_worker_integrations",
) -> StudioWorker:
    actual_scope = scope or _scope()
    return StudioWorker(
        queue or InMemoryRunQueue(),
        adapter or FakeComfyAdapter(),
        CasStorage(tmp_path / "cas"),
        actual_scope,
        WorkerConfig(worker_id, output_kind="video", max_output_bytes=256 * 1024 * 1024),
        core_store=core_store,
    )


def _multi_consumer_graph() -> dict[str, Any]:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "h3.safetensors"}},
        "2": {"class_type": "EasyCache", "inputs": {"model": ["1", 0], "reuse_threshold": 0.3}},
        "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "steps": 4}},
        "4": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["9", 0]}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"text": "integration"}},
    }


@pytest.mark.asyncio
async def test_worker_apply_h3_loras_preserves_order_strength_and_all_consumers(tmp_path: Path) -> None:
    """typed配列→live inventory→実worker method→全model consumerを確認する。"""

    adapter = FakeComfyAdapter(
        lora_names=(LORA_A_NAME, LORA_B_NAME),
        h3_lora_folder_names=(LORA_A_NAME, LORA_B_NAME),
    )
    worker = _worker(tmp_path, adapter=adapter)
    graph = _multi_consumer_graph()
    original = copy.deepcopy(graph)
    controls = {
        "h3_loras": [
            {"adapter_id": LORA_A_ID, "strength": 0.35},
            {"adapter_id": LORA_B_ID, "strength": 1.25},
        ]
    }

    transformed = await worker._apply_h3_lora(graph, controls)

    assert graph == original
    assert transformed["__studio_h3_lora"]["inputs"] == {
        "model": ["1", 0],
        "lora_name": LORA_A_NAME,
        "strength_model": 0.35,
    }
    assert transformed["__studio_h3_lora_2"]["inputs"] == {
        "model": ["__studio_h3_lora", 0],
        "lora_name": LORA_B_NAME,
        "strength_model": 1.25,
    }
    for node_id in ("2", "3", "4"):
        assert transformed[node_id]["inputs"]["model"] == ["__studio_h3_lora_2", 0]


@pytest.mark.asyncio
async def test_worker_apply_h3_loras_rejects_stale_second_and_keeps_legacy_controls(tmp_path: Path) -> None:
    """二本目だけが消えたときにfail closedし、旧単一selectionは維持する。"""

    adapter = FakeComfyAdapter(
        lora_names=(LORA_A_NAME, LORA_B_NAME),
        h3_lora_folder_names=(LORA_A_NAME, LORA_B_NAME),
    )
    worker = _worker(tmp_path, adapter=adapter)
    graph = _multi_consumer_graph()
    original = copy.deepcopy(graph)
    controls = {
        "h3_loras": [
            {"adapter_id": LORA_A_ID, "strength": 0.35},
            {"adapter_id": LORA_B_ID, "strength": 1.25},
        ]
    }

    adapter.lora_names = (LORA_A_NAME,)
    adapter.h3_lora_folder_names = (LORA_A_NAME,)
    with pytest.raises(ComfyAdapterError, match="inventory"):
        await worker._apply_h3_lora(graph, controls)
    assert graph == original

    # The historical flat controls remain accepted and only insert the legacy
    # single-loader path.  An omitted controls object remains a no-op.
    adapter.lora_names = (LORA_A_NAME, LORA_B_NAME)
    adapter.h3_lora_folder_names = (LORA_A_NAME, LORA_B_NAME)
    legacy = await worker._apply_h3_lora(
        graph,
        {"adapter_id": LORA_A_ID, "adapter_strength": 0.65},
    )
    assert legacy["__studio_h3_lora"]["inputs"]["lora_name"] == LORA_A_NAME
    assert legacy["__studio_h3_lora"]["inputs"]["strength_model"] == 0.65
    assert "__studio_h3_lora_2" not in legacy
    assert await worker._apply_h3_lora(graph, {}) == graph


class _RealCpuVideoAdapter(FakeComfyAdapter):
    """Fake Comfy transport carrying a real local MP4/AAC payload."""

    def __init__(self, video_bytes: bytes, poster_bytes: bytes, *, unet_name: str) -> None:
        super().__init__(
            auto_complete=True,
            output=video_bytes,
            unet_names=(unet_name,),
            h3_folder_names=(unet_name,),
        )
        self.raw_video = bytes(video_bytes)
        self.poster_bytes = bytes(poster_bytes)
        self.submitted_graph: dict[str, Any] | None = None

    async def submit(self, compiled_graph: dict[str, Any], manifest: Any):
        graph = copy.deepcopy(dict(compiled_graph))
        # The marker is transport-owned fake behavior, added after the worker
        # has bound and validated the server registry graph.
        graph["media"] = "video"
        self.submitted_graph = graph
        submitted = await super().submit(graph, manifest)
        self.prompts[submitted.prompt_id].outputs["0"] = self.raw_video
        return submitted

    async def history(self, prompt_id: str):
        history = await super().history(prompt_id)
        poster_filename = f"first-frame-{prompt_id}.png"
        poster_subfolder = f"fake/{prompt_id}"
        poster = {
            "filename": poster_filename,
            "subfolder": poster_subfolder,
            "type": "output",
            "mime_type": "image/png",
        }
        video_metadata = {
            "mime_type": "video/mp4",
            "width": 32,
            "height": 24,
            "duration_ms": 1500,
            "frame_rate": 8.0,
            "video_codec": "h264",
            "has_audio": True,
            "audio": {
                "codec": "aac",
                "channels": 2,
                "sample_rate_hz": 32000,
                "duration_ms": 1500,
            },
            "poster": {
                "checksum": hashlib.sha256(self.poster_bytes).hexdigest(),
                "byte_size": len(self.poster_bytes),
                "mime_type": "image/png",
            },
        }
        for node_output in history.get("outputs", {}).values():
            for entries in node_output.values():
                for entry in entries:
                    if isinstance(entry, dict) and str(entry.get("filename", "")).endswith(".mp4"):
                        entry["video_metadata"] = dict(video_metadata)
                        entry["poster"] = dict(poster)
        return history

    async def fetch_output(self, reference: Any) -> bytes:
        if isinstance(reference, VideoOutputReference):
            return await super().fetch_output(reference)
        if reference.filename == f"first-frame-{reference.prompt_id}.png":
            return self.poster_bytes
        return await super().fetch_output(reference)


def _build_real_cpu_mp4(tmp_path: Path) -> tuple[bytes, bytes]:
    ffmpeg = resolve_ffmpeg_path()
    ffprobe = resolve_ffprobe_path()
    if ffmpeg is None or ffprobe is None:
        pytest.skip("server-owned FFmpeg/ffprobe is unavailable")
    source_path = tmp_path / "moving-source.mp4"
    poster_path = tmp_path / "moving-source-poster.png"
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x24:rate=8:duration=1.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=32000:duration=1.5",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-shortest",
            "-movflags",
            "+faststart",
            str(source_path),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-i",
            str(source_path),
            "-map",
            "0:v:0",
            "-frames:v",
            "1",
            "-an",
            "-f",
            "image2",
            "-c:v",
            "png",
            str(poster_path),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    video_bytes = source_path.read_bytes()
    poster_bytes = poster_path.read_bytes()
    source_path.unlink(missing_ok=True)
    poster_path.unlink(missing_ok=True)
    return video_bytes, poster_bytes


async def _run_real_cpu_video_variant(
    *,
    fixture_state: Any,
    video_bytes: bytes,
    poster_bytes: bytes,
    root: Path,
    core_store: InMemoryCoreStore,
    enabled: bool,
    unet_name: str,
    monkeypatch: pytest.MonkeyPatch,
    ordinal: int,
) -> tuple[Any, Any, Any]:
    body = copy.deepcopy(fixture_state.body)
    body["workflow_selection"] = fixture_state.selector.as_selection().model_dump(mode="json")
    body["workflow_selection"]["named_parameters"] = [{"name": "seed", "value": 0}]
    body["idempotency_key"] = f"worker-integrations-x04-{ordinal}-plan"
    body["media_settings"]["poster"]["enabled"] = True
    if enabled:
        body["media_settings"]["postprocess"] = {
            "frame_interpolation": True,
            "target_fps": 16.0,
            "upscale": True,
            "scale": 2.0,
        }
    else:
        body["media_settings"].pop("postprocess", None)
    plan = await fixture_state.store.create_plan(
        fixture_state.scope,
        body,
        idempotency_key=body["idempotency_key"],
    )
    preview = await fixture_state.store.preview_plan(
        fixture_state.scope,
        plan.video_plan_id,
        idempotency_key=f"worker-integrations-x04-{ordinal}-preview",
    )
    application = await fixture_state.store.apply_preview(
        fixture_state.scope,
        preview.video_preview_id,
        idempotency_key=f"worker-integrations-x04-{ordinal}-apply",
        expected_preview_checksum=preview.preview_checksum,
    )
    job = await fixture_state.store.run_application(
        fixture_state.scope,
        application.video_application_id,
        proposal_checksum=application.proposal_checksum,
        idempotency_key=f"worker-integrations-x04-{ordinal}-run",
    )
    adapter = _RealCpuVideoAdapter(video_bytes, poster_bytes, unet_name=unet_name)
    storage = CasStorage(root / f"cas-{ordinal}")
    worker_scope = fixture_state.scope.model_copy(update={"role": MembershipRole.WORKER})
    runtime = VideoPostProcessRuntime(
        ffmpeg=resolve_ffmpeg_path(),
        ffprobe=resolve_ffprobe_path(),
        work_root=root / f"postprocess-{ordinal}",
    )
    monkeypatch.setattr(
        video_postprocess.VideoPostProcessRuntime,
        "from_environment",
        classmethod(lambda cls, **_kwargs: runtime),
    )
    worker = StudioWorker(
        fixture_state.queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig(
            f"wrk_73_03_x04_{ordinal}",
            output_kind="video",
            max_output_bytes=256 * 1024 * 1024,
            video_probe_policy=VideoProbePolicy(require_poster=True),
        ),
        core_store=core_store,
        video_store=fixture_state.store,
        workflow_registry=_Registry(),
    )
    assert await worker.run_once() == job.run_id
    completed = await fixture_state.queue.get_run(worker_scope, job.run_id)
    assert completed.status == RunStatus.SUCCEEDED, completed.quarantine_reason
    assert completed.output_version_id is not None
    asset = next(
        item
        for item in fixture_state.queue._assets.values()
        if item.asset_id in completed.output_asset_ids and item.mime_type == "video/mp4"
    )
    version = fixture_state.queue._output_versions[completed.output_version_id]
    return completed, asset, version


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True], ids=["postprocess-off", "postprocess-on"])
async def test_real_cpu_video_plan_worker_cas_typed_output_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
) -> None:
    """通常VideoPlan→Preview→Apply→Run→Worker→CAS→typed outputを実測する。"""

    video_bytes, poster_bytes = _build_real_cpu_mp4(tmp_path)
    original_checksum = hashlib.sha256(video_bytes).hexdigest()
    f = fixture(native=True)
    unet_name = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    f.selector = f.selector.model_copy(
        update={"model_id": comfy_unet_model_id(unet_name), "workflow_version_id": "wfv_h3_video_01"}
    )
    f.registry.register(f.selector, workspace_id=f.scope.workspace_id, project_id=f.scope.project_id)
    body = copy.deepcopy(f.body)
    body["workflow_selection"] = f.selector.as_selection().model_dump(mode="json")
    body["idempotency_key"] = f"worker-integrations-{int(enabled)}-plan"
    body["media_settings"]["poster"]["enabled"] = True
    if enabled:
        body["media_settings"]["postprocess"] = {
            "frame_interpolation": True,
            "target_fps": 16.0,
            "upscale": True,
            "scale": 2.0,
        }
    else:
        body["media_settings"].pop("postprocess", None)

    plan = await f.store.create_plan(f.scope, body, idempotency_key=body["idempotency_key"])
    preview = await f.store.preview_plan(f.scope, plan.video_plan_id)
    application = await f.store.apply_preview(
        f.scope,
        preview.video_preview_id,
        idempotency_key=f"worker-integrations-{int(enabled)}-apply",
        expected_preview_checksum=preview.preview_checksum,
    )
    job = await f.store.run_application(
        f.scope,
        application.video_application_id,
        proposal_checksum=application.proposal_checksum,
        idempotency_key=f"worker-integrations-{int(enabled)}-run",
    )

    adapter = _RealCpuVideoAdapter(video_bytes, poster_bytes, unet_name=unet_name)
    storage = CasStorage(tmp_path / "worker-cas")
    core_store = _GalleryCoreStore(f.queue)
    worker_scope = f.scope.model_copy(update={"role": MembershipRole.WORKER})
    # Keep postprocess temporary children in the requested test-only tree.
    runtime = VideoPostProcessRuntime(
        ffmpeg=resolve_ffmpeg_path(),
        ffprobe=resolve_ffprobe_path(),
        work_root=tmp_path / "postprocess-work",
    )
    monkeypatch.setattr(
        video_postprocess.VideoPostProcessRuntime,
        "from_environment",
        classmethod(lambda cls, **_kwargs: runtime),
    )
    worker = StudioWorker(
        f.queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig(
            f"wrk_73_03_video_{int(enabled)}",
            output_kind="video",
            max_output_bytes=256 * 1024 * 1024,
            video_probe_policy=VideoProbePolicy(require_poster=True),
        ),
        video_store=f.store,
        workflow_registry=_Registry(),
        core_store=core_store,
    )

    assert await worker.run_once() == job.run_id
    completed = await f.queue.get_run(worker_scope, job.run_id)
    assert completed.status == RunStatus.SUCCEEDED, completed.quarantine_reason
    assert completed.output_version_id is not None
    assert adapter.raw_video == video_bytes

    asset = next(
        item
        for item in f.queue._assets.values()
        if item.asset_id in completed.output_asset_ids and item.mime_type == "video/mp4"
    )
    assert storage.verify(asset.storage_key, asset.checksum)
    facts = asset.metadata["video_execution"]
    assert facts["prompt"] == plan.prompt
    assert facts["actual_seed"] == 0
    assert facts["seed_evidence"] == "comfy_bound_graph"
    assert facts["seed_provenance"] == "unreported"
    assert facts["models"][0]["model_name"] == unet_name
    assert facts["graph_source"] == "worker_bound"
    assert len(facts["execution_graph_hash"]) == 64
    version = f.queue._output_versions[completed.output_version_id]
    assert version.provenance_json["generation_result"] == facts
    gallery = await core_store.list_gallery(f.scope)
    assert len(gallery) == 1
    assert gallery[0].output_version_id == completed.output_version_id
    assert gallery[0].asset_id == asset.asset_id
    assert gallery[0].checksum == asset.checksum == version.checksum
    probe = asset.metadata["video_probe"]
    assert (probe["width"], probe["height"]) == ((64, 48) if enabled else (32, 24))
    assert probe["frame_rate"] == pytest.approx(16.0 if enabled else 8.0, abs=0.1)
    assert probe["has_audio"] is True
    assert probe["audio"]["codec"] == "aac"
    assert probe["audio"]["channels"] == 2
    assert probe["audio"]["sample_rate_hz"] == 32000

    if enabled:
        postprocess = asset.metadata["video_postprocess"]
        assert version.provenance_json["video_postprocess"] == postprocess
        assert postprocess["input_checksum"] == original_checksum
        assert postprocess["output_checksum"] == asset.checksum
        assert [step["operation"] for step in postprocess["processing_history"]] == [
            "frame_interpolation",
            "upscale",
        ]
        assert [
            postprocess["input_metadata"]["width"],
            postprocess["input_metadata"]["height"],
        ] == [32, 24]
        assert [
            postprocess["output_metadata"]["width"],
            postprocess["output_metadata"]["height"],
        ] == [64, 48]
        assert postprocess["output_metadata"]["has_audio"] is True
    else:
        assert asset.checksum == original_checksum
        assert "video_postprocess" not in asset.metadata
        assert "video_postprocess" not in version.provenance_json

    # InMemoryRunQueue deliberately keeps the related poster CAS object out of
    # its Asset table, while the canonical video metadata pins its storage key.
    # Read that exact CAS object to verify dimensions of the final poster.
    poster_storage_key = asset.metadata["poster_storage_key"]
    assert storage.verify(poster_storage_key, asset.metadata["video_probe"]["poster"]["checksum"])
    with storage.open(poster_storage_key) as handle, Image.open(handle) as poster_image:
        assert poster_image.size == ((64, 48) if enabled else (32, 24))
    assert any(
        event["run_id"] == job.run_id and event["event_type"] == "run.succeeded"
        for event in f.queue._events
    )

    # A fresh worker instance only observes the durable queue/CAS state and
    # does not submit a second fake provider operation.
    reloaded = StudioWorker(
        f.queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig(f"wrk_73_03_video_reload_{int(enabled)}", output_kind="video"),
        video_store=f.store,
        workflow_registry=_Registry(),
        core_store=core_store,
    )
    assert await reloaded.run_once() is None
    reloaded_plan = await f.store.get_plan(f.scope, plan.video_plan_id)
    reloaded_job = await f.store.get_job(f.scope, job.video_job_id)
    if enabled:
        assert reloaded_plan.media_settings.postprocess is not None
    else:
        assert reloaded_plan.media_settings.postprocess is None
    assert reloaded_job.status == "succeeded"
    assert len(reloaded_job.outputs) == 1
    assert reloaded_job.outputs[0].checksum == asset.checksum
    assert reloaded_job.outputs[0].audio.enabled is True
    assert reloaded_job.outputs[0].poster.enabled is True
    reloaded_gallery = await core_store.list_gallery(f.scope)
    assert len(reloaded_gallery) == 1
    assert reloaded_gallery[0].output_version_id == completed.output_version_id
    assert reloaded_gallery[0].checksum == asset.checksum


@pytest.mark.asyncio
async def test_x04_video_postprocess_variants_persist_gallery_and_compare(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同一T2V入力のOFF/ON成果物をGallery→Compareへ保存する。"""

    video_bytes, poster_bytes = _build_real_cpu_mp4(tmp_path)
    original_checksum = hashlib.sha256(video_bytes).hexdigest()
    fixture_state = fixture(native=True)
    unet_name = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    fixture_state.selector = fixture_state.selector.model_copy(
        update={"model_id": comfy_unet_model_id(unet_name), "workflow_version_id": "wfv_h3_video_01"}
    )
    fixture_state.registry.register(
        fixture_state.selector,
        workspace_id=fixture_state.scope.workspace_id,
        project_id=fixture_state.scope.project_id,
    )
    core_store = _GalleryCoreStore(fixture_state.queue)
    results = []
    for ordinal, enabled in enumerate((False, True)):
        results.append(
            await _run_real_cpu_video_variant(
                fixture_state=fixture_state,
                video_bytes=video_bytes,
                poster_bytes=poster_bytes,
                root=tmp_path,
                core_store=core_store,
                enabled=enabled,
                unet_name=unet_name,
                monkeypatch=monkeypatch,
                ordinal=ordinal,
            )
        )

    off_run, off_asset, off_version = results[0]
    on_run, on_asset, on_version = results[1]
    assert off_run.request_json["prompt"] == on_run.request_json["prompt"]
    assert off_run.request_json["named_inputs"] == on_run.request_json["named_inputs"] == {"seed": 0}
    assert off_run.request_json["asset_bindings"] == on_run.request_json["asset_bindings"] == []
    for key in ("workflow_version_id", "video_selector_id", "model_id", "adapter_id"):
        assert off_run.request_json[key] == on_run.request_json[key]
    off_settings = dict(off_run.request_json["media_settings"])
    on_settings = dict(on_run.request_json["media_settings"])
    off_settings.pop("postprocess", None)
    on_settings.pop("postprocess", None)
    assert off_settings == on_settings
    assert off_version.provenance_json["generation_result"]["actual_seed"] == 0
    assert on_version.provenance_json["generation_result"]["actual_seed"] == 0
    assert off_asset.checksum == original_checksum
    assert on_asset.checksum != off_asset.checksum

    gallery = await core_store.list_gallery(fixture_state.scope)
    assert len(gallery) == 2
    gallery_by_output = {item.output_version_id: item for item in gallery}
    assert gallery_by_output[off_version.output_version_id].checksum == off_asset.checksum
    assert gallery_by_output[on_version.output_version_id].checksum == on_asset.checksum

    compare = await core_store.create_compare(
        fixture_state.scope,
        {
            "gallery_ids": [item.gallery_id for item in gallery],
            "group_by": "seed",
            "idempotency_key": "video-x04-compare-01",
        },
    )
    compare_id = compare.compare_id
    loaded = await core_store.get_compare(fixture_state.scope, compare_id)
    assert loaded.compare_id == compare_id
    assert tuple(loaded.gallery_ids) == tuple(item.gallery_id for item in gallery)
    assert {item.output_version_id for item in loaded.source_snapshots} == {
        off_version.output_version_id,
        on_version.output_version_id,
    }
    assert {item.checksum for item in loaded.source_snapshots} == {
        off_asset.checksum,
        on_asset.checksum,
    }


async def _active_postprocess_worker(tmp_path: Path) -> tuple[StudioWorker, InMemoryRunQueue, ScopeContext, Any, Any]:
    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(
        scope,
        {
            "purpose": "video_prompt",
            "output_kind": "video",
            "prompt": "lease test",
            "video_plan_id": "vpl_73_03_lease_test",
            "video_application_id": "vapp_73_03_lease_test",
            "video_job_id": "vjob_73_03_lease_test",
        },
        idempotency_key="worker-integrations-lease-run",
    )
    lease = await queue.claim_next(worker_scope, "wrk_73_03_lease")
    assert lease is not None
    await queue.start(worker_scope, lease)
    worker = _worker(
        tmp_path,
        queue=queue,
        adapter=FakeComfyAdapter(),
        scope=worker_scope,
        worker_id="wrk_73_03_lease",
    )
    run = await queue.get_run(worker_scope, created.run.run_id)
    return worker, queue, scope, lease, run


@pytest.mark.asyncio
async def test_worker_postprocess_renews_short_lease_until_fake_operation_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, queue, scope, lease, run = await _active_postprocess_worker(tmp_path)
    started = asyncio.Event()
    cleaned = asyncio.Event()
    heartbeat_count = 0
    result = SimpleNamespace(output_bytes=b"processed")

    async def fake_postprocess(*_args: Any, **_kwargs: Any) -> Any:
        started.set()
        try:
            await asyncio.sleep(0.65)
        finally:
            cleaned.set()
        return result

    original_heartbeat = worker._heartbeat

    async def heartbeat(renewed_lease: Any) -> Any:
        nonlocal heartbeat_count
        heartbeat_count += 1
        return await original_heartbeat(renewed_lease)

    monkeypatch.setattr(video_postprocess, "postprocess_video", fake_postprocess)
    monkeypatch.setattr(worker, "_heartbeat", heartbeat)
    processed, renewed = await worker._postprocess_video_with_lease(
        lease,
        run,
        b"input",
        {},
        poster_enabled=False,
    )

    assert processed is result
    assert renewed.expires_at > lease.expires_at
    assert heartbeat_count >= 1
    assert started.is_set() and cleaned.is_set()
    assert (await queue.get_run(scope, run.run_id)).output_version_id is None
    assert not queue._assets


@pytest.mark.asyncio
async def test_worker_postprocess_cancel_stops_only_fake_child_and_publishes_no_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, queue, scope, lease, run = await _active_postprocess_worker(tmp_path)
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def fake_postprocess(*_args: Any, **_kwargs: Any) -> Any:
        started.set()
        try:
            await asyncio.sleep(10)
        finally:
            cleaned.set()
        return SimpleNamespace(output_bytes=b"should-not-publish")

    monkeypatch.setattr(video_postprocess, "postprocess_video", fake_postprocess)
    operation = asyncio.create_task(
        worker._postprocess_video_with_lease(lease, run, b"input", {}, poster_enabled=False)
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    await queue.cancel(scope, run.run_id)
    processed, _ = await asyncio.wait_for(operation, timeout=2)

    cancelled = await queue.get_run(scope, run.run_id)
    assert processed is None
    assert cancelled.status == RunStatus.CANCELLED
    assert cleaned.is_set()
    assert cancelled.output_version_id is None
    assert not queue._assets


@pytest.mark.asyncio
async def test_worker_postprocess_fence_loss_cleans_fake_child_and_publishes_no_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker, queue, _scope_owner, lease, run = await _active_postprocess_worker(tmp_path)
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def fake_postprocess(*_args: Any, **_kwargs: Any) -> Any:
        started.set()
        try:
            await asyncio.sleep(10)
        finally:
            cleaned.set()
        return SimpleNamespace(output_bytes=b"stale-worker-output")

    async def lose_fence(_lease: Any) -> Any:
        raise FencingError("test fence loss")

    monkeypatch.setattr(video_postprocess, "postprocess_video", fake_postprocess)
    monkeypatch.setattr(worker, "_heartbeat", lose_fence)
    operation = asyncio.create_task(
        worker._postprocess_video_with_lease(lease, run, b"input", {}, poster_enabled=False)
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    with pytest.raises(FencingError, match="fence"):
        await asyncio.wait_for(operation, timeout=2)

    stale = await queue.get_run(worker.scope, run.run_id)
    assert cleaned.is_set()
    assert stale.status == RunStatus.RUNNING
    assert stale.output_version_id is None
    assert not queue._assets
