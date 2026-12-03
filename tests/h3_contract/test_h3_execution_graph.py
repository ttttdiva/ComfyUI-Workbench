from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from generation_studio.comfy import (
    ComfyAdapterError,
    FakeComfyAdapter,
    comfy_lora_adapter_id,
    comfy_unet_model_id,
    inject_h3_lora,
)
from generation_studio.assistant_editing import AssistantEditingService, InMemoryAssistantStore
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3 import H3Store
from generation_studio.h3_character_swap import CHARACTER_SWAP_PRESET_ID
from generation_studio.h3_execution import (
    H3_UPSCALE_PROFILE_V2,
    H3ExecutionError,
    bind_h3_execution_graph,
    ensure_continuation_summary,
    inject_h3_ultimate_upscale,
    normalize_h3_canvas,
    normalize_h3_length,
    validate_h3_native_graph,
    validate_native_h3_graph_contract,
)
from generation_studio.llm import InMemoryPromptStore
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from generation_studio.workflow import WorkflowDefinitionInput, WorkflowRegistry

from apps.worker.runner import StudioWorker, WorkerConfig
from tests.h3_contract.h3_graph_fixtures import (
    h3_base_t2va_graph,
    h3_native_rf2va_graph,
    h3_native_t2va_graph,
    h3_reference_rf2va_graph,
)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


@pytest.mark.parametrize(
    ("seconds", "frames", "expected"),
    [
        (5, None, 124),
        (None, 120, 124),
        (None, 124, 124),
    ],
)
def test_normalize_h3_length_snaps_to_17k_plus_5(seconds, frames, expected) -> None:
    assert normalize_h3_length(duration_seconds=seconds, frames=frames) == expected


def test_normalize_h3_canvas_aligns_short_edge() -> None:
    width, height = normalize_h3_canvas(1000, 500)
    assert width % 32 == 0 and height % 32 == 0


@pytest.mark.asyncio
async def test_t2va_prompt_and_length_patched_without_mutating_template(tmp_path) -> None:
    template = h3_base_t2va_graph()
    original = copy.deepcopy(template)
    adapter = FakeComfyAdapter()
    cas = CasStorage(tmp_path)
    cas.ingest(b"frame", mime_type="image/png")
    scope = _scope()

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        return b"frame", "image/png"

    request = {
        "purpose": "h3_base",
        "h3_mode": "T2VA",
        "named_inputs": {"prompt": "A cinematic walk", "frames": 124},
        "workflow_controls": {"seed": 42},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    graph = await bind_h3_execution_graph(h3_base_t2va_graph(), request, scope=scope, adapter=adapter, resolve_asset_bytes=resolve)
    assert graph["5"]["inputs"]["prompt"] == "A cinematic walk"
    assert graph["5"]["inputs"]["length"] == 124
    assert graph["6"]["inputs"]["noise_seed"] == 42
    assert "seed" not in graph["5"]["inputs"]
    assert template == original


@pytest.mark.asyncio
async def test_i2va_wires_load_image_to_first_frame(tmp_path) -> None:
    adapter = FakeComfyAdapter()
    scope = _scope()

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        return b"png-bytes", "image/png"

    request = {
        "purpose": "h3_base",
        "h3_mode": "I2VA",
        "named_inputs": {"prompt": "Animate"},
        "asset_bindings": [
            {
                "source_type": "asset",
                "source_id": opaque_id("ast"),
                "source_checksum": "a" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "first_frame",
            }
        ],
        "reference_bindings": {},
    }
    graph = await bind_h3_execution_graph(h3_base_t2va_graph(), request, scope=scope, adapter=adapter, resolve_asset_bytes=resolve)
    loader = next(node for node in graph.values() if node.get("class_type") == "LoadImage")
    assert loader["inputs"]["image"] in adapter.staged_inputs
    assert graph["5"]["inputs"]["first_frame"][0] in graph


@pytest.mark.asyncio
async def test_frame_observer_receives_uploaded_bytes_and_graph_filename():
    adapter = FakeComfyAdapter()
    observations = []

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        return b"exact-frame", "image/png"

    async def observe(**values):
        observations.append(values)

    request = {"purpose": "h3_base", "h3_mode": "I2VA", "named_inputs": {"prompt": "Animate"},
               "asset_bindings": [{"source_type": "asset", "source_id": "ast_frame", "role": "first_frame"}]}
    graph = await bind_h3_execution_graph(h3_base_t2va_graph(), request, scope=_scope(), adapter=adapter,
                                          resolve_asset_bytes=resolve, staged_frame_observer=observe)
    assert len(observations) == 1
    observed = observations[0]
    loader = graph[graph["5"]["inputs"]["first_frame"][0]]
    assert observed["data"] == b"exact-frame"
    assert observed["source_id"] == "ast_frame"
    assert observed["staged_name"] == loader["inputs"]["image"]
    assert observed["staged_name"] in adapter.staged_inputs


@pytest.mark.asyncio
async def test_reference_wires_flattened_slots_in_no_slot_production_template(tmp_path) -> None:
    adapter = FakeComfyAdapter()
    scope = _scope()
    video_id = opaque_id("ast")
    audio_id = opaque_id("ast")

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        if source_id == video_id:
            return b"video-bytes", "video/mp4"
        return b"audio-bytes", "audio/wav"

    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": ensure_continuation_summary("Continue motion.")},
        "reference_bindings": {"video_1": video_id, "audio_1": audio_id},
        "asset_bindings": [
            {
                "source_type": "asset",
                "source_id": video_id,
                "source_checksum": "a" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": audio_id,
                "source_checksum": "b" * 64,
                "media_type": "audio",
                "label": "<Audio 1>",
                "role": "audio",
            },
        ],
    }
    template = h3_reference_rf2va_graph()
    assert not any(
        key == group or key.startswith(f"{group}.")
        for key in template["5"]["inputs"]
        for group in ("ref_images", "ref_videos", "ref_video_audios", "ref_audios")
    )
    graph = await bind_h3_execution_graph(template, request, scope=scope, adapter=adapter, resolve_asset_bytes=resolve)
    ref_inputs = graph["5"]["inputs"]
    ref_video_components_id = ref_inputs["ref_videos.ref_video_0"][0]
    ref_video_audio_components_id = ref_inputs["ref_video_audios.ref_video_audio_0"][0]
    assert ref_video_components_id in graph
    assert graph[ref_video_components_id]["class_type"] == "GetVideoComponents"
    assert ref_inputs["ref_videos.ref_video_0"][1] == 0
    assert ref_video_audio_components_id == ref_video_components_id
    assert ref_inputs["ref_video_audios.ref_video_audio_0"][1] == 1
    assert ref_inputs["ref_audios.ref_audio_0"][0] in graph
    assert graph[ref_inputs["ref_audios.ref_audio_0"][0]]["class_type"] == "LoadAudio"
    assert not any(key in ref_inputs for key in ("ref_images", "ref_videos", "ref_video_audios", "ref_audios"))
    assert "[video continuation]" in request["named_inputs"]["prompt"].lower()
    for node in graph.values():
        if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
            for value in node["inputs"].values():
                if isinstance(value, str):
                    assert not value.startswith(("ast_", "outv_"))


@pytest.mark.asyncio
async def test_reference_wires_video_from_core_nested_binding(tmp_path) -> None:
    adapter = FakeComfyAdapter()
    scope = _scope()
    output_version_id = opaque_id("outv")
    checksum = "d" * 64

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        assert source_type == "output_version"
        assert source_id == output_version_id
        assert expected_checksum == checksum
        return b"video-bytes", "video/mp4"

    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": ensure_continuation_summary("Continue motion.")},
        "reference_bindings": {
            "video_1": {
                "source_type": "output_version",
                "source_id": output_version_id,
                "checksum": checksum,
                "source_checksum": checksum,
                "asset_id": opaque_id("ast"),
                "mime_type": "video/mp4",
            }
        },
        "asset_bindings": [
            {
                "source_type": "output_version",
                "source_id": output_version_id,
                "source_checksum": checksum,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            }
        ],
    }
    graph = await bind_h3_execution_graph(h3_reference_rf2va_graph(), request, scope=scope, adapter=adapter, resolve_asset_bytes=resolve)
    ref_inputs = graph["5"]["inputs"]
    assert ref_inputs["ref_videos.ref_video_0"][0] in graph
    assert graph[ref_inputs["ref_videos.ref_video_0"][0]]["class_type"] == "GetVideoComponents"
    loader_id = graph[ref_inputs["ref_videos.ref_video_0"][0]]["inputs"]["video"][0]
    assert graph[loader_id]["class_type"] == "LoadVideo"
    for node in graph.values():
        if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
            for value in node["inputs"].values():
                if isinstance(value, str):
                    assert not value.startswith(("ast_", "outv_"))


@pytest.mark.asyncio
async def test_reference_video_without_audio_wires_video_soundtrack_from_components(tmp_path) -> None:
    adapter = FakeComfyAdapter()
    scope = _scope()
    video_id = opaque_id("ast")

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        del scope, source_type, expected_checksum
        return b"video-bytes", "video/mp4"

    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": ensure_continuation_summary("Continue motion.")},
        "reference_bindings": {"video_1": video_id},
        "asset_bindings": [
            {
                "source_type": "asset",
                "source_id": video_id,
                "source_checksum": "a" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
        ],
    }
    graph = await bind_h3_execution_graph(h3_reference_rf2va_graph(), request, scope=scope, adapter=adapter, resolve_asset_bytes=resolve)
    ref_inputs = graph["5"]["inputs"]
    components_id = ref_inputs["ref_videos.ref_video_0"][0]
    assert graph[components_id]["class_type"] == "GetVideoComponents"
    assert ref_inputs["ref_video_audios.ref_video_audio_0"] == [components_id, 1]
    assert "ref_audios.ref_audio_0" not in ref_inputs
    for node in graph.values():
        if isinstance(node, dict) and node.get("class_type") == "LoadAudio":
            raise AssertionError("video-only reference must not create LoadAudio nodes")


@pytest.mark.asyncio
async def test_reference_rebuilds_comfy_dynamiccombo_dotted_slots(tmp_path) -> None:
    """Comfy 0.34's flattened dynamic-combo inputs replace stale slots safely."""
    adapter = FakeComfyAdapter()
    scope = _scope()
    video_id = opaque_id("ast")
    picture_id = opaque_id("ast")
    audio_id = opaque_id("ast")
    graph_template = h3_reference_rf2va_graph()
    graph_template["5"]["inputs"].update(
        {
            "ref_images.ref_image_0": ["stale-image", 0],
            "ref_videos.ref_video_0": ["stale-video", 0],
            "ref_video_audios.ref_video_audio_0": ["stale-video-audio", 0],
            "ref_audios.ref_audio_0": ["stale-audio", 0],
        }
    )

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        del scope, source_type, expected_checksum
        if source_id == video_id:
            return b"video-bytes", "video/mp4"
        if source_id == picture_id:
            return b"picture-bytes", "image/png"
        return b"audio-bytes", "audio/wav"

    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": ensure_continuation_summary("Continue motion.")},
        "reference_bindings": {"video_1": video_id, "picture_1": picture_id, "audio_1": audio_id},
        "asset_bindings": [
            {
                "source_type": "asset",
                "source_id": video_id,
                "source_checksum": "a" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": picture_id,
                "source_checksum": "b" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": audio_id,
                "source_checksum": "c" * 64,
                "media_type": "audio",
                "label": "<Audio 1>",
                "role": "reference",
            },
        ],
    }

    graph = await bind_h3_execution_graph(
        graph_template,
        request,
        scope=scope,
        adapter=adapter,
        resolve_asset_bytes=resolve,
    )
    ref_inputs = graph["5"]["inputs"]
    video_components_id = ref_inputs["ref_videos.ref_video_0"][0]

    assert ref_inputs["ref_images.ref_image_0"][0] in graph
    assert graph[ref_inputs["ref_images.ref_image_0"][0]]["class_type"] == "LoadImage"
    assert graph[video_components_id]["class_type"] == "GetVideoComponents"
    assert ref_inputs["ref_video_audios.ref_video_audio_0"] == [video_components_id, 1]
    assert ref_inputs["ref_audios.ref_audio_0"][0] in graph
    assert graph[ref_inputs["ref_audios.ref_audio_0"][0]]["class_type"] == "LoadAudio"
    assert not any(key in ref_inputs for key in ("ref_images", "ref_videos", "ref_video_audios", "ref_audios"))
    assert not any(
        key.startswith(("ref_images.", "ref_videos.", "ref_video_audios.", "ref_audios."))
        and key
        not in {
            "ref_images.ref_image_0",
            "ref_videos.ref_video_0",
            "ref_video_audios.ref_video_audio_0",
            "ref_audios.ref_audio_0",
        }
        for key in ref_inputs
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("legacy_group", "legacy_value"),
    [
        ("ref_images", {"ref_image_0": ["legacy-image", 0]}),
        ("ref_videos", "legacy-video"),
        ("ref_video_audios", None),
        ("ref_audios", {"ref_audio_0": ["legacy-audio", 0]}),
    ],
)
async def test_reference_rejects_legacy_nested_dynamic_groups(legacy_group, legacy_value) -> None:
    """Legacy nested dynamic groups are invalid ComfyUI 0.34 templates."""

    adapter = FakeComfyAdapter()
    scope = _scope()
    graph_template = h3_reference_rf2va_graph()
    graph_template["5"]["inputs"][legacy_group] = legacy_value
    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": ensure_continuation_summary("Continue motion.")},
        "reference_bindings": {},
        "asset_bindings": [],
    }

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        raise AssertionError("legacy nested input must fail before resolving media")

    with pytest.raises(H3ExecutionError, match="legacy nested dynamic group"):
        await bind_h3_execution_graph(
            graph_template,
            request,
            scope=scope,
            adapter=adapter,
            resolve_asset_bytes=resolve,
        )


@pytest.mark.asyncio
async def test_character_swap_video_does_not_bind_soundtrack_from_components(tmp_path) -> None:
    """Character Swap never binds reference soundtrack or standalone audio."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_PRESET_ID

    adapter = FakeComfyAdapter()
    scope = _scope()
    video_id = opaque_id("ast")
    picture_id = opaque_id("ast")
    audio_id = opaque_id("ast")

    graph_template = h3_reference_rf2va_graph()
    graph_template["5"]["inputs"].update(
        {
            "ref_video_audios.ref_video_audio_0": ["stale-video-audio", 0],
            "ref_audios.ref_audio_0": ["stale-audio", 0],
        }
    )

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        del scope, source_type, expected_checksum
        if source_id == video_id:
            return b"video-bytes", "video/mp4"
        if source_id == picture_id:
            return b"picture-bytes", "image/png"
        raise AssertionError(f"Character Swap must not resolve audio source {source_id}")

    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": ensure_continuation_summary("Character Swap motion.")},
        "workflow_controls": {"pipeline_preset_id": CHARACTER_SWAP_PRESET_ID},
        "reference_bindings": {"video_1": video_id, "picture_1": picture_id, "audio_1": audio_id},
        "asset_bindings": [
            {
                "source_type": "asset",
                "source_id": video_id,
                "source_checksum": "a" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": picture_id,
                "source_checksum": "b" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            },
        ],
    }
    graph = await bind_h3_execution_graph(graph_template, request, scope=scope, adapter=adapter, resolve_asset_bytes=resolve)
    ref_inputs = graph["5"]["inputs"]

    # Video should still bind to ref_videos.ref_video_0
    components_id = ref_inputs["ref_videos.ref_video_0"][0]
    assert graph[components_id]["class_type"] == "GetVideoComponents"

    # Picture should bind to ref_images.ref_image_0
    picture_node_id = ref_inputs["ref_images.ref_image_0"][0]
    assert graph[picture_node_id]["class_type"] == "LoadImage"

    # Audio should NOT be bound for Character Swap
    assert not any(key.startswith("ref_video_audios.") for key in ref_inputs)
    assert not any(key.startswith("ref_audios.") for key in ref_inputs)
    assert not any(key in ref_inputs for key in ("ref_videos", "ref_images", "ref_video_audios", "ref_audios"))


@pytest.mark.asyncio
async def test_character_swap_rebuilds_dotted_video_and_image_without_audio_prefix(tmp_path) -> None:
    """Character Swap uses flattened video/image slots and leaves no audio slot."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_PRESET_ID

    adapter = FakeComfyAdapter()
    scope = _scope()
    video_id = opaque_id("ast")
    picture_id = opaque_id("ast")
    graph_template = h3_reference_rf2va_graph()
    graph_template["5"]["inputs"].update(
        {
            "ref_images.ref_image_0": ["stale-image", 0],
            "ref_videos.ref_video_0": ["stale-video", 0],
            "ref_video_audios.ref_video_audio_0": ["stale-video-audio", 0],
        }
    )

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        del scope, source_type, expected_checksum
        if source_id == video_id:
            return b"video-bytes", "video/mp4"
        return b"picture-bytes", "image/png"

    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": ensure_continuation_summary("Character Swap motion.")},
        "workflow_controls": {"pipeline_preset_id": CHARACTER_SWAP_PRESET_ID},
        "reference_bindings": {"video_1": video_id, "picture_1": picture_id},
        "asset_bindings": [
            {
                "source_type": "asset",
                "source_id": video_id,
                "source_checksum": "a" * 64,
                "media_type": "video",
                "label": "<Video 1>",
                "role": "reference",
            },
            {
                "source_type": "asset",
                "source_id": picture_id,
                "source_checksum": "b" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            },
        ],
    }

    graph = await bind_h3_execution_graph(
        graph_template,
        request,
        scope=scope,
        adapter=adapter,
        resolve_asset_bytes=resolve,
    )
    ref_inputs = graph["5"]["inputs"]
    video_components_id = ref_inputs["ref_videos.ref_video_0"][0]

    assert graph[video_components_id]["class_type"] == "GetVideoComponents"
    assert graph[ref_inputs["ref_images.ref_image_0"][0]]["class_type"] == "LoadImage"
    assert "ref_video_audios.ref_video_audio_0" not in ref_inputs
    assert not any(key.startswith("ref_video_audios.") for key in ref_inputs)
    assert not any(key in ref_inputs for key in ("ref_videos", "ref_images", "ref_audios"))


@pytest.mark.asyncio
async def test_character_swap_prepare_pin_reaches_reference_node_prompt_without_mutating_revision() -> None:
    """The execution pin wins over the proposal prompt all the way to Comfy."""

    scope = _scope()
    natural_request = "中央の人物を添付画像の人物に置き換える。"
    video_id = opaque_id("ast")
    picture_id = opaque_id("ast")
    video_binding = {
        "source_type": "asset",
        "source_id": video_id,
        "source_checksum": "a" * 64,
        "media_type": "video",
        "label": "<Video 1>",
        "role": "reference",
    }
    picture_binding = {
        "source_type": "asset",
        "source_id": picture_id,
        "source_checksum": "b" * 64,
        "media_type": "picture",
        "label": "<Picture 1>",
        "role": "reference",
    }
    prompt_store = InMemoryPromptStore(allow_synthetic_confirm=True)
    h3_store = H3Store(prompt_store)
    job = await h3_store.create_job(
        scope,
        natural_request=natural_request,
        purpose="h3_reference",
        provider_id="fake",
        model_id="fake-v1",
        asset_bindings=[video_binding, picture_binding],
        workflow_controls={"pipeline_preset_id": CHARACTER_SWAP_PRESET_ID},
        idempotency_key="character-swap-pin-graph",
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    processed = await h3_store.process_job(worker_scope, job.job_id)
    assert processed.status == "succeeded"
    plan = await h3_store.get_plan(scope, job.plan_id or "")
    revision = await h3_store.get_revision(scope, plan.current_revision_id or "")
    exact_output = revision.exact_output
    output_checksum = revision.output_checksum
    plan_checksum = revision.plan_checksum

    service = AssistantEditingService(InMemoryAssistantStore(), h3_store=h3_store)
    pin = await service.prepare_generate(scope, plan.plan_id)
    assert natural_request in pin.compiled_prompt
    assert "in-place replacement, not an addition" in pin.compiled_prompt
    assert "<Video 1> is the source clip and owns visual style" in pin.compiled_prompt
    assert pin.compiled_prompt.endswith(natural_request)

    async def resolve_asset_bytes(_scope, *, source_type, source_id, expected_checksum=None):
        assert source_type == "asset"
        if source_id == video_id:
            assert expected_checksum == "a" * 64
            return b"video-bytes", "video/mp4"
        assert source_id == picture_id
        assert expected_checksum == "b" * 64
        return b"picture-bytes", "image/png"

    # The application proposal still carries immutable revision.exact_output;
    # only named_inputs receives the execution pin, mirroring the production
    # confirmation callback and the binder's precedence rule.
    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "prompt": exact_output,
        "named_inputs": {"prompt": pin.compiled_prompt},
        "workflow_controls": {"pipeline_preset_id": CHARACTER_SWAP_PRESET_ID},
        "reference_bindings": {"video_1": video_id, "picture_1": picture_id},
        "asset_bindings": [video_binding, picture_binding],
    }
    graph = await bind_h3_execution_graph(
        h3_reference_rf2va_graph(),
        request,
        scope=scope,
        adapter=FakeComfyAdapter(),
        resolve_asset_bytes=resolve_asset_bytes,
    )
    target = next(node for node in graph.values() if node.get("class_type") == "MiniMaxH3ReferenceToVideo")
    assert target["inputs"]["prompt"] == pin.compiled_prompt
    assert natural_request in target["inputs"]["prompt"]
    assert "in-place replacement, not an addition" in target["inputs"]["prompt"]

    unchanged = await h3_store.get_revision(scope, revision.revision_id)
    assert unchanged.exact_output == exact_output
    assert unchanged.output_checksum == output_checksum
    assert unchanged.plan_checksum == plan_checksum


@pytest.mark.asyncio
async def test_reference_audio_without_video_is_standalone_only(tmp_path) -> None:
    adapter = FakeComfyAdapter()
    scope = _scope()
    audio_id = opaque_id("ast")

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        del scope, source_type, expected_checksum
        return b"audio-bytes", "audio/wav"

    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": ensure_continuation_summary("Continue motion.")},
        "reference_bindings": {"audio_1": audio_id},
        "asset_bindings": [
            {
                "source_type": "asset",
                "source_id": audio_id,
                "source_checksum": "b" * 64,
                "media_type": "audio",
                "label": "<Audio 1>",
                "role": "audio",
            },
        ],
    }
    graph = await bind_h3_execution_graph(h3_reference_rf2va_graph(), request, scope=scope, adapter=adapter, resolve_asset_bytes=resolve)
    ref_inputs = graph["5"]["inputs"]
    assert ref_inputs["ref_audios.ref_audio_0"][0] in graph
    assert graph[ref_inputs["ref_audios.ref_audio_0"][0]]["class_type"] == "LoadAudio"
    assert "ref_videos.ref_video_0" not in ref_inputs
    assert "ref_video_audios.ref_video_audio_0" not in ref_inputs
    assert not any(key in ref_inputs for key in ("ref_videos", "ref_video_audios", "ref_audios"))
    for node in graph.values():
        if isinstance(node, dict) and node.get("class_type") == "GetVideoComponents":
            raise AssertionError("audio-only reference must not create GetVideoComponents nodes")


def _lora_node(graph: dict[str, Any]) -> dict[str, Any] | None:
    return next((node for node in graph.values() if node.get("class_type") == "LoraLoaderModelOnly"), None)


async def _finalize_h3_graph(
    template: dict[str, Any],
    request: dict[str, Any],
    *,
    scope: ScopeContext,
    adapter: FakeComfyAdapter,
    cas_root: Path,
) -> dict[str, Any]:
    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        del scope, source_type, source_id, expected_checksum
        return b"frame", "image/png"

    graph = await bind_h3_execution_graph(template, request, scope=scope, adapter=adapter, resolve_asset_bytes=resolve)
    worker = StudioWorker(
        InMemoryRunQueue(),
        adapter,
        CasStorage(cas_root),
        scope,
        WorkerConfig("worker-h3-lora"),
    )
    controls = request.get("workflow_controls")
    graph = await worker._apply_h3_generation_model(graph, controls)
    return await worker._apply_h3_lora(graph, controls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("duration_seconds", "expected_length"),
    [(5.0, 124), (10.0, 243)],
)
async def test_fl2va_duration_from_workflow_controls(tmp_path, duration_seconds, expected_length) -> None:
    adapter = FakeComfyAdapter()
    scope = _scope()
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {"duration_seconds": duration_seconds},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    graph = await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=scope, adapter=adapter, cas_root=tmp_path)
    assert graph["5"]["inputs"]["length"] == expected_length


@pytest.mark.asyncio
async def test_rf2va_duration_from_workflow_controls(tmp_path) -> None:
    adapter = FakeComfyAdapter()
    scope = _scope()
    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": ensure_continuation_summary("Continue motion.")},
        "workflow_controls": {"duration_seconds": 10.0},
        "reference_bindings": {},
        "asset_bindings": [],
    }
    graph = await _finalize_h3_graph(h3_reference_rf2va_graph(), request, scope=scope, adapter=adapter, cas_root=tmp_path)
    assert graph["5"]["inputs"]["length"] == 243


@pytest.mark.asyncio
async def test_duration_from_projected_named_inputs_only(tmp_path) -> None:
    adapter = FakeComfyAdapter()
    scope = _scope()
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk", "duration_seconds": 5.0},
        "workflow_controls": {},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    graph = await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=scope, adapter=adapter, cas_root=tmp_path)
    assert graph["5"]["inputs"]["length"] == 124


@pytest.mark.asyncio
async def test_no_adapter_id_skips_lora_node(tmp_path) -> None:
    # Keep the global enum and H3-owned folder explicit.  The worker must
    # still skip injection when the request intentionally has no adapter_id.
    adapter = FakeComfyAdapter(
        lora_names=("test_lora.safetensors",),
        h3_lora_folder_names=("test_lora.safetensors",),
    )
    scope = _scope()
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    graph = await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=scope, adapter=adapter, cas_root=tmp_path)
    assert _lora_node(graph) is None


@pytest.mark.asyncio
async def test_adapter_strength_defaults_to_one(tmp_path) -> None:
    lora_name = "test_lora.safetensors"
    adapter = FakeComfyAdapter(lora_names=(lora_name,), h3_lora_folder_names=(lora_name,))
    adapter_id = comfy_lora_adapter_id(lora_name)
    scope = _scope()
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {"adapter_id": adapter_id},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    graph = await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=scope, adapter=adapter, cas_root=tmp_path)
    lora = _lora_node(graph)
    assert lora is not None
    assert lora["inputs"]["strength_model"] == 1.0


@pytest.mark.asyncio
async def test_adapter_strength_is_applied(tmp_path) -> None:
    lora_name = "test_lora.safetensors"
    adapter = FakeComfyAdapter(lora_names=(lora_name,), h3_lora_folder_names=(lora_name,))
    adapter_id = comfy_lora_adapter_id(lora_name)
    scope = _scope()
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {"adapter_id": adapter_id, "adapter_strength": 0.65},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    graph = await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=scope, adapter=adapter, cas_root=tmp_path)
    lora = _lora_node(graph)
    assert lora is not None
    assert lora["inputs"]["strength_model"] == 0.65


@pytest.mark.asyncio
async def test_unknown_lora_adapter_fails_closed(tmp_path) -> None:
    adapter = FakeComfyAdapter(
        lora_names=("other_lora.safetensors",),
        h3_lora_folder_names=("other_lora.safetensors",),
    )
    scope = _scope()
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {"adapter_id": "wad_not_in_enum_aaaaaaaa"},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    with pytest.raises(ComfyAdapterError, match="not available"):
        await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=scope, adapter=adapter, cas_root=tmp_path)


@pytest.mark.asyncio
async def test_selected_lora_removed_from_h3_folder_fails_closed_at_execution(tmp_path) -> None:
    """A stale selection must never silently continue without its LoRA."""

    lora_name = "test_lora.safetensors"
    adapter = FakeComfyAdapter(
        # The global Comfy enum remains unchanged to prove that H3 folder
        # ownership, rather than enum membership alone, is authoritative.
        lora_names=(lora_name,),
        h3_lora_folder_names=(lora_name,),
    )
    controls = {
        "adapter_id": comfy_lora_adapter_id(lora_name),
        "adapter_strength": 0.65,
    }
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": controls,
        "asset_bindings": [],
        "reference_bindings": {},
    }

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        del scope, source_type, source_id, expected_checksum
        return b"frame", "image/png"

    graph = await bind_h3_execution_graph(
        h3_base_t2va_graph(),
        request,
        scope=_scope(),
        adapter=adapter,
        resolve_asset_bytes=resolve,
    )
    worker = StudioWorker(
        InMemoryRunQueue(),
        adapter,
        CasStorage(tmp_path),
        _scope(),
        WorkerConfig("worker-h3-lora-stale"),
    )

    # Simulate a delete/restart between plan selection and execution.  The
    # live global enum still advertises the file, but the H3-owned folder no
    # longer does; execution must fail closed before graph injection.
    adapter.h3_lora_folder_names = ()
    with pytest.raises(ComfyAdapterError, match="H3 LoRA inventory"):
        await worker._apply_h3_lora(graph, controls)


@pytest.mark.asyncio
async def test_selected_lora_search_order_winner_change_fails_closed_at_execution(tmp_path) -> None:
    """A restart/config change that moves the winner outside H3 is rejected."""

    lora_name = "test_lora.safetensors"
    h3_root = tmp_path / "h3-loras"
    global_root = tmp_path / "global-loras"
    h3_root.mkdir()
    global_root.mkdir()
    (h3_root / lora_name).write_bytes(b"h3")
    (global_root / lora_name).write_bytes(b"global")

    adapter = FakeComfyAdapter(
        lora_names=(lora_name,),
        h3_lora_folder_names=(lora_name,),
        h3_lora_model_root=h3_root,
        lora_search_roots=(h3_root, global_root),
    )
    controls = {"adapter_id": comfy_lora_adapter_id(lora_name)}
    worker = StudioWorker(
        InMemoryRunQueue(),
        adapter,
        CasStorage(tmp_path / "cas"),
        _scope(),
        WorkerConfig("worker-h3-lora-order"),
    )

    # Selection/execution succeeds while the H3 root is Comfy's winner.
    selected = await worker._apply_h3_lora(h3_base_t2va_graph(), controls)
    lora = _lora_node(selected)
    assert lora is not None and lora["inputs"]["lora_name"] == lora_name

    # Simulate a search-order change after selection.  The global enum still
    # contains the same relative name, but Comfy would now load the outside
    # file, so the H3 resolver must return no winner.
    adapter._lora_search_roots = (global_root, h3_root)
    with pytest.raises(ComfyAdapterError, match="H3 LoRA inventory"):
        await worker._apply_h3_lora(h3_base_t2va_graph(), controls)


@pytest.mark.parametrize("strength", [2.01, -0.01, float("nan"), True])
def test_inject_h3_lora_rejects_invalid_strength(strength) -> None:
    graph = h3_base_t2va_graph()
    with pytest.raises(ComfyAdapterError, match="strength_model"):
        inject_h3_lora(graph, "test_lora.safetensors", strength_model=strength)


def test_lora_injection_preserves_seed_target() -> None:
    graph = h3_base_t2va_graph()
    patched = inject_h3_lora(graph, "test_lora.safetensors")
    assert any(node.get("class_type") == "LoraLoaderModelOnly" for node in patched.values())
    assert patched["6"]["inputs"]["noise_seed"] == 0


@pytest.mark.asyncio
async def test_selected_generation_model_overrides_unet_name(tmp_path) -> None:
    unet_name = "10erosMaxInt8Ref2va_v10Beta.safetensors"
    adapter = FakeComfyAdapter(
        unet_names=(unet_name, "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "wan22_high_noise.safetensors"),
        h3_folder_names=(unet_name, "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
    )
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {"generation_model_id": comfy_unet_model_id(unet_name)},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    graph = await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=_scope(), adapter=adapter, cas_root=tmp_path)
    assert graph["1"]["inputs"]["unet_name"] == unet_name


@pytest.mark.asyncio
async def test_unselected_generation_model_keeps_workflow_default(tmp_path) -> None:
    adapter = FakeComfyAdapter(
        unet_names=("10erosMaxInt8Ref2va_v10Beta.safetensors",),
        h3_folder_names=("10erosMaxInt8Ref2va_v10Beta.safetensors",),
    )
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    graph = await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=_scope(), adapter=adapter, cas_root=tmp_path)
    assert graph["1"]["inputs"]["unet_name"] == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"


@pytest.mark.asyncio
async def test_generation_model_fails_without_unet_loader(tmp_path) -> None:
    unet_name = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    adapter = FakeComfyAdapter(unet_names=(unet_name,), h3_folder_names=(unet_name,))
    template = h3_base_t2va_graph()
    del template["1"]
    template["2"]["inputs"]["model"] = ["missing", 0]
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {"generation_model_id": comfy_unet_model_id(unet_name)},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    with pytest.raises(ComfyAdapterError, match="no UNETLoader"):
        await _finalize_h3_graph(template, request, scope=_scope(), adapter=adapter, cas_root=tmp_path)


@pytest.mark.asyncio
async def test_generation_model_fails_when_unet_target_is_ambiguous(tmp_path) -> None:
    unet_name = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    adapter = FakeComfyAdapter(unet_names=(unet_name,), h3_folder_names=(unet_name,))
    template = h3_base_t2va_graph()
    template["99"] = {"class_type": "UNETLoader", "inputs": {"unet_name": "other.safetensors", "weight_dtype": "default"}}
    template["98"] = {"class_type": "EasyCache", "inputs": {"model": ["99", 0]}}
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {"generation_model_id": comfy_unet_model_id(unet_name)},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    with pytest.raises(ComfyAdapterError, match="ambiguous"):
        await _finalize_h3_graph(template, request, scope=_scope(), adapter=adapter, cas_root=tmp_path)


@pytest.mark.asyncio
async def test_unknown_generation_model_fails_closed(tmp_path) -> None:
    adapter = FakeComfyAdapter(
        unet_names=("minimax_h3_fl2va_pruned_int8_convrot.safetensors",),
        h3_folder_names=("minimax_h3_fl2va_pruned_int8_convrot.safetensors",),
    )
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {"generation_model_id": "gmd_not_in_enum_aaaaaaaa"},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    with pytest.raises(ComfyAdapterError, match="H3 inventory"):
        await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=_scope(), adapter=adapter, cas_root=tmp_path)


@pytest.mark.asyncio
async def test_non_h3_generation_model_fails_closed(tmp_path) -> None:
    wan_name = "wan22_high_noise.safetensors"
    h3_name = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    adapter = FakeComfyAdapter(unet_names=(wan_name, h3_name), h3_folder_names=(h3_name,))
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {"generation_model_id": comfy_unet_model_id(wan_name)},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    with pytest.raises(ComfyAdapterError, match="H3 inventory"):
        await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=_scope(), adapter=adapter, cas_root=tmp_path)


@pytest.mark.asyncio
async def test_search_order_collision_generation_model_fails_closed(tmp_path) -> None:
    wan = tmp_path / "wan"
    h3 = tmp_path / "h3"
    wan.mkdir()
    h3.mkdir()
    (wan / "same.safetensors").write_bytes(b"wan")
    (h3 / "same.safetensors").write_bytes(b"h3")
    adapter = FakeComfyAdapter(
        unet_names=("same.safetensors",),
        h3_folder_names=("same.safetensors",),
        h3_diffusion_model_root=h3,
        diffusion_search_roots=(wan, h3),
    )
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {"generation_model_id": comfy_unet_model_id("same.safetensors")},
        "asset_bindings": [],
        "reference_bindings": {},
    }
    with pytest.raises(ComfyAdapterError, match="H3 inventory"):
        await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=_scope(), adapter=adapter, cas_root=tmp_path)


@pytest.mark.asyncio
async def test_generation_model_and_lora_apply_together(tmp_path) -> None:
    unet_name = "10erosMaxInt8Ref2va_v10Beta.safetensors"
    lora_name = "test_lora.safetensors"
    adapter = FakeComfyAdapter(
        unet_names=(unet_name,),
        lora_names=(lora_name,),
        h3_folder_names=(unet_name,),
        h3_lora_folder_names=(lora_name,),
    )
    request = {
        "purpose": "h3_base",
        "h3_mode": "FL2VA",
        "named_inputs": {"prompt": "A cinematic walk"},
        "workflow_controls": {
            "generation_model_id": comfy_unet_model_id(unet_name),
            "adapter_id": comfy_lora_adapter_id(lora_name),
            "adapter_strength": 0.4,
        },
        "asset_bindings": [],
        "reference_bindings": {},
    }
    graph = await _finalize_h3_graph(h3_base_t2va_graph(), request, scope=_scope(), adapter=adapter, cas_root=tmp_path)
    assert graph["1"]["inputs"]["unet_name"] == unet_name
    lora = _lora_node(graph)
    assert lora is not None
    assert lora["inputs"]["lora_name"] == lora_name
    assert lora["inputs"]["strength_model"] == 0.4
    assert lora["inputs"]["model"] == ["1", 0]


def test_registry_compiled_graph_remains_immutable_after_bind() -> None:
    definition = WorkflowDefinitionInput(name="h3-t2va", graph_template=h3_base_t2va_graph())
    record = WorkflowRegistry().register(definition)
    before = copy.deepcopy(record.compiled_graph)
    assert validate_h3_native_graph(before, mode="T2VA") == []
    assert record.compiled_graph == before


@pytest.mark.parametrize("legacy_group", ("ref_images", "ref_videos", "ref_video_audios", "ref_audios"))
def test_native_h3_contract_rejects_legacy_nested_dynamic_groups(legacy_group: str) -> None:
    graph = h3_native_rf2va_graph()
    graph["6"]["inputs"][legacy_group] = None

    errors = validate_native_h3_graph_contract(graph)

    assert errors
    assert "flattened dotted" in errors[0]


def _nodes_of_class(graph: dict[str, Any], class_type: str) -> list[dict[str, Any]]:
    return [node for node in graph.values() if node.get("class_type") == class_type]


def test_h3_upscale_off_is_structurally_unchanged() -> None:
    template = h3_native_t2va_graph()
    before = copy.deepcopy(template)
    patched = inject_h3_ultimate_upscale(template, enabled=False)
    assert patched == before
    assert not _nodes_of_class(patched, "MMH3UltimateUpscale")
    assert patched["12"]["inputs"]["samples"] == ["11", 0]
    assert patched["13"]["inputs"]["samples"] == ["11", 0]
    assert template == before


def test_h3_upscale_injects_fixed_profile_and_rewires_both_decoders() -> None:
    template = h3_native_t2va_graph(width=768, height=768)
    before = copy.deepcopy(template)
    patched = inject_h3_ultimate_upscale(template)

    assert template == before
    assert len(_nodes_of_class(patched, "MMH3LatentUpscaleWithModelParams")) == 1
    assert len(_nodes_of_class(patched, "MMH3TemporalSplitParams")) == 1
    assert len(_nodes_of_class(patched, "MMH3SpatialSplitParams")) == 0
    assert len(_nodes_of_class(patched, "MMH3UltimateUpscale")) == 1

    latent_params = _nodes_of_class(patched, "MMH3LatentUpscaleWithModelParams")[0]
    assert latent_params["inputs"] == {
        "model_name": "minimax_h3_latent_upscaler_3d_fp16.safetensors",
        "width": 1536,
        "height": 1536,
        "device": "cuda",
        "precision": "fp16",
    }
    assert _nodes_of_class(patched, "MMH3TemporalSplitParams")[0]["inputs"] == {
        "chunk_length": 85,
        "temporal_overlap": 17,
        "anchor_strength": 0.999,
    }

    # The base H3 conditioning/latent path must remain untouched.  MMH3 gets
    # a server-owned target-canvas conditioning clone instead of conditioning
    # encoded at the base resolution.
    assert patched["6"]["inputs"]["width"] == 768
    assert patched["6"]["inputs"]["height"] == 768
    assert patched["10"]["inputs"]["conditioning"] == ["6", 0]
    assert patched["11"]["inputs"]["latent_image"] == ["6", 1]
    target_nodes = [
        (node_id, node)
        for node_id, node in patched.items()
        if node.get("class_type") == "MiniMaxH3ImageToVideo" and node_id != "6"
    ]
    assert len(target_nodes) == 1
    target_conditioning_id, target_conditioning = target_nodes[0]
    assert target_conditioning["inputs"]["width"] == 1536
    assert target_conditioning["inputs"]["height"] == 1536

    ultimate = _nodes_of_class(patched, "MMH3UltimateUpscale")[0]
    assert ultimate["inputs"]["model"] == ["2", 0]
    assert ultimate["inputs"]["conditioning"] == [target_conditioning_id, 0]
    assert ultimate["inputs"]["latent"] == ["11", 0]
    assert ultimate["inputs"]["noise"] == ["7", 0]
    assert ultimate["inputs"]["sampler"] == ["8", 0]
    assert ultimate["inputs"]["sigmas"] == ["9", 0]
    assert ultimate["inputs"]["cfg"] == 1.0
    assert ultimate["inputs"]["latent_upscale_param"][1] == 0
    assert ultimate["inputs"]["temporal_split_param"][1] == 0
    assert "spatial_split_param" not in ultimate["inputs"]

    ultimate_id = next(node_id for node_id, node in patched.items() if node.get("class_type") == "MMH3UltimateUpscale")
    assert patched["12"]["inputs"]["samples"] == [ultimate_id, 0]
    assert patched["13"]["inputs"]["samples"] == [ultimate_id, 0]
    assert patched["14"]["class_type"] == "CreateVideo"
    assert patched["14"]["inputs"] == {
        "images": ["12", 0],
        "fps": 24.0,
        "audio": ["13", 0],
        "bit_depth": 8,
    }
    save_nodes = [node for node in patched.values() if node.get("class_type") == "SaveVideo"]
    assert len(save_nodes) == 1
    assert save_nodes[0]["inputs"]["video"] == ["14", 0]
    assert H3_UPSCALE_PROFILE_V2 == "mmh3_2x_whole_frame_v2"


def test_h3_upscale_rejects_failed_legacy_tile_profile() -> None:
    with pytest.raises(H3ExecutionError, match="unsupported H3 upscale profile"):
        inject_h3_ultimate_upscale(h3_native_t2va_graph(), profile="mmh3_2x_balanced_v1")


def test_h3_upscale_v2_fails_closed_for_uncertified_large_canvas() -> None:
    with pytest.raises(H3ExecutionError, match="currently certifies only a 1536x1536 target canvas"):
        inject_h3_ultimate_upscale(h3_native_t2va_graph(width=1344, height=768))


@pytest.mark.asyncio
async def test_h3_upscale_rf2va_clones_bound_reference_edges_for_target_conditioning() -> None:
    """RF2VA's post-bind reference edges are copied into the target branch."""

    adapter = FakeComfyAdapter()
    source_id = opaque_id("ast")
    scope = _scope()

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        del scope, source_type, source_id, expected_checksum
        return b"image-bytes", "image/png"

    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {
            "prompt": ensure_continuation_summary("Continue motion."),
            "width": 768,
            "height": 768,
        },
        "reference_bindings": {"picture_1": source_id},
        "asset_bindings": [
            {
                "source_type": "asset",
                "source_id": source_id,
                "source_checksum": "a" * 64,
                "media_type": "picture",
                "label": "<Picture 1>",
                "role": "reference",
            }
        ],
    }
    bound = await bind_h3_execution_graph(
        h3_native_rf2va_graph(width=768, height=768),
        request,
        scope=scope,
        adapter=adapter,
        resolve_asset_bytes=resolve,
    )
    original = copy.deepcopy(bound)
    patched = inject_h3_ultimate_upscale(bound, enforce_profile_limits=False)

    assert bound == original
    assert patched["6"]["inputs"]["width"] == 768
    assert patched["6"]["inputs"]["height"] == 768
    assert patched["11"]["inputs"]["latent_image"] == ["6", 1]
    target_nodes = [
        (node_id, node)
        for node_id, node in patched.items()
        if node.get("class_type") == "MiniMaxH3ReferenceToVideo" and node_id != "6"
    ]
    assert len(target_nodes) == 1
    target_id, target = target_nodes[0]
    assert target["inputs"]["width"] == 1536
    assert target["inputs"]["height"] == 1536
    assert target["inputs"]["ref_images.ref_image_0"] == original["6"]["inputs"]["ref_images.ref_image_0"]
    assert target["inputs"]["ref_images.ref_image_0"] is not original["6"]["inputs"]["ref_images.ref_image_0"]

    ultimate = _nodes_of_class(patched, "MMH3UltimateUpscale")[0]
    assert ultimate["inputs"]["conditioning"] == [target_id, 0]
    assert ultimate["inputs"]["latent"] == ["11", 0]
    for node in patched.values():
        if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
            for value in node["inputs"].values():
                if isinstance(value, str):
                    assert not value.startswith(("ast_", "outv_"))
    with pytest.raises(H3ExecutionError, match="does not certify RF2VA"):
        inject_h3_ultimate_upscale(bound)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda graph: graph.update({"15": copy.deepcopy(graph["11"])}),
        lambda graph: graph.pop("13"),
        lambda graph: graph["6"]["inputs"].update(width=1330),
    ],
)
def test_h3_upscale_ambiguity_missing_decode_and_invalid_dimensions_fail_closed(mutate) -> None:
    graph = h3_native_t2va_graph()
    mutate(graph)
    with pytest.raises(H3ExecutionError):
        inject_h3_ultimate_upscale(graph)


def test_h3_upscale_rejects_non_basic_guider() -> None:
    graph = h3_native_t2va_graph(width=768, height=768)
    graph["10"]["class_type"] = "CFGGuider"
    with pytest.raises(H3ExecutionError, match="BasicGuider"):
        inject_h3_ultimate_upscale(graph)


@pytest.mark.asyncio
async def test_character_swap_lora_injection_after_unet_loader(tmp_path) -> None:
    """Character Swap LoRA is injected after UNETLoader, model reaches sampler via BasicGuider."""
    from generation_studio.comfy import comfy_lora_adapter_id
    from generation_studio.h3_character_swap import (
        CHARACTER_SWAP_LORA_FILENAME,
        CHARACTER_SWAP_PRESET_ID,
    )

    adapter = FakeComfyAdapter(
        lora_names=(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),
        h3_lora_folder_names=(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),
    )
    request = {
        "purpose": "h3_reference",
        "h3_mode": "RF2VA",
        "named_inputs": {"prompt": "Character Swap test"},
        "workflow_controls": {
            "pipeline_preset_id": CHARACTER_SWAP_PRESET_ID,
            "adapter_id": comfy_lora_adapter_id(CHARACTER_SWAP_LORA_FILENAME),
            "adapter_strength": 1.0,
        },
        "asset_bindings": [],
        "reference_bindings": {},
    }

    # Use h3_native_rf2va_graph: UNET is node 1, MiniMaxH3SigmaShift node 2 consumes model
    graph = await _finalize_h3_graph(h3_native_rf2va_graph(), request, scope=_scope(), adapter=adapter, cas_root=tmp_path)

    # Find LoraLoaderModelOnly node
    lora_nodes = [(node_id, node) for node_id, node in graph.items()
                  if node.get("class_type") == "LoraLoaderModelOnly"]
    assert len(lora_nodes) == 1
    lora_id, lora_node = lora_nodes[0]

    # LoRA should consume UNETLoader output (node 1)
    assert lora_node["inputs"]["model"] == ["1", 0]
    assert lora_node["inputs"]["lora_name"] == CHARACTER_SWAP_LORA_FILENAME
    assert lora_node["inputs"]["strength_model"] == 1.0

    # MiniMaxH3SigmaShift (node 2) should consume LoRA output
    assert graph["2"]["inputs"]["model"] == [lora_id, 0]

    # BasicGuider (node 10) should consume MiniMaxH3SigmaShift output
    assert graph["10"]["inputs"]["model"] == ["2", 0]


@pytest.mark.asyncio
async def test_character_swap_lora_strength_validation(tmp_path) -> None:
    """Character Swap LoRA strength accepts 0.0-2.0, rejects outside range."""
    from generation_studio.comfy import comfy_lora_adapter_id
    from generation_studio.h3_character_swap import (
        CHARACTER_SWAP_LORA_FILENAME,
        CHARACTER_SWAP_PRESET_ID,
    )

    adapter = FakeComfyAdapter(
        lora_names=(CHARACTER_SWAP_LORA_FILENAME,),
        h3_lora_folder_names=(CHARACTER_SWAP_LORA_FILENAME,),
    )

    # Test valid strengths: 0.0, 1.0, 2.0
    for valid_strength in [0.0, 1.0, 2.0]:
        request = {
            "purpose": "h3_reference",
            "h3_mode": "RF2VA",
            "named_inputs": {"prompt": "Character Swap test"},
            "workflow_controls": {
                "pipeline_preset_id": CHARACTER_SWAP_PRESET_ID,
                "adapter_id": comfy_lora_adapter_id(CHARACTER_SWAP_LORA_FILENAME),
                "adapter_strength": valid_strength,
            },
            "asset_bindings": [],
            "reference_bindings": {},
        }
        graph = await _finalize_h3_graph(h3_native_rf2va_graph(), request, scope=_scope(), adapter=adapter, cas_root=tmp_path)
        lora_nodes = [node for node in graph.values() if node.get("class_type") == "LoraLoaderModelOnly"]
        assert len(lora_nodes) == 1
        assert lora_nodes[0]["inputs"]["strength_model"] == valid_strength

    # Test invalid strength: outside 0-2 range
    for invalid_strength in [-0.1, 2.1]:
        request = {
            "purpose": "h3_reference",
            "h3_mode": "RF2VA",
            "named_inputs": {"prompt": "Character Swap test"},
            "workflow_controls": {
                "pipeline_preset_id": CHARACTER_SWAP_PRESET_ID,
                "adapter_id": comfy_lora_adapter_id(CHARACTER_SWAP_LORA_FILENAME),
                "adapter_strength": invalid_strength,
            },
            "asset_bindings": [],
            "reference_bindings": {},
        }
        with pytest.raises(ComfyAdapterError, match="strength_model"):
            await _finalize_h3_graph(h3_native_rf2va_graph(), request, scope=_scope(), adapter=adapter, cas_root=tmp_path)
