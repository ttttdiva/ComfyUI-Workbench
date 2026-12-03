"""FeiHou実行時のschema、Run pinとCAS入力境界。"""
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from generation_studio.comfy import ComfyAdapterError, comfy_unet_model_id
from generation_studio import feihou_video_execution as execution
from generation_studio.video import VideoWorkflowSelector, VideoValidationError, _validate_selector_capability
from generation_studio.video import _feihou_inline_refmod_supported
from apps.worker.runner import StudioWorker


def schema():
    info = {name: {"input": {"required": {"image" if name == "LoadImage" else "file" if name == "LoadVideo" else "audio": [["one"]]}}} for name in execution.FEIHOU_SCHEMA_NODES}
    info["FeiHouEasyH3RemixLoader"]["input"]["required"].update({"remix_model": [["model.safetensors"]], "text_encoder": [["encoder.safetensors"]], "video_vae": [["video.safetensors"]], "audio_vae": [["audio.safetensors"]]})
    info["FeiHouEasyH3SampleEnhancer2nd"]["input"]["required"]["latent_upscaler"] = [["up.safetensors"]]
    info["FeiHouEasyH3SampleEnhancer1st"]["input"]["required"].update({"sampler_name": [["euler"]], "scheduler": [["beta"]]})
    return info


def test_schema_pin_ignores_dynamic_media_library():
    first = schema()
    second = schema()
    second["LoadImage"]["input"]["required"]["image"][0].append("other.png")
    second["FeiHouEasyH3RemixLoader"]["input"]["required"]["remix_model"][0].append("other.safetensors")
    assert execution.feihou_schema_hash(first) == execution.feihou_schema_hash(second)
    second["SaveVideo"]["input"]["required"]["audio"][0].append("changed")
    assert execution.feihou_schema_hash(first) != execution.feihou_schema_hash(second)


def test_output_geometry_matches_official_frame_alignment():
    assert execution.feihou_expected_output(960, 544, 12, 2) == {"base_width": 960, "base_height": 544, "width": 1920, "height": 1088, "fps": 24, "frame_count": 294, "duration_ms": 12250}


def test_output_node_is_explicit():
    history = {"outputs": {"preview": {"videos": [{"filename": "wrong.mp4"}]}, "output": {"videos": [{"filename": "final.mp4"}]}}}
    final, preview = StudioWorker._video_output_slots("prompt_abcdefgh", history, {"feihou": {}})
    assert final.filename == "final.mp4" and preview is None


def test_inline_refmod_capability_requires_live_sockets():
    caps = SimpleNamespace(available=True, node_classes=("MiniMaxH3RefModExtract",),
        node_inputs={"MiniMaxH3RefModExtract": ("refs_image", "vae", "save"), "FeiHouEasyH3Setup": ("refmods",)})
    assert _feihou_inline_refmod_supported(caps)
    caps.node_inputs["FeiHouEasyH3Setup"] = ()
    assert not _feihou_inline_refmod_supported(caps)


def test_feihou_rejects_reference_gaps_and_mixed_modes():
    roles = [{"role": "reference_picture_1", "media": "image"}, {"role": "reference_picture_2", "media": "image"}, "first_frame"]
    selector = VideoWorkflowSelector(selector_id="wsl_abcdefgh", workflow_version_id="wfv_abcdefgh", model_id="gmd_abcdefgh", adapter_id="wad_abcdefgh", render_profile_id="rpf_abcdefgh", verified=True, evidence={"feihou": True, "supported_binding_roles": roles})
    payload = {"workflow_selection": {"named_parameters": []}, "media_settings": {"duration_ms": 12000, "fps": 24}, "asset_bindings": [{"role": "reference_picture_2", "media_type": "image"}]}
    with pytest.raises(VideoValidationError):
        _validate_selector_capability(selector, payload)
    payload["asset_bindings"] = [{"role": "first_frame", "media_type": "image"}, {"role": "reference_picture_1", "media_type": "image"}]
    with pytest.raises(VideoValidationError):
        _validate_selector_capability(selector, payload)


@pytest.mark.parametrize("value,model,roles,allowed", [
    (True, "v0.6-int8-convrot-v2", ["reference_picture_1"], True),
    (False, "v0.6-bf16", ["reference_picture_1"], True),
    (True, "v0.6-bf16", ["reference_picture_1"], False),
    (True, "v0.6-int8-convrot-v2", [], False),
    (True, "v0.6-int8-convrot-v2", ["reference_picture_1", "reference_picture_2"], False),
    ("true", "v0.6-int8-convrot-v2", ["reference_picture_1"], False),
    (1, "v0.6-int8-convrot-v2", ["reference_picture_1"], False),
])
def test_inline_refmod_contract(value, model, roles, allowed):
    import contextlib
    supported = [{"role": role, "media": "image"} for role in ("reference_picture_1", "reference_picture_2")]
    selector = VideoWorkflowSelector(selector_id="wsl_abcdefgh", workflow_version_id="wfv_abcdefgh", model_id="gmd_abcdefgh", adapter_id="wad_abcdefgh", render_profile_id="rpf_abcdefgh", verified=True, evidence={"feihou": True, "feihou_model": model, "supported_binding_roles": supported})
    payload = {"workflow_selection": {"named_parameters": [{"name": "inline_refmod", "value": value}]}, "media_settings": {"duration_ms": 12000, "fps": 24}, "asset_bindings": [{"role": role, "media_type": "image"} for role in roles]}
    with contextlib.nullcontext() if allowed else pytest.raises(VideoValidationError):
        _validate_selector_capability(selector, payload)


@pytest.mark.asyncio
async def test_feihou_run_checks_pin_and_stages_ordered_cas(monkeypatch):
    from generation_studio import h3_feihou_runtime
    monkeypatch.setattr(h3_feihou_runtime, "verify_feihou_file_identities", lambda *_: None)
    info = schema()
    pin = {"model_name": "model.safetensors", "text_encoder_name": "encoder.safetensors", "video_vae_name": "video.safetensors", "audio_vae_name": "audio.safetensors", "latent_upscaler_name": "up.safetensors", "object_info_hash": execution.feihou_schema_hash(info)}
    data = b"image"
    checksum = hashlib.sha256(data).hexdigest()
    adapter = SimpleNamespace(_request=AsyncMock(return_value=object()), stage_image_input=AsyncMock(side_effect=lambda name, data, mime: name))
    worker = SimpleNamespace(adapter=adapter, scope=object(), _resolve_h3_media_bytes=AsyncMock(return_value=(data, "image/png")))
    request = {"feihou": True, "model_id": comfy_unet_model_id(pin["model_name"]), "prompt": "film", "named_inputs": {"width": 768, "height": 768}, "media_settings": {"duration_ms": 12000, "fps": 24}, "asset_bindings": [{"source_type":"asset", "source_id":"ast_reference01", "source_checksum":checksum, "media_type":"image", "role":"reference_picture_1"}]}
    run = SimpleNamespace(run_id="run_abcdefgh", request_json=request)
    monkeypatch.setattr(execution, "_decode_comfy_mapping", lambda *_: info)
    monkeypatch.setattr(execution, "build_feihou_graph", lambda info, **kwargs: kwargs)
    graph = await execution.bind_feihou_video(worker, run, {}, {"feihou":pin})
    assert graph["seconds"] == 12
    assert graph["images"] == (f"studio-{checksum}.png",)
    assert graph["output_prefix"] == "studio_feihou_run_abcdefgh"
    request["model_id"] = "gmd_incorrect"
    with pytest.raises(ComfyAdapterError):
        await execution.bind_feihou_video(worker, run, {}, {"feihou":pin})


@pytest.mark.asyncio
async def test_inline_refmod_worker_requires_node_revision_and_exact_image(monkeypatch):
    from generation_studio import h3_feihou_runtime
    from generation_studio.h3_feihou_registry import MODELS
    monkeypatch.setattr(h3_feihou_runtime, "verify_feihou_file_identities", lambda *_: None)
    monkeypatch.setattr(execution, "verify_inline_refmod_revision", lambda: None)
    info = schema()
    model = MODELS["v0.6-int8-convrot-v2"]
    info["FeiHouEasyH3RemixLoader"]["input"]["required"]["remix_model"][0] = [model]
    info["MiniMaxH3RefModExtract"] = {"input": {}}
    pin = {"model_name": model, "text_encoder_name": "encoder.safetensors", "video_vae_name": "video.safetensors", "audio_vae_name": "audio.safetensors", "latent_upscaler_name": "up.safetensors", "object_info_hash": execution.feihou_schema_hash(info)}
    data = b"image"
    checksum = hashlib.sha256(data).hexdigest()
    adapter = SimpleNamespace(_request=AsyncMock(return_value=object()), stage_image_input=AsyncMock(side_effect=lambda name, data, mime: name))
    worker = SimpleNamespace(adapter=adapter, scope=object(), _resolve_h3_media_bytes=AsyncMock(return_value=(data, "image/png")))
    request = {"feihou": True, "model_id": comfy_unet_model_id(model), "prompt": "film", "named_inputs": {"width": 768, "height": 768, "inline_refmod": True}, "media_settings": {"duration_ms": 12000, "fps": 24}, "asset_bindings": [{"source_type": "asset", "source_id": "ast_reference01", "source_checksum": checksum, "media_type": "image", "role": "reference_picture_1"}]}
    run = SimpleNamespace(run_id="run_abcdefgh", request_json=request)
    monkeypatch.setattr(execution, "_decode_comfy_mapping", lambda *_: info)
    monkeypatch.setattr(execution, "build_feihou_graph", lambda info, **kwargs: kwargs)
    assert (await execution.bind_feihou_video(worker, run, {}, {"feihou": pin}))["inline_refmod"] is True
    info.pop("MiniMaxH3RefModExtract")
    with pytest.raises(ComfyAdapterError):
        await execution.bind_feihou_video(worker, run, {}, {"feihou": pin})


@pytest.mark.asyncio
async def test_saved_refmod_binds_loader_and_rejects_drift(monkeypatch):
    from generation_studio import h3_feihou_runtime
    from generation_studio.h3_feihou_registry import MODELS
    monkeypatch.setattr(h3_feihou_runtime, "verify_feihou_file_identities", lambda *_: None)
    seen = []
    monkeypatch.setattr(execution, "verify_saved_refmod", lambda snapshot, profiles: seen.append(snapshot))
    info = schema()
    model = MODELS["v0.6-int8-convrot-v2"]
    info["FeiHouEasyH3RemixLoader"]["input"]["required"]["remix_model"][0] = [model]
    info["MiniMaxH3RefModsLoader"] = {"input": {"required": {"mod_1": [["(none)", "studio/h3mod_123"], {}]}}}
    pin = {"model_name": model, "text_encoder_name": "encoder.safetensors", "video_vae_name": "video.safetensors", "audio_vae_name": "audio.safetensors", "latent_upscaler_name": "up.safetensors", "object_info_hash": execution.feihou_schema_hash(info)}
    adapter = SimpleNamespace(_request=AsyncMock(return_value=object()), stage_image_input=AsyncMock())
    worker = SimpleNamespace(adapter=adapter, scope=object(), _resolve_h3_media_bytes=AsyncMock())
    saved = {"runtime_logical_name": "studio/h3mod_123", "source_asset_id": "ast_reference01", "source_checksum": "a" * 64}
    request = {"feihou": True, "model_id": comfy_unet_model_id(model), "prompt": "film", "named_inputs": {"width": 768, "height": 768}, "media_settings": {"duration_ms": 12000, "fps": 24}, "asset_bindings": [], "saved_refmod": saved}
    run = SimpleNamespace(run_id="run_abcdefgh", request_json=request)
    monkeypatch.setattr(execution, "_decode_comfy_mapping", lambda *_: info)
    monkeypatch.setattr(execution, "build_feihou_graph", lambda info, **kwargs: kwargs)
    graph = await execution.bind_feihou_video(worker, run, {}, {"feihou": pin})
    assert graph["refmods"] == (("studio/h3mod_123", 1.0),)
    assert graph["images"] == () and seen == [saved]
    worker._resolve_h3_media_bytes.assert_not_called()
    request["asset_bindings"].append({"role": "reference_picture_1"})
    with pytest.raises(ComfyAdapterError):
        await execution.bind_feihou_video(worker, run, {}, {"feihou": pin})
