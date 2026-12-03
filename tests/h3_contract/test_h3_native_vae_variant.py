import copy
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from generation_studio.h3_video_vae import (
    build_native_vae_variant, native_graph_hash, validate_native_vae_variant,
    resolve_official_native_source,
    validate_bound_native_vae_variant,
)
from tests.h3_contract.h3_graph_fixtures import h3_native_rf2va_graph, h3_native_t2va_graph


@pytest.mark.parametrize("mode", ["T2VA", "I2VA", "L2VA", "FL2VA", "RF2VA"])
def test_native_variant_is_exact_official_graph_except_video_loader(mode):
    official = h3_native_rf2va_graph() if mode == "RF2VA" else h3_native_t2va_graph()
    digest = native_graph_hash(official)
    variant = build_native_vae_variant(official, official_graph_hash=digest, mode=mode, video_vae_id="seamless_anime")
    validate_native_vae_variant(variant, official, official_graph_hash=digest, mode=mode, video_vae_id="seamless_anime")
    assert build_native_vae_variant(official, official_graph_hash=digest, mode=mode) == official
    for node_id, key, value in [("5", "vae_name", "other"), ("9", "denoise", 0.7)]:
        changed = copy.deepcopy(variant)
        changed[node_id]["inputs"][key] = value
        with pytest.raises(ValueError):
            validate_native_vae_variant(changed, official, official_graph_hash=digest, mode=mode, video_vae_id="seamless_anime")
    changed = copy.deepcopy(variant)
    changed["99"] = {"class_type": "Extra", "inputs": {}}
    with pytest.raises(ValueError):
        validate_native_vae_variant(changed, official, official_graph_hash=digest, mode=mode, video_vae_id="seamless_anime")


def test_native_variant_rejects_untrusted_pin_and_mode():
    official = h3_native_t2va_graph()
    digest = native_graph_hash(official)
    for pin, mode, choice in [("0" * 64, "T2VA", "seamless_anime"), (digest, "RF2VA", "seamless_anime"), (digest, "T2VA", "arbitrary.safetensors")]:
        with pytest.raises(ValueError):
            build_native_vae_variant(official, official_graph_hash=pin, mode=mode, video_vae_id=choice)


@pytest.mark.asyncio
async def test_native_official_resolution_requires_verified_matching_profile(monkeypatch):
    import generation_studio.workflow as registry

    monkeypatch.setattr(registry, "_assert_immutable_hashes", lambda row: None)
    digest = "a" * 64
    workflow = SimpleNamespace(immutable=True, compiled_graph_hash=digest, studio_definition_json={})
    render = SimpleNamespace(workflow_version_id="wfv_test", enabled=True, verification="verified")
    smoke = SimpleNamespace(available=True, evidence_json={"status": "verified", "source_hash": digest, "compiled_graph_hash": digest})
    scope = SimpleNamespace(workspace_id="wsp_test", project_id="prj_test")

    class Session:
        def __init__(self):
            self.rows = iter((workflow, render, smoke))

        async def scalar(self, statement):
            return next(self.rows)

    async def resolve():
        return await resolve_official_native_source(Session(), scope, workflow_version_id="wfv_test", render_profile_id="rpf_test", expected_hash=digest)

    assert await resolve() is workflow
    render.workflow_version_id = "wfv_other"
    with pytest.raises(ValueError):
        await resolve()
    render.workflow_version_id = "wfv_test"
    smoke.evidence_json["source_hash"] = "b" * 64
    with pytest.raises(ValueError):
        await resolve()


@pytest.mark.parametrize("mode", ["T2VA", "I2VA", "L2VA", "FL2VA", "RF2VA"])
def test_native_bound_graph_only_permits_binder_mutations(mode):
    official = h3_native_rf2va_graph() if mode == "RF2VA" else h3_native_t2va_graph()
    source = build_native_vae_variant(official, official_graph_hash=native_graph_hash(official), mode=mode, video_vae_id="seamless_anime")
    bound = copy.deepcopy(source)
    target_id = next(k for k, v in source.items() if v["class_type"] in {"MiniMaxH3ReferenceToVideo", "MiniMaxH3ImageToVideo"})
    inputs = bound[target_id]["inputs"]
    inputs["prompt"] = "test"
    for role in {"T2VA": (), "I2VA": ("first_frame",), "L2VA": ("last_frame",), "FL2VA": ("first_frame", "last_frame"), "RF2VA": ()}[mode]:
        node = "__studio_h3_load_" + role
        inputs[role] = [node, 0]
        bound[node] = {"class_type": "LoadImage", "inputs": {"image": role + ".png"}}
    if mode == "RF2VA":
        node = "__studio_h3_load_ref_image_0"
        inputs["ref_images.ref_image_0"] = [node, 0]
        bound[node] = {"class_type": "LoadImage", "inputs": {"image": "ref.png"}}
    roles = {"T2VA": [], "I2VA": ["first_frame"], "L2VA": ["last_frame"], "FL2VA": ["first_frame", "last_frame"], "RF2VA": ["reference_picture"]}[mode]
    validate_bound_native_vae_variant(bound, source, mode=mode, video_vae_id="seamless_anime", proven_roles=roles)
    overridden = copy.deepcopy(bound)
    overridden["1"]["inputs"]["unet_name"] = "DasiwaMinimaxH3_dasiwaHybridV2_int8.safetensors"
    with pytest.raises(ValueError):
        validate_bound_native_vae_variant(overridden, source, mode=mode, video_vae_id="seamless_anime", proven_roles=roles)
    validate_bound_native_vae_variant(overridden, source, mode=mode, video_vae_id="seamless_anime", proven_roles=roles, expected_unet_name="DasiwaMinimaxH3_dasiwaHybridV2_int8.safetensors")
    with pytest.raises(ValueError):
        validate_bound_native_vae_variant(overridden, source, mode=mode, video_vae_id="seamless_anime", proven_roles=roles, expected_unet_name="other.safetensors")
    overridden["1"]["inputs"]["weight_dtype"] = "other"
    with pytest.raises(ValueError):
        validate_bound_native_vae_variant(overridden, source, mode=mode, video_vae_id="seamless_anime", proven_roles=roles, expected_unet_name="DasiwaMinimaxH3_dasiwaHybridV2_int8.safetensors")
    with pytest.raises(ValueError):
        validate_bound_native_vae_variant(bound, source, mode=mode, video_vae_id="seamless_anime", proven_roles=["wrong"])
    for node, key, value in [("5", "vae_name", "wrong"), ("8", "sampler_name", "wrong"), ("11", "guider", ["1", 0])]:
        changed = copy.deepcopy(bound)
        changed[node]["inputs"][key] = value
        with pytest.raises(ValueError):
            validate_bound_native_vae_variant(changed, source, mode=mode, video_vae_id="seamless_anime", proven_roles=roles)
    for denoise in (float("nan"), 0.5):
        changed = copy.deepcopy(bound)
        changed["9"]["inputs"]["denoise"] = denoise
        with pytest.raises(ValueError):
            validate_bound_native_vae_variant(changed, source, mode=mode, video_vae_id="seamless_anime", proven_roles=roles)


@pytest.mark.asyncio
async def test_fl2va_existing_operator_source_is_restored_after_real_binder():
    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.h3_execution import bind_h3_execution_graph

    path = Path(__file__).resolve().parents[2] / "scripts" / "video-verify-fl2va.py"
    spec = importlib.util.spec_from_file_location("fl2va_vae_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    official = module._bind_graph(h3_native_t2va_graph(), first_name="first.png", last_name="last.png",
                                  seed=1, settings={"prompt": "original"})
    source = build_native_vae_variant(official, official_graph_hash=native_graph_hash(official), mode="FL2VA", video_vae_id="seamless_anime")

    async def resolve(scope, *, source_type, source_id, expected_checksum=None):
        return b"frame", "image/png"

    request = {"purpose": "h3_base", "h3_mode": "FL2VA", "named_inputs": {"prompt": "new"},
               "asset_bindings": [{"role": "first_frame", "source_id": "ast_first", "source_type": "asset"},
                                  {"role": "last_frame", "source_id": "ast_last", "source_type": "asset"}],
               "h3_video_vae": "seamless_anime"}
    bound = await bind_h3_execution_graph(source, request, scope=None, adapter=FakeComfyAdapter(),
                                          resolve_asset_bytes=resolve, runtime_bindings={"video_vae_id": "seamless_anime"},
                                          native_vae_source_verified=True)
    validate_bound_native_vae_variant(bound, source, mode="FL2VA", video_vae_id="seamless_anime", proven_roles=["first_frame", "last_frame"])
    altered = copy.deepcopy(bound)
    altered["__codex_fl2va_first_6"]["inputs"]["image"] = "altered.png"
    with pytest.raises(ValueError):
        validate_bound_native_vae_variant(altered, source, mode="FL2VA", video_vae_id="seamless_anime", proven_roles=["first_frame", "last_frame"])


@pytest.mark.asyncio
async def test_official_fl2va_legacy_receipt_requires_matching_scoped_profile(monkeypatch):
    from generation_studio.core import _workflow_selector_id
    from generation_studio.video_mode_evidence import parse_fl2va_evidence
    import generation_studio.workflow as registry

    monkeypatch.setattr(registry, "_assert_immutable_hashes", lambda row: None)
    graph = h3_native_t2va_graph()
    digest = native_graph_hash(graph)
    workflow_id, render_id = "wfv_test", "rpf_test"
    selector = _workflow_selector_id(workflow_id, render_id)
    classes = {"UNETLoader", "MiniMaxH3ImageToVideo", "DaSiWa_EnhancedVideoCombine"}
    pins = [f"{k}|{v['class_type']}|{native_graph_hash({k: v})}" for k, v in sorted(graph.items(), key=lambda item: (len(item[0]), item[0])) if v["class_type"] in classes]
    receipt = {"status": "verified", "result": "PASS", "receipt_id": "p_test", "selector_id": selector,
               "workflow_version_id": workflow_id, "compiled_graph_hash": digest, "model_id": "gmd_test",
               "model_filename": graph["1"]["inputs"]["unet_name"], "model_checksum": "a" * 64,
               "node_pins": pins, "input_sha256": {"first_frame": "b" * 64, "last_frame": "c" * 64},
               "output_sha256": "d" * 64, "output_metadata": {"mime_type": "video/mp4", "codec": "h264", "width": 1344, "height": 768, "frame_count": 39, "fps": 24, "duration_ms": 1625},
               "gpu_device": "cuda:0", "gpu_profile": "rtx5090-h3-fl2va-short", "mode": "FL2VA"}
    strict = parse_fl2va_evidence(receipt).model_dump(mode="json")
    workflow = SimpleNamespace(immutable=True, compiled_graph_hash=digest, compiled_graph_json=graph, studio_definition_json={})
    render = SimpleNamespace(workflow_version_id=workflow_id, enabled=True, verification="verified", evidence_json={"source": "fl2va_operator_runtime", "compiled_graph_hash": digest, "selector_id": selector, "model_id": "gmd_test", "video_mode_evidence": strict})
    smoke = SimpleNamespace(available=True, evidence_json={"status": "verified", "source": "fl2va_operator_runtime", "verified_video_modes": ["FL2VA"], "video_mode_evidence": copy.deepcopy(strict)})
    scope = SimpleNamespace(workspace_id="wsp_test", project_id="prj_test")
    class Session:
        def __init__(self): self.rows = iter((workflow, render, smoke))
        async def scalar(self, statement): return next(self.rows)
    async def resolve():
        return await resolve_official_native_source(Session(), scope, workflow_version_id=workflow_id, render_profile_id=render_id, expected_hash=digest)
    assert await resolve() is workflow
    render.evidence_json["selector_id"] = "wsl_wrong"
    with pytest.raises(ValueError):
        await resolve()
    render.evidence_json["selector_id"] = selector
    smoke.evidence_json["video_mode_evidence"]["compiled_graph_hash"] = "f" * 64
    with pytest.raises(ValueError):
        await resolve()
