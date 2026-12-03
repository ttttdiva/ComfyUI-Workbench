from __future__ import annotations

from dataclasses import replace

import httpx
import pytest

from generation_studio.comfy import (
    MMH3CertificationCache,
    MMH3UpscaleAttestation,
    MMH3_COMFY_CORE_GIT_COMMIT,
    MMH3_UPSCALE_CERTIFIED_PROFILE,
    MMH3_UPSCALE_MODEL_NAME,
    MMH3_UPSCALE_MODEL_SHA256,
    MMH3_UPSCALE_MODEL_SIZE,
    MMH3_UPSCALE_NODE_GIT_COMMIT,
    MMH3_UPSCALE_REQUIRED_INPUTS,
    ComfyCapabilities,
    HttpComfyAdapter,
    _resolve_mmh3_model_path,
    comfy_h3_ultimate_upscale_certified,
    comfy_h3_ultimate_upscale_available,
)


def _ready_capabilities() -> ComfyCapabilities:
    return ComfyCapabilities(
        server_version="0.33.0",
        object_info_hash="object-info",
        node_classes=tuple(MMH3_UPSCALE_REQUIRED_INPUTS),
        available=True,
        node_inputs={
            class_name: tuple(sorted(inputs))
            for class_name, inputs in MMH3_UPSCALE_REQUIRED_INPUTS.items()
        },
        node_input_enums={
            "MMH3LatentUpscaleWithModelParams": {
                "model_name": (MMH3_UPSCALE_MODEL_NAME,),
            },
        },
    )


def test_mmh3_upscale_capability_requires_complete_runtime_contract() -> None:
    assert comfy_h3_ultimate_upscale_available(_ready_capabilities()) is True


def test_mmh3_upscale_capability_fails_when_runtime_is_unavailable() -> None:
    assert comfy_h3_ultimate_upscale_available(replace(_ready_capabilities(), available=False)) is False


def test_mmh3_upscale_capability_fails_when_required_class_is_missing() -> None:
    capabilities = _ready_capabilities()
    missing = tuple(item for item in capabilities.node_classes if item != "MMH3TemporalSplitParams")
    assert comfy_h3_ultimate_upscale_available(replace(capabilities, node_classes=missing)) is False


def test_mmh3_upscale_capability_fails_when_required_input_is_missing() -> None:
    capabilities = _ready_capabilities()
    missing = dict(capabilities.node_inputs)
    missing["MMH3SpatialSplitParams"] = tuple(
        item for item in missing["MMH3SpatialSplitParams"] if item != "overlap_blend"
    )
    assert comfy_h3_ultimate_upscale_available(replace(capabilities, node_inputs=missing)) is False


def test_mmh3_upscale_capability_fails_when_learned_model_enum_is_missing_or_unsafe() -> None:
    capabilities = _ready_capabilities()
    no_model = {"MMH3LatentUpscaleWithModelParams": {"model_name": ()}}
    assert comfy_h3_ultimate_upscale_available(replace(capabilities, node_input_enums=no_model)) is False

    unsafe_model = {
        "MMH3LatentUpscaleWithModelParams": {
            "model_name": ("C:/models/" + MMH3_UPSCALE_MODEL_NAME,),
        },
    }
    assert comfy_h3_ultimate_upscale_available(replace(capabilities, node_input_enums=unsafe_model)) is False


def test_mmh3_upscale_capability_fails_closed_for_malformed_inventory_shapes() -> None:
    capabilities = _ready_capabilities()
    assert comfy_h3_ultimate_upscale_available(replace(capabilities, node_inputs=None)) is False
    assert comfy_h3_ultimate_upscale_available(replace(capabilities, node_input_enums=None)) is False


def test_mmh3_profile_requires_exact_assets_and_quality_attestation() -> None:
    ready = replace(
        _ready_capabilities(),
        mmh3_attestation=MMH3UpscaleAttestation(
            node_git_commit=MMH3_UPSCALE_NODE_GIT_COMMIT,
            comfy_core_git_commit=MMH3_COMFY_CORE_GIT_COMMIT,
            model_sha256=MMH3_UPSCALE_MODEL_SHA256,
            model_size=MMH3_UPSCALE_MODEL_SIZE,
            quality_certified=True,
            quality_profile=MMH3_UPSCALE_CERTIFIED_PROFILE,
        ),
    )
    assert comfy_h3_ultimate_upscale_certified(ready) is True
    assert comfy_h3_ultimate_upscale_certified(
        replace(ready, mmh3_attestation=replace(ready.mmh3_attestation, quality_certified=False))
    ) is False
    assert comfy_h3_ultimate_upscale_certified(
        replace(ready, mmh3_attestation=replace(ready.mmh3_attestation, model_sha256="0" * 64))
    ) is False
    assert comfy_h3_ultimate_upscale_certified(
        replace(ready, mmh3_attestation=replace(ready.mmh3_attestation, model_size=1))
    ) is False
    assert comfy_h3_ultimate_upscale_certified(
        replace(ready, mmh3_attestation=replace(ready.mmh3_attestation, quality_certified="true"))
    ) is False
    assert comfy_h3_ultimate_upscale_certified(
        replace(ready, mmh3_attestation=replace(ready.mmh3_attestation, quality_profile="mmh3_2x_balanced_v1"))
    ) is False
    assert comfy_h3_ultimate_upscale_certified(replace(ready, mmh3_attestation=None)) is False


def test_mmh3_model_hash_is_cached_by_file_identity(tmp_path) -> None:
    model = tmp_path / MMH3_UPSCALE_MODEL_NAME
    model.write_bytes(b"small test model")
    calls = 0

    def reader(path):
        nonlocal calls
        calls += 1
        return "a" * 64

    cache = MMH3CertificationCache(
        environ={"GENERATION_STUDIO_MMH3_UPSCALE_PROFILE_CERTIFIED": MMH3_UPSCALE_CERTIFIED_PROFILE},
        node_root=tmp_path / "missing-node",
        model_path=model,
        hash_reader=reader,
    )
    first = cache.snapshot()
    second = cache.snapshot()
    assert first == second
    assert calls == 1
    assert first.model_size == len(b"small test model")


def test_mmh3_model_resolver_mirrors_comfy_default_search_order(tmp_path) -> None:
    portable = tmp_path / "portable"
    ui = portable / "ComfyUI"
    ui.mkdir(parents=True)
    (ui / "folder_paths.py").write_text("# test marker\n", encoding="utf-8")
    first = tmp_path / "first"
    preferred = tmp_path / "preferred"
    first.mkdir()
    preferred.mkdir()
    model_name = MMH3_UPSCALE_MODEL_NAME
    (first / model_name).write_bytes(b"first")
    (preferred / model_name).write_bytes(b"preferred")
    (portable / "extra_model_paths.yaml").write_text(
        f"""first:\n    base_path: {first.as_posix()}\n    latent_upscale_models: .\n\npreferred:\n    base_path: {preferred.as_posix()}\n    is_default: true\n    latent_upscale_models: .\n""",
        encoding="utf-8",
    )
    resolved = _resolve_mmh3_model_path({"COMFYUI_PORTABLE_ROOT": str(portable)})
    assert resolved == (preferred / model_name).resolve()
    assert _resolve_mmh3_model_path(
        {
            "COMFYUI_PORTABLE_ROOT": str(portable),
            "GENERATION_STUDIO_MMH3_MODEL_PATH": str(first / model_name),
        }
    ) is None


@pytest.mark.asyncio
async def test_http_object_info_new_style_combo_options_expose_mmh3_model_enum() -> None:
    object_info: dict[str, object] = {}
    for class_name, inputs in MMH3_UPSCALE_REQUIRED_INPUTS.items():
        fields: dict[str, object] = {}
        for field_name in inputs:
            if class_name == "MMH3LatentUpscaleWithModelParams" and field_name == "model_name":
                fields[field_name] = ["COMBO", {"options": [MMH3_UPSCALE_MODEL_NAME]}]
            else:
                fields[field_name] = ["STRING"]
        object_info[class_name] = {"input": {"required": fields}}

    async def object_info_response(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=object_info)

    client = httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(object_info_response),
    )
    try:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        capabilities = await adapter.capabilities()
        assert capabilities.node_input_enums["MMH3LatentUpscaleWithModelParams"]["model_name"] == (
            MMH3_UPSCALE_MODEL_NAME,
        )
        assert comfy_h3_ultimate_upscale_available(capabilities) is True
    finally:
        await client.aclose()
