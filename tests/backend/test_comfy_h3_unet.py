from __future__ import annotations

from pathlib import Path

import pytest

from generation_studio.comfy import (
    ComfyAdapterError,
    ComfyCapabilities,
    FakeComfyAdapter,
    apply_h3_unet_name,
    comfy_h3_unet_name_for_model,
    comfy_h3_unet_options,
    comfy_unet_model_id,
    comfy_unet_name_for_model,
    comfy_unet_options,
    list_h3_diffusion_model_relatives,
    reconstruct_diffusion_models_search_roots,
    resolve_h3_diffusion_model_root,
)
from tests.h3_contract.h3_graph_fixtures import h3_base_t2va_graph, h3_reference_rf2va_graph

H3_FL2VA = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
H3_REF2VA = "minimax_h3_ref2va_pruned_nvfp4.safetensors"
H3_EROS = "10erosMaxInt8Ref2va_v10Beta.safetensors"
WAN_UNET = "wan22_high_noise.safetensors"
LTX_UNET = "ltx2_video.safetensors"
ANIMA_UNET = "animaCatTower_v01.safetensors"


def _capabilities(*names: str) -> ComfyCapabilities:
    return ComfyCapabilities(
        server_version="test",
        object_info_hash="hash",
        node_classes=("UNETLoader",),
        node_input_enums={"UNETLoader": {"unet_name": names}},
    )


def _touch_models(root: Path, *relative_names: str) -> None:
    for name in relative_names:
        path = root.joinpath(*name.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-h3-weight")


def test_comfy_unet_options_extract_live_enum_and_skip_unsafe_values() -> None:
    capabilities = _capabilities(
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        r"D:\AI\models\secret.safetensors",
        "../escape.safetensors",
        "",
        "minimax_h3_ref2va_pruned_nvfp4.safetensors",
    )
    options = comfy_unet_options(capabilities)
    assert [item.label for item in options] == [
        "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "minimax_h3_ref2va_pruned_nvfp4.safetensors",
    ]
    assert all(item.model_id.startswith("gmd_") for item in options)


def test_comfy_unet_opaque_id_is_stable_and_reversible() -> None:
    name = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    first = comfy_unet_model_id(name)
    second = comfy_unet_model_id(name)
    assert first == second
    capabilities = _capabilities(name, "minimax_h3_ref2va_pruned_nvfp4.safetensors")
    assert comfy_unet_name_for_model(first, capabilities) == name


def test_stale_unet_id_fails_closed_after_model_removed() -> None:
    name = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    model_id = comfy_unet_model_id(name)
    remaining = _capabilities("minimax_h3_ref2va_pruned_nvfp4.safetensors")
    assert comfy_unet_name_for_model(model_id, remaining) is None


def test_apply_h3_unet_name_overrides_unique_loader() -> None:
    graph = apply_h3_unet_name(h3_base_t2va_graph(), "10erosMaxInt8Ref2va_v10Beta.safetensors")
    assert graph["1"]["inputs"]["unet_name"] == "10erosMaxInt8Ref2va_v10Beta.safetensors"
    assert h3_base_t2va_graph()["1"]["inputs"]["unet_name"] == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"


def test_apply_h3_unet_name_fails_without_loader() -> None:
    graph = h3_reference_rf2va_graph()
    del graph["1"]
    with pytest.raises(ComfyAdapterError, match="no UNETLoader"):
        apply_h3_unet_name(graph, "minimax_h3_ref2va_pruned_nvfp4.safetensors")


def test_apply_h3_unet_name_fails_when_multiple_loaders_are_ambiguous() -> None:
    graph = h3_base_t2va_graph()
    graph["99"] = {
        "class_type": "UNETLoader",
        "inputs": {"unet_name": "other.safetensors", "weight_dtype": "default"},
    }
    graph["98"] = {"class_type": "EasyCache", "inputs": {"model": ["99", 0]}}
    with pytest.raises(ComfyAdapterError, match="ambiguous"):
        apply_h3_unet_name(graph, "minimax_h3_fl2va_pruned_int8_convrot.safetensors")


def test_apply_h3_unet_name_uses_runtime_binding_when_multiple_loaders_exist() -> None:
    graph = h3_base_t2va_graph()
    graph["99"] = {
        "class_type": "UNETLoader",
        "inputs": {"unet_name": "other.safetensors", "weight_dtype": "default"},
    }
    patched = apply_h3_unet_name(
        graph,
        "10erosMaxInt8Ref2va_v10Beta.safetensors",
        runtime_bindings={"unet": {"node_id": "99"}},
    )
    assert patched["99"]["inputs"]["unet_name"] == "10erosMaxInt8Ref2va_v10Beta.safetensors"
    assert patched["1"]["inputs"]["unet_name"] == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"


def test_invalid_absolute_unet_enum_is_rejected() -> None:
    with pytest.raises(ComfyAdapterError, match="invalid Comfy UNET"):
        apply_h3_unet_name(h3_base_t2va_graph(), r"D:\AI\models\secret.safetensors")


def test_h3_inventory_includes_folder_and_live_intersection() -> None:
    capabilities = _capabilities(H3_EROS, WAN_UNET, LTX_UNET)
    options = comfy_h3_unet_options(capabilities, (H3_EROS, H3_FL2VA))
    assert [item.label for item in options] == [H3_EROS]
    assert options[0].model_id == comfy_unet_model_id(H3_EROS)


def test_h3_inventory_excludes_folder_only_and_live_only_models() -> None:
    capabilities = _capabilities(H3_FL2VA, WAN_UNET, ANIMA_UNET)
    options = comfy_h3_unet_options(capabilities, (H3_FL2VA, H3_REF2VA))
    assert [item.label for item in options] == [H3_FL2VA]
    assert comfy_h3_unet_name_for_model(comfy_unet_model_id(WAN_UNET), capabilities, (H3_FL2VA, H3_REF2VA)) is None
    assert comfy_h3_unet_name_for_model(comfy_unet_model_id(H3_REF2VA), capabilities, (H3_FL2VA, H3_REF2VA)) is None


def test_h3_inventory_matches_relative_subfolder_not_basename() -> None:
    nested = "custom/10erosMaxInt8Ref2va_v10Beta.safetensors"
    capabilities = _capabilities(H3_EROS, nested, WAN_UNET)
    options = comfy_h3_unet_options(capabilities, (nested, H3_FL2VA))
    assert [item.label for item in options] == [nested]
    collision = comfy_h3_unet_options(capabilities, (H3_EROS,))
    assert [item.label for item in collision] == [H3_EROS]


def test_h3_inventory_rejects_traversal_and_absolute_relatives() -> None:
    capabilities = _capabilities(H3_FL2VA, WAN_UNET)
    options = comfy_h3_unet_options(
        capabilities,
        (
            H3_FL2VA,
            "../escape.safetensors",
            r"D:\AI\models\secret.safetensors",
            "/abs/model.safetensors",
            r"..\other.safetensors",
        ),
    )
    assert [item.label for item in options] == [H3_FL2VA]


def test_h3_opaque_id_stays_stable_for_intersection() -> None:
    model_id = comfy_unet_model_id(H3_EROS)
    capabilities = _capabilities(H3_EROS, WAN_UNET)
    assert comfy_h3_unet_name_for_model(model_id, capabilities, (H3_EROS, H3_FL2VA)) == H3_EROS
    assert model_id == comfy_unet_model_id(H3_EROS)


def test_h3_env_root_lists_relative_files(tmp_path: Path) -> None:
    root = tmp_path / "h3_diffusion"
    _touch_models(root, H3_EROS, f"custom/{H3_FL2VA}")
    (root / "notes.txt").write_text("ignore", encoding="utf-8")
    environ = {"GENERATION_STUDIO_H3_DIFFUSION_MODEL_ROOT": str(root)}
    assert list_h3_diffusion_model_relatives(environ=environ) == (H3_EROS, f"custom/{H3_FL2VA}")
    assert resolve_h3_diffusion_model_root(environ=environ) == root.resolve()


def test_h3_yaml_minimax_section_only(tmp_path: Path) -> None:
    comfy_root = tmp_path / "portable"
    h3_root = tmp_path / "h3_models" / "diffusion_models"
    wan_root = tmp_path / "wan_models" / "checkpoint"
    _touch_models(h3_root, H3_EROS, H3_FL2VA)
    _touch_models(wan_root, WAN_UNET)
    yaml_path = comfy_root / "ComfyUI" / "extra_model_paths.yaml"
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text(
        "\n".join(
            [
                "wan22:",
                f"    base_path: {tmp_path / 'wan_models'}",
                "    diffusion_models: checkpoint",
                "minimax_h3:",
                f"    base_path: {tmp_path / 'h3_models'}",
                "    diffusion_models: diffusion_models",
                "ltx:",
                f"    base_path: {tmp_path / 'ltx_models'}",
                "    diffusion_models: checkpoint",
            ]
        ),
        encoding="utf-8",
    )
    environ = {"GENERATION_STUDIO_COMFY_ROOT": str(comfy_root)}
    relatives = list_h3_diffusion_model_relatives(environ=environ)
    assert set(relatives) == {H3_EROS, H3_FL2VA}
    assert WAN_UNET not in relatives


def test_h3_yaml_accepts_prefixed_minimax_section_name(tmp_path: Path) -> None:
    comfy_root = tmp_path / "portable"
    h3_root = tmp_path / "cold_e" / "video" / "minimax_h3" / "diffusion_models"
    _touch_models(h3_root, H3_EROS)
    yaml_path = comfy_root / "ComfyUI" / "extra_model_paths.yaml"
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text(
        "\n".join(
            [
                "e_cold_video_minimax_h3:",
                f"    base_path: {tmp_path / 'cold_e' / 'video' / 'minimax_h3'}",
                "    diffusion_models: diffusion_models",
            ]
        ),
        encoding="utf-8",
    )
    environ = {"GENERATION_STUDIO_COMFY_ROOT": str(comfy_root)}
    assert resolve_h3_diffusion_model_root(environ=environ) == h3_root.resolve()
    assert list_h3_diffusion_model_relatives(environ=environ) == (H3_EROS,)


def test_h3_env_overrides_yaml_and_missing_root_is_empty(tmp_path: Path) -> None:
    yaml_h3 = tmp_path / "yaml_h3" / "diffusion_models"
    env_h3 = tmp_path / "env_h3"
    _touch_models(yaml_h3, H3_FL2VA)
    _touch_models(env_h3, H3_EROS)
    comfy_root = tmp_path / "portable"
    yaml_path = comfy_root / "extra_model_paths.yaml"
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text(
        f"minimax_h3:\n    base_path: {tmp_path / 'yaml_h3'}\n    diffusion_models: diffusion_models\n",
        encoding="utf-8",
    )
    both = {
        "GENERATION_STUDIO_H3_DIFFUSION_MODEL_ROOT": str(env_h3),
        "GENERATION_STUDIO_COMFY_ROOT": str(comfy_root),
    }
    assert list_h3_diffusion_model_relatives(environ=both) == (H3_EROS,)
    assert list_h3_diffusion_model_relatives(environ={}) == ()
    assert resolve_h3_diffusion_model_root(environ={}) is None


def test_fake_adapter_h3_folder_is_injected_not_scanned_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = tmp_path / "real_h3"
    _touch_models(real, H3_EROS)
    monkeypatch.setenv("GENERATION_STUDIO_H3_DIFFUSION_MODEL_ROOT", str(real))
    adapter = FakeComfyAdapter(unet_names=(H3_EROS, WAN_UNET), h3_folder_names=(H3_FL2VA,))
    assert adapter.h3_folder_relatives() == (H3_FL2VA,)
    empty = FakeComfyAdapter(unet_names=(H3_EROS, WAN_UNET))
    assert empty.h3_folder_relatives() == ()


def test_h3_yaml_rejects_traversal_diffusion_models(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    _touch_models(outside, WAN_UNET)
    comfy_root = tmp_path / "portable"
    yaml_path = comfy_root / "extra_model_paths.yaml"
    yaml_path.parent.mkdir(parents=True)
    yaml_path.write_text(
        "\n".join(
            [
                "minimax_h3:",
                f"    base_path: {tmp_path / 'h3_models'}",
                "    diffusion_models: ../outside",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "h3_models").mkdir()
    assert list_h3_diffusion_model_relatives(environ={"GENERATION_STUDIO_COMFY_ROOT": str(comfy_root)}) == ()


def test_fake_adapter_can_scan_an_injected_root(tmp_path: Path) -> None:
    root = tmp_path / "injected"
    _touch_models(root, H3_EROS, f"pack/{H3_REF2VA}")
    adapter = FakeComfyAdapter(unet_names=(H3_EROS, f"pack/{H3_REF2VA}", WAN_UNET), h3_diffusion_model_root=root)
    assert adapter.h3_folder_relatives() == (H3_EROS, f"pack/{H3_REF2VA}")
    options = comfy_h3_unet_options(_capabilities(H3_EROS, f"pack/{H3_REF2VA}", WAN_UNET), adapter=adapter)
    assert [item.label for item in options] == [H3_EROS, f"pack/{H3_REF2VA}"]


def test_windows_backslash_live_enum_matches_posix_folder() -> None:
    nested = "custom/foo.safetensors"
    capabilities = _capabilities(r"custom\foo.safetensors", WAN_UNET)
    options = comfy_h3_unet_options(capabilities, (nested,))
    assert [item.label for item in options] == [nested]
    assert options[0].model_id == comfy_unet_model_id(nested)


def test_posix_live_enum_matches_posix_folder() -> None:
    nested = "custom/foo.safetensors"
    options = comfy_h3_unet_options(_capabilities(nested, WAN_UNET), (nested,))
    assert [item.label for item in options] == [nested]


def test_backslash_and_slash_enums_share_stable_gmd_id() -> None:
    assert comfy_unet_model_id(r"custom\foo.safetensors") == comfy_unet_model_id("custom/foo.safetensors")
    assert comfy_unet_options(_capabilities(r"custom\foo.safetensors"))[0].label == "custom/foo.safetensors"


def test_unsafe_relative_enums_are_rejected() -> None:
    capabilities = _capabilities(
        r"..\foo.safetensors",
        "../foo.safetensors",
        r"D:\foo.safetensors",
        r"\\server\share\foo.safetensors",
        "/foo.safetensors",
        r"custom\..\foo.safetensors",
        H3_FL2VA,
    )
    options = comfy_h3_unet_options(
        capabilities,
        (
            r"..\foo.safetensors",
            "../foo.safetensors",
            r"D:\foo.safetensors",
            r"\\server\share\foo.safetensors",
            "/foo.safetensors",
            r"custom\..\foo.safetensors",
            H3_FL2VA,
        ),
    )
    assert [item.label for item in options] == [H3_FL2VA]
    assert comfy_unet_options(capabilities)[0].label == H3_FL2VA


def test_collision_excludes_when_earlier_root_wins(tmp_path: Path) -> None:
    wan = tmp_path / "wan"
    h3 = tmp_path / "h3"
    _touch_models(wan, "same.safetensors")
    _touch_models(h3, "same.safetensors")
    adapter = FakeComfyAdapter(
        unet_names=("same.safetensors",),
        h3_folder_names=("same.safetensors",),
        h3_diffusion_model_root=h3,
        diffusion_search_roots=(wan, h3),
    )
    assert comfy_h3_unet_options(_capabilities("same.safetensors"), adapter=adapter) == ()
    assert comfy_h3_unet_name_for_model(comfy_unet_model_id("same.safetensors"), _capabilities("same.safetensors"), adapter=adapter) is None


def test_collision_includes_when_h3_root_wins(tmp_path: Path) -> None:
    wan = tmp_path / "wan"
    h3 = tmp_path / "h3"
    _touch_models(wan, "same.safetensors")
    _touch_models(h3, "same.safetensors")
    adapter = FakeComfyAdapter(
        unet_names=("same.safetensors",),
        h3_folder_names=("same.safetensors",),
        h3_diffusion_model_root=h3,
        diffusion_search_roots=(h3, wan),
    )
    options = comfy_h3_unet_options(_capabilities("same.safetensors"), adapter=adapter)
    assert [item.label for item in options] == ["same.safetensors"]


def test_non_collision_includes_only_h3_file(tmp_path: Path) -> None:
    wan = tmp_path / "wan"
    h3 = tmp_path / "h3"
    _touch_models(wan, WAN_UNET)
    _touch_models(h3, H3_EROS)
    adapter = FakeComfyAdapter(
        unet_names=(WAN_UNET, H3_EROS),
        h3_folder_names=(H3_EROS,),
        h3_diffusion_model_root=h3,
        diffusion_search_roots=(wan, h3),
    )
    options = comfy_h3_unet_options(_capabilities(WAN_UNET, H3_EROS), adapter=adapter)
    assert [item.label for item in options] == [H3_EROS]


def test_nested_collision_uses_full_relative_path(tmp_path: Path) -> None:
    wan = tmp_path / "wan"
    h3 = tmp_path / "h3"
    nested = "custom/foo.safetensors"
    _touch_models(wan, nested)
    _touch_models(h3, nested)
    adapter = FakeComfyAdapter(
        unet_names=(r"custom\foo.safetensors",),
        h3_folder_names=(nested,),
        h3_diffusion_model_root=h3,
        diffusion_search_roots=(wan, h3),
    )
    assert comfy_h3_unet_options(_capabilities(r"custom\foo.safetensors"), adapter=adapter) == ()
    adapter_h3_first = FakeComfyAdapter(
        unet_names=(nested,),
        h3_folder_names=(nested,),
        h3_diffusion_model_root=h3,
        diffusion_search_roots=(h3, wan),
    )
    options = comfy_h3_unet_options(_capabilities(nested), adapter=adapter_h3_first)
    assert [item.label for item in options] == [nested]


def test_symlink_escape_is_not_an_h3_candidate(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    h3 = tmp_path / "h3"
    outside.mkdir()
    h3.mkdir()
    target = outside / "foo.safetensors"
    target.write_bytes(b"escaped")
    link = h3 / "foo.safetensors"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is not permitted")
    adapter = FakeComfyAdapter(
        unet_names=("foo.safetensors",),
        h3_folder_names=("foo.safetensors",),
        h3_diffusion_model_root=h3,
        diffusion_search_roots=(h3,),
    )
    assert comfy_h3_unet_options(_capabilities("foo.safetensors"), adapter=adapter) == ()
    assert list_h3_diffusion_model_relatives(h3) == ()


def test_reconstructed_search_order_matches_comfy_add_rules(tmp_path: Path) -> None:
    portable = tmp_path / "portable"
    comfy_ui = portable / "ComfyUI"
    (comfy_ui / "models" / "unet").mkdir(parents=True)
    (comfy_ui / "models" / "diffusion_models").mkdir(parents=True)
    (comfy_ui / "folder_paths.py").write_text("# marker\n", encoding="utf-8")
    anima = tmp_path / "anima"
    wan = tmp_path / "wan"
    h3 = tmp_path / "h3" / "diffusion_models"
    anima.mkdir()
    wan.mkdir()
    h3.mkdir(parents=True)
    yaml_path = comfy_ui / "extra_model_paths.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "models:",
                f"    base_path: {anima.parent}",
                "    is_default: true",
                "    diffusion_models: anima",
                "    unet: anima",
                "wan22:",
                f"    base_path: {wan.parent}",
                "    diffusion_models: wan",
                "    unet: wan",
                "minimax_h3:",
                f"    base_path: {h3.parent}",
                "    diffusion_models: diffusion_models",
            ]
        ),
        encoding="utf-8",
    )
    roots = reconstruct_diffusion_models_search_roots(environ={"GENERATION_STUDIO_COMFY_ROOT": str(portable)})
    normalized = [Path(item).resolve() for item in roots]
    assert normalized[0] == anima.resolve()
    assert (comfy_ui / "models" / "unet").resolve() in normalized
    assert (comfy_ui / "models" / "diffusion_models").resolve() in normalized
    assert wan.resolve() in normalized
    assert h3.resolve() in normalized
    assert normalized.index(anima.resolve()) < normalized.index((comfy_ui / "models" / "unet").resolve())
    assert normalized.index((comfy_ui / "models" / "unet").resolve()) < normalized.index(wan.resolve())
    assert normalized.index(wan.resolve()) < normalized.index(h3.resolve())


def test_character_swap_ref2va_model_in_h3_inventory() -> None:
    """Character Swap Ref2VA model appears in H3 UNET options when available."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_REF2VA_MODEL_FILENAME

    # Character Swap Ref2VA model is in both live and folder
    options = comfy_h3_unet_options(
        _capabilities(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, H3_FL2VA),
        (CHARACTER_SWAP_REF2VA_MODEL_FILENAME, H3_FL2VA)
    )
    labels = [item.label for item in options]
    assert CHARACTER_SWAP_REF2VA_MODEL_FILENAME in labels


def test_character_swap_ref2va_model_id() -> None:
    """Character Swap Ref2VA model can be referenced by model ID."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_REF2VA_MODEL_FILENAME

    model_id = comfy_unet_model_id(CHARACTER_SWAP_REF2VA_MODEL_FILENAME)
    capabilities = _capabilities(CHARACTER_SWAP_REF2VA_MODEL_FILENAME)
    folder_relatives = (CHARACTER_SWAP_REF2VA_MODEL_FILENAME,)
    filename = comfy_h3_unet_name_for_model(model_id, capabilities, folder_relatives)
    assert filename == CHARACTER_SWAP_REF2VA_MODEL_FILENAME


def test_character_swap_ref2va_model_excluded_when_not_in_h3_folder() -> None:
    """Character Swap Ref2VA model excluded when only in live enum but not H3 folder."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_REF2VA_MODEL_FILENAME

    # Character Swap Ref2VA model in live enum but not in H3 folder
    options = comfy_h3_unet_options(
        _capabilities(CHARACTER_SWAP_REF2VA_MODEL_FILENAME, H3_FL2VA),
        (H3_FL2VA,)  # Missing Character Swap Ref2VA model
    )
    labels = [item.label for item in options]
    assert CHARACTER_SWAP_REF2VA_MODEL_FILENAME not in labels


def test_character_swap_ref2va_model_excluded_when_not_live() -> None:
    """Character Swap Ref2VA model excluded when in H3 folder but not live enum."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_REF2VA_MODEL_FILENAME

    # Character Swap Ref2VA model in H3 folder but not in live enum
    options = comfy_h3_unet_options(
        _capabilities(H3_FL2VA),  # Missing Character Swap Ref2VA model
        (CHARACTER_SWAP_REF2VA_MODEL_FILENAME, H3_FL2VA)
    )
    labels = [item.label for item in options]
    assert CHARACTER_SWAP_REF2VA_MODEL_FILENAME not in labels


def test_character_swap_ref2va_graph_injection() -> None:
    """Character Swap Ref2VA model can be injected into reference graph."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_REF2VA_MODEL_FILENAME

    # Use base graph instead since reference already has same Ref2VA model
    original_graph = h3_base_t2va_graph()
    original_unet = original_graph["1"]["inputs"]["unet_name"]  # FL2VA model

    # Apply Character Swap Ref2VA model (returns new graph)
    modified_graph = apply_h3_unet_name(original_graph, CHARACTER_SWAP_REF2VA_MODEL_FILENAME)

    assert modified_graph["1"]["inputs"]["unet_name"] == CHARACTER_SWAP_REF2VA_MODEL_FILENAME
    assert modified_graph["1"]["inputs"]["unet_name"] != original_unet  # Changed from FL2VA to Ref2VA
    # Original graph unchanged
    assert original_graph["1"]["inputs"]["unet_name"] == original_unet
