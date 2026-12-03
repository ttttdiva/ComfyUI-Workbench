from __future__ import annotations

from pathlib import Path

import pytest
from generation_studio.comfy import (
    ComfyCapabilities,
    FakeComfyAdapter,
    comfy_h3_lora_name_for_adapter,
    comfy_h3_lora_options,
    comfy_lora_adapter_id,
    comfy_lora_options,
    list_h3_lora_relatives,
    reconstruct_lora_search_roots,
    resolve_h3_lora_model_root,
)


def _capabilities(*names: str) -> ComfyCapabilities:
    return ComfyCapabilities(
        server_version="test",
        object_info_hash="hash",
        node_classes=("LoraLoaderModelOnly",),
        node_input_enums={"LoraLoaderModelOnly": {"lora_name": names}},
    )


def _touch(root: Path, *relative_names: str) -> None:
    for name in relative_names:
        path = root.joinpath(*name.replace("\\", "/").split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-lora")


def _portable_with_yaml(tmp_path: Path, yaml_text: str) -> Path:
    portable = tmp_path / "portable"
    comfy = portable / "ComfyUI"
    (comfy / "models" / "loras").mkdir(parents=True)
    (comfy / "folder_paths.py").write_text("# marker\n", encoding="utf-8")
    (comfy / "extra_model_paths.yaml").write_text(yaml_text, encoding="utf-8")
    return portable


def test_h3_lora_inventory_is_live_and_folder_intersection() -> None:
    options = comfy_h3_lora_options(_capabilities("A.safetensors", "B.safetensors", "WAN.safetensors"), ("A.safetensors", "B.safetensors", "C.safetensors"))
    assert [item.label for item in options] == ["A.safetensors", "B.safetensors"]


def test_pika_distilled_adapters_do_not_use_generic_lora_paths() -> None:
    names = (
        "nested/pika_h3_flex_ref2va_v1_bf16.safetensors",
        "nested\\PIKA_H3_FLEX_FL2VA_V1_BF16.safetensors",
        "ordinary.safetensors",
    )
    caps = _capabilities(*names)
    assert [item.label for item in comfy_h3_lora_options(caps, names)] == ["ordinary.safetensors"]
    assert [item.label for item in comfy_lora_options(caps)] == ["ordinary.safetensors"]
    for name in names[:2]:
        assert comfy_h3_lora_name_for_adapter(comfy_lora_adapter_id(name), caps, names) is None


def test_h3_lora_folder_only_and_live_only_are_excluded() -> None:
    options = comfy_h3_lora_options(_capabilities("A.safetensors"), ("A.safetensors", "B.safetensors"))
    assert [item.label for item in options] == ["A.safetensors"]
    assert comfy_h3_lora_options(_capabilities("A.safetensors", "WAN.safetensors"), ("A.safetensors",))
    assert [item.label for item in comfy_h3_lora_options(_capabilities("A.safetensors", "WAN.safetensors"), ("A.safetensors",))] == ["A.safetensors"]


def test_h3_lora_yaml_uses_minimax_section_and_user_shape(tmp_path: Path) -> None:
    h3 = tmp_path / "minimax_h3"
    _touch(h3 / "lora", "H3_Motion_BoosterV2.safetensors", "2d_nsfw_minimax_h3_v1.safetensors", "MysticXXX_MMH3-V3.safetensors")
    wan = tmp_path / "wan"
    _touch(wan / "loras", "wan_only.safetensors")
    portable = _portable_with_yaml(
        tmp_path,
        "\n".join(
            (
                "wan22:",
                f"    base_path: {wan}",
                "    loras: loras",
                "minimax_h3:",
                f"    base_path: {h3}",
                "    loras: lora/",
            )
        ),
    )
    env = {"GENERATION_STUDIO_COMFY_ROOT": str(portable)}
    assert resolve_h3_lora_model_root(environ=env) == (h3 / "lora").resolve()
    assert set(list_h3_lora_relatives(environ=env)) == {
        "H3_Motion_BoosterV2.safetensors",
        "2d_nsfw_minimax_h3_v1.safetensors",
        "MysticXXX_MMH3-V3.safetensors",
    }
    capabilities = _capabilities(
        "H3_Motion_BoosterV2.safetensors",
        "2d_nsfw_minimax_h3_v1.safetensors",
        "MysticXXX_MMH3-V3.safetensors",
        "wan_only.safetensors",
    )
    options = comfy_h3_lora_options(capabilities, adapter=FakeComfyAdapter(), environ=env)
    assert [item.label for item in options] == []
    # Production (non-fake) discovery uses the YAML root and search order.
    options = comfy_h3_lora_options(capabilities, environ=env)
    assert [item.label for item in options] == [
        "2d_nsfw_minimax_h3_v1.safetensors",
        "H3_Motion_BoosterV2.safetensors",
        "MysticXXX_MMH3-V3.safetensors",
    ]


def test_h3_lora_fresh_discovery_add_and_delete(tmp_path: Path) -> None:
    root = tmp_path / "h3" / "lora"
    root.mkdir(parents=True)
    adapter = FakeComfyAdapter(h3_lora_model_root=root)
    capabilities = _capabilities("first.safetensors", "new.safetensors")
    _touch(root, "first.safetensors")
    assert [item.label for item in comfy_h3_lora_options(capabilities, adapter=adapter)] == ["first.safetensors"]
    _touch(root, "new.safetensors")
    assert [item.label for item in comfy_h3_lora_options(capabilities, adapter=adapter)] == ["first.safetensors", "new.safetensors"]
    (root / "first.safetensors").unlink()
    assert [item.label for item in comfy_h3_lora_options(capabilities, adapter=adapter)] == ["new.safetensors"]


def test_h3_lora_backslash_canonicalization_and_opaque_ids() -> None:
    capabilities = _capabilities(r"pack\Mystic.safetensors")
    options = comfy_h3_lora_options(capabilities, ("pack/Mystic.safetensors",))
    assert [item.label for item in options] == ["pack/Mystic.safetensors"]
    assert options[0].adapter_id == comfy_lora_adapter_id(r"pack\Mystic.safetensors")
    assert comfy_lora_options(capabilities)[0].label == "pack/Mystic.safetensors"


def test_h3_lora_rejects_absolute_unc_and_traversal_names() -> None:
    safe = "safe.safetensors"
    capabilities = _capabilities(safe, "../escape.safetensors", r"..\escape.safetensors", r"D:\\secret.safetensors", r"\\server\share\x.safetensors", "/absolute.safetensors")
    options = comfy_h3_lora_options(capabilities, (safe, "../escape.safetensors", r"..\escape.safetensors", r"D:\\secret.safetensors", r"\\server\share\x.safetensors", "/absolute.safetensors"))
    assert [item.label for item in options] == [safe]


def test_h3_lora_search_order_collision_excludes_non_winner(tmp_path: Path) -> None:
    default = tmp_path / "default"
    h3 = tmp_path / "h3"
    _touch(default, "same.safetensors")
    _touch(h3, "same.safetensors")
    capabilities = _capabilities("same.safetensors")
    outside_winner = FakeComfyAdapter(
        h3_lora_folder_names=("same.safetensors",),
        h3_lora_model_root=h3,
        lora_search_roots=(default, h3),
    )
    assert comfy_h3_lora_options(capabilities, adapter=outside_winner) == ()
    h3_winner = FakeComfyAdapter(
        h3_lora_folder_names=("same.safetensors",),
        h3_lora_model_root=h3,
        lora_search_roots=(h3, default),
    )
    assert [item.label for item in comfy_h3_lora_options(capabilities, adapter=h3_winner)] == ["same.safetensors"]


def test_reconstruct_lora_search_order_applies_default_prepend(tmp_path: Path) -> None:
    h3 = tmp_path / "h3"
    default = tmp_path / "default"
    appended = tmp_path / "appended"
    portable = _portable_with_yaml(
        tmp_path,
        "\n".join(
            (
                "normal:",
                f"    base_path: {appended.parent}",
                "    loras: appended",
                "preferred:",
                f"    base_path: {default.parent}",
                "    is_default: true",
                "    loras: default",
                "minimax_h3:",
                f"    base_path: {h3.parent}",
                "    loras: h3",
            )
        ),
    )
    roots = [item.resolve() for item in reconstruct_lora_search_roots(environ={"GENERATION_STUDIO_COMFY_ROOT": str(portable)})]
    assert roots[0] == default.resolve()
    assert roots.index((portable / "ComfyUI" / "models" / "loras").resolve()) < roots.index(appended.resolve())
    assert roots.index(appended.resolve()) < roots.index(h3.resolve())


def test_h3_lora_root_resolution_failure_is_empty_and_fake_does_not_scan_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = tmp_path / "real"
    _touch(real, "machine.safetensors")
    monkeypatch.setenv("GENERATION_STUDIO_H3_LORA_MODEL_ROOT", str(real))
    fake = FakeComfyAdapter(h3_lora_folder_names=("only_fake.safetensors",))
    assert [item.label for item in comfy_h3_lora_options(_capabilities("machine.safetensors", "only_fake.safetensors"), adapter=fake)] == ["only_fake.safetensors"]
    assert comfy_h3_lora_options(_capabilities("machine.safetensors"), environ={}) == ()


def test_h3_lora_stale_adapter_id_fails_closed() -> None:
    adapter_id = comfy_lora_adapter_id("gone.safetensors")
    assert comfy_h3_lora_name_for_adapter(adapter_id, _capabilities("remaining.safetensors"), ("remaining.safetensors",)) is None


def test_h3_lora_symlink_escape_is_not_inventory(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    root = tmp_path / "h3"
    outside.mkdir()
    root.mkdir()
    _touch(outside, "escaped.safetensors")
    link = root / "escaped.safetensors"
    try:
        link.symlink_to(outside / "escaped.safetensors")
    except OSError:
        pytest.skip("symlink creation is not permitted")
    assert list_h3_lora_relatives(root) == ()


def test_character_swap_lora_in_inventory() -> None:
    """Character Swap LoRA appears in H3 LoRA options when available."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_LORA_FILENAME

    # Character Swap LoRA is in both live and folder
    options = comfy_h3_lora_options(
        _capabilities(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),
        (CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors")
    )
    labels = [item.label for item in options]
    assert CHARACTER_SWAP_LORA_FILENAME in labels


def test_character_swap_lora_adapter_id() -> None:
    """Character Swap LoRA can be referenced by adapter ID."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_LORA_FILENAME

    adapter_id = comfy_lora_adapter_id(CHARACTER_SWAP_LORA_FILENAME)
    capabilities = _capabilities(CHARACTER_SWAP_LORA_FILENAME)
    folder_relatives = (CHARACTER_SWAP_LORA_FILENAME,)
    filename = comfy_h3_lora_name_for_adapter(adapter_id, capabilities, folder_relatives)
    assert filename == CHARACTER_SWAP_LORA_FILENAME


def test_character_swap_lora_excluded_when_not_in_h3_folder() -> None:
    """Character Swap LoRA excluded when only in live enum but not H3 folder."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_LORA_FILENAME

    # Character Swap LoRA in live enum but not in H3 folder
    options = comfy_h3_lora_options(
        _capabilities(CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors"),
        ("other_h3.safetensors",)  # Missing Character Swap LoRA
    )
    labels = [item.label for item in options]
    assert CHARACTER_SWAP_LORA_FILENAME not in labels


def test_character_swap_lora_excluded_when_not_live() -> None:
    """Character Swap LoRA excluded when in H3 folder but not live enum."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_LORA_FILENAME

    # Character Swap LoRA in H3 folder but not in live enum
    options = comfy_h3_lora_options(
        _capabilities("other_h3.safetensors"),  # Missing Character Swap LoRA
        (CHARACTER_SWAP_LORA_FILENAME, "other_h3.safetensors")
    )
    labels = [item.label for item in options]
    assert CHARACTER_SWAP_LORA_FILENAME not in labels


@pytest.mark.parametrize('name', ('MM-H3 - Age Slider v4.safetensors', 'sliders/MM-H3 - Age Slider v4.safetensors', 'sliders\\MM-H3 - Age Slider v4.safetensors'))
def test_age_slider_uses_normal_h3_inventory_but_is_never_an_image_lora(name):
    from generation_studio.comfy import comfy_lora_name_for_adapter, comfy_lora_options
    caps = _capabilities(name)
    expected = name.replace('\\', '/')
    options = comfy_h3_lora_options(caps, (name,))
    assert [item.label for item in options] == [expected]
    adapter_id = comfy_lora_adapter_id(name)
    assert comfy_h3_lora_name_for_adapter(adapter_id, caps, (name,)) == expected
    assert not comfy_lora_options(caps)
    assert comfy_lora_name_for_adapter(adapter_id, caps) is None
    assert comfy_h3_lora_name_for_adapter(adapter_id, _capabilities(), (name,)) is None


def test_age_slider_metadata_distinguishes_missing_from_unverified():
    from generation_studio.comfy import comfy_h3_lora_candidates
    name = 'MM-H3 - Age Slider v4.safetensors'
    adapter = FakeComfyAdapter(h3_lora_folder_names=(name,))
    missing = comfy_h3_lora_candidates(_capabilities(), adapter=adapter)[0]
    assert missing.availability == 'model_missing'
    available = comfy_h3_lora_candidates(_capabilities(name), adapter=adapter)[0]
    assert available.availability == 'available'
    assert available.compatibility_status == 'unverified'
    assert available.publisher_strength is None
    assert available.default_strength == 1 and available.default_strength_source == 'application_default'


def test_age_like_names_are_not_broadly_excluded_from_image_options():
    from generation_studio.comfy import comfy_lora_options
    assert comfy_lora_options(_capabilities('portrait_age.safetensors'))
