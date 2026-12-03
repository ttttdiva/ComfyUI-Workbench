"""H3専用Hot/Cold inventoryの集約と安全境界。実モデル・実設定には触れない。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from generation_studio import comfy


@pytest.fixture(params=["diffusion", "lora"])
def category(request):
    if request.param == "diffusion":
        return SimpleNamespace(
            key="diffusion_models", local="diffusion_models", kind="UNETLoader", field="unet_name",
            env="GENERATION_STUDIO_H3_DIFFUSION_MODEL_ROOT",
            roots=comfy.resolve_h3_diffusion_model_roots,
            root=comfy.resolve_h3_diffusion_model_root,
            names=comfy.list_h3_diffusion_model_relatives,
            options=comfy.comfy_h3_unet_options, identify=comfy.comfy_unet_model_id,
            resolve=comfy.comfy_h3_unet_name_for_model,
            search=comfy.reconstruct_diffusion_models_search_roots,
            winner=comfy.resolve_comfy_diffusion_enum_file,
            option_id=lambda option: option.model_id,
        )
    return SimpleNamespace(
        key="loras", local="loras", kind="LoraLoaderModelOnly", field="lora_name",
        env="GENERATION_STUDIO_H3_LORA_MODEL_ROOT",
        roots=comfy.resolve_h3_lora_model_roots,
        root=comfy.resolve_h3_lora_model_root,
        names=comfy.list_h3_lora_relatives,
        options=comfy.comfy_h3_lora_options, identify=comfy.comfy_lora_adapter_id,
        resolve=comfy.comfy_h3_lora_name_for_adapter,
        search=comfy.reconstruct_lora_search_roots,
        winner=comfy.resolve_comfy_lora_enum_file,
        option_id=lambda option: option.adapter_id,
    )


def _touch(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic-weight")


def _caps(category, *names):
    return comfy.ComfyCapabilities(
        server_version="synthetic", object_info_hash="synthetic", node_classes=(category.kind,),
        node_input_enums={category.kind: {category.field: tuple(names)}},
    )


@pytest.fixture
def inventory(tmp_path, category):
    portable = tmp_path / "portable"
    ui = portable / "ComfyUI"
    ui.mkdir(parents=True)
    (ui / "folder_paths.py").write_text("# synthetic marker\n")
    hot = tmp_path / "hot" / "video" / "minimax_h3"
    cold = tmp_path / "cold" / "video" / "minimax_h3"
    outside = tmp_path / "wan"
    yaml = ui / "extra_model_paths.yaml"
    yaml.write_text(
        f"empty_minimax_h3:\n    base_path: {tmp_path / 'empty'}\n    text_encoders: encoder\n"
        f"minimax_h3:\n    base_path: {hot}\n    {category.key}: |\n        primary/\n        secondary/\n"
        f"e_cold_video_minimax_h3:\n    base_path: {cold}\n    {category.key}: primary\n"
        f"duplicate_minimax_h3:\n    base_path: {hot}\n    {category.key}: primary\n"
        f"wan22:\n    base_path: {outside}\n    {category.key}: primary\n",
        encoding="utf-8",
    )
    _touch(hot / "primary", "hot.safetensors", "same.safetensors", "nested/same.safetensors")
    _touch(hot / "secondary", "second.safetensors")
    _touch(cold / "primary", "cold.safetensors", "same.safetensors")
    _touch(outside / "primary", "wan.safetensors")
    env = {"GENERATION_STUDIO_COMFY_ROOT": str(portable)}
    caps = _caps(category, "hot.safetensors", "cold.safetensors", "second.safetensors",
                 "same.safetensors", "nested/same.safetensors", "wan.safetensors", "live-only.safetensors")
    return SimpleNamespace(portable=portable, ui=ui, hot=hot, cold=cold, outside=outside,
                           yaml=yaml, env=env, caps=caps)


def test_all_owned_sections_and_category_items_preserve_ids(category, inventory):
    h = inventory
    expected = (h.hot / "primary", h.hot / "secondary", h.cold / "primary")
    assert category.roots(environ=h.env) == expected
    assert category.root(environ=h.env) == expected[0]
    options = category.options(h.caps, environ=h.env)
    names = [row.label for row in options]
    assert names == ["cold.safetensors", "hot.safetensors", "nested/same.safetensors",
                     "same.safetensors", "second.safetensors"]
    assert category.names(environ=h.env) == tuple(names)
    assert len({category.option_id(row) for row in options}) == len(options)
    for row in options:
        assert category.option_id(row) == category.identify(row.label)
        assert category.resolve(category.identify(row.label), h.caps, environ=h.env) == row.label
    assert str(h.hot) not in repr(options) and str(h.cold) not in repr(options)


def test_diffusion_unet_alias_is_owned_and_searchable(tmp_path):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    (ui / "folder_paths.py").write_text("# synthetic\n")
    root = tmp_path / "h3"
    _touch(root / "first", "first.safetensors")
    _touch(root / "second", "second.safetensors")
    (ui / "extra_model_paths.yaml").write_text(
        f"minimax_h3:\n    base_path: {root}\n    unet: first\n    diffusion_models: second\n")
    env = {"GENERATION_STUDIO_COMFY_ROOT": str(ui)}
    assert comfy.resolve_h3_diffusion_model_roots(environ=env) == (root / "first", root / "second")
    caps = comfy.ComfyCapabilities(server_version="test", object_info_hash="test",
        node_input_enums={"UNETLoader": {"unet_name": ("first.safetensors", "second.safetensors")}})
    assert [row.label for row in comfy.comfy_h3_unet_options(caps, environ=env)] == ["first.safetensors", "second.safetensors"]


def test_single_override_remains_exclusive_and_invalid_does_not_fallback(category, inventory):
    h = inventory
    env = {**h.env, category.env: str(h.cold / "primary")}
    assert category.roots(environ=env) == (h.cold / "primary",)
    # same.safetensors is still shadowed by the Hot winner, which is outside this override.
    assert [row.label for row in category.options(h.caps, environ=env)] == ["cold.safetensors"]
    env[category.env] = str(h.cold / "missing")
    assert category.roots(environ=env) == ()
    assert category.names(environ=env) == ()
    assert category.options(h.caps, environ=env) == ()


def test_external_shadow_rejected_and_owned_duplicate_has_one_winner(category, inventory):
    h = inventory
    outside = h.ui / "models" / category.local
    _touch(outside, "same.safetensors")
    assert "same.safetensors" not in [row.label for row in category.options(h.caps, environ=h.env)]
    assert category.winner("same.safetensors", category.search(environ=h.env)) == outside / "same.safetensors"
    (outside / "same.safetensors").unlink()
    assert category.winner("same.safetensors", category.search(environ=h.env)) == h.hot / "primary" / "same.safetensors"
    assert [row.label for row in category.options(h.caps, environ=h.env)].count("same.safetensors") == 1
    # Comfyのis_default順変更を反映してもenum/IDは増殖しない。
    h.yaml.write_text(h.yaml.read_text().replace(
        "e_cold_video_minimax_h3:\n", "e_cold_video_minimax_h3:\n    is_default: true\n"))
    assert category.winner("same.safetensors", category.search(environ=h.env)) == h.cold / "primary" / "same.safetensors"
    assert [row.label for row in category.options(h.caps, environ=h.env)].count("same.safetensors") == 1


def test_missing_root_add_remove_and_config_refresh(category, inventory):
    h = inventory
    selected = category.identify("cold.safetensors")
    assert category.resolve(selected, h.caps, environ=h.env) == "cold.safetensors"
    (h.cold / "primary" / "cold.safetensors").unlink()
    assert category.resolve(selected, h.caps, environ=h.env) is None
    (h.cold / "primary" / "same.safetensors").unlink()
    (h.cold / "primary").rmdir()
    assert category.roots(environ=h.env) == (h.hot / "primary", h.hot / "secondary")
    assert "hot.safetensors" in [row.label for row in category.options(h.caps, environ=h.env)]
    _touch(h.cold / "primary", "cold.safetensors")
    assert category.resolve(selected, h.caps, environ=h.env) == "cold.safetensors"
    h.yaml.write_text(h.yaml.read_text().replace("e_cold_video_minimax_h3:", "e_cold_video_other:"))
    assert category.resolve(selected, h.caps, environ=h.env) is None


@pytest.mark.parametrize("bad", ["../escape", ".", "/", "/absolute", r"D:\whole-drive", r"\\server\share"])
def test_unsafe_mapping_never_broadens_owned_roots(category, inventory, bad):
    h = inventory
    with h.yaml.open("a") as stream:
        stream.write(f"bad_minimax_h3:\n    base_path: {h.hot}\n    {category.key}: {bad}\n")
    assert category.roots(environ=h.env) == (h.hot / "primary", h.hot / "secondary", h.cold / "primary")
    assert "wan.safetensors" not in [row.label for row in category.options(h.caps, environ=h.env)]


def test_symlink_root_and_file_escape_rejected(category, inventory):
    h = inventory
    try:
        (h.hot / "escaped-root").symlink_to(h.outside / "primary", target_is_directory=True)
        (h.cold / "primary" / "wan.safetensors").symlink_to(h.outside / "primary" / "wan.safetensors")
    except OSError:
        pytest.skip("symlink is unavailable on this test host")
    with h.yaml.open("a") as stream:
        stream.write(f"escaped_minimax_h3:\n    base_path: {h.hot}\n    {category.key}: escaped-root\n")
    assert category.roots(environ=h.env) == (h.hot / "primary", h.hot / "secondary", h.cold / "primary")
    assert "wan.safetensors" not in category.names(environ=h.env)
    assert "wan.safetensors" not in [row.label for row in category.options(h.caps, environ=h.env)]


@pytest.mark.parametrize("mode", ["names", "empty", "getter"])
def test_fake_inventory_does_not_consult_environment_roots(category, inventory, monkeypatch, mode):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Fake inventory accessed machine roots")
    monkeypatch.setattr(comfy, "resolve_h3_diffusion_model_roots", forbidden)
    monkeypatch.setattr(comfy, "resolve_h3_lora_model_roots", forbidden)
    monkeypatch.setattr(comfy, "reconstruct_diffusion_models_search_roots", forbidden)
    monkeypatch.setattr(comfy, "reconstruct_lora_search_roots", forbidden)
    if mode == "names":
        adapter = comfy.FakeComfyAdapter(h3_folder_names=("hot.safetensors",), h3_lora_folder_names=("hot.safetensors",))
    elif mode == "empty":
        adapter = comfy.FakeComfyAdapter()
    else:
        adapter = SimpleNamespace(h3_folder_relatives=lambda: ("hot.safetensors",),
                                  h3_lora_relatives=lambda: ("hot.safetensors",))
    expected = [] if mode == "empty" else ["hot.safetensors"]
    assert [row.label for row in category.options(inventory.caps, adapter=adapter, environ=inventory.env)] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["delete", "external_shadow", "config_removed", "live_removed"])
async def test_worker_rechecks_multiple_owned_roots(category, inventory, monkeypatch, tmp_path, mutation):
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.storage import CasStorage

    from apps.worker.runner import StudioWorker, WorkerConfig
    from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph
    from tests.h3_contract.test_h3_execution_graph import _scope

    h = inventory
    for name in ("GENERATION_STUDIO_H3_DIFFUSION_MODEL_ROOT", "GENERATION_STUDIO_H3_LORA_MODEL_ROOT", "COMFYUI_PORTABLE_ROOT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GENERATION_STUDIO_COMFY_ROOT", str(h.portable))
    # capabilitiesだけのadapterで、本番のYAML discovery経路を通す。
    async def capabilities():
        return h.caps
    adapter = SimpleNamespace(capabilities=capabilities)
    worker = StudioWorker(InMemoryRunQueue(), adapter, CasStorage(tmp_path / "cas"), _scope(), WorkerConfig("h3-multiple-test"))
    if category.key == "loras":
        apply = worker._apply_h3_lora
        controls = {"adapter_id": category.identify("cold.safetensors"), "adapter_strength": 0.4}
    else:
        apply = worker._apply_h3_generation_model
        controls = {"generation_model_id": category.identify("cold.safetensors")}
    graph = await apply(h3_native_t2va_graph(), controls)
    assert any(node["inputs"].get(category.field) == "cold.safetensors" for node in graph.values())
    if mutation == "delete":
        (h.cold / "primary" / "cold.safetensors").unlink()
    elif mutation == "external_shadow":
        _touch(h.ui / "models" / category.local, "cold.safetensors")
    elif mutation == "config_removed":
        h.yaml.write_text(h.yaml.read_text().replace("e_cold_video_minimax_h3:", "e_cold_video_other:"))
    else:
        h.caps = _caps(category, "hot.safetensors")
    with pytest.raises(comfy.ComfyAdapterError, match="H3"):
        await apply(h3_native_t2va_graph(), controls)


@pytest.mark.parametrize("header", ["wan-models", '"wan other"', "'wan_models'"])
def test_non_h3_yaml_headers_keep_ownership_and_real_search_winner(category, inventory, header):
    h = inventory
    _touch(h.outside / "primary", "same.safetensors")
    with h.yaml.open("a") as stream:
        stream.write(f"{header}:\n    base_path: {h.outside}\n    is_default: true\n    {category.key}: primary\n")
    assert category.roots(environ=h.env) == (h.hot / "primary", h.hot / "secondary", h.cold / "primary")
    assert category.winner("same.safetensors", category.search(environ=h.env)) == h.outside / "primary" / "same.safetensors"
    assert "same.safetensors" not in [row.label for row in category.options(h.caps, environ=h.env)]


def test_production_override_without_search_roots_is_fail_closed(category, inventory):
    h = inventory
    env = {category.env: str(h.cold / "primary")}
    assert category.names(environ=env) == ("cold.safetensors", "same.safetensors")
    assert category.options(h.caps, environ=env) == ()
    assert category.options(h.caps, environ=h.env, search_roots=()) == ()


@pytest.mark.parametrize("invalid", ["broken: [", "- list", "bad: 7", "bad:\n    loras: [one, two]", "bad:\n    is_default: 'false'"])
def test_invalid_yaml_cannot_invent_search_order(category, inventory, invalid):
    h = inventory
    h.yaml.write_text(invalid)
    assert category.roots(environ=h.env) == ()
    assert category.search(environ=h.env) == ()
    assert category.options(h.caps, environ=h.env) == ()


def test_yaml_folded_scalar_is_not_multiple_category_roots(category, inventory):
    h = inventory
    h.yaml.write_text(f"minimax_h3:\n    base_path: {h.hot}\n    {category.key}: >\n        primary\n        secondary\n")
    assert category.roots(environ=h.env) == ()
    assert category.search(environ=h.env)[-1] == h.hot / "primary secondary"
    _touch(h.hot / "primary secondary", "folded.safetensors")
    assert category.roots(environ=h.env) == (h.hot / "primary secondary",)
