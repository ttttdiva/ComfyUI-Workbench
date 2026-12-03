from generation_studio.comfy import reconstruct_vae_search_roots, resolve_comfy_vae_enum_file


def test_vae_search_uses_comfy_order_and_rejects_unsafe_names(tmp_path):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    (ui / "folder_paths.py").write_text("# fixture\n")
    preferred = tmp_path / "preferred"
    appended = tmp_path / "appended"
    preferred.mkdir()
    appended.mkdir()
    (ui / "extra_model_paths.yaml").write_text(
        f"normal:\n    base_path: {tmp_path}\n    vae: appended\n"
        f"preferred:\n    base_path: {tmp_path}\n    is_default: true\n    vae: preferred\n",
        encoding="utf-8",
    )
    roots = reconstruct_vae_search_roots(environ={"GENERATION_STUDIO_COMFY_ROOT": str(ui)})
    assert roots == (preferred, ui / "models" / "vae", appended)
    (preferred / "same.safetensors").write_bytes(b"winner")
    (appended / "same.safetensors").write_bytes(b"other")
    assert resolve_comfy_vae_enum_file("same.safetensors", roots) == preferred / "same.safetensors"
    assert resolve_comfy_vae_enum_file("../same.safetensors", roots) is None


def test_vae_search_rejects_unreadable_configuration(tmp_path):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    (ui / "folder_paths.py").write_text("# fixture\n")
    (ui / "extra_model_paths.yaml").write_text("broken: [", encoding="utf-8")
    assert reconstruct_vae_search_roots(environ={"GENERATION_STUDIO_COMFY_ROOT": str(ui)}) == ()
