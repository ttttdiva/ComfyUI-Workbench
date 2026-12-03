"""巨大 weight/Comfy/DB/GPU を使わず実ファイル境界を検証する。"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from generation_studio import ph3_image_runtime as runtime


@pytest.fixture
def models(tmp_path, monkeypatch):
    pins, enums, paths = {}, {}, {}
    for component, (node, field, relative, _, _) in runtime.PH3_IMAGE_ASSETS.items():
        payload = f"synthetic pinned {component}".encode()
        category = runtime._CATEGORIES[component]
        name = "p-h3-image/" + relative.rsplit("/", 1)[-1]
        path = tmp_path / category / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        paths[component] = path
        pins[component] = (node, field, relative, len(payload), hashlib.sha256(payload).hexdigest())
        enums.setdefault(node, {}).setdefault(field, []).append(name)
    monkeypatch.setattr(runtime, "PH3_IMAGE_ASSETS", pins)
    caps = {"available": True, "node_input_enums": enums}
    roots = lambda category: (tmp_path / category,)
    return caps, roots, paths


def test_verifies_four_actual_files_with_safe_receipt(models, tmp_path):
    caps, roots, _ = models
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=roots)
    assert result["ready"]
    assert set(result["components"]) == {"unet", "encoder", "upsampler", "vae"}
    assert all(row["winner_root_index"] == 0 for row in result["components"].values())
    assert str(tmp_path) not in json.dumps(result)
    assert all(len(row["winner_path_sha256"]) == 64 for row in result["components"].values())


@pytest.mark.parametrize("component", ["unet", "encoder", "upsampler", "vae"])
def test_actual_file_missing_despite_enum(models, component):
    caps, roots, paths = models
    paths[component].unlink()
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=roots)
    assert not result["ready"]
    assert result["components"][component]["reason"] == "missing"


def test_deduplicated_enum_still_detects_shadow_root(models, tmp_path):
    caps, roots, paths = models
    other = tmp_path / "shadow"
    shadow = other / paths["unet"].relative_to(roots("diffusion_models")[0])
    shadow.parent.mkdir(parents=True)
    shadow.write_bytes(paths["unet"].read_bytes())
    resolver = lambda category: (other, *roots(category))
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=resolver)
    assert not result["ready"]
    assert result["components"]["unet"]["reason"] == "ambiguous"
    assert result["components"]["unet"]["winner_root_index"] == 0
    assert result["components"]["unet"]["candidate_count"] == 2


@pytest.mark.parametrize("bad", ["../p-h3-image_w4a8.safetensors", "/p-h3-image_w4a8.safetensors", "C:\\p-h3-image_w4a8.safetensors", "\x00/p-h3-image_w4a8.safetensors"])
def test_untrusted_enum_path_rejected(models, bad):
    caps, roots, _ = models
    caps["node_input_enums"]["UNETLoader"]["unet_name"] = [bad]
    assert runtime.verify_ph3_image_runtime(caps, root_resolver=roots)["components"]["unet"]["reason"] == "unknown"


def test_different_enum_names_same_basename_rejected(models):
    caps, roots, _ = models
    caps["node_input_enums"]["UNETLoader"]["unet_name"].append("other/p-h3-image_w4a8.safetensors")
    assert runtime.verify_ph3_image_runtime(caps, root_resolver=roots)["components"]["unet"]["reason"] == "ambiguous"


@pytest.mark.parametrize("payload,reason", [(b"short", "size_mismatch"), (b"x" * len(b"synthetic pinned unet"), "sha256_mismatch")])
def test_wrong_file_bytes_rejected(models, payload, reason):
    caps, roots, paths = models
    paths["unet"].write_bytes(payload)
    assert runtime.verify_ph3_image_runtime(caps, root_resolver=roots)["components"]["unet"]["reason"] == reason


def test_symlink_outside_server_root_rejected(models, tmp_path):
    caps, roots, paths = models
    path = paths["unet"]
    outside = tmp_path / "private"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=roots)
    assert result["components"]["unet"]["reason"] == "unknown"
    assert str(outside) not in json.dumps(result)


def test_cache_reuses_only_unchanged_identity(models, monkeypatch):
    caps, roots, paths = models
    cache = runtime.Ph3ImageHashCache()
    original = hashlib.file_digest
    calls = []
    def digest(stream, algorithm):
        calls.append(stream.name)
        return original(stream, algorithm)
    monkeypatch.setattr(hashlib, "file_digest", digest)
    assert runtime.verify_ph3_image_runtime(caps, root_resolver=roots, hash_cache=cache)["ready"]
    assert runtime.verify_ph3_image_runtime(caps, root_resolver=roots, hash_cache=cache)["ready"]
    assert len(calls) == 4
    prior = paths["unet"].stat()
    paths["unet"].write_bytes(b"x" * prior.st_size)
    os.utime(paths["unet"], ns=(prior.st_atime_ns, prior.st_mtime_ns + 1_000_000))
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=roots, hash_cache=cache)
    assert result["components"]["unet"]["reason"] == "sha256_mismatch"
    assert len(calls) == 5  # 同じ size でも stat が変化すれば失効。


def test_replacement_during_hash_is_changed(models, monkeypatch):
    caps, roots, paths = models
    original = hashlib.file_digest
    def digest(stream, algorithm):
        result = original(stream, algorithm)
        if stream.name == str(paths["unet"]):
            fresh = paths["unet"].with_suffix(".new")
            fresh.write_bytes(paths["unet"].read_bytes())
            fresh.replace(paths["unet"])
        return result
    monkeypatch.setattr(hashlib, "file_digest", digest)
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=roots, hash_cache=runtime.Ph3ImageHashCache())
    assert result["components"]["unet"]["reason"] in ({"changed", "unknown"} if os.name == "nt" else {"changed"})


def test_new_shadow_during_hash_is_changed(models, tmp_path, monkeypatch):
    caps, roots, paths = models
    extra = tmp_path / "other"
    original = hashlib.file_digest
    def digest(stream, algorithm):
        result = original(stream, algorithm)
        if stream.name == str(paths["unet"]):
            target = extra / "p-h3-image" / paths["unet"].name
            target.parent.mkdir(parents=True)
            target.write_bytes(paths["unet"].read_bytes())
        return result
    monkeypatch.setattr(hashlib, "file_digest", digest)
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=lambda cat: (extra, *roots(cat)), hash_cache=runtime.Ph3ImageHashCache())
    assert result["components"]["unet"]["reason"] in ({"changed", "unknown"} if os.name == "nt" else {"changed"})


def test_later_component_hash_cannot_hide_earlier_change(models, monkeypatch):
    caps, roots, paths = models
    original = hashlib.file_digest
    def digest(stream, algorithm):
        result = original(stream, algorithm)
        if stream.name == str(paths["vae"]):
            paths["unet"].write_bytes(b"x" * paths["unet"].stat().st_size)
        return result
    monkeypatch.setattr(hashlib, "file_digest", digest)
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=roots, hash_cache=runtime.Ph3ImageHashCache())
    assert result["components"]["unet"]["reason"] in ({"changed", "unknown"} if os.name == "nt" else {"changed"})


def test_root_order_change_during_hash_is_changed(models, tmp_path):
    caps, roots, _ = models
    state = {"swap": False}
    class Cache(runtime.Ph3ImageHashCache):
        def sha256(self, path):
            value = super().sha256(path)
            state["swap"] = True
            return value
    def resolver(category):
        current = roots(category)
        return (tmp_path / "new", *current) if state["swap"] else current
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=resolver, hash_cache=Cache())
    assert result["components"]["unet"]["reason"] in ({"changed", "unknown"} if os.name == "nt" else {"changed"})


@pytest.mark.parametrize("resolver", [lambda _: (), lambda _: (Path("relative"),), lambda _: "client/path"])
def test_unknown_roots_fail_closed(models, resolver):
    caps, _, _ = models
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=resolver)
    assert not result["ready"]
    assert all(row["reason"] == "unknown" for row in result["components"].values())


def test_reconstructs_default_aliases_and_extra_precedence(tmp_path):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    (ui / "folder_paths.py").write_text("# synthetic standard layout")
    (ui / "extra_model_paths.yaml").write_text("""ordinary:
  base_path: ../shared
  clip: encoders
  diffusion_models: diffusion
preferred:
  base_path: ../preferred
  is_default: true
  text_encoders: |-
    first
    second
  unet: diffusion
  vae: vae
""")
    env = {"GENERATION_STUDIO_COMFY_ROOT": str(tmp_path)}
    roots = runtime.resolve_ph3_image_search_roots("text_encoders", environ=env)
    assert roots == (tmp_path / "preferred/second", tmp_path / "preferred/first", ui / "models/text_encoders", ui / "models/clip", tmp_path / "shared/encoders", ui / "output/clip")
    assert runtime.resolve_ph3_image_search_roots("diffusion_models", environ=env) == (tmp_path / "preferred/diffusion", ui / "models/unet", ui / "models/diffusion_models", tmp_path / "shared/diffusion", ui / "output/diffusion_models")
    assert runtime.resolve_ph3_image_search_roots("vae", environ=env) == (tmp_path / "preferred/vae", ui / "models/vae", ui / "output/vae")


def test_bad_config_and_invalid_explicit_root_do_not_fallback(tmp_path):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    (ui / "extra_model_paths.yaml").write_text("broken: [")
    with pytest.raises(ValueError, match="unknown"):
        runtime.resolve_ph3_image_search_roots("vae", environ={"COMFYUI_PORTABLE_ROOT": str(tmp_path)})
    with pytest.raises(ValueError, match="unknown"):
        runtime.resolve_ph3_image_search_roots("vae", environ={"GENERATION_STUDIO_COMFY_ROOT": str(tmp_path / "absent"), "COMFYUI_PORTABLE_ROOT": str(tmp_path)})


def test_same_resolved_root_alias_is_not_false_shadow(models, tmp_path):
    caps, roots, _ = models
    alias = tmp_path / "diffusion-alias"
    alias.symlink_to(roots("diffusion_models")[0], target_is_directory=True)
    def resolver(category):
        return (alias, *roots(category)) if category == "diffusion_models" else roots(category)
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=resolver)
    assert result["ready"]
    assert result["components"]["unet"]["candidate_count"] == 1


def test_disappearance_during_hash_is_changed(models, monkeypatch):
    caps, roots, paths = models
    original = hashlib.file_digest
    def digest(stream, algorithm):
        result = original(stream, algorithm)
        if stream.name == str(paths["unet"]):
            paths["unet"].unlink()
        return result
    monkeypatch.setattr(hashlib, "file_digest", digest)
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=roots, hash_cache=runtime.Ph3ImageHashCache())
    assert result["components"]["unet"]["reason"] in ({"changed", "unknown"} if os.name == "nt" else {"changed"})


def test_cache_hit_stat_is_rechecked(models, monkeypatch):
    _, _, paths = models
    cache = runtime.Ph3ImageHashCache()
    path = paths["unet"]
    expected = cache.sha256(path)
    original = Path.stat
    calls = 0
    def changing_stat(self, *args, **kwargs):
        nonlocal calls
        if self == path:
            calls += 1
            if calls == 2:
                info = original(self)
                os.utime(self, ns=(info.st_atime_ns, info.st_mtime_ns + 1_000_000))
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", changing_stat)
    with pytest.raises(ValueError, match="changed"):
        cache.sha256(path)
    assert expected


def test_non_regular_file_and_broken_link_fail_closed(models):
    caps, roots, paths = models
    paths["unet"].unlink()
    paths["unet"].mkdir()
    paths["vae"].unlink()
    paths["vae"].symlink_to(paths["vae"].with_suffix(".absent"))
    result = runtime.verify_ph3_image_runtime(caps, root_resolver=roots)
    assert result["components"]["unet"]["reason"] == "unknown"
    assert result["components"]["vae"]["reason"] == "unknown"


def test_unavailable_capability_never_reads_roots(models):
    caps, _, _ = models
    caps["available"] = False
    def forbidden(_):
        pytest.fail("unavailable instance must not resolve local files")
    assert not runtime.verify_ph3_image_runtime(caps, root_resolver=forbidden)["ready"]


def test_portable_root_yaml_never_overrides_comfy_standard_yaml(tmp_path):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    (ui / "extra_model_paths.yaml").write_text("real:\n  base_path: ../real\n  vae: vae\n")
    (tmp_path / "extra_model_paths.yaml").write_text("wrong:\n  base_path: wrong\n  is_default: true\n  vae: vae\n")
    roots = runtime.resolve_ph3_image_search_roots("vae", environ={"COMFYUI_PORTABLE_ROOT": str(tmp_path)})
    assert roots == (ui / "models/vae", tmp_path / "real/vae", ui / "output/vae")


def test_folder_values_keep_literal_env_tilde_and_spaces(tmp_path, monkeypatch):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    monkeypatch.setenv("PH3_TEST_BASE", str(tmp_path / "expanded"))
    (ui / "extra_model_paths.yaml").write_text('''real:
  base_path: $PH3_TEST_BASE
  text_encoders: " $PH3_TEST_BASE \\n~/literal"
''')
    roots = runtime.resolve_ph3_image_search_roots("text_encoders", environ={"COMFYUI_PORTABLE_ROOT": str(tmp_path)})
    assert roots[-3:-1] == (tmp_path / "expanded/ $PH3_TEST_BASE ", tmp_path / "expanded/~/literal")
    assert roots[-1] == ui / "output/clip"


def test_same_size_mtime_restored_overwrite_invalidates_cache(models):
    _, _, paths = models
    path = paths["unet"]
    cache = runtime.Ph3ImageHashCache()
    before = path.stat()
    old = cache.sha256(path)
    path.write_bytes(b"x" * before.st_size)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    current = cache.sha256(path)
    assert current != old
    assert current == hashlib.sha256(path.read_bytes()).hexdigest()


def test_explicit_server_cli_configs_follow_initial_in_order_and_output_last(tmp_path):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    (ui / "main.py").touch()
    (ui / "extra_model_paths.yaml").write_text("first:\n  vae: initial\n")
    one, two = tmp_path / "one.yaml", tmp_path / "two.yaml"
    one.write_text("first:\n  vae: cli-one\n")
    two.write_text("first:\n  is_default: true\n  vae: cli-two\n")
    result = runtime.resolve_ph3_image_search_roots("vae", environ={"COMFYUI_PORTABLE_ROOT": str(tmp_path)}, extra_model_paths_configs=(one, two))
    assert result == (tmp_path / "cli-two", ui / "models/vae", ui / "initial", tmp_path / "cli-one", ui / "output/vae")


@pytest.mark.parametrize("config", ["relative.yaml", "missing.yaml"])
def test_missing_or_relative_explicit_server_config_is_unknown(tmp_path, config):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    (ui / "main.py").touch()
    path = Path(config) if config.startswith("relative") else tmp_path / config
    with pytest.raises(runtime._Unverified, match="unknown"):
        runtime.resolve_ph3_image_search_roots("vae", environ={"COMFYUI_PORTABLE_ROOT": str(tmp_path)}, extra_model_paths_configs=(path,))


def test_server_output_override_replaces_default_output_root(tmp_path):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    (ui / "main.py").touch()
    result = runtime.resolve_ph3_image_search_roots("text_encoders", environ={"COMFYUI_PORTABLE_ROOT": str(tmp_path)}, output_directory=tmp_path / "custom-output")
    assert result == (ui / "models/text_encoders", ui / "models/clip", tmp_path / "custom-output/clip")


def test_server_base_and_models_overrides_match_comfy_defaults(tmp_path):
    ui=tmp_path/'ComfyUI';ui.mkdir()
    base, models = tmp_path/'base',tmp_path/'weights'
    resolver=runtime._ph3_startup_root_resolver(['ComfyUI/main.py','--base-directory',str(base),'--models-directory',str(models)],environ={'COMFYUI_PORTABLE_ROOT':str(tmp_path)})
    assert resolver('vae')==(models/'vae',base/'output/vae')


@pytest.mark.parametrize('argv',[[], 'main.py', ['foreign/main.py'], ['main.py','--unknown'],
    ['main.py','--base-directory','relative'], ['main.py','--models-directory','relative'],
    ['main.py','--output-directory','relative'], ['main.py','--extra-model-paths-config','relative'],
    ['main.py','--extra-model-paths-config'], ['main.py','--enable-manager','--enable-manager']])
def test_untrusted_or_unsupported_startup_argv_is_rejected(tmp_path,argv):
    (tmp_path/'ComfyUI').mkdir()
    with pytest.raises(runtime._Unverified):
        runtime._ph3_startup_root_resolver(argv,environ={'COMFYUI_PORTABLE_ROOT':str(tmp_path)})


@pytest.mark.asyncio
async def test_facade_prefers_server_injected_real_roots(models):
    from types import SimpleNamespace
    caps,roots,_=models
    result=await runtime.verify_ph3_image_adapter_runtime(SimpleNamespace(ph3_image_root_resolver=roots),caps)
    assert result['ready'] and result['runtime_roots_attested']
    assert result['root_source']=='server_injected'


@pytest.mark.asyncio
async def test_facade_rejects_unknown_adapter_without_file_access(models):
    caps,_,_=models
    result=await runtime.verify_ph3_image_adapter_runtime(object(),caps)
    assert not result['ready'] and result['root_reason']=='unknown'


@pytest.mark.asyncio
async def test_facade_rejects_custom_transport_before_loopback_probe(tmp_path,monkeypatch):
    import httpx
    from generation_studio.comfy import HttpComfyAdapter
    ui=tmp_path/'ComfyUI';ui.mkdir()
    requests=[]
    def reply(request):
        requests.append((request.method,str(request.url)))
        return httpx.Response(200,json={'system':{'argv':['ComfyUI/main.py','--windows-standalone-build','--enable-manager','--disable-comfy-compiler']}},request=request)
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8188',transport=httpx.MockTransport(reply)) as client:
        adapter=HttpComfyAdapter('http://127.0.0.1:8188',client=client)
        result=await runtime.verify_ph3_image_adapter_runtime(adapter,{'available':False},environ={'COMFYUI_PORTABLE_ROOT':str(tmp_path)})
    assert requests==[]
    assert result['root_source']=='unverified'
    assert not result['ready'] and result['root_reason']=='unknown'
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.asyncio
async def test_facade_rejects_different_injected_client_origin_before_request():
    import httpx
    from generation_studio.comfy import HttpComfyAdapter
    def deny(request):raise AssertionError('wrong instance must never be requested')
    async with httpx.AsyncClient(base_url='http://127.0.0.1:9999',transport=httpx.MockTransport(deny)) as client:
        result=await runtime.verify_ph3_image_adapter_runtime(HttpComfyAdapter('http://127.0.0.1:8188',client=client),{'available':False})
    assert not result['ready'] and result['root_source']=='unverified'


@pytest.mark.asyncio
async def test_facade_rejects_remote_even_when_adapter_allowlisted():
    from generation_studio.comfy import HttpComfyAdapter
    result=await runtime.verify_ph3_image_adapter_runtime(HttpComfyAdapter('http://192.0.2.1:8188',allowed_hosts={'192.0.2.1'}),{'available':False})
    assert not result['ready'] and result['root_source']=='unverified'


@pytest.mark.asyncio
async def test_facade_never_uses_startup_argv_to_establish_live_roots(tmp_path):
    import httpx
    from generation_studio.comfy import HttpComfyAdapter
    (tmp_path/'ComfyUI').mkdir()
    calls=[]
    def reply(request):
        calls.append(1)
        argv=['main.py'] if len(calls)==1 else ['main.py','--disable-comfy-compiler']
        return httpx.Response(200,json={'system':{'argv':argv}},request=request)
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8188',transport=httpx.MockTransport(reply)) as client:
        result=await runtime.verify_ph3_image_adapter_runtime(HttpComfyAdapter('http://127.0.0.1:8188',client=client),{'available':False},environ={'COMFYUI_PORTABLE_ROOT':str(tmp_path)})
    assert calls==[]
    assert not result['ready'] and result['root_reason']=='unknown'


@pytest.mark.asyncio
@pytest.mark.parametrize('failure',['empty','exception'])
async def test_failed_injected_root_lookup_never_claims_attestation(models,failure):
    from types import SimpleNamespace
    caps,_,_=models
    def failed(category):
        if failure=='exception':raise OSError('private absolute path must not leak')
        return ()
    result=await runtime.verify_ph3_image_adapter_runtime(SimpleNamespace(ph3_image_root_resolver=failed),caps)
    assert not result['ready'] and not result['runtime_roots_attested']
    assert result['root_reason']=='injected_runtime_verification_failed'
    assert 'private' not in json.dumps(result)
