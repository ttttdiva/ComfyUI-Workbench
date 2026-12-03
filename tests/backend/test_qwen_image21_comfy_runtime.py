"""Qwen-Image-2.1 ComfyUI 実モデル検証の合成試験。実 weight/GPU を使わない。"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from generation_studio import ph3_image_runtime as ph3
from generation_studio import qwen_image21_comfy_profiles as profiles
from generation_studio import qwen_image21_comfy_runtime as runtime

NORMAL = "qwen21-comfy-normal"
NOCT_V4 = "qwen21-comfy-noct-v4"
NOCT_ANIME = "qwen21-comfy-noct-anime-v1"
LORA_PROFILE = "qwen21-comfy-thesealpacas-v2"
UNET_FILENAME = profiles.QWEN_IMAGE21_COMFY_UNET_FILENAME


@pytest.fixture
def models(tmp_path, monkeypatch):
    """test 限定 pin fixture。実 pin は profiles module の定数からだけ取る。

    UNET は filename ごとに 1 payload、共通 CLIP/VAE は各 1 payload、LoRA は
    1 payload を小さい temp bytes で作る。profile は test pin へ replace し、
    mapping ごと差し替えることで canonical として扱う。
    """
    sub = "qwen21"
    clip_data = b"synthetic qwen21 clip"
    vae_data = b"synthetic qwen21 vae"
    clip_path = tmp_path / "text_encoders" / sub / profiles.QWEN_IMAGE21_COMFY_CLIP_FILENAME
    vae_path = tmp_path / "vae" / sub / profiles.QWEN_IMAGE21_COMFY_VAE_FILENAME
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    vae_path.parent.mkdir(parents=True, exist_ok=True)
    clip_path.write_bytes(clip_data)
    vae_path.write_bytes(vae_data)
    monkeypatch.setattr(
        profiles, "QWEN_IMAGE21_COMFY_CLIP_SHA256", hashlib.sha256(clip_data).hexdigest()
    )
    monkeypatch.setattr(profiles, "QWEN_IMAGE21_COMFY_CLIP_SIZE", len(clip_data))
    monkeypatch.setattr(
        profiles, "QWEN_IMAGE21_COMFY_VAE_SHA256", hashlib.sha256(vae_data).hexdigest()
    )
    monkeypatch.setattr(profiles, "QWEN_IMAGE21_COMFY_VAE_SIZE", len(vae_data))

    unet_payloads = {
        canonical.unet_filename: f"synthetic qwen21 {canonical.unet_filename}".encode()
        for canonical in profiles.QWEN_IMAGE21_COMFY_PROFILES.values()
    }
    lora_data = b"synthetic qwen21 lora"
    paths: dict[tuple[str, str], Path] = {}
    for filename, data in unet_payloads.items():
        path = tmp_path / "diffusion_models" / sub / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    lora_path = tmp_path / "loras" / sub / profiles.QWEN_IMAGE21_COMFY_LORA_FILENAME
    lora_path.parent.mkdir(parents=True, exist_ok=True)
    lora_path.write_bytes(lora_data)

    live = lambda filename: f"{sub}/{filename}"
    enums = {
        "UNETLoader": {"unet_name": [live(name) for name in sorted(unet_payloads)]},
        "CLIPLoader": {"clip_name": [live(profiles.QWEN_IMAGE21_COMFY_CLIP_FILENAME)]},
        "VAELoader": {"vae_name": [live(profiles.QWEN_IMAGE21_COMFY_VAE_FILENAME)]},
        "LoraLoaderModelOnly": {"lora_name": [live(profiles.QWEN_IMAGE21_COMFY_LORA_FILENAME)]},
    }
    test_profiles = {}
    for key, canonical in profiles.QWEN_IMAGE21_COMFY_PROFILES.items():
        data = unet_payloads[canonical.unet_filename]
        paths[(key, "unet")] = tmp_path / "diffusion_models" / sub / canonical.unet_filename
        paths[(key, "clip")] = clip_path
        paths[(key, "vae")] = vae_path
        edits = {"unet_sha256": hashlib.sha256(data).hexdigest(), "unet_size": len(data)}
        if canonical.has_lora:
            paths[(key, "lora")] = lora_path
            edits["lora_sha256"] = hashlib.sha256(lora_data).hexdigest()
            edits["lora_size"] = len(lora_data)
        test_profiles[key] = replace(canonical, **edits)
    monkeypatch.setattr(profiles, "QWEN_IMAGE21_COMFY_PROFILES", test_profiles)
    caps = {"available": True, "node_input_enums": enums}
    roots = lambda category: (tmp_path / category,)
    return caps, roots, paths, test_profiles


def verify(models, key):
    caps, roots, _, _ = models
    return runtime.verify_qwen_image21_comfy_runtime(caps, profile=key, root_resolver=roots)


@pytest.mark.parametrize("key", [NORMAL, NOCT_V4, NOCT_ANIME, LORA_PROFILE])
def test_verifies_all_profiles_with_safe_receipt(models, tmp_path, key):
    _, _, _, test_profiles = models
    result = verify(models, key)
    assert result["ready"]
    assert result["profile"] == key
    assert result["revision"] == test_profiles[key].unet_revision
    expected = {"unet", "clip", "vae"} | ({"lora"} if test_profiles[key].has_lora else set())
    assert set(result["components"]) == expected
    assert str(tmp_path) not in json.dumps(result)
    assert all(row["winner_root_index"] == 0 for row in result["components"].values())
    assert all(len(row["winner_path_sha256"]) == 64 for row in result["components"].values())
    assert all(len(row["search_roots_sha256"]) == 64 for row in result["components"].values())
    assert all(row["status"] == "verified" for row in result["components"].values())


def test_canonical_instance_accepted_and_tampered_instance_rejected(models):
    caps, roots, _, test_profiles = models
    profile = test_profiles[NORMAL]
    assert runtime.verify_qwen_image21_comfy_runtime(caps, profile=profile, root_resolver=roots)[
        "ready"
    ]
    tampered = replace(profile, unet_size=profile.unet_size + 1)
    result = runtime.verify_qwen_image21_comfy_runtime(caps, profile=tampered, root_resolver=roots)
    assert not result["ready"] and result["components"] == {} and result["profile"] is None


@pytest.mark.parametrize(
    "edit",
    [
        {"default_cfg": True},
        {"default_cfg": 1},
        {"default_steps": 40.0},
        {"default_width": 1024.0},
        {"is_noct": 1},
    ],
)
def test_resolve_profile_rejects_bool_int_float_swaps(models, edit):
    _, _, _, test_profiles = models
    swapped = replace(test_profiles[NORMAL], **edit)
    assert runtime._resolve_profile(swapped) is None


def test_resolve_profile_returns_canonical_instance_not_caller(models):
    _, _, _, test_profiles = models
    canonical = test_profiles[NORMAL]
    twin = replace(canonical)
    assert twin is not canonical and twin == canonical
    assert runtime._resolve_profile(twin) is canonical


def test_resolve_profile_rejects_unknown_key_and_accepts_exact_mapping(models):
    _, _, _, test_profiles = models
    canonical = test_profiles[NORMAL]
    assert runtime._resolve_profile(asdict(canonical)) is canonical
    extra = asdict(canonical)
    extra["unknown_key"] = "x"
    assert runtime._resolve_profile(extra) is None
    missing = asdict(canonical)
    del missing["default_cfg"]
    assert runtime._resolve_profile(missing) is None


def test_unknown_profile_key_fails_closed(models):
    result = verify(models, "qwen21-comfy-unknown")
    assert not result["ready"]
    assert result["components"] == {}
    assert result["profile"] is None
    assert result["reason"] == "unknown_profile"
    assert result["revision"] is None


def test_unknown_profile_path_is_never_reflected_in_receipt(models):
    caps, roots, _, _ = models
    result = runtime.verify_qwen_image21_comfy_runtime(
        caps, profile="C:\\synthetic-private-path", root_resolver=roots
    )
    assert not result["ready"]
    assert result["components"] == {}
    assert result["profile"] is None
    assert result["reason"] == "unknown_profile"
    assert result["revision"] is None
    assert "synthetic-private-path" not in json.dumps(result)
    assert "C:" not in json.dumps(result)


@pytest.mark.parametrize("component", ["unet", "clip", "vae"])
def test_actual_file_missing_despite_enum(models, component):
    _, _, paths, _ = models
    paths[(NORMAL, component)].unlink()
    result = verify(models, NORMAL)
    assert not result["ready"]
    assert result["components"][component]["reason"] == "missing"


def test_missing_lora_stops_only_lora_profile(models):
    _, _, paths, _ = models
    paths[(LORA_PROFILE, "lora")].unlink()
    for key in (NORMAL, NOCT_V4, NOCT_ANIME, LORA_PROFILE):
        result = verify(models, key)
        if key == LORA_PROFILE:
            assert not result["ready"]
            assert result["components"]["lora"]["reason"] == "missing"
        else:
            assert result["ready"]


def test_other_profiles_files_are_not_required(models):
    _, _, paths, _ = models
    paths[(NOCT_V4, "unet")].unlink()
    assert verify(models, NORMAL)["ready"]
    result = verify(models, NOCT_V4)
    assert not result["ready"]
    assert result["components"]["unet"]["reason"] == "missing"


def test_deduplicated_enum_still_detects_shadow_root(models, tmp_path):
    caps, roots, paths, _ = models
    other = tmp_path / "shadow"
    shadow = other / paths[(NORMAL, "unet")].relative_to(roots("diffusion_models")[0])
    shadow.parent.mkdir(parents=True)
    shadow.write_bytes(paths[(NORMAL, "unet")].read_bytes())
    resolver = lambda category: (other, *roots(category))
    result = runtime.verify_qwen_image21_comfy_runtime(caps, profile=NORMAL, root_resolver=resolver)
    assert not result["ready"]
    assert result["components"]["unet"]["reason"] == "ambiguous"
    assert result["components"]["unet"]["winner_root_index"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        "../" + UNET_FILENAME,
        "/" + UNET_FILENAME,
        "C:\\" + UNET_FILENAME,
        "sub//" + UNET_FILENAME,
        "sub/./" + UNET_FILENAME,
        "sub/../" + UNET_FILENAME,
        "sub\x01/" + UNET_FILENAME,
        "sub:dir/" + UNET_FILENAME,
    ],
)
def test_untrusted_enum_path_rejected(models, bad):
    caps, roots, _, _ = models
    caps["node_input_enums"]["UNETLoader"]["unet_name"] = [bad]
    result = runtime.verify_qwen_image21_comfy_runtime(caps, profile=NORMAL, root_resolver=roots)
    assert result["components"]["unet"]["reason"] == "unknown"


def test_different_enum_names_same_basename_rejected(models):
    caps, roots, _, _ = models
    caps["node_input_enums"]["UNETLoader"]["unet_name"].append("other/" + UNET_FILENAME)
    result = runtime.verify_qwen_image21_comfy_runtime(caps, profile=NORMAL, root_resolver=roots)
    assert result["components"]["unet"]["reason"] == "ambiguous"


def test_exact_and_subfolder_same_basename_is_ambiguous(models, tmp_path):
    caps, roots, paths, _ = models
    # exact bare file also exists with the same pinned bytes, so the current
    # helper returns it; after the helper fix this must be ambiguous instead.
    bare = tmp_path / "diffusion_models" / UNET_FILENAME
    bare.write_bytes(paths[(NORMAL, "unet")].read_bytes())
    caps["node_input_enums"]["UNETLoader"]["unet_name"].insert(0, UNET_FILENAME)
    result = runtime.verify_qwen_image21_comfy_runtime(caps, profile=NORMAL, root_resolver=roots)
    assert not result["ready"]
    assert result["components"]["unet"]["reason"] == "ambiguous"


@pytest.mark.parametrize(
    "payload,reason",
    [
        (b"short", "size_mismatch"),
        (b"x" * len(b"synthetic qwen21 " + UNET_FILENAME.encode()), "sha256_mismatch"),
    ],
)
def test_wrong_file_bytes_rejected(models, payload, reason):
    _, _, paths, _ = models
    paths[(NORMAL, "unet")].write_bytes(payload)
    assert verify(models, NORMAL)["components"]["unet"]["reason"] == reason


def test_symlink_outside_server_root_rejected(models, tmp_path):
    _, _, paths, _ = models
    path = paths[(NORMAL, "unet")]
    outside = tmp_path / "private"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    result = verify(models, NORMAL)
    assert result["components"]["unet"]["reason"] == "unknown"
    assert str(outside) not in json.dumps(result)


def test_cache_reuses_only_unchanged_identity(models, monkeypatch):
    caps, roots, paths, _ = models
    cache = ph3.Ph3ImageHashCache()
    original = hashlib.file_digest
    calls = []

    def digest(stream, algorithm):
        calls.append(stream.name)
        return original(stream, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", digest)
    assert runtime.verify_qwen_image21_comfy_runtime(
        caps, profile=NORMAL, root_resolver=roots, hash_cache=cache
    )["ready"]
    assert runtime.verify_qwen_image21_comfy_runtime(
        caps, profile=NORMAL, root_resolver=roots, hash_cache=cache
    )["ready"]
    assert len(calls) == 3
    prior = paths[(NORMAL, "unet")].stat()
    paths[(NORMAL, "unet")].write_bytes(b"x" * prior.st_size)
    os.utime(paths[(NORMAL, "unet")], ns=(prior.st_atime_ns, prior.st_mtime_ns + 1_000_000))
    result = runtime.verify_qwen_image21_comfy_runtime(
        caps, profile=NORMAL, root_resolver=roots, hash_cache=cache
    )
    assert result["components"]["unet"]["reason"] == "sha256_mismatch"
    assert len(calls) == 4  # 同じ size でも stat が変化すれば失効。


def test_replacement_during_hash_is_changed(models, monkeypatch):
    caps, roots, paths, _ = models
    original = hashlib.file_digest

    def digest(stream, algorithm):
        result = original(stream, algorithm)
        if stream.name == str(paths[(NORMAL, "unet")]):
            fresh = paths[(NORMAL, "unet")].with_suffix(".new")
            fresh.write_bytes(paths[(NORMAL, "unet")].read_bytes())
            fresh.replace(paths[(NORMAL, "unet")])
        return result

    monkeypatch.setattr(hashlib, "file_digest", digest)
    result = runtime.verify_qwen_image21_comfy_runtime(
        caps, profile=NORMAL, root_resolver=roots, hash_cache=ph3.Ph3ImageHashCache()
    )
    assert result["components"]["unet"]["reason"] in (
        {"changed", "unknown"} if os.name == "nt" else {"changed"}
    )


def test_new_shadow_during_hash_is_changed(models, tmp_path, monkeypatch):
    caps, roots, paths, _ = models
    extra = tmp_path / "other"
    original = hashlib.file_digest

    def digest(stream, algorithm):
        result = original(stream, algorithm)
        if stream.name == str(paths[(NORMAL, "unet")]):
            target = (
                extra
                / "diffusion_models"
                / paths[(NORMAL, "unet")].relative_to(roots("diffusion_models")[0])
            )
            target.parent.mkdir(parents=True)
            target.write_bytes(paths[(NORMAL, "unet")].read_bytes())
        return result

    monkeypatch.setattr(hashlib, "file_digest", digest)
    result = runtime.verify_qwen_image21_comfy_runtime(
        caps,
        profile=NORMAL,
        root_resolver=lambda cat: (
            (extra / cat, *roots(cat)) if cat == "diffusion_models" else roots(cat)
        ),
        hash_cache=ph3.Ph3ImageHashCache(),
    )
    assert result["components"]["unet"]["reason"] in (
        {"changed", "unknown"} if os.name == "nt" else {"changed"}
    )


def test_later_component_hash_cannot_hide_earlier_change(models, monkeypatch):
    caps, roots, paths, _ = models
    original = hashlib.file_digest

    def digest(stream, algorithm):
        result = original(stream, algorithm)
        if stream.name == str(paths[(NORMAL, "vae")]):
            paths[(NORMAL, "unet")].write_bytes(b"x" * paths[(NORMAL, "unet")].stat().st_size)
        return result

    monkeypatch.setattr(hashlib, "file_digest", digest)
    result = runtime.verify_qwen_image21_comfy_runtime(
        caps, profile=NORMAL, root_resolver=roots, hash_cache=ph3.Ph3ImageHashCache()
    )
    assert result["components"]["unet"]["reason"] in (
        {"changed", "unknown"} if os.name == "nt" else {"changed"}
    )


def test_root_order_change_during_hash_is_changed(models, tmp_path):
    caps, roots, _, _ = models
    state = {"swap": False}

    class Cache(ph3.Ph3ImageHashCache):
        def sha256(self, path):
            value = super().sha256(path)
            state["swap"] = True
            return value

    def resolver(category):
        current = roots(category)
        return (tmp_path / "new", *current) if state["swap"] else current

    result = runtime.verify_qwen_image21_comfy_runtime(
        caps, profile=NORMAL, root_resolver=resolver, hash_cache=Cache()
    )
    assert result["components"]["unet"]["reason"] in (
        {"changed", "unknown"} if os.name == "nt" else {"changed"}
    )


@pytest.mark.parametrize(
    "resolver", [lambda _: (), lambda _: (Path("relative"),), lambda _: "client/path"]
)
def test_unknown_roots_fail_closed(models, resolver):
    caps, _, _, _ = models
    result = runtime.verify_qwen_image21_comfy_runtime(caps, profile=NORMAL, root_resolver=resolver)
    assert not result["ready"]
    assert all(row["reason"] == "unknown" for row in result["components"].values())


def test_disappearance_during_hash_is_changed(models, monkeypatch):
    caps, roots, paths, _ = models
    original = hashlib.file_digest

    def digest(stream, algorithm):
        result = original(stream, algorithm)
        if stream.name == str(paths[(NORMAL, "unet")]):
            paths[(NORMAL, "unet")].unlink()
        return result

    monkeypatch.setattr(hashlib, "file_digest", digest)
    result = runtime.verify_qwen_image21_comfy_runtime(
        caps, profile=NORMAL, root_resolver=roots, hash_cache=ph3.Ph3ImageHashCache()
    )
    assert result["components"]["unet"]["reason"] in (
        {"changed", "unknown"} if os.name == "nt" else {"changed"}
    )


def test_non_regular_file_and_broken_link_fail_closed(models):
    _, _, paths, _ = models
    paths[(NORMAL, "unet")].unlink()
    paths[(NORMAL, "unet")].mkdir()
    paths[(NORMAL, "vae")].unlink()
    paths[(NORMAL, "vae")].symlink_to(paths[(NORMAL, "vae")].with_suffix(".absent"))
    result = verify(models, NORMAL)
    assert result["components"]["unet"]["reason"] == "unknown"
    assert result["components"]["vae"]["reason"] == "unknown"


def test_unavailable_capability_never_reads_roots(models):
    caps, _, _, _ = models
    caps["available"] = False

    def forbidden(_):
        pytest.fail("unavailable instance must not resolve local files")

    assert not runtime.verify_qwen_image21_comfy_runtime(
        caps, profile=NORMAL, root_resolver=forbidden
    )["ready"]
