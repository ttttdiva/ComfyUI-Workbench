"""Verified FeiHou Video Run の入力を既存CASとComfyへ結び付ける。"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import os
from pathlib import Path
from collections.abc import Mapping
from copy import deepcopy

from .comfy import ComfyAdapterError, _decode_comfy_mapping, comfy_unet_model_id
from .h3_feihou_graph import build_feihou_graph

FEIHOU_SCHEMA_NODES = ("FeiHouEasyH3RemixLoader", "FeiHouEasyH3MediaBridge", "FeiHouEasyH3Setup",
    "FeiHouEasyH3SampleEnhancer1st", "FeiHouEasyH3SampleEnhancer2nd", "FeiHouEasyH3Output",
    "RandomNoise", "SamplerCustomAdvanced", "VAEDecode", "VAEDecodeAudio", "CreateVideo", "SaveVideo",
    "LoadImage", "LoadVideo", "LoadAudio")


def verify_inline_refmod_revision():
    """任意のinline抽出だけ、参照ノードのcommitと変更有無を検査する。"""
    from .h3_feihou_runtime import ROOT, _git, _runtime_paths
    config = json.loads((ROOT / "runtime" / "generation-studio" / "config.json").read_text(encoding="utf8"))
    root, _, _ = _runtime_paths(config)
    node = root / "custom_nodes" / "ComfyUI-MiniMaxH3Mod"
    if (_git(node, "rev-parse", "HEAD").decode().strip() != "6131c1f62c612a074d6aac8435c26ffa19c00563"
            or _git(node, "status", "--porcelain=v1", "--untracked-files=all").strip()):
        raise ValueError("inline RefMod node revision differs")


def verify_saved_refmod(snapshot, profiles):
    """稼働中の検索順で選ばれる実体と保存済みartifactを照合する。"""
    from .h3_feihou_runtime import ROOT, INTENT_DIR, _identity, _process_snapshot, _runtime_paths, _subprocess, EXPECTED_HASHES
    revision = "6131c1f62c612a074d6aac8435c26ffa19c00563"
    if (not isinstance(snapshot, Mapping) or snapshot.get("extractor_revision") != revision
            or snapshot.get("video_vae_sha256") != EXPECTED_HASHES["video_vae_name"]
            or snapshot.get("variant") not in ("full", "compressed")
            or snapshot.get("runtime_logical_name") != "studio/" + str(snapshot.get("refmod_id"))
            or not re.fullmatch(r"[0-9a-f]{64}", str(snapshot.get("sha256", "")))):
        raise ValueError("saved RefMod provenance differs")
    verify_inline_refmod_revision()
    config = json.loads((ROOT / "runtime" / "generation-studio" / "config.json").read_text(encoding="utf8"))
    root, models, python = _runtime_paths(config)
    process = _process_snapshot(config)
    watched = [root / "extra_model_paths.yaml", root / "folder_paths.py", root / "utils" / "extra_config.py",
               root / "custom_nodes" / "ComfyUI-MiniMaxH3Mod" / "nodes.py"]
    if process["extra_config"]:
        watched.append(Path(process["extra_config"]))
    identities = {str(p): _identity(p) for p in watched}
    if any(p.stat().st_mtime_ns // 1_000_000 > process["started"] for p in watched):
        raise ValueError("Comfy resolver changed since startup")
    source = r'''
import json, os, pathlib, sys
root=pathlib.Path(sys.argv[1]); models=sys.argv[2]; name=sys.argv[3]; extra=sys.argv[4]; sys.argv=[sys.argv[0]]
sys.path.insert(0,str(root))
from comfy.cli_args import args
args.models_directory=models
import folder_paths
from utils.extra_config import load_extra_path_config
load_extra_path_config(str(root/'extra_model_paths.yaml'))
if extra: load_extra_path_config(extra)
folder_paths.add_model_folder_path('refmods',os.path.join(folder_paths.models_dir,'refmods'))
pack=root/'custom_nodes'/'ComfyUI-MiniMaxH3Mod'
dirs=list(folder_paths.get_folder_paths('refmods'))
for d in (os.path.join(folder_paths.models_dir,'refmods'),os.path.join(folder_paths.models_dir,'mods'),str(pack.parent/'models'/'mods'),str(pack/'mods'),os.path.join(folder_paths.models_dir,'audio_refmods')):
    if d not in dirs and os.path.isdir(d): dirs.append(d)
winner=None
for d in dirs:
    p=os.path.join(d,name)+'.safetensors'; base=os.path.realpath(d); target=os.path.realpath(p)
    try: contained=os.path.commonpath((base,target))==base
    except ValueError: contained=False
    if contained and os.path.isfile(p): winner=os.path.realpath(p); break
print(json.dumps(winner))
'''
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for key in ("TEMP", "TMP", "TMPDIR"):
        env[key] = str(INTENT_DIR)
    logical = snapshot["runtime_logical_name"]
    resolved = profiles.resolve_refmod(logical, snapshot["sha256"])
    raw = _subprocess([str(python), "-s", "-c", source, str(root), str(models), logical, process["extra_config"] or ""], env=env)
    winner = json.loads(raw.decode("utf8").strip().splitlines()[-1])
    if (not winner or Path(winner).resolve() != resolved["path"].resolve()
            or _process_snapshot(config) != process or any(_identity(Path(k)) != v for k, v in identities.items())):
        raise ValueError("saved RefMod loader winner differs")
    profiles.resolve_refmod(logical, snapshot["sha256"])


def feihou_expected_output(width: int, height: int, seconds: float, upscale: float) -> dict:
    """公式nodeの17-frame整列と32px aspect優先upscaleを再現する。"""
    ideal_w, ideal_h = width * upscale, height * upscale
    aspect = width / height
    widths = {max(32, math.floor(ideal_w / 32) * 32), max(32, math.ceil(ideal_w / 32) * 32)}
    heights = {max(32, math.floor(ideal_h / 32) * 32), max(32, math.ceil(ideal_h / 32) * 32)}
    def score(size):
        w, h = size
        return (abs(math.log((w / h) / aspect)), math.hypot((w - ideal_w) / max(ideal_w, 1), (h - ideal_h) / max(ideal_h, 1)))
    out_w, out_h = min(((w, h) for w in widths for h in heights), key=score)
    frames = 5 + 17 * max(0, round((max(5.0, seconds * 24) - 5) / 17))
    return {"base_width": width, "base_height": height, "width": out_w, "height": out_h,
            "fps": 24, "frame_count": frames, "duration_ms": round(frames * 1000 / 24)}


def feihou_schema_hash(info):
    selected = {}
    dynamic = {"LoadImage": {"image"}, "LoadVideo": {"file"}, "LoadAudio": {"audio"},
        "FeiHouEasyH3RemixLoader": {"remix_model", "second_sampling_model", "text_encoder", "video_vae", "audio_vae"},
        "FeiHouEasyH3SampleEnhancer2nd": {"latent_upscaler"}}
    for name in FEIHOU_SCHEMA_NODES:
        if not isinstance(info.get(name), dict):
            raise ValueError("FeiHou node schema is unavailable")  # noqa: TRY004 - Invalid runtime inventory.
        node = deepcopy(info[name])
        for section in ("required", "optional"):
            for key in dynamic.get(name, ()):
                spec = node.get("input", {}).get(section, {}).get(key)
                if not isinstance(spec, list) or not spec:
                    continue
                if isinstance(spec[0], list):
                    spec[0] = ["<runtime-asset-library>"]
                    if len(spec) > 1 and isinstance(spec[1], dict) and "default" in spec[1]:
                        spec[1]["default"] = "<runtime-asset-library>"
                elif spec[0] == "COMBO" and len(spec) > 1 and isinstance(spec[1], dict):
                    spec[1]["options"] = ["<runtime-asset-library>"]
                    if "default" in spec[1]:
                        spec[1]["default"] = "<runtime-asset-library>"
        selected[name] = node
    return hashlib.sha256(json.dumps(selected, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


async def bind_feihou_video(worker, run, graph, runtime_bindings):
    request = run.request_json
    pin = runtime_bindings.get("feihou") if isinstance(runtime_bindings, Mapping) else None
    keys = {"model_name", "text_encoder_name", "video_vae_name", "audio_vae_name", "latent_upscaler_name", "object_info_hash"}
    if (request.get("feihou") is not True or not isinstance(pin, Mapping) or set(pin) != keys
            or request.get("model_id") != comfy_unet_model_id(pin["model_name"])):
        raise ComfyAdapterError("FeiHou Run and Registry pin do not match")
    if any(not isinstance(pin[k], str) or not pin[k] for k in keys):
        raise ComfyAdapterError("FeiHou Registry pin is invalid")
    from .h3_feihou_runtime import verify_feihou_file_identities
    try:
        await asyncio.to_thread(verify_feihou_file_identities, pin, request.get("feihou_file_identities"))
    except (ValueError, OSError) as exc:
        raise ComfyAdapterError("FeiHou dependency identity has changed") from exc
    response = await worker.adapter._request("GET", "/object_info")
    info = _decode_comfy_mapping(response, "/object_info")
    try:
        actual = feihou_schema_hash(info)
    except (TypeError, ValueError, KeyError) as exc:
        raise ComfyAdapterError("FeiHou runtime schema is unavailable") from exc
    if actual != pin["object_info_hash"]:
        raise ComfyAdapterError("FeiHou runtime schema has changed")
    for cls, field, pin_key in (("FeiHouEasyH3RemixLoader", "remix_model", "model_name"),
            ("FeiHouEasyH3RemixLoader", "text_encoder", "text_encoder_name"),
            ("FeiHouEasyH3RemixLoader", "video_vae", "video_vae_name"),
            ("FeiHouEasyH3RemixLoader", "audio_vae", "audio_vae_name"),
            ("FeiHouEasyH3SampleEnhancer2nd", "latent_upscaler", "latent_upscaler_name")):
        specs = info[cls]["input"]
        spec = specs.get("required", {}).get(field) or specs.get("optional", {}).get(field)
        options = spec[0] if isinstance(spec, list) and spec and isinstance(spec[0], list) else (spec[1].get("options") if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], dict) else None)
        if not isinstance(options, list) or pin[pin_key] not in options:
            raise ComfyAdapterError("FeiHou pinned dependency is absent from live loader")
    named = request.get("named_inputs") or {}
    media = request.get("media_settings") or {}
    if not isinstance(named, Mapping) or not isinstance(media, Mapping):
        raise ComfyAdapterError("FeiHou input settings are invalid")
    inline_refmod = named.get("inline_refmod", False)
    saved_refmod = request.get("saved_refmod")
    if type(inline_refmod) is not bool:
        raise ComfyAdapterError("FeiHou inline RefMod setting is invalid")
    if saved_refmod is not None:
        from .h3_feihou_registry import MODELS
        from .h3_production_runtime import RuntimeProfiles
        bindings = request.get("asset_bindings") or ()
        if (inline_refmod or pin["model_name"] != MODELS["v0.6-int8-convrot-v2"]
                or not isinstance(saved_refmod, Mapping) or bindings
                or not isinstance(saved_refmod.get("source_asset_id"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", str(saved_refmod.get("source_checksum", "")))):
            raise ComfyAdapterError("FeiHou saved RefMod input is invalid")
        loader = info.get("MiniMaxH3RefModsLoader", {}).get("input", {}).get("required", {})
        option = loader.get("mod_1")
        options = option[0] if isinstance(option, list) and option and isinstance(option[0], list) else None
        if not isinstance(options, list) or saved_refmod.get("runtime_logical_name") not in options:
            raise ComfyAdapterError("FeiHou saved RefMod is absent from live loader")
        try:
            await asyncio.to_thread(verify_saved_refmod, saved_refmod,
                getattr(worker, "h3_production_profiles", None) or RuntimeProfiles())
        except Exception as exc:
            raise ComfyAdapterError("FeiHou saved RefMod identity differs") from exc
    if inline_refmod:
        from .h3_feihou_registry import MODELS
        bindings = request.get("asset_bindings") or ()
        if (pin["model_name"] != MODELS["v0.6-int8-convrot-v2"]
                or len(bindings) != 1 or not isinstance(bindings[0], Mapping)
                or bindings[0].get("role") != "reference_picture_1" or bindings[0].get("media_type") != "image"
                or not isinstance(info.get("MiniMaxH3RefModExtract"), Mapping)):
            raise ComfyAdapterError("FeiHou inline RefMod input or node is unavailable")
        try:
            await asyncio.to_thread(verify_inline_refmod_revision)
        except Exception as exc:
            raise ComfyAdapterError("FeiHou inline RefMod node revision is unavailable") from exc
    for field, default in (("sampler_name", "euler"), ("scheduler", "beta")):
        selected = named.get("sampler" if field == "sampler_name" else field, default)
        inputs = info["FeiHouEasyH3SampleEnhancer1st"]["input"]
        spec = inputs.get("required", {}).get(field) or inputs.get("optional", {}).get(field)
        options = spec[0] if isinstance(spec, list) and spec and isinstance(spec[0], list) else (spec[1].get("options") if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], dict) else None)
        if not isinstance(options, list) or selected not in options:
            raise ComfyAdapterError("FeiHou sampler or scheduler is unavailable")
    refs = {"image": [], "video": [], "audio": []}
    frames = {}
    extensions = {"image/png":"png", "image/jpeg":"jpg", "image/webp":"webp", "video/mp4":"mp4", "video/webm":"webm", "audio/wav":"wav", "audio/x-wav":"wav", "audio/mpeg":"mp3", "audio/flac":"flac", "audio/ogg":"ogg"}
    for binding in request.get("asset_bindings") or ():
        if not isinstance(binding, Mapping):
            raise ComfyAdapterError("FeiHou reference is invalid")
        kind, role = binding.get("media_type"), binding.get("role")
        match = re.fullmatch(r"reference_(picture|video|audio)_([1-9][0-9]*)", str(role))
        if role not in {"first_frame", "last_frame"} and (not match or {"picture":"image", "video":"video", "audio":"audio"}[match[1]] != kind):
            raise ComfyAdapterError("FeiHou reference role is invalid")
        if role in {"first_frame", "last_frame"} and kind != "image":
            raise ComfyAdapterError("FeiHou keyframe must be an image")
        data, mime = await worker._resolve_h3_media_bytes(worker.scope, source_type=binding.get("source_type"), source_id=binding.get("source_id"), expected_checksum=binding.get("source_checksum"))
        if not isinstance(mime, str) or not mime.startswith(str(kind) + "/") or mime not in extensions or hashlib.sha256(data).hexdigest() != binding.get("source_checksum"):
            raise ComfyAdapterError("FeiHou reference checksum or media differs")
        filename = f"studio-{binding['source_checksum']}.{extensions[mime]}"
        staged = await getattr(worker.adapter, f"stage_{kind}_input")(filename, data, mime)
        if staged != filename:
            raise ComfyAdapterError("FeiHou staging identity differs")
        if role in {"first_frame", "last_frame"}:
            frames[role] = filename
        else:
            if int(match[2]) != len(refs[kind]) + 1:
                raise ComfyAdapterError("FeiHou reference slots must be ordered")
            refs[kind].append(filename)
    try:
        return build_feihou_graph(info, **{k: pin[k] for k in keys if k != "object_info_hash"},
            prompt=request.get("prompt", ""), seed=named.get("seed", 0),
            width=named.get("width", media.get("width")), height=named.get("height", media.get("height")),
            seconds=media.get("duration_ms", 12000) / 1000, fps=media.get("fps", 24),
            steps=named.get("steps", 8), split_step=named.get("split_step", 4),
            sampler=named.get("sampler", "euler"), scheduler=named.get("scheduler", "beta"),
            upscale_by=named.get("upscale_by", 2), images=tuple(refs["image"]), videos=tuple(refs["video"]),
            audios=tuple(refs["audio"]), first_frame=frames.get("first_frame"), last_frame=frames.get("last_frame"),
            output_prefix=f"studio_feihou_{run.run_id}", inline_refmod=inline_refmod,
            refmods=((saved_refmod["runtime_logical_name"], 1.0),) if saved_refmod is not None else ())
    except (ValueError, TypeError, KeyError) as exc:
        raise ComfyAdapterError("FeiHou graph input validation failed") from exc
