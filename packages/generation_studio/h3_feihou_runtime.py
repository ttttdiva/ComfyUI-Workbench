"""FeiHou の実行中 Comfy モデル探索と依存実体の照合。"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path

from .h3_feihou_registry import MODELS

ROOT = Path(__file__).resolve().parents[2]
INTENT_DIR = ROOT / ".runtime" / "feihou-remix-registry"
DEFAULTS = {"text_encoder_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video_vae_name": "minimax_h3_video_vae_fp16.safetensors", "audio_vae_name": "minimax_h3_audio_vae_fp32.safetensors",
    "latent_upscaler_name": "minimax_h3_latent_upscaler_3d_fp16.safetensors"}
EXPECTED_HASHES = {"text_encoder_name": "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
    "video_vae_name": "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
    "audio_vae_name": "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
    "latent_upscaler_name": "043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2"}


def _subprocess(args, *, cwd=ROOT, env=None):
    return subprocess.run(args, cwd=str(cwd), env=env, check=True, capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=60).stdout


def _runtime_paths(config):
    raw = config.get("comfy_root")
    raw_models = config.get("comfy_models_directory")
    if not isinstance(raw, str) or not isinstance(raw_models, str) or not raw_models:
        raise ValueError("configured Comfy root and models directory required")
    root = Path(raw).resolve()
    if root.name.lower() != "comfyui":
        root = root / "ComfyUI"
    models = Path(raw_models).resolve()
    python = root.parent / "python_embeded" / "python.exe"
    if not root.is_dir() or not models.is_dir() or not python.is_file():
        raise ValueError("configured Comfy runtime is unavailable")
    return root, models, python


def _process_snapshot(config):
    root, models, python = _runtime_paths(config)
    command = ("$p=(Get-NetTCPConnection -State Listen -LocalPort 8188 -ErrorAction Stop).OwningProcess | "
        "Select-Object -Unique; if (@($p).Count -ne 1) { exit 3 }; "
        "$v=Get-CimInstance Win32_Process -Filter ('ProcessId = '+$p); "
        "@{ command=$v.CommandLine; executable=$v.ExecutablePath; started=([DateTimeOffset]$v.CreationDate).ToUnixTimeMilliseconds(); pid=$v.ProcessId } | ConvertTo-Json -Compress")
    result = json.loads(_subprocess(["powershell", "-NoProfile", "-NonInteractive", "-Command", command]))
    actual = [x.strip('"').replace('/', '\\').lower() for x in shlex.split(result["command"], posix=False)]
    if (Path(result["executable"]).resolve() != python.resolve() or "-s" not in actual
            or not any(x in (str(root / "main.py").lower(), r"comfyui\main.py") for x in actual)
            or actual.count("--models-directory") != 1 or actual.index("--models-directory") + 1 >= len(actual)
            or Path(actual[actual.index("--models-directory") + 1]).resolve() != models
            or "--base-directory" in actual or actual.count("--extra-model-paths-config") > 1):
        raise ValueError("running Comfy process or model mapping differs from configuration")
    result["extra_config"] = None
    if "--extra-model-paths-config" in actual:
        index = actual.index("--extra-model-paths-config") + 1
        expected = (ROOT / "runtime" / "generation-studio" / "comfy-extra-model-paths.yaml").resolve()
        if index >= len(actual) or Path(actual[index]).resolve() != expected or not expected.is_file():
            raise ValueError("unknown Comfy extra model path configuration")
        if index + 1 < len(actual) and not actual[index + 1].startswith("--"):
            raise ValueError("additional Comfy extra path configurations are not supported")
        result["extra_config"] = str(expected)
    return result


def _git(directory, *args):
    return _subprocess(["git", "-C", str(directory), *args])


def _identity(path):
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "dev": stat.st_dev, "ino": stat.st_ino}


def _resolve_paths(binding, config):
    root, models, python = _runtime_paths(config)
    process = _process_snapshot(config)
    watched = [root / "extra_model_paths.yaml", root / "folder_paths.py", root / "utils" / "extra_config.py"]
    if process["extra_config"]:
        watched.append(Path(process["extra_config"]))
    snapshots = {str(p): _identity(p) for p in watched}
    if any(p.stat().st_mtime_ns // 1_000_000 > process["started"] for p in watched):
        raise ValueError("model path configuration changed since Comfy startup")
    source = r'''
import json, pathlib, sys
root=pathlib.Path(sys.argv[1]); models=sys.argv[2]; names=json.loads(sys.argv[3]); extra=sys.argv[4]; sys.argv=[sys.argv[0]]
sys.path.insert(0,str(root))
from comfy.cli_args import args
args.models_directory=models
import folder_paths
from utils.extra_config import load_extra_path_config
load_extra_path_config(str(root/'extra_model_paths.yaml'))
if extra: load_extra_path_config(extra)
items={'model_name':'diffusion_models','text_encoder_name':'text_encoders','video_vae_name':'vae','audio_vae_name':'vae','latent_upscaler_name':'latent_upscale_models'}
print(json.dumps({key:folder_paths.get_full_path(category,names[key]) for key,category in items.items()}))
'''
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    for key in ("TEMP", "TMP", "TMPDIR"):
        env[key] = str(INTENT_DIR)
    raw = _subprocess([str(python), "-s", "-c", source, str(root), str(models), json.dumps(binding), process["extra_config"] or ""], env=env)
    paths = json.loads(raw.decode("utf8").strip().splitlines()[-1])
    if _process_snapshot(config) != process or any(_identity(Path(k)) != v for k, v in snapshots.items()):
        raise ValueError("Comfy process or resolver changed during dependency check")
    return paths, process, snapshots


def verify_feihou_file_identities(binding, identities, *, config=None):
    """live process の探索順と profile に固定した実体の一致を確認する。"""
    if config is None:
        config = json.loads((ROOT / "runtime" / "generation-studio" / "config.json").read_text(encoding="utf8"))
    if config.get("comfy_host", "127.0.0.1") not in ("localhost", "127.0.0.1") or int(config.get("comfy_port") or 8188) != 8188:
        raise ValueError("local Comfy endpoint required")
    paths, process, snapshots = _resolve_paths(binding, config)
    expected = {"model_name", "text_encoder_name", "video_vae_name", "audio_vae_name", "latent_upscaler_name"}
    if not isinstance(identities, dict) or set(identities) != expected:
        raise ValueError("FeiHou pinned identities missing")
    if any(not isinstance(paths.get(k), str) or _identity(Path(paths[k])) != identities[k] for k in expected):
        raise ValueError("FeiHou model file identity differs")
    if _process_snapshot(config) != process or any(_identity(Path(k)) != v for k, v in snapshots.items()):
        raise ValueError("Comfy process or resolver changed during file check")


def _dependencies_sync(binding, config):
    if any(binding.get(k) != v for k, v in DEFAULTS.items()) or binding.get("model_name") not in MODELS.values():
        raise ValueError("unapproved FeiHou dependencies")
    root, _, _ = _runtime_paths(config)
    node = root / "custom_nodes" / "ComfyUI-FeiHou-Easy-H3"
    process = _process_snapshot(config)
    watched = [root / "extra_model_paths.yaml", root / "folder_paths.py", root / "utils" / "extra_config.py"]
    if process["extra_config"]:
        watched.append(Path(process["extra_config"]))
    snapshots = {str(p): _identity(p) for p in watched}
    if any(p.stat().st_mtime_ns // 1_000_000 > process["started"] for p in watched):
        raise ValueError("model path configuration changed since Comfy startup")
    core_rev = _git(root, "rev-parse", "HEAD").decode().strip()
    node_rev = _git(node, "rev-parse", "HEAD").decode().strip()
    if _git(node, "status", "--porcelain=v1", "--untracked-files=all").strip():
        raise ValueError("FeiHou node has uncommitted or untracked changes")
    core_status = _git(root, "status", "--porcelain=v1", "--untracked-files=normal").decode().splitlines()
    if any(line.startswith("?? ") and line[3:].replace("\\", "/") != "backup/" for line in core_status):
        raise ValueError("unexpected untracked Comfy files")
    diff = _git(root, "diff", "--binary", "HEAD")
    core_diff = hashlib.sha1(b"blob " + str(len(diff)).encode() + b"\0" + diff).hexdigest()
    paths, resolved_process, resolved_snapshots = _resolve_paths(binding, config)
    if resolved_process != process or resolved_snapshots != snapshots:
        raise ValueError("Comfy resolver changed before hashing")
    expected = dict(EXPECTED_HASHES)
    expected["model_name"] = ("cff5558af4cbebb06447c2ab8f5ca2e97ccceb4fa3b9fdc0af0d6e546170bf53"
        if binding["model_name"] == MODELS["v0.6-int8-convrot-v2"] else "b54bafa601ef7808d2573f1505e128dd8f81478cd6f08b7ba5166acedc548895")
    identities = {}
    for key, digest in expected.items():
        raw_path = paths.get(key)
        if not isinstance(raw_path, str):
            raise ValueError("Comfy model lookup failed: " + key)  # noqa: TRY004 - missing lookup result, not a caller type error
        path = Path(raw_path)
        before = _identity(path)
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest or _identity(path) != before:
            raise ValueError("Comfy model checksum or identity mismatch: " + key)
        identities[key] = before
    if (_process_snapshot(config) != process or any(_identity(Path(k)) != v for k, v in snapshots.items())
            or any(_identity(Path(paths[k])) != identity for k, identity in identities.items())
            or _git(root, "rev-parse", "HEAD").decode().strip() != core_rev
            or _git(node, "rev-parse", "HEAD").decode().strip() != node_rev
            or _git(node, "status", "--porcelain=v1", "--untracked-files=all").strip()
            or _git(root, "diff", "--binary", "HEAD") != diff):
        raise ValueError("Comfy process or resolver changed during dependency check")
    return {"model_sha256": expected["model_name"], "text_encoder_sha256": expected["text_encoder_name"],
        "video_vae_sha256": expected["video_vae_name"], "audio_vae_sha256": expected["audio_vae_name"],
        "latent_upscaler_sha256": expected["latent_upscaler_name"], "node_revision": node_rev,
        "core_revision": core_rev, "core_diff_blob": core_diff, "file_identities": identities}


async def check_dependencies(binding, config):
    return await asyncio.to_thread(_dependencies_sync, binding, config)


def recheck_dependencies(binding, fingerprints, config):
    """同一processの直近SHA検証後、昇格直前に探索順・実体・コードを再照合する。"""
    verify_feihou_file_identities(binding, fingerprints["file_identities"], config=config)
    root, _, _ = _runtime_paths(config)
    node = root / "custom_nodes" / "ComfyUI-FeiHou-Easy-H3"
    core_revision = _git(root, "rev-parse", "HEAD").decode().strip()
    node_revision = _git(node, "rev-parse", "HEAD").decode().strip()
    diff = _git(root, "diff", "--binary", "HEAD")
    core_diff = hashlib.sha1(b"blob " + str(len(diff)).encode() + b"\0" + diff).hexdigest()
    if (core_revision != fingerprints["core_revision"] or node_revision != fingerprints["node_revision"]
            or core_diff != fingerprints["core_diff_blob"]
            or _git(node, "status", "--porcelain=v1", "--untracked-files=all").strip()):
        raise ValueError("FeiHou runtime code changed since dependency verification")
    core_status = _git(root, "status", "--porcelain=v1", "--untracked-files=normal").decode().splitlines()
    if any(line.startswith("?? ") and line[3:].replace("\\", "/") != "backup/" for line in core_status):
        raise ValueError("unexpected untracked Comfy files")
    verify_feihou_file_identities(binding, fingerprints["file_identities"], config=config)
