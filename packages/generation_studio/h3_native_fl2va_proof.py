"""Native FL2VA の実履歴から Registry 用 receipt を組み立てる。"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import shutil
from fractions import Fraction
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from .comfy import _resolve_comfy_ui_dir
from .h3_production_runtime import _RuntimeArtifactHashes

_MODEL_HASHES = _RuntimeArtifactHashes(max_entries=16)


def _validate_native_video_timing(data: Any, frames: int) -> int:
    """実動画 stream の全 frame と timestamp を固定 24 fps と照合する。"""
    if type(frames) is not int or frames < 5 or frames % 17 != 5:
        raise ValueError("FL2VA frame count invalid")
    if not isinstance(data, Mapping) or not isinstance(data.get("streams"), list) or len(data["streams"]) != 1:
        raise ValueError("FL2VA video stream ambiguous")
    stream = data["streams"][0]
    items = data.get("frames")
    if not isinstance(stream, Mapping) or not isinstance(items, list) or len(items) != frames:
        raise ValueError("FL2VA video frame count mismatch")
    try:
        if int(stream["nb_read_frames"]) != frames or Fraction(stream["avg_frame_rate"]) != 24:
            raise ValueError("FL2VA video frame count or fps mismatch")
        duration = Fraction(str(stream["duration"]))
        start = Fraction(str(stream["start_time"]))
        timestamps = [Fraction(str(item["best_effort_timestamp_time"])) for item in items]
    except (KeyError, TypeError, ZeroDivisionError, ValueError, OverflowError) as exc:
        raise ValueError("FL2VA video timing invalid") from exc
    tolerance = Fraction(1, 1000)
    if start < 0 or abs(timestamps[0] - start) > tolerance or duration <= 0 or abs(duration - Fraction(frames, 24)) > tolerance:
        raise ValueError("FL2VA video duration mismatch")
    if any(abs(timestamp - timestamps[0] - Fraction(index, 24)) > tolerance
           for index, timestamp in enumerate(timestamps)):
        raise ValueError("FL2VA video timestamps mismatch")
    return round(duration * 1000)


def _probe_native_video_timing(storage: Any, checksum: str, frames: int) -> int:
    """検証済み CAS を seek 可能な stream として ffprobe に渡す。"""
    from .video_postprocess import resolve_ffprobe_path
    executable = resolve_ffprobe_path() if os.environ.get("GENERATION_STUDIO_FFPROBE") else shutil.which("ffprobe")
    if not executable:
        raise ValueError("FL2VA ffprobe unavailable")
    try:
        with storage.open(storage.object_key(checksum)) as source:
            before = os.fstat(source.fileno())
            if hashlib.file_digest(source, "sha256").hexdigest() != checksum:
                raise ValueError("FL2VA CAS output checksum mismatch")
            result = subprocess.run([executable, "-v", "error", "-select_streams", "v:0", "-count_frames",
                "-show_entries", "stream=nb_read_frames,avg_frame_rate,duration,start_time:frame=best_effort_timestamp_time",
                "-of", "json", str(source.name)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=120, check=False, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            after = os.fstat(source.fileno())
            path_stat = os.stat(source.name)
            identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
            if identity(before) != identity(after) or before.st_ctime_ns != after.st_ctime_ns or identity(after) != identity(path_stat):
                raise ValueError("FL2VA CAS output changed during probe")
        if result.returncode or len(result.stdout) > 8 * 1024 * 1024:
            raise ValueError("FL2VA ffprobe video timing failed")
        data = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError("FL2VA ffprobe video timing failed") from exc
    return _validate_native_video_timing(data, frames)


def canonicalize_native_provider_fps(graph: dict[str, Any]) -> None:
    """Comfy の FLOAT 変換を native proof の提出前 graph に適用する。"""
    outputs = [node for node in graph.values() if isinstance(node, dict)
               and node.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
    if len(outputs) != 1 or not isinstance(outputs[0].get("inputs"), dict):
        raise ValueError("native proof output node is ambiguous")
    inputs = outputs[0]["inputs"]
    fps = inputs.get("frame_rate")
    if type(fps) not in (int, float) or not 1 <= fps <= 240 or not math.isfinite(fps):
        raise ValueError("native proof frame rate is invalid")
    inputs["frame_rate"] = float(fps)


def _digest(path: Path) -> str:
    """同一ファイルの安定した identity に限り検証済み SHA を再利用する。"""
    return _MODEL_HASHES.sha256(path)


def _input_root() -> Path:
    raw = next((os.environ.get(k, "").strip() for k in ("GENERATION_STUDIO_COMFY_ROOT", "COMFYUI_PORTABLE_ROOT") if os.environ.get(k, "").strip()), "")
    ui = _resolve_comfy_ui_dir(Path(raw)) if raw else None
    if ui is None or not (ui / "input").is_dir():
        raise ValueError("normal Comfy input root unavailable")
    return (ui / "input").resolve()


def _frame_path(root: Path, name: Any) -> Path:
    if (not isinstance(name, str) or not name or "\\" in name or ":" in name
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError("unsafe FL2VA input filename")
    relative = PurePosixPath(name)
    if relative.is_absolute():
        raise ValueError("unsafe FL2VA input filename")
    path = root.joinpath(*relative.parts).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("FL2VA staged input is missing or outside Comfy input")
    return path


def _pins(graph: Mapping[str, Any]) -> list[str]:
    targets = {"UNETLoader", "MiniMaxH3ImageToVideo", "DaSiWa_EnhancedVideoCombine"}
    pins = []
    for key, node in sorted(graph.items(), key=lambda item: (len(str(item[0])), str(item[0]))):
        if isinstance(node, Mapping) and node.get("class_type") in targets:
            encoded = json.dumps({str(key): node}, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
            pins.append(f"{key}|{node['class_type']}|{hashlib.sha256(encoded).hexdigest()}")
    if len(pins) != 3:
        raise ValueError("native FL2VA graph node pins are ambiguous")
    return pins


async def resolve_fl2va_asset_pair(*, store: Any, storage: Any, scope: Any,
                                     asset_bindings: Any) -> dict[str, dict[str, Any]]:
    """scope 内 Asset と CAS bytes を提出前に読み、両 frame の実データを固定する。

    呼出側は Run lease/fencing 下でこの結果を graph と共に提出時証拠へ結合する。
    この関数単独の返却値は runtime proof でも profile activation の根拠でもない。
    """
    return await resolve_native_technical_assets(store=store, storage=storage, scope=scope, asset_bindings=asset_bindings, mode="FL2VA")


async def resolve_native_technical_assets(*, store: Any, storage: Any, scope: Any, asset_bindings: Any, mode: str) -> dict[str, dict[str, Any]]:
    """モードごとに厳密な Asset role と immutable CAS bytes を検証する。"""
    import io
    from PIL import Image
    from .upload_stream import magic_detected_mime

    expected = {"T2VA": set(), "I2VA": {"first_frame"}, "FL2VA": {"first_frame", "last_frame"}}.get(mode)
    if expected is None:
        raise ValueError("unsupported native technical mode")
    if (not isinstance(asset_bindings, (list, tuple)) or len(asset_bindings) != len(expected)
            or any(not isinstance(item, Mapping) for item in asset_bindings)):
        raise ValueError("FL2VA requires two scoped image assets")
    roles = {item.get("role"): item for item in asset_bindings}
    if set(roles) != expected:
        raise ValueError("native technical input roles mismatch")
    result = {}
    dimensions = None
    for role, item in roles.items():
        source_id = item.get("source_id")
        if item.get("source_type", "asset") != "asset" or not isinstance(source_id, str) or not source_id.startswith("ast_"):
            raise ValueError("FL2VA frame must be a scoped Asset")
        metadata = await store.resolve_h3_media_metadata(scope, source_type="asset", source_id=source_id)
        if (metadata.asset_id != source_id or metadata.workspace_id != scope.workspace_id
                or metadata.project_id != scope.project_id or metadata.state != "ready"
                or metadata.mime_type not in {"image/png", "image/jpeg", "image/webp"}
                or type(metadata.byte_size) is not int or not 0 < metadata.byte_size <= 64 * 1024 * 1024):
            raise ValueError("FL2VA Asset metadata invalid")
        with storage.open(metadata.storage_key) as stream:
            payload = stream.read(metadata.byte_size + 1)
        digest = hashlib.sha256(payload).hexdigest()
        if (len(payload) != metadata.byte_size or digest != metadata.checksum
                or storage.object_key(digest) != metadata.storage_key
                or magic_detected_mime(payload) != metadata.mime_type
                or (item.get("source_checksum") is not None and item["source_checksum"] != digest)):
            raise ValueError("FL2VA CAS bytes or checksum mismatch")
        try:
            with Image.open(io.BytesIO(payload)) as image:
                width, height = image.size
                image.verify()
        except Exception as exc:
            raise ValueError("FL2VA input image invalid") from exc
        if (width <= 0 or height <= 0 or width > 16384 or height > 16384
                or (metadata.width is not None and metadata.width != width)
                or (metadata.height is not None and metadata.height != height)):
            raise ValueError("FL2VA image geometry mismatch")
        if dimensions is not None and dimensions != (width, height):
            raise ValueError("FL2VA frame dimensions differ")
        dimensions = (width, height)
        result[role] = {"asset_id": source_id, "checksum": digest, "mime_type": metadata.mime_type,
                        "width": width, "height": height, "bytes": payload}
    return result


async def capture_observed_comfy_config(adapter: Any) -> dict[str, str]:
    """同一 endpoint と構成の観測値。実 prompt の GPU 利用証明ではない。"""
    from .comfy import _decode_comfy_mapping
    base = getattr(adapter, "base_url", None)
    request = getattr(adapter, "_request", None)
    if not isinstance(base, str) or not base or not callable(request):
        raise ValueError("FL2VA server configuration observation unavailable")
    stats = _decode_comfy_mapping(await request("GET", "/system_stats"), "/system_stats")
    devices = stats.get("devices")
    cuda = [d for d in devices if isinstance(d, Mapping) and isinstance(d.get("name"), str)
            and d["name"].split() and d["name"].split()[0] == "cuda:0"] if isinstance(devices, list) else []
    if len(cuda) != 1:
        raise ValueError("FL2VA unique CUDA configuration unavailable")
    system = stats.get("system")
    if not isinstance(system, Mapping) or not isinstance(system.get("comfyui_version"), str):
        raise ValueError("FL2VA server version observation unavailable")
    stable = {"endpoint": base, "comfyui_version": system["comfyui_version"], "device_name": cuda[0]["name"]}
    digest = hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    return {"gpu_device": "cuda:0", "gpu_profile": "observed-server-config-" + digest}


def validate_fl2va_fenced_events(*, run: Any, pre: Any, submitted: Any,
        workflow_id: str, render_id: str, source_hash: str, provider_hash: str,
        prompt_id: str, bound_graph: Mapping[str, Any], mode: str = "FL2VA") -> dict[str, dict[str, Any]]:
    """scope 済み RunEvent の同一 attempt/fence・実 bound graph を照合する。"""
    if not isinstance(pre, Mapping) or not isinstance(submitted, Mapping):
        raise ValueError("FL2VA fenced Run events missing")
    if (getattr(run, "prompt_id", None) != prompt_id or getattr(run, "status", None) != "succeeded"
            or pre.get("workflow_version_id") != workflow_id or pre.get("render_profile_id") != render_id
            or pre.get("source_graph_hash") != source_hash or pre.get("provider_graph_hash") != provider_hash
            or submitted.get("prompt_id") != prompt_id or submitted.get("provider_graph_hash") != provider_hash
            or type(pre.get("attempt")) is not int or type(getattr(run, "attempt", None)) is not int
            or pre["attempt"] < 1 or pre["attempt"] > run.attempt
            or type(pre.get("fencing_token")) is not int or pre["fencing_token"] <= 0
            or submitted.get("attempt") != pre["attempt"] or submitted.get("fencing_token") != pre["fencing_token"]):
        raise ValueError("FL2VA Run transport evidence mismatch")
    inputs = pre.get("inputs")
    roles = {"T2VA": set(), "I2VA": {"first_frame"}, "FL2VA": {"first_frame", "last_frame"}}.get(mode)
    if roles is None or not isinstance(inputs, Mapping) or set(inputs) != roles:
        raise ValueError("FL2VA Run input pins missing")
    conditioning = [node.get("inputs") for node in bound_graph.values() if isinstance(node, Mapping)
                    and node.get("class_type") == "MiniMaxH3ImageToVideo"]
    if len(conditioning) != 1 or not isinstance(conditioning[0], Mapping):
        raise ValueError("FL2VA bound conditioning missing")
    for role, pin in inputs.items():
        if (not isinstance(pin, Mapping) or set(pin) != {"asset_id", "checksum", "staged_name", "mime_type", "width", "height"}
                or not isinstance(pin.get("asset_id"), str) or not pin["asset_id"].startswith("ast_")
                or not isinstance(pin.get("checksum"), str) or len(pin["checksum"]) != 64
                or any(c not in "0123456789abcdef" for c in pin["checksum"])
                or pin.get("mime_type") not in {"image/png", "image/jpeg", "image/webp"}
                or type(pin.get("width")) is not int or type(pin.get("height")) is not int
                or pin["width"] <= 0 or pin["height"] <= 0):
            raise ValueError("FL2VA Run input pin malformed")
        node = bound_graph.get("__studio_h3_load_" + role)
        if (conditioning[0].get(role) != ["__studio_h3_load_" + role, 0]
                or not isinstance(node, Mapping) or node.get("class_type") != "LoadImage"
                or not isinstance(node.get("inputs"), Mapping)
                or node["inputs"].get("image") != pin.get("staged_name")):
            raise ValueError("FL2VA bound loader and Run input differ")
    return {role: dict(pin) for role, pin in inputs.items()}


async def _reserved_request_without_outputs(session: Any, scope: Any, run: Any,
                                            request: Mapping[str, Any], output_sha256: str) -> dict[str, Any]:
    """Run が server-ingest 時に追記した output link のみ実 row に照合する。"""
    from sqlalchemy import select
    from .models import Asset, OutputVersion
    names = {"output_asset_ids", "output_version_ids", "related_asset_ids"}
    fields = set(request) & names
    if not fields:
        raise ValueError("FL2VA output linkage missing")
    if not {"output_asset_ids", "output_version_ids"}.issubset(fields):
        raise ValueError("FL2VA output linkage incomplete")
    assets, versions = request["output_asset_ids"], request["output_version_ids"]
    if (not isinstance(assets, list) or not isinstance(versions, list) or not assets
            or len(assets) != len(versions) or len(set(assets)) != len(assets)
            or len(set(versions)) != len(versions)
            or any(not isinstance(value, str) or not value.startswith("ast_") for value in assets)
            or any(not isinstance(value, str) or not value.startswith("outv_") for value in versions)
            or versions[0] != getattr(run, "output_version_id", None)):
        raise ValueError("FL2VA output linkage invalid")
    output_rows = list((await session.scalars(select(OutputVersion).where(
        OutputVersion.workspace_id == scope.workspace_id, OutputVersion.project_id == scope.project_id,
        OutputVersion.run_id == run.id, OutputVersion.id.in_(versions)).with_for_update())).all())
    indexed = {row.id: row for row in output_rows}
    if set(indexed) != set(versions):
        raise ValueError("FL2VA output versions are not scoped to Run")
    for asset_id, version_id in zip(assets, versions):
        row = indexed[version_id]
        if row.immutable is not True or row.asset_id != asset_id or row.manifest_id != run.manifest_id:
            raise ValueError("FL2VA output version mismatch")
    primary = indexed[versions[0]]
    if primary.checksum != output_sha256:
        raise ValueError("FL2VA output checksum differs from Registry proof")
    related = request.get("related_asset_ids", [])
    provenance = primary.provenance_json or {}
    related_entries = provenance.get("related_assets", []) if isinstance(provenance, Mapping) else None
    if (not isinstance(related, list) or not isinstance(related_entries, list)
            or any(not isinstance(item, Mapping) or not isinstance(item.get("asset_id"), str) for item in related_entries)
            or related != [item["asset_id"] for item in related_entries]):
        raise ValueError("FL2VA related assets differ from output provenance")
    ids = set(assets) | set(related)
    scoped_assets = list((await session.scalars(select(Asset).where(
        Asset.workspace_id == scope.workspace_id, Asset.project_id == scope.project_id,
        Asset.id.in_(ids)))).all())
    by_id = {row.id: row for row in scoped_assets}
    if set(by_id) != ids or any(by_id[indexed[v].asset_id].checksum != indexed[v].checksum for v in versions):
        raise ValueError("FL2VA output assets do not match immutable versions")
    if any(by_id[item["asset_id"]].checksum != item.get("checksum") for item in related_entries):
        raise ValueError("FL2VA related asset checksum mismatch")
    return {key: value for key, value in request.items() if key not in names}


async def resolve_trusted_native_model(session: Any, scope: Any, *, workflow_id: str,
        initial_proof: Mapping[str, Any], source_hash: str, output_sha256: str,
        adapter: Any) -> str:
    """scoped profile・同一 Run の fenced pin・live H3 winner を照合する。"""
    import asyncio
    from sqlalchemy import select
    from .comfy import (comfy_h3_unet_name_for_model, reconstruct_diffusion_models_search_roots,
                        resolve_comfy_diffusion_enum_file, _history_provider_graph_hash)
    from .models import Run, RunEvent, VideoProfileRecord, ExecutionManifest
    from .repository import body_digest

    binding = initial_proof.get("binding") if isinstance(initial_proof, Mapping) else None
    if (not isinstance(binding, Mapping) or binding.get("kind") not in {"native_h3_technical", "native_fl2va_technical"}
            or initial_proof.get("state") not in {"submitted", "verified"}):
        raise ValueError("trusted native model reservation missing")
    mode = binding.get("mode") if binding.get("kind") == "native_h3_technical" else "FL2VA"
    if mode not in {"T2VA", "I2VA", "FL2VA"}:
        raise ValueError("trusted native mode invalid")
    run = await session.scalar(select(Run).where(Run.id == initial_proof.get("run_id"),
        Run.workspace_id == scope.workspace_id, Run.project_id == scope.project_id).with_for_update())
    profile = await session.scalar(select(VideoProfileRecord).where(VideoProfileRecord.id == binding.get("video_profile_id"),
        VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id).with_for_update())
    model_id = binding.get("model_id")
    roles = {"T2VA": [], "I2VA": ["first_frame"], "FL2VA": ["first_frame", "last_frame"]}[mode]
    if (run is None or profile is None or not isinstance(model_id, str)
            or profile.workflow_version_id != workflow_id or profile.render_profile_id != binding.get("render_profile_id")
            or profile.workflow_selector_id != binding.get("selector_id") or profile.generation_model_ids_json != [model_id]
            or set(profile.supported_binding_roles_json or []) != set(roles)
            or run.prompt_id != initial_proof.get("prompt_id") or run.idempotency_key != binding.get("run_key")):
        raise ValueError("trusted native profile or Run mismatch")
    request = run.request_json or {}
    original = await _reserved_request_without_outputs(session, scope, run, request, output_sha256)
    if (body_digest(original) != binding.get("request_digest") or request.get("model_id") != model_id
            or request.get("workflow_version_id") != workflow_id or request.get("h3_mode") != mode):
        raise ValueError("trusted native request mismatch")
    manifest = await session.scalar(select(ExecutionManifest).where(ExecutionManifest.id == run.manifest_id,
        ExecutionManifest.run_id == run.id, ExecutionManifest.workspace_id == scope.workspace_id,
        ExecutionManifest.project_id == scope.project_id))
    if manifest is None or manifest.immutable is not True or manifest.workflow_version_id != workflow_id or manifest.compiled_graph_hash != source_hash:
        raise ValueError("trusted native manifest mismatch")
    events = list((await session.scalars(select(RunEvent).where(RunEvent.run_id == run.id,
        RunEvent.workspace_id == scope.workspace_id, RunEvent.project_id == scope.project_id,
        RunEvent.event_type.in_(["run.h3_fl2va_pre_submit", "run.h3_fl2va_submitted"]))
        .order_by(RunEvent.sequence).with_for_update())).all())
    pres = [e for e in events if e.event_type == "run.h3_fl2va_pre_submit"]
    posts = [e for e in events if e.event_type == "run.h3_fl2va_submitted"]
    if len(pres) != 1 or len(posts) != 1 or pres[0].sequence >= posts[0].sequence:
        raise ValueError("trusted native fenced events invalid")
    pre, post = pres[0].payload_json, posts[0].payload_json
    history = await adapter.history(run.prompt_id)
    provider_hash = initial_proof.get("graph_hash")
    if not isinstance(history, Mapping) or _history_provider_graph_hash(history) != provider_hash:
        raise ValueError("trusted native history mismatch")
    raw = history.get("prompt")
    bound = raw[2] if isinstance(raw, (list, tuple)) and len(raw) >= 3 else raw
    if not isinstance(bound, Mapping):
        bound = history.get("prompt_graph")
    if not isinstance(bound, Mapping):
        raise ValueError("trusted native bound graph missing")
    pins = validate_fl2va_fenced_events(run=run, pre=pre, submitted=post, workflow_id=workflow_id,
        render_id=binding["render_profile_id"], source_hash=source_hash, provider_hash=provider_hash,
        prompt_id=run.prompt_id, bound_graph=bound, mode=mode)
    expected_assets = [{"role": role, "source_type": "asset", "source_id": pins[role]["asset_id"],
                        "source_checksum": pins[role]["checksum"]} for role in roles]
    if request.get("asset_bindings") != expected_assets or request.get("input_bindings") != expected_assets:
        raise ValueError("trusted native fenced input pins mismatch")
    if pre.get("model_id") != model_id:
        raise ValueError("trusted native model pin mismatch")
    fresh = getattr(adapter, "fresh_capabilities", None)
    if not callable(fresh):
        raise ValueError("fresh H3 inventory unavailable")
    name = comfy_h3_unet_name_for_model(model_id, await fresh(), adapter=adapter)
    if not name:
        raise ValueError("trusted native model unavailable")
    winner = resolve_comfy_diffusion_enum_file(name, reconstruct_diffusion_models_search_roots())
    if winner is None or await asyncio.to_thread(_digest, winner) != pre.get("model_sha256"):
        raise ValueError("trusted native model winner checksum mismatch")
    return name


async def produce_native_fl2va_receipt(*, session: Any, scope: Any, storage: Any,
        source_graph: Mapping[str, Any], smoke: Mapping[str, Any], proof: Mapping[str, Any],
        selector: str, workflow_id: str, render_id: str, model_ids: list[str],
        expected_model_sha256: str, adapter: Any, probe_output: Any, trusted_unet_name: str | None = None) -> dict[str, Any]:
    """fenced Run と Registry の同一 prompt・実入力・出力から strict receipt を生成する。"""
    import asyncio
    from sqlalchemy import select
    from .comfy import OutputReference, _history_provider_graph_hash, comfy_unet_model_id
    from .models import Run, RunEvent, WorkflowCapability
    from .workflow import _initial_proof_payload
    from .repository import PostgresRunRepository, body_digest
    from .h3_video_vae import native_graph_hash, validate_bound_native_vae_variant
    from .h3_vae_runtime_proof import validate_h3_vae_proof
    from .video_media import VideoMetadata, VideoProbePolicy
    from .video_mode_evidence import verify_fl2va_registry_evidence

    graph_hash = native_graph_hash(source_graph)
    if (not isinstance(proof, Mapping) or not isinstance(smoke, Mapping)
            or not validate_h3_vae_proof(proof, smoke=smoke, mode="FL2VA", video_vae_id="seamless_anime",
                workflow_version_id=workflow_id, render_profile_id=render_id, source_hash=graph_hash)
            or not callable(probe_output) or not isinstance(model_ids, list) or len(model_ids) != 1):
        raise ValueError("FL2VA requires matching verified Registry proof")
    prompt_id = proof["prompt_id"]
    run = await session.scalar(select(Run).where(Run.prompt_id == prompt_id,
        Run.workspace_id == scope.workspace_id, Run.project_id == scope.project_id).with_for_update())
    if run is None:
        raise ValueError("FL2VA scoped technical Run missing")
    reservation = await session.scalar(select(WorkflowCapability).where(
        WorkflowCapability.workflow_version_id == workflow_id,
        WorkflowCapability.capability == "runtime_initial_proof").with_for_update())
    initial = _initial_proof_payload(reservation, workflow_id)
    request = run.request_json or {}
    technical = request.get("h3_native_fl2va_technical")
    reserved_request = await _reserved_request_without_outputs(session, scope, run, request, proof["output_sha256"])
    binding = initial.get("binding") or {}
    if (initial.get("state") != "verified" or initial.get("run_id") != run.id
            or initial.get("prompt_id") != prompt_id or initial.get("graph_hash") != proof["provider_graph_hash"]
            or binding.get("kind") != "native_fl2va_technical" or binding.get("render_profile_id") != render_id
            or binding.get("run_key") != run.idempotency_key or binding.get("request_digest") != body_digest(reserved_request)
            or binding.get("selector_id") != selector or binding.get("model_id") != model_ids[0]
            or technical != {"proof_id": initial.get("proof_id"), "run_key": run.idempotency_key}):
        raise ValueError("FL2VA technical Run reservation mismatch")
    events = list((await session.scalars(select(RunEvent).where(RunEvent.run_id == run.id,
        RunEvent.workspace_id == scope.workspace_id, RunEvent.project_id == scope.project_id,
        RunEvent.event_type.in_(["run.h3_fl2va_pre_submit", "run.h3_fl2va_submitted"]))
        .order_by(RunEvent.sequence).with_for_update())).all())
    pres = [x for x in events if x.event_type == "run.h3_fl2va_pre_submit"]
    posts = [x for x in events if x.event_type == "run.h3_fl2va_submitted"]
    if len(pres) != 1 or len(posts) != 1 or pres[0].sequence >= posts[0].sequence:
        raise ValueError("FL2VA fenced Run event sequence missing or ambiguous")
    pre, submitted = pres[0].payload_json, posts[0].payload_json
    if (not isinstance(pre, Mapping) or pre.get("model_id") != model_ids[0]
            or pre.get("model_sha256") != expected_model_sha256):
        raise ValueError("FL2VA model proof differs from official model")
    history = await adapter.history(prompt_id)
    status = history.get("status") if isinstance(history, Mapping) else None
    if (not isinstance(status, Mapping) or status.get("completed") is not True
            or status.get("status_str") != "success" or history.get("provider_graph_hash") != proof["provider_graph_hash"]
            or _history_provider_graph_hash(history) != proof["provider_graph_hash"]):
        raise ValueError("FL2VA history differs from Registry proof")
    raw = history.get("prompt")
    bound = raw[2] if isinstance(raw, (list, tuple)) and len(raw) >= 3 else raw
    if not isinstance(bound, Mapping):
        bound = history.get("prompt_graph")
    if not isinstance(bound, Mapping):
        raise ValueError("FL2VA bound history graph missing")
    validate_bound_native_vae_variant(bound, source_graph, mode="FL2VA", video_vae_id="seamless_anime",
                                      proven_roles=["first_frame", "last_frame"], expected_unet_name=trusted_unet_name)
    pins = validate_fl2va_fenced_events(run=run, pre=pre, submitted=submitted, workflow_id=workflow_id,
        render_id=render_id, source_hash=graph_hash, provider_hash=proof["provider_graph_hash"],
        prompt_id=prompt_id, bound_graph=bound)
    for role, prefix in (("first_frame", "first"), ("last_frame", "last")):
        if (pins[role]["asset_id"] != binding.get(prefix + "_asset_id")
                or pins[role]["checksum"] != binding.get(prefix + "_checksum")):
            raise ValueError("FL2VA input differs from initial reservation")
    bindings = [{"role": role, "source_type": "asset", "source_id": pin["asset_id"],
                 "source_checksum": pin["checksum"]} for role, pin in pins.items()]
    assets = await resolve_fl2va_asset_pair(store=PostgresRunRepository(session), storage=storage,
                                             scope=scope, asset_bindings=bindings)
    for role, pin in pins.items():
        if any(assets[role][field] != pin[field] for field in ("asset_id", "checksum", "mime_type", "width", "height")):
            raise ValueError("FL2VA CAS asset differs from submitted pin")
    observed = await capture_observed_comfy_config(adapter)
    if pre.get("gpu_observation") != observed:
        raise ValueError("FL2VA observed server configuration changed")
    unets = [node for node in source_graph.values() if isinstance(node, Mapping) and node.get("class_type") == "UNETLoader"]
    if len(unets) != 1:
        raise ValueError("FL2VA UNet loader ambiguous")
    model_filename = trusted_unet_name if trusted_unet_name is not None else unets[0].get("inputs", {}).get("unet_name")
    if not isinstance(model_filename, str) or comfy_unet_model_id(model_filename) != model_ids[0]:
        raise ValueError("FL2VA model does not match immutable source")
    from .comfy import reconstruct_diffusion_models_search_roots, resolve_comfy_diffusion_enum_file
    winner = resolve_comfy_diffusion_enum_file(model_filename, reconstruct_diffusion_models_search_roots())
    if winner is None or await asyncio.to_thread(_digest, winner) != expected_model_sha256:
        raise ValueError("FL2VA loader-winning model checksum mismatch")
    ref = smoke.get("output_reference")
    if not isinstance(ref, Mapping):
        raise ValueError("FL2VA output reference missing")
    payload = await adapter.fetch_output(OutputReference(prompt_id, str(ref.get("node_id")),
        str(ref.get("filename")), str(ref.get("subfolder") or ""), str(ref.get("type"))))
    if not payload or hashlib.sha256(payload).hexdigest() != proof["output_sha256"]:
        raise ValueError("FL2VA output bytes mismatch")
    metadata = await probe_output(payload)
    if not isinstance(metadata, VideoMetadata) or metadata.probe_source != "ffprobe":
        raise ValueError("FL2VA output ffprobe missing")
    metadata.validate(payload, policy=VideoProbePolicy(require_video_codec=True))
    cond = [n["inputs"] for n in bound.values() if isinstance(n, Mapping) and n.get("class_type") == "MiniMaxH3ImageToVideo"]
    if len(cond) != 1:
        raise ValueError("FL2VA conditioning ambiguous")
    frames = cond[0].get("length")
    if (type(frames) is not int or frames < 5 or frames % 17 != 5 or metadata.width != cond[0].get("width")
            or metadata.height != cond[0].get("height") or metadata.frame_rate != 24):
        raise ValueError("FL2VA output geometry or temporal shape mismatch")
    video_duration_ms = await asyncio.to_thread(_probe_native_video_timing, storage, proof["output_sha256"], frames)
    receipt = {"schema_version": "fl2va-runtime-evidence.v1", "status": "verified", "receipt_status": "succeeded",
        "receipt_id": prompt_id, "selector_id": selector, "workflow_version_id": workflow_id,
        "compiled_graph_hash": graph_hash, "model_id": model_ids[0], "model_filename": model_filename,
        "model_checksum": expected_model_sha256, "node_pins": _pins(source_graph),
        "first_frame_sha256": pins["first_frame"]["checksum"], "last_frame_sha256": pins["last_frame"]["checksum"],
        "output_sha256": proof["output_sha256"], "output_metadata": {"mime_type": metadata.mime_type,
        "codec": metadata.video_codec, "width": metadata.width, "height": metadata.height,
        "frame_count": frames, "fps": 24, "duration_ms": video_duration_ms},
        **observed, "mode": "FL2VA"}
    dto = verify_fl2va_registry_evidence(selector={**receipt, "verified": True},
        workflow_version={"id": workflow_id, "immutable": True, "compiled_graph_hash": graph_hash}, evidence=receipt)
    return dto.model_dump(mode="json")


async def verify_native_technical_run(*, session: Any, scope: Any, storage: Any,
        source_graph: Mapping[str, Any], smoke: Mapping[str, Any], proof: Mapping[str, Any],
        selector: str, workflow_id: str, render_id: str, model_ids: list[str], mode: str, adapter: Any,
        trusted_unet_name: str | None = None) -> None:
    """T2/I2 の同一 Run・fence・CAS・実 graph と model winner を照合する。"""
    import asyncio
    from sqlalchemy import select
    from .comfy import _history_provider_graph_hash, comfy_unet_model_id, reconstruct_diffusion_models_search_roots, resolve_comfy_diffusion_enum_file
    from .models import Run, RunEvent, WorkflowCapability
    from .workflow import _initial_proof_payload
    from .repository import PostgresRunRepository, body_digest
    from .h3_video_vae import native_graph_hash, validate_bound_native_vae_variant
    from .h3_vae_runtime_proof import validate_h3_vae_proof
    roles = {"T2VA": [], "I2VA": ["first_frame"]}.get(mode)
    graph_hash = native_graph_hash(source_graph)
    if roles is None or len(model_ids) != 1 or not validate_h3_vae_proof(proof, smoke=smoke, mode=mode,
            video_vae_id="seamless_anime", workflow_version_id=workflow_id, render_profile_id=render_id, source_hash=graph_hash):
        raise ValueError("native technical verified proof mismatch")
    prompt_id = proof["prompt_id"]
    run = await session.scalar(select(Run).where(Run.prompt_id == prompt_id, Run.workspace_id == scope.workspace_id,
                                               Run.project_id == scope.project_id).with_for_update())
    if run is None:
        raise ValueError("native technical Run missing")
    reservation = await session.scalar(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == workflow_id,
        WorkflowCapability.capability == "runtime_initial_proof").with_for_update())
    initial = _initial_proof_payload(reservation, workflow_id)
    request = run.request_json or {}
    original = await _reserved_request_without_outputs(session, scope, run, request, proof["output_sha256"])
    binding = initial.get("binding") or {}
    if (initial.get("state") != "verified" or initial.get("run_id") != run.id or initial.get("prompt_id") != prompt_id
            or initial.get("graph_hash") != proof["provider_graph_hash"] or binding.get("kind") != "native_h3_technical"
            or binding.get("mode") != mode or binding.get("render_profile_id") != render_id
            or binding.get("run_key") != run.idempotency_key or binding.get("request_digest") != body_digest(original)
            or binding.get("selector_id") != selector or binding.get("model_id") != model_ids[0]
            or request.get("h3_native_technical") != {"proof_id": initial.get("proof_id"), "run_key": run.idempotency_key}):
        raise ValueError("native technical reservation mismatch")
    events = list((await session.scalars(select(RunEvent).where(RunEvent.run_id == run.id,
        RunEvent.workspace_id == scope.workspace_id, RunEvent.project_id == scope.project_id,
        RunEvent.event_type.in_(["run.h3_fl2va_pre_submit", "run.h3_fl2va_submitted"]))
        .order_by(RunEvent.sequence).with_for_update())).all())
    pres = [x for x in events if x.event_type == "run.h3_fl2va_pre_submit"]
    posts = [x for x in events if x.event_type == "run.h3_fl2va_submitted"]
    if len(pres) != 1 or len(posts) != 1 or pres[0].sequence >= posts[0].sequence:
        raise ValueError("native technical fenced events invalid")
    pre, submitted = pres[0].payload_json, posts[0].payload_json
    history = await adapter.history(prompt_id)
    if not isinstance(history, Mapping) or _history_provider_graph_hash(history) != proof["provider_graph_hash"]:
        raise ValueError("native technical history mismatch")
    raw = history.get("prompt")
    bound = raw[2] if isinstance(raw, (list, tuple)) and len(raw) >= 3 else raw
    if not isinstance(bound, Mapping):
        bound = history.get("prompt_graph")
    if not isinstance(bound, Mapping):
        raise ValueError("native technical bound graph missing")
    validate_bound_native_vae_variant(bound, source_graph, mode=mode, video_vae_id="seamless_anime", proven_roles=roles, expected_unet_name=trusted_unet_name)
    pins = validate_fl2va_fenced_events(run=run, pre=pre, submitted=submitted, workflow_id=workflow_id,
        render_id=render_id, source_hash=graph_hash, provider_hash=proof["provider_graph_hash"],
        prompt_id=prompt_id, bound_graph=bound, mode=mode)
    expected = binding.get("assets")
    if not isinstance(expected, list) or expected != [{"role": r, "asset_id": pins[r]["asset_id"], "checksum": pins[r]["checksum"]} for r in roles]:
        raise ValueError("native technical input reservation mismatch")
    assets = await resolve_native_technical_assets(store=PostgresRunRepository(session), storage=storage, scope=scope,
        asset_bindings=[{"role": r, "source_type": "asset", "source_id": pins[r]["asset_id"], "source_checksum": pins[r]["checksum"]} for r in roles], mode=mode)
    for role in roles:
        if any(assets[role][key] != pins[role][key] for key in ("asset_id", "checksum", "mime_type", "width", "height")):
            raise ValueError("native technical asset changed")
    await verify_native_observed_config(pre, adapter)
    unets = [n for n in source_graph.values() if isinstance(n, Mapping) and n.get("class_type") == "UNETLoader"]
    filename = (trusted_unet_name if trusted_unet_name is not None else unets[0].get("inputs", {}).get("unet_name")) if len(unets) == 1 else None
    if not isinstance(filename, str) or comfy_unet_model_id(filename) != model_ids[0] or pre.get("model_id") != model_ids[0]:
        raise ValueError("native technical model mismatch")
    winner = resolve_comfy_diffusion_enum_file(filename, reconstruct_diffusion_models_search_roots())
    if winner is None or await asyncio.to_thread(_digest, winner) != pre.get("model_sha256"):
        raise ValueError("native technical model winner mismatch")


async def verify_native_observed_config(pre: Mapping[str, Any], adapter: Any) -> None:
    """提出前のサーバー設定観測と昇格時の観測が一致することを要求する。"""
    if pre.get("gpu_observation") != await capture_observed_comfy_config(adapter):
        raise ValueError("native technical observed server configuration changed")
