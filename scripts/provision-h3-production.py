"""実GPU receiptを再照合し、H3 ProductionのRegistryとローカルpinを登録する。"""
from __future__ import annotations

import argparse
import asyncio
import fractions
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path
from urllib.parse import quote

import httpx
from generation_studio.comfy import HttpComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.h3_production import digest
from generation_studio.h3_production_graphs import build_graphs, schema_nodes
from generation_studio.h3_production_runtime import Profile, RuntimeProfiles, schema_hash
from generation_studio.workflow import PostgresWorkflowRegistry
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

ROOT = Path(__file__).resolve().parents[1]
PINS = {"comfyui": "98cc0bf84b7cb1383654c5b402e7612d875d6d22",
        "context_loop": "d80304f05ecc2f504e64cbfb636e2a21d4409909",
        "refmod": "6131c1f62c612a074d6aac8435c26ffa19c00563",
        "motion_context": "361624fb406b63eb6694442eac6c895fc1533a70"}

STAGE_SPECS = {
    "validation": {
        "profile_id": "h3-v07-validation",
        "width": 256,
        "height": 256,
        "scene_one": "context56-1",
        "frame_lengths": {"scene_one": 56, "generation": 51, "assembly": 107},
    },
    "production": {
        "profile_id": "h3-v07-production",
        "width": 512,
        "height": 512,
        "scene_one": "production124-1",
        "frame_lengths": {"scene_one": 124, "generation": 102, "assembly": 226},
    },
}
TERMINAL_STATES = {"success", "succeeded", "completed"}
RECEIPT_SCHEMA_V1 = "h3-c07-operator-receipt.v1"
RECEIPT_SCHEMA_V2 = "h3-c07-operator-receipt.v2"
RECEIPT_SCHEMA_ALLOWLIST = frozenset({RECEIPT_SCHEMA_V1, RECEIPT_SCHEMA_V2})
LEGACY_REFMOD_ARTIFACT_ID = "validation_refmod"
MAX_FILETIME = (1 << 64) - 1


def _hidden_subprocess_kwargs():
    """Keep non-interactive Windows helpers out of the visible console."""

    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def write_json(path, value, *, allow_overwrite=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not allow_overwrite and path.exists():
        raise ValueError(f"evidence already exists: {path.name}")
    temp = path.with_suffix(path.suffix + ".tmp")
    # workflows/はLF限定。WindowsでCRLFへ変換させない。
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    temp.replace(path)


def _fraction(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        if isinstance(value, fractions.Fraction):
            return value
        if isinstance(value, int):
            return fractions.Fraction(value, 1)
        if isinstance(value, float):
            return fractions.Fraction(str(value))
        if isinstance(value, str):
            text = value.strip()
            if not text or text.upper() in {"N/A", "NA", "NONE"}:
                return None
            return fractions.Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None
    return None


def _prompt_id(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9._:-]{1,160}", value))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _probe_media_file(path):
    """Run the server-owned ffprobe against the receipt's actual media bytes."""
    ffprobe = shutil.which("ffprobe") or shutil.which("ffprobe.exe")
    if not ffprobe:
        raise ValueError("ffprobe is unavailable")
    command = [
        ffprobe,
        "-v", "error",
        "-show_entries",
        "stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration",
        "-of", "json",
        str(path),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60, **_hidden_subprocess_kwargs())
        value = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("ffprobe rejected output media") from exc
    streams = value.get("streams")
    if not isinstance(streams, list):
        raise TypeError("ffprobe streams are missing")
    return {
        "streams": [
            {
                key: item.get(key)
                for key in ("index", "codec_type", "codec_name", "width", "height", "r_frame_rate", "avg_frame_rate", "nb_frames", "duration")
                if key in item
            }
            for item in streams
            if isinstance(item, dict)
        ],
        "format_duration": (value.get("format") or {}).get("duration") if isinstance(value.get("format"), dict) else None,
    }


def _strict_ffprobe(receipt, *, width, height, frames):
    observation = receipt.get("output_observation")
    if receipt.get("video_output_proof") != "PASS" or not isinstance(observation, dict):
        raise ValueError("video output observation is missing")
    ffprobe = observation.get("ffprobe")
    if not isinstance(ffprobe, dict):
        raise TypeError("ffprobe evidence is missing")
    streams = ffprobe.get("streams")
    if not isinstance(streams, list):
        raise TypeError("ffprobe streams are missing")
    videos = [item for item in streams if isinstance(item, dict) and item.get("codec_type") == "video"]
    audios = [item for item in streams if isinstance(item, dict) and item.get("codec_type") == "audio"]
    if len(videos) != 1 or len(audios) != 1:
        raise ValueError("video/audio stream count is not exact")
    video, audio = videos[0], audios[0]
    if video.get("width") != width or video.get("height") != height:
        raise ValueError("video dimensions do not match stage")
    if str(video.get("codec_name", "")).lower() not in {"h264", "avc1"} or str(audio.get("codec_name", "")).lower() != "aac":
        raise ValueError("video/audio codec does not match stage")
    expected_fps = fractions.Fraction(24, 1)
    # r_frame_rate is the canonical stage clock.  ffprobe's average rate can
    # carry a small container/codec rounding difference, so it is advisory.
    reference_rate = _fraction(video.get("r_frame_rate"))
    average_rate = _fraction(video.get("avg_frame_rate"))
    if reference_rate != expected_fps or (
        average_rate is not None and abs(average_rate - expected_fps) > fractions.Fraction(1, 100)
    ):
        raise ValueError("fps does not match stage")
    try:
        actual_frames = int(video.get("nb_frames"))
    except (TypeError, ValueError) as exc:
        raise ValueError("frame count is missing") from exc
    if actual_frames != frames:
        raise ValueError("frame count does not match stage")
    expected_duration = fractions.Fraction(frames, 24)
    video_duration = _fraction(video.get("duration"))
    container_duration = _fraction(ffprobe.get("format_duration"))
    audio_duration = _fraction(audio.get("duration"))
    if video_duration is None or container_duration is None or audio_duration is None:
        raise ValueError("duration is missing")
    if abs(video_duration - expected_duration) > fractions.Fraction(1, 1000):
        raise ValueError("video duration does not match stage")
    # AAC priming/padding and container duration can differ by a small amount;
    # frame count remains the exact stage contract.
    if any(abs(duration - expected_duration) > fractions.Fraction(1, 10) for duration in (container_duration, audio_duration)):
        raise ValueError("duration does not match stage")
    if observation.get("sha256") is None or not re.fullmatch(r"[0-9a-f]{64}", str(observation.get("sha256"))):
        raise ValueError("output checksum is missing")
    return {"width": width, "height": height, "fps": "24/1", "frame_count": actual_frames, "duration_seconds": str(expected_duration)}


def _history_success(history, graph_hash):
    if not isinstance(history, dict):
        raise TypeError("history is not an object")
    status = history.get("status")
    status_name = str(status.get("status_str") or status.get("status") or "").casefold() if isinstance(status, dict) else ""
    if status_name not in TERMINAL_STATES or status.get("completed") is not True:
        raise ValueError("history is not a successful terminal state")
    if history.get("provider_graph_hash") != graph_hash:
        raise ValueError("history graph hash does not match evidence graph")


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.upper() in {"N/A", "NA", "NONE"}:
            return None
        try:
            parsed = float(text)
        except ValueError:
            return None
        if not math.isfinite(parsed):
            return None
        return int(parsed) if parsed.is_integer() else parsed
    return None


def _numeric_is_nonfinite(value):
    if isinstance(value, float):
        return not math.isfinite(value)
    return isinstance(value, str) and value.strip().casefold() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}


def _strict_filetime(value):
    return value if type(value) is int and 0 < value <= MAX_FILETIME else None


def _receipt_schema_version(receipt):
    if not isinstance(receipt, dict):
        raise TypeError("receipt is not an object")
    schema_version = receipt.get("schema_version")
    if not isinstance(schema_version, str) or schema_version not in RECEIPT_SCHEMA_ALLOWLIST:
        raise ValueError("receipt schema_version is unsupported")
    return schema_version


def _validated_process_identity_pin(value):
    if not isinstance(value, dict) or value.get("status") != "PINNED" or value.get("port") != 8188:
        raise ValueError("GPU process identity pin is missing")
    listeners = value.get("listeners")
    if not isinstance(listeners, list) or not listeners:
        raise ValueError("GPU process identity pin listeners are missing")
    normalized = []
    for item in listeners:
        if (
            not isinstance(item, dict)
            or type(item.get("pid")) is not int
            or item["pid"] <= 0
            or item.get("owner_identity_present") is not True
            or item.get("listener") is not True
            or _strict_filetime(item.get("creation_filetime")) is None
            or item.get("process_alive") is not True
        ):
            raise ValueError("GPU process identity pin fields are invalid")
        normalized.append(item)
    return normalized


def _assert_gpu_observation(
    observation,
    *,
    require_active_utilization: bool = True,
    schema_version: str | None = None,
    process_identity_pin=None,
):
    """Require the driver-produced PID/UUID/CUDA/active-utilization shape."""
    if not isinstance(observation, dict) or observation.get("status") != "VERIFIED" or observation.get("synthetic") is True:
        raise ValueError("GPU observation is not a verified native observation")
    device = observation.get("device")
    process = observation.get("process_identity")
    nvml = observation.get("nvidia_smi")
    apps = observation.get("matching_compute_apps")
    if (
        not isinstance(device, dict) or device.get("type") != "CUDA" or type(device.get("index")) is not int
        or not isinstance(device.get("name"), str) or not device["name"].strip()
        or not isinstance(process, dict) or type(process.get("pid")) is not int or process["pid"] <= 0
        or process.get("owner_identity_present") is not True
        or not isinstance(nvml, dict) or type(nvml.get("index")) is not int
        or nvml.get("index") != device["index"]
        or not isinstance(nvml.get("uuid"), str) or not nvml["uuid"].strip()
        or not isinstance(nvml.get("name"), str) or not nvml["name"].strip()
        or not isinstance(apps, list) or not apps
    ):
        raise ValueError("GPU PID/UUID/CUDA identity evidence is incomplete")
    if schema_version == RECEIPT_SCHEMA_V2:
        creation_filetime = _strict_filetime(process.get("creation_filetime"))
        if creation_filetime is None or process.get("process_alive") is not True:
            raise ValueError("GPU process creation identity evidence is incomplete")
        if not isinstance(process_identity_pin, list) or not any(
            item.get("pid") == process.get("pid")
            and item.get("creation_filetime") == creation_filetime
            and item.get("process_alive") is True
            for item in process_identity_pin
        ):
            raise ValueError("GPU process identity does not match the pinned listener")
    total = _number(nvml.get("memory_total_mib"))
    raw_utilization = nvml.get("utilization_percent")
    if _numeric_is_nonfinite(raw_utilization) or isinstance(raw_utilization, bool):
        raise ValueError("GPU utilization evidence is invalid")
    utilization = _number(nvml.get("utilization_percent"))
    if utilization is not None and (utilization < 0 or utilization > 100):
        raise ValueError("GPU utilization evidence is out of range")
    if total is None or total <= 0 or (require_active_utilization and (utilization is None or utilization <= 0)):
        raise ValueError("GPU total memory or active utilization evidence is invalid")
    for key in ("memory_used_mib", "memory_free_mib"):
        if _numeric_is_nonfinite(nvml.get(key)):
            raise ValueError("GPU memory evidence is non-finite")
        value = _number(nvml.get(key))
        if value is not None and value < 0:
            raise ValueError("GPU memory evidence is invalid")
    app_pids = set()
    for app in apps:
        if (
            not isinstance(app, dict) or type(app.get("pid")) is not int or app["pid"] <= 0
            or type(app.get("gpu_index")) is not int or app["gpu_index"] != nvml["index"]
            or app.get("gpu_uuid") != nvml["uuid"]
        ):
            raise ValueError("GPU compute-app PID/UUID evidence is inconsistent")
        used = _number(app.get("used_gpu_memory_mib"))
        if _numeric_is_nonfinite(app.get("used_gpu_memory_mib")):
            raise ValueError("GPU compute-app memory evidence is non-finite")
        if used is not None and used <= 0:
            raise ValueError("GPU compute-app memory evidence is inactive")
        app_pids.add(app["pid"])
    if process["pid"] not in app_pids:
        raise ValueError("GPU process identity is not the active compute app")


def _execution_markers_and_gpu_proof(receipt):
    schema_version = _receipt_schema_version(receipt)
    if receipt.get("state") != "terminal" or receipt.get("gpu_proof") != "VERIFIED" or receipt.get("actual_gpu") is not True:
        raise ValueError("GPU proof is not VERIFIED")
    process_identity_pin = _validated_process_identity_pin(receipt.get("process_identity_pin")) if schema_version == RECEIPT_SCHEMA_V2 else None
    observer_flags = [
        value for key, value in receipt.items()
        if key in {"observer_stopped", "background_observer_stopped"}
    ]
    if not observer_flags or any(value is not True for value in observer_flags):
        raise ValueError("GPU observer did not stop cleanly")
    gpu_evidence = receipt.get("gpu_evidence")
    if not isinstance(gpu_evidence, dict):
        raise TypeError("GPU evidence is missing")
    accepted = gpu_evidence.get("accepted")
    terminal = gpu_evidence.get("terminal")
    if not isinstance(accepted, dict) or accepted.get("status") != "VERIFIED" or not isinstance(terminal, dict) or terminal.get("status") != "VERIFIED":
        raise ValueError("GPU boundary evidence is incomplete")
    start = receipt.get("history_execution_start_at_ns")
    success = receipt.get("history_execution_success_at_ns")
    accepted_at = receipt.get("accepted_at_ns")
    terminal_at = receipt.get("terminal_observed_at_ns")
    if any(type(value) is not int or value <= 0 for value in (accepted_at, start, success, terminal_at)) or not accepted_at <= start <= success <= terminal_at:
        raise ValueError("history execution markers are missing or out of order")
    if (
        accepted.get("synthetic") is True or terminal.get("synthetic") is True
        or type(accepted.get("observed_at_ns")) is not int or accepted.get("observed_at_ns") <= 0
        or type(terminal.get("observed_at_ns")) is not int or terminal.get("observed_at_ns") <= 0
        or not accepted_at <= accepted["observed_at_ns"] <= terminal_at
        or not success <= terminal["observed_at_ns"] <= terminal_at
    ):
        raise ValueError("GPU boundary samples are outside the execution window")
    _assert_gpu_observation(
        accepted,
        require_active_utilization=False,
        schema_version=schema_version,
        process_identity_pin=process_identity_pin,
    )
    _assert_gpu_observation(
        terminal,
        require_active_utilization=False,
        schema_version=schema_version,
        process_identity_pin=process_identity_pin,
    )
    samples = [
        value for key, value in gpu_evidence.items() if str(key).startswith("inrun-") and isinstance(value, dict)
    ] + [value for value in receipt.get("background_gpu_samples", ()) if isinstance(value, dict)]
    verified_samples = [value for value in samples if value.get("status") == "VERIFIED"]
    malformed_verified_samples = [
        value for value in verified_samples
        if type(value.get("observed_at_ns")) is not int or value.get("observed_at_ns") <= 0
    ]
    in_window_samples = [
        value for value in verified_samples
        if type(value.get("observed_at_ns")) is int
        and value.get("observed_at_ns") > 0
        and start <= value["observed_at_ns"] <= success
    ]
    if malformed_verified_samples or not in_window_samples or not all(
        value.get("synthetic") is not True
        and type(value.get("observed_at_ns")) is int and value.get("observed_at_ns") > 0
        and start <= value["observed_at_ns"] <= success
        for value in in_window_samples
    ):
        raise ValueError("GPU execution-window samples are incomplete")
    for sample in in_window_samples:
        _assert_gpu_observation(
            sample,
            schema_version=schema_version,
            process_identity_pin=process_identity_pin,
        )


def _cpu_assembly_proof(receipt):
    if (
        receipt.get("state") != "terminal"
        or receipt.get("cpu_artifact_proof") != "PASS"
        or receipt.get("gpu_proof") != "UNVERIFIED"
        or receipt.get("actual_gpu") is not False
    ):
        raise ValueError("CPU assembly artifact proof is missing")
    observer_flags = [
        value for key, value in receipt.items()
        if key in {"observer_stopped", "background_observer_stopped"}
    ]
    if not observer_flags or any(value is not True for value in observer_flags):
        raise ValueError("assembly observer did not stop cleanly")


def _resolve_refmod_file(runtime, logical_name, expected_sha256):
    root_value = runtime.get("refmod_root") if isinstance(runtime, dict) else None
    if not isinstance(root_value, str):
        raise TypeError("RefMod runtime root is missing")
    root = Path(root_value).resolve(strict=True)
    path = (root / (logical_name + ".safetensors")).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("RefMod artifact is missing")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected_sha256:
        raise ValueError("RefMod artifact checksum does not match receipt")
    return path


def _refmod_artifact_proof(receipt, graph, runtime):
    proof = receipt.get("refmod_artifact_proof")
    if not isinstance(proof, dict) or proof.get("status") != "PASS" or not re.fullmatch(r"[0-9a-f]{64}", str(proof.get("sha256") or "")):
        raise ValueError("RefMod artifact proof is missing")
    extract = graph.get("extract") if isinstance(graph, dict) else None
    name = extract.get("inputs", {}).get("name") if isinstance(extract, dict) else None
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", name):
        raise ValueError("RefMod logical name is invalid")
    if proof.get("logical_name") not in {name, "studio/" + name}:
        raise ValueError("RefMod logical name does not match graph")
    path = _resolve_refmod_file(runtime, "studio/" + name, proof["sha256"])
    if proof.get("runtime_file_name") and Path(str(proof["runtime_file_name"])).name != path.name:
        raise ValueError("RefMod artifact filename does not match")
    classes = {node.get("class_type") for node in graph.values() if isinstance(node, dict)}
    if classes != {"LoadImage", "VAELoader", "MiniMaxH3RefModExtract"}:
        raise ValueError("RefMod graph must be VAE-only extract topology")
    mode = {"Full Reference": "encode", "Compressed Reference": "training"}.get(
        graph.get("extract", {}).get("inputs", {}).get("mode")
    )
    if mode is None:
        raise ValueError("RefMod extraction mode is invalid")
    with path.open("rb") as stream:
        raw_size = stream.read(8)
        if len(raw_size) != 8:
            raise ValueError("RefMod safetensors header is missing")
        header_size = struct.unpack("<Q", raw_size)[0]
        if not 2 <= header_size <= 1024 * 1024 or 8 + header_size >= path.stat().st_size:
            raise ValueError("RefMod safetensors header size is invalid")
        header = json.loads(stream.read(header_size))
    metadata_raw = header.get("__metadata__", {}).get("refmod_meta") if isinstance(header, dict) and isinstance(header.get("__metadata__"), dict) else None
    metadata = json.loads(metadata_raw) if isinstance(metadata_raw, str) else None
    if not isinstance(metadata, dict) or metadata.get("name") != name or metadata.get("kind") != "image" or metadata.get("mode") != mode:
        raise ValueError("RefMod metadata identity is invalid")
    if not any(key != "__metadata__" for key in header):
        raise ValueError("RefMod tensor payload is missing")
    return {"name": name, "sha256": proof["sha256"], "byte_size": path.stat().st_size}


def _validate_receipt(receipt, graph, *, kind, spec, frames, runtime, evidence_dir, expected_stem=None):
    _receipt_schema_version(receipt)
    if not _prompt_id(receipt.get("prompt_id")):
        raise ValueError(f"{kind}: receipt prompt_id is invalid")
    expected_output_kind = "refmod" if kind == "refmod_creation" else "video"
    expected_gpu_proof = kind != "assembly"
    if (
        not isinstance(receipt.get("stem"), str)
        or (expected_stem is not None and receipt.get("stem") != expected_stem)
        or receipt.get("output_kind") != expected_output_kind
        or receipt.get("fake_offline") is not False
        or receipt.get("requires_gpu_proof") is not expected_gpu_proof
    ):
        raise ValueError(f"{kind}: driver receipt wire identity does not match the provision contract")
    graph_hash = digest(graph)
    if receipt.get("graph_hash") != graph_hash:
        raise ValueError(f"{kind}: receipt graph hash does not match graph")
    if receipt.get("observer_stopped", receipt.get("background_observer_stopped")) is not True and receipt.get("background_observer_stopped") is not True:
        raise ValueError(f"{kind}: observer stop evidence is missing")
    if kind == "assembly":
        _cpu_assembly_proof(receipt)
        media = _strict_ffprobe(receipt, width=spec["width"], height=spec["height"], frames=frames)
    elif kind == "refmod_creation":
        _execution_markers_and_gpu_proof(receipt)
        media = None
    else:
        _execution_markers_and_gpu_proof(receipt)
        media = _strict_ffprobe(receipt, width=spec["width"], height=spec["height"], frames=frames)
    if media is not None:
        observation = receipt["output_observation"]
        filename = observation.get("file")
        if not isinstance(filename, str) or Path(filename).name != filename or Path(filename).suffix.lower() not in {".mp4", ".webm"}:
            raise ValueError(f"{kind}: output file reference is unsafe")
        output_path = evidence_dir / filename
        if not output_path.is_file() or sha256(output_path) != observation["sha256"]:
            raise ValueError(f"{kind}: output bytes do not match ffprobe receipt")
        actual_ffprobe = _probe_media_file(output_path)
        actual_media = _strict_ffprobe(
            {"video_output_proof": "PASS", "output_observation": {"sha256": observation["sha256"], "ffprobe": actual_ffprobe}},
            width=spec["width"], height=spec["height"], frames=frames,
        )
        if actual_media != media:
            raise ValueError(f"{kind}: actual ffprobe does not match the receipt contract")
    artifact = _refmod_artifact_proof(receipt, graph, runtime) if kind == "refmod_creation" else None
    return {"graph_hash": graph_hash, "media": media, "artifact": artifact}


def _media_frame_count(spec, kind):
    frame_lengths = spec.get("frame_lengths") if isinstance(spec, dict) else None
    if not isinstance(frame_lengths, dict) or kind not in frame_lengths:
        raise ValueError(f"{kind}: stage media frame contract is missing")
    frames = frame_lengths[kind]
    if type(frames) is not int or frames <= 0:
        raise ValueError(f"{kind}: stage media frame contract is invalid")
    return frames


def _validate_refmod_bindings(refmod_graph, consumers):
    extract = refmod_graph.get("extract") if isinstance(refmod_graph, dict) else None
    extract_inputs = extract.get("inputs") if isinstance(extract, dict) else None
    refmod_name = extract_inputs.get("name") if isinstance(extract_inputs, dict) else None
    if not isinstance(refmod_name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", refmod_name):
        raise ValueError("RefMod extraction logical name is invalid")
    logical = "studio/" + refmod_name
    for consumer_kind, consumer_graph in consumers:
        refmods = consumer_graph.get("refmods") if isinstance(consumer_graph, dict) else None
        actual_logical = refmods.get("inputs", {}).get("mod_1") if isinstance(refmods, dict) else None
        if actual_logical != logical:
            raise ValueError(f"{consumer_kind} graph RefMod logical name does not match extraction")
    return logical


def _profile_refmod_artifacts(model_pins, previous, profile_id, reference, checksum):
    """Build profile-scoped RefMod pins while retaining legacy global files."""
    model_files = model_pins["artifact_files"]
    model_artifacts = model_pins["artifacts"]
    previous_files = previous.get("artifact_files", {}) if isinstance(previous, dict) else {}
    if not isinstance(previous_files, dict):
        previous_files = {}
    artifacts = {key: value for key, value in model_artifacts.items() if key != LEGACY_REFMOD_ARTIFACT_ID}
    files = {key: value for key, value in model_files.items() if key != LEGACY_REFMOD_ARTIFACT_ID}
    refmod_artifact_id = f"{profile_id}_refmod"
    artifacts[refmod_artifact_id] = checksum
    files[refmod_artifact_id] = str(reference)
    artifact_files = {**previous_files, **files}
    if LEGACY_REFMOD_ARTIFACT_ID not in previous_files and LEGACY_REFMOD_ARTIFACT_ID in model_files:
        artifact_files[LEGACY_REFMOD_ARTIFACT_ID] = model_files[LEGACY_REFMOD_ARTIFACT_ID]
    return artifacts, artifact_files, refmod_artifact_id


def _validate_stage_args(purpose, profile_id, frames):
    spec = STAGE_SPECS.get(purpose)
    if spec is None or profile_id != spec["profile_id"]:
        raise ValueError("purposeとstage固有Profile IDが一致しません")
    if not isinstance(frames, list) or any(type(value) is not int or value <= 0 for value in frames):
        raise ValueError("framesが不正です")
    expected_frames = 56 if purpose == "validation" else 124
    if frames != [expected_frames]:
        raise ValueError("C07 stageのframe lengthが固定pinと一致しません")
    return spec


async def provision(args):
    spec = _validate_stage_args(args.purpose, args.profile_id, args.frames)
    if not args.frames or any(type(value) is not int or value <= 0 for value in args.frames):
        raise ValueError("framesが不正です")
    if args.evidence_dir.joinpath(f"provision-{args.profile_id}.json").exists():
        raise ValueError("同じevidenceのprovision receiptを上書きできません")
    config = json.loads((ROOT / "runtime/generation-studio/config.json").read_text(encoding="utf-8-sig"))
    db = config["database"]
    database_url = f"postgresql+asyncpg://{db['user']}:{quote(db['password'], safe='')}@{db['host']}:{db['port']}/{db['name']}"
    config_path = ROOT / "runtime/generation-studio/h3-production.json"
    if os.environ.get("GENERATION_STUDIO_H3_PRODUCTION_CONFIG"):
        config_path = Path(os.environ["GENERATION_STUDIO_H3_PRODUCTION_CONFIG"])
    comfy = Path(args.comfy_root).resolve(strict=True)
    previous = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    model_pins = json.loads((args.evidence_dir / "model-pins.json").read_text(encoding="utf-8"))
    adapter = HttpComfyAdapter("http://127.0.0.1:8188", timeout=30)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=30) as api:
        auth = await api.post("/api/v1/auth/session", json={"schema_version": "1.0", "grant_type": "bootstrap_token", "bootstrap_token": config["bootstrap_token"]})
        auth.raise_for_status()
        session = auth.json()["session"]
    scope = ScopeContext(principal_id=session["principal_id"], session_id=session["session_id"],
        workspace_id=session["workspace_id"], project_id=session["project_id"], role=MembershipRole(session["role"]))
    info = (await adapter._request("GET", "/object_info")).json()
    templates = build_graphs(info, **{key + "_name": Path(model_pins["artifact_files"][symbol]).name
        for key, symbol in (("model", "h3_model"), ("text_encoder", "text_encoder"),
                            ("video_vae", "video_vae"), ("audio_vae", "audio_vae"))})
    stems = {"generation": args.generation, "assembly": args.assembly, "refmod_creation": args.refmod}
    scene_stem = args.scene_one or spec["scene_one"]
    graphs = {}; receipts = {}
    stage_checks = {}
    for kind, stem in stems.items():
        graphs[kind] = json.loads((args.evidence_dir / f"{stem}-graph.json").read_text(encoding="utf-8"))
        receipts[kind] = json.loads((args.evidence_dir / f"{stem}-receipt.json").read_text(encoding="utf-8"))
        history = await adapter.history(receipts[kind]["prompt_id"])
        _history_success(history, digest(graphs[kind]))
        receipt_frames = _media_frame_count(spec, kind) if kind != "refmod_creation" else _media_frame_count(spec, "scene_one")
        stage_checks[kind] = {"history": history, "receipt": _validate_receipt(receipts[kind], graphs[kind], kind=kind, spec=spec, frames=receipt_frames, runtime=previous, evidence_dir=args.evidence_dir, expected_stem=stem)}
    scene_graph_path = args.evidence_dir / f"{scene_stem}-graph.json"
    scene_receipt_path = args.evidence_dir / f"{scene_stem}-receipt.json"
    if not scene_graph_path.is_file() or not scene_receipt_path.is_file():
        raise ValueError("scene 1のGPU receipt/graphがありません")
    scene_graph = json.loads(scene_graph_path.read_text(encoding="utf-8"))
    scene_receipt = json.loads(scene_receipt_path.read_text(encoding="utf-8"))
    scene_history = await adapter.history(scene_receipt.get("prompt_id"))
    _history_success(scene_history, digest(scene_graph))
    stage_checks["scene_one"] = {"history": scene_history, "receipt": _validate_receipt(scene_receipt, scene_graph, kind="scene_one", spec=spec, frames=_media_frame_count(spec, "scene_one"), runtime=previous, evidence_dir=args.evidence_dir, expected_stem=scene_stem)}
    # The RefMod file is checked before any Registry/config mutation.  Every
    # consumer graph must bind the exact logical name emitted by RefMod extract.
    logical = _validate_refmod_bindings(
        graphs["refmod_creation"],
        (("generation", graphs["generation"]), ("scene_one", scene_graph)),
    )
    if not isinstance(previous, dict) or not isinstance(previous.get("refmod_root"), str):
        raise ValueError("Configure the external refmod_root before provisioning H3")
    refmod_runtime = previous
    refmod_sha256 = str(stage_checks["refmod_creation"]["receipt"]["artifact"]["sha256"])
    reference = _resolve_refmod_file(refmod_runtime, logical, refmod_sha256)
    artifacts, artifact_files, _refmod_artifact_id = _profile_refmod_artifacts(
        model_pins, previous, args.profile_id, reference, refmod_sha256,
    )
    engine = create_async_engine(database_url)
    registry = PostgresWorkflowRegistry(async_sessionmaker(engine, expire_on_commit=False))
    versions = {}
    try:
        for kind, graph in graphs.items():
            graph_hash = digest(graph)
            payload = {"name": f"H3 0.7 {args.purpose} {kind}", "api_graph": graph,
                "description": "実GPU成功graph。入力はStudioが安全なbindingで固定します。"}
            versions[kind] = await registry.create_definition(scope, payload,
                idempotency_key=f"h3v07-{args.profile_id}-{kind}-{graph_hash[:16]}")
            print(f"Registry登録: {kind}", flush=True)
        bindings = {}
        for kind, template in templates.items():
            pin = template.pin(versions[kind]["workflow_version_id"])
            bindings[kind] = pin.model_copy(update={"compiled_graph_hash": digest(graphs[kind])})
        profile = Profile(profile_id=args.profile_id, title=args.title, purpose=args.purpose,
            workspace_id=scope.workspace_id, project_id=scope.project_id, adapter_revision="context-loop/0.7",
            repositories=PINS, artifacts=artifacts, object_info_hash=schema_hash(info, schema_nodes(templates)),
            schema_nodes=schema_nodes(templates), **bindings, frame_lengths=args.frames,
            max_frames=max(args.frames), evidence_id=f"h3-v07-{args.profile_id}-gpu")
        runtime = {**previous, "repository_roots": {"comfyui": str(comfy),
            **{key: str(comfy / "custom_nodes" / name) for key, name in (
                ("context_loop", "ComfyUI-MiniMaxH3-Context-Loop"), ("refmod", "ComfyUI-MiniMaxH3Mod"),
                ("motion_context", "ComfyUI-H3-Motion-Context-MultiRef"))}},
            "artifact_files": artifact_files,
            "refmod_root": refmod_runtime["refmod_root"],
            "profiles": [p for p in previous.get("profiles", []) if p["profile_id"] != args.profile_id] + [profile.model_dump(mode="json")]}
        runtime_profiles = RuntimeProfiles(runtime)
        await runtime_profiles.verify(profile, adapter)
        for kind, version in versions.items():
            evidence = {"prompt_id": receipts[kind]["prompt_id"], "source_hash": version["compiled_graph_hash"],
                "compiled_graph_hash": version["compiled_graph_hash"]}
            if kind == "refmod_creation":
                name = graphs[kind]["extract"]["inputs"]["name"]
                refmod_sha256 = str(stage_checks[kind]["receipt"]["artifact"]["sha256"])
                resolved = runtime_profiles.resolve_refmod("studio/" + name, refmod_sha256)
                evidence["runtime_artifact"] = {"kind": "h3_refmod", "profile_id": args.profile_id, "sha256": resolved["sha256"]}
            verified = await registry.verify(scope, version["workflow_version_id"], evidence, adapter=adapter,
                idempotency_key=f"h3verify-{args.profile_id}-{kind}-{digest(evidence)[:16]}", _runtime_profiles=runtime_profiles)
            if verified.get("verification") != "verified" or verified.get("active") is not True:
                raise ValueError(f"{kind}: Registry verify did not activate a verified version")
        # Only after every stage has passed the strict gates may the target
        # profile/config and tracked API-format graph files be updated.
        write_json(config_path, runtime)
        for kind, version in versions.items():
            write_json(ROOT / "workflows" / f"h3-production-v07-{args.purpose}-{kind}_api.json", graphs[kind])
            print(f"実GPU再照合・activate: {kind}", flush=True)
        write_json(args.evidence_dir / f"provision-{args.profile_id}.json", {
            "profile": profile.public(), "workflows": {k: {field: v[field] for field in (
                "workflow_version_id", "compiled_graph_hash", "definition_hash")} for k, v in versions.items()},
            "prompt_ids": {k: v["prompt_id"] for k, v in receipts.items()}, "scene_one_prompt_id": scene_receipt["prompt_id"],
            "stage_checks": {k: {"history_status": str(v["history"].get("status", {}).get("status_str", "")), "graph_hash": v["receipt"]["graph_hash"]} for k, v in stage_checks.items()},
            "verified": True})
    finally:
        await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--comfy-root", default=r"D:\tool\ComfyUI_windows_portable\ComfyUI")
    parser.add_argument("--profile-id", default="h3-v07-validation")
    parser.add_argument("--title", default="H3 RefMod 検証用 256px / 56f")
    parser.add_argument("--purpose", choices=("validation", "production"), default="validation")
    parser.add_argument("--frames", type=int, nargs="+", default=[56])
    parser.add_argument("--generation", default="context56-2delivery")
    parser.add_argument("--assembly", default="context56-assembly")
    parser.add_argument("--refmod", default="extract-validated")
    parser.add_argument("--scene-one", default=None, help="Scene 1 GPU receipt stem; stage default is used when omitted")
    asyncio.run(provision(parser.parse_args()))
