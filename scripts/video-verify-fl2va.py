"""FL2VA検証オペレーター。

既定動作は読み取り専用preflightです。ComfyUIへのsubmit、入力upload、Registry
書込み、プロセス停止は行いません。GPU submitを行うのは明示的な ``--execute``
だけで、History・output bytes・ffprobe・graph/model pinが一致した場合だけruntime
receiptを出力します。operator候補receiptはproduction Registry昇格の証明ではありません。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "packages") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "packages"))

from generation_studio.video_mode_evidence import (
    FL2VA_MODE,
    VideoModeEvidenceError,
    verify_fl2va_operator_evidence,
    verify_fl2va_registry_evidence,
)

DEFAULT_CONFIG = REPO_ROOT / "runtime" / "generation-studio" / "config.json"
DEFAULT_WORK_ROOT = REPO_ROOT / ".runtime" / "video-verify-fl2va"
DEFAULT_RECEIPT_NAME = "fl2va-verification.json"
REQUIRED_NODE_CLASSES = frozenset(
    {"MiniMaxH3ImageToVideo", "LoadImage", "DaSiWa_EnhancedVideoCombine"}
)
SUCCESS_STATUSES = frozenset({"success", "succeeded", "completed"})


class PreflightBlocked(RuntimeError):
    """安全に報告できるpreflight阻害条件。"""


@dataclass(frozen=True)
class PreflightResult:
    status: str
    result: str
    checks: tuple[dict[str, Any], ...] = ()
    blockers: tuple[str, ...] = ()

    def payload(self) -> dict[str, Any]:
        return {
            "schema_version": "fl2va-preflight.v1",
            "status": self.status,
            "result": self.result,
            "checks": list(self.checks),
            "blockers": list(self.blockers),
            "secret_free": True,
        }


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreflightBlocked(f"JSON入力を読めません（{type(exc).__name__}）") from exc
    if not isinstance(value, dict):
        raise PreflightBlocked("JSON入力がobjectではありません")
    return value


def _graph_hash(graph: Mapping[str, Any]) -> str:
    """Calculate the same canonical API graph hash used by WorkflowVersion."""

    canonical = json.dumps(dict(graph), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _graph_model_filenames(graph: Mapping[str, Any]) -> tuple[str, ...]:
    names: list[str] = []
    for node in graph.values():
        if not isinstance(node, Mapping) or "unetloader" not in str(node.get("class_type", "")).lower():
            continue
        inputs = node.get("inputs") if isinstance(node.get("inputs"), Mapping) else {}
        value = next((inputs.get(key) for key in ("unet_name", "model_name", "checkpoint_name") if inputs.get(key)), None)
        if isinstance(value, str) and value.strip() and "/" not in value and "\\" not in value and ".." not in value:
            names.append(value.strip())
    return tuple(dict.fromkeys(names))


def _live_unet_names(object_info: Any) -> set[str]:
    names: set[str] = set()
    if not isinstance(object_info, Mapping):
        return names
    for class_name, class_info in object_info.items():
        if "unetloader" not in str(class_name).lower() or not isinstance(class_info, Mapping):
            continue
        input_info = class_info.get("input") if isinstance(class_info.get("input"), Mapping) else {}
        required = input_info.get("required") if isinstance(input_info.get("required"), Mapping) else {}
        for key in ("unet_name", "model_name", "checkpoint_name"):
            values = required.get(key)
            if isinstance(values, (list, tuple)):
                values = values[0] if values and isinstance(values[0], (list, tuple)) else values
            if isinstance(values, (list, tuple)):
                names.update(str(item) for item in values if isinstance(item, str))
    return names


def _comfy_install_root(root: Path) -> Path:
    resolved = root.resolve()
    return resolved if resolved.name.casefold() == "comfyui" else resolved / "ComfyUI"


def _model_search_roots(config: Mapping[str, Any], comfy_root: Path) -> tuple[Path, ...]:
    install = _comfy_install_root(comfy_root)
    roots: list[Path] = []
    # Reuse Workbench's H3-specific Comfy search order so Cold_E model roots
    # are considered exactly as the worker sees them; do not assume D: Hot.
    try:
        from generation_studio.comfy import resolve_h3_diffusion_model_roots

        runtime_env = dict(os.environ)
        runtime_env["GENERATION_STUDIO_COMFY_ROOT"] = str(comfy_root)
        runtime_env["COMFYUI_PORTABLE_ROOT"] = str(comfy_root)
        roots.extend(resolve_h3_diffusion_model_roots(environ=runtime_env))
    except (ImportError, OSError, TypeError, ValueError):
        pass
    roots.extend((install / "models" / "diffusion_models", install / "models" / "unet"))
    for key in ("model_root", "comfy_model_root"):
        value = config.get(key)
        if isinstance(value, str) and value.strip():
            roots.extend((Path(value) / "diffusion_models", Path(value) / "unet"))
    extra_paths = install / "extra_model_paths.yaml"
    if extra_paths.is_file():
        base_path: Path | None = None
        try:
            for raw_line in extra_paths.read_text(encoding="utf-8-sig").splitlines():
                line = raw_line.strip()
                if line.startswith("base_path:"):
                    raw_value = line.split(":", 1)[1].strip().strip("'\"")
                    base_path = Path(raw_value) if raw_value else None
                elif line.startswith("diffusion_models:") and base_path is not None:
                    raw_value = line.split(":", 1)[1].strip().strip("'\"")
                    if raw_value:
                        roots.append(base_path / raw_value)
        except (OSError, UnicodeError):
            pass
    return tuple(dict.fromkeys(root.resolve() for root in roots))


def _find_model_file(config: Mapping[str, Any], comfy_root: Path, filename: str) -> Path | None:
    for root in _model_search_roots(config, comfy_root):
        candidate = root / filename
        if candidate.is_file():
            return candidate
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validation_output_dir(comfy_root: Path) -> Path:
    """Return the only permitted runtime validation output directory."""

    return _comfy_install_root(comfy_root) / "output" / "codex_validation"


def _http_json(base_url: str, path: str, *, timeout: float = 15.0) -> tuple[int, Any]:
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except HTTPError as exc:
        return int(exc.code), None
    except (OSError, URLError, TimeoutError):
        return 0, None
    try:
        return int(response.status), json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return int(response.status), None


def _http_bytes(base_url: str, path: str, *, timeout: float = 120.0) -> tuple[int, bytes]:
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        headers={"Accept": "video/*,application/octet-stream"},
        method="GET",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return int(response.status), response.read()
    except HTTPError as exc:
        return int(exc.code), b""
    except (OSError, URLError, TimeoutError):
        return 0, b""


def _http_post_bytes(base_url: str, path: str, body: bytes, *, content_type: str, timeout: float = 120.0) -> tuple[int, Any]:
    request = Request(
        f"{base_url.rstrip('/')}{path}",
        data=body,
        headers={"Accept": "application/json", "Content-Type": content_type},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except HTTPError as exc:
        return int(exc.code), None
    except (OSError, URLError, TimeoutError):
        return 0, None
    try:
        return int(response.status), json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return int(response.status), None


def _png_gray(width: int, height: int, *, value: int) -> bytes:
    """Create a tiny deterministic neutral RGB PNG without image libraries."""

    width = max(1, min(int(width), 256))
    height = max(1, min(int(height), 256))
    value = max(0, min(int(value), 255))
    rows = [b"\x00" + bytes((value, value, value)) * width for _ in range(height)]

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"".join(rows), level=9))
        + chunk(b"IEND", b"")
    )


def _neutral_frames(work_root: Path, *, width: int = 64, height: int = 64) -> tuple[Path, Path, dict[str, str]]:
    work_root = work_root.resolve()
    if not work_root.is_relative_to((REPO_ROOT / ".runtime").resolve()):
        raise PreflightBlocked("neutral frame作業領域が.local外です")
    work_root.mkdir(parents=True, exist_ok=True)
    first = work_root / "first_frame.png"
    last = work_root / "last_frame.png"
    first_bytes = _png_gray(width, height, value=128)
    last_bytes = _png_gray(width, height, value=136)
    first.write_bytes(first_bytes)
    last.write_bytes(last_bytes)
    return first, last, {
        "first_frame": hashlib.sha256(first_bytes).hexdigest(),
        "last_frame": hashlib.sha256(last_bytes).hexdigest(),
    }


def _gpu_probe() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "reason": "nvidia-smiを利用できません"}
    try:
        result = subprocess.run(
            [executable, "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {"available": False, "reason": "GPU在席確認に失敗しました"}
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if result.returncode != 0 or not rows:
        return {"available": False, "reason": "GPU在席情報が空です"}
    # Only expose counts and numeric capacity; no driver diagnostics are
    # copied into a durable receipt.
    parsed: list[dict[str, Any]] = []
    for row in rows:
        fields = [item.strip() for item in row.split(",")]
        if len(fields) != 4:
            continue
        try:
            parsed.append({"index": int(fields[0]), "memory_total_mb": int(fields[2]), "memory_free_mb": int(fields[3])})
        except ValueError:
            continue
    if not parsed:
        return {"available": False, "reason": "GPU在席情報の形式が不正です"}
    return {"available": True, "device_count": len(parsed), "devices": parsed}


def _object_info_check(object_info: Any, *, expected_model_filename: str | None = None) -> tuple[bool, list[str]]:
    if not isinstance(object_info, dict):
        return False, sorted(REQUIRED_NODE_CLASSES)
    missing = sorted(name for name in REQUIRED_NODE_CLASSES if name not in object_info)
    has_fl2va_model = "fl2va" in json.dumps(object_info, ensure_ascii=False).lower()
    if not has_fl2va_model:
        missing.append("FL2VA model enum")
    if expected_model_filename and expected_model_filename not in _live_unet_names(object_info):
        missing.append("選択FL2VA model enum")
    return not missing, missing


def _bundle_model_filename(bundle: Mapping[str, Any]) -> str | None:
    evidence = bundle.get("evidence") if isinstance(bundle.get("evidence"), Mapping) else {}
    selector = bundle.get("selector") if isinstance(bundle.get("selector"), Mapping) else {}
    selector_evidence = selector.get("evidence") if isinstance(selector.get("evidence"), Mapping) else {}
    merged = {**dict(selector_evidence), **dict(evidence)}
    raw = merged.get("model_filename") or merged.get("model_file") or merged.get("unet_filename")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    model = merged.get("model_pin") or merged.get("model")
    if isinstance(model, Mapping):
        value = model.get("filename") or model.get("model_filename") or model.get("model_file") or model.get("unet_filename")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _bundle_evidence_value(bundle: Mapping[str, Any], *keys: str) -> Any:
    evidence = bundle.get("evidence") if isinstance(bundle.get("evidence"), Mapping) else {}
    selector = bundle.get("selector") if isinstance(bundle.get("selector"), Mapping) else {}
    selector_evidence = selector.get("evidence") if isinstance(selector.get("evidence"), Mapping) else {}
    merged = {**dict(selector_evidence), **dict(evidence)}
    for key in keys:
        if merged.get(key) is not None:
            return merged[key]
    return None


def _queue_busy(queue: Any) -> bool:
    if not isinstance(queue, dict):
        return True
    running = queue.get("queue_running") or queue.get("running") or []
    pending = queue.get("queue_pending") or queue.get("pending") or []
    return bool(running or pending)


def _static_registry_evidence_ok(bundle: Mapping[str, Any]) -> bool:
    """Check immutable pins before a runtime output exists."""

    selector = bundle.get("selector")
    workflow = bundle.get("workflow_version")
    evidence = bundle.get("evidence")
    if not isinstance(selector, Mapping) or not isinstance(workflow, Mapping) or not isinstance(evidence, Mapping):
        return False
    selector_evidence = selector.get("evidence") if isinstance(selector.get("evidence"), Mapping) else {}
    merged = {**dict(selector_evidence), **dict(evidence)}
    bundle_kind = str(bundle.get("bundle_kind") or "production_registry")
    selector_verified = selector.get("verified") is True or (
        bundle_kind == "operator_validation_candidate" and selector.get("verified") is False
    )
    graph_hash = str(merged.get("compiled_graph_hash") or merged.get("compiled_graph_checksum") or "")
    workflow_hash = str(workflow.get("compiled_graph_hash") or "")
    model_checksum = str(merged.get("model_checksum") or merged.get("model_sha256") or "")
    pins = merged.get("node_pins") or merged.get("required_node_pins")
    return (
        selector_verified
        and workflow.get("immutable") is True
        and str(selector.get("workflow_version_id") or "") == str(workflow.get("id") or workflow.get("workflow_version_id") or workflow.get("version_id") or "")
        and str(selector.get("selector_id") or "")
        and graph_hash == workflow_hash
        and len(graph_hash) == 64
        and all(char in "0123456789abcdef" for char in graph_hash)
        and str(selector.get("model_id") or selector.get("generation_model_id") or merged.get("model_id") or "")
        and bool(_bundle_model_filename(bundle))
        and len(model_checksum) == 64
        and all(char in "0123456789abcdef" for char in model_checksum)
        and bool(pins)
        and str(merged.get("mode") or merged.get("h3_mode") or "").upper() == FL2VA_MODE
    )


def preflight(
    *,
    config_path: Path = DEFAULT_CONFIG,
    comfy_url: str | None = None,
    registry_evidence_path: Path | None = None,
) -> PreflightResult:
    """Read runtime inventory and return a sanitized non-submit result."""

    checks: list[dict[str, Any]] = []
    blockers: list[str] = []
    try:
        config = _load_json(config_path)
        checks.append({"name": "runtime_config", "ok": True})
    except PreflightBlocked as exc:
        checks.append({"name": "runtime_config", "ok": False})
        blockers.append(str(exc))
        config = {}

    base_url = str(comfy_url or os.environ.get("GENERATION_STUDIO_COMFY_URL") or config.get("comfy_url") or "http://127.0.0.1:8188")
    status, system = _http_json(base_url, "/system_stats")
    checks.append({"name": "comfy_system_stats", "ok": status == 200 and isinstance(system, dict)})
    if status != 200 or not isinstance(system, dict):
        blockers.append("ComfyUI system_statsを読めません")

    object_status, object_info = _http_json(base_url, "/object_info")
    object_ok, missing_nodes = _object_info_check(object_info)
    checks.append({"name": "comfy_object_info", "ok": object_status == 200 and object_ok, "missing": missing_nodes})
    if object_status != 200 or not object_ok:
        blockers.append("ComfyUIのFL2VA node/model enumが不足しています")

    status, queue = _http_json(base_url, "/queue")
    queue_ok = status == 200 and not _queue_busy(queue)
    checks.append({"name": "comfy_queue_idle", "ok": queue_ok})
    if status != 200:
        blockers.append("ComfyUI queue状態を読めません")
    elif not queue_ok:
        blockers.append("ComfyUI queueがbusyです。job停止は行いません")

    gpu = _gpu_probe()
    checks.append({"name": "gpu_inventory", "ok": bool(gpu.get("available")), "device_count": gpu.get("device_count", 0)})
    if not gpu.get("available"):
        blockers.append("GPU在席情報を確認できません")
    elif not any(int(item.get("memory_free_mb", 0)) >= 20_000 for item in gpu.get("devices", ())):
        blockers.append("FL2VA profileに必要な空きGPU memoryがありません")

    if registry_evidence_path is None:
        blockers.append("authoritative FL2VA registry evidence pathが未指定です")
    else:
        try:
            bundle = _load_json(registry_evidence_path)
            complete = {"selector", "workflow_version", "evidence"}.issubset(bundle)
            evidence_ok = _static_registry_evidence_ok(bundle)
            expected_model_filename = _bundle_model_filename(bundle)
            live_model_ok = expected_model_filename is None or expected_model_filename in _live_unet_names(object_info)
            checks.append({"name": "live_model_pin", "ok": object_status == 200 and live_model_ok})
            if not live_model_ok:
                blockers.append("live ComfyUI model enumに選択FL2VA modelがありません")
            if (
                complete
                and isinstance(bundle.get("selector"), dict)
                and isinstance(bundle.get("workflow_version"), dict)
                and isinstance(bundle.get("evidence"), dict)
                and {"output_sha256", "output_metadata", "input_sha256"}.issubset(bundle["evidence"])
            ):
                # A prior complete receipt, when present, is checked here;
                # static registry pins are sufficient before this run has an
                # output checksum to compare.
                try:
                    verify_fl2va_registry_evidence(
                        selector=bundle["selector"],
                        workflow_version=bundle["workflow_version"],
                        evidence=bundle["evidence"],
                    )
                except (VideoModeEvidenceError, TypeError, ValueError, KeyError):
                    evidence_ok = False
            checks.append({"name": "registry_evidence_json", "ok": complete and evidence_ok})
            if not complete:
                blockers.append("registry evidence bundleが不完全です")
            elif not evidence_ok:
                blockers.append("registry evidenceがauthoritative selector/WorkflowVersionと一致しません")
        except PreflightBlocked as exc:
            checks.append({"name": "registry_evidence_json", "ok": False})
            blockers.append(str(exc))

    result = "BLOCKED" if blockers else "NOT_RUN"
    return PreflightResult(status=result, result=result, checks=tuple(checks), blockers=tuple(blockers))


def _multipart_image(filename: str, payload: bytes) -> tuple[bytes, str]:
    boundary = "----codex-fl2va-upload"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
        "Content-Type: image/png\r\n\r\n"
    ).encode("ascii") + payload + f"\r\n--{boundary}--\r\n".encode("ascii")
    return body, f"multipart/form-data; boundary={boundary}"


def _upload_image(base_url: str, path: Path) -> str:
    body, content_type = _multipart_image(path.name, path.read_bytes())
    status, payload = _http_post_bytes(base_url, "/upload/image", body, content_type=content_type)
    if status not in {200, 201} or not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
        raise PreflightBlocked("ComfyUI image uploadに失敗しました")
    return str(payload["name"])


def _bind_graph(graph: Mapping[str, Any], *, first_name: str, last_name: str, seed: int, settings: Mapping[str, Any]) -> dict[str, Any]:
    """Bind only typed FL2VA slots in a server-provided API graph."""

    bound = json.loads(json.dumps(dict(graph), ensure_ascii=False))
    targets = [
        (str(node_id), node)
        for node_id, node in bound.items()
        if isinstance(node, dict) and node.get("class_type") == "MiniMaxH3ImageToVideo"
    ]
    if len(targets) != 1:
        raise PreflightBlocked("pinned graphにnative H3 targetが1つだけありません")
    target_id, target = targets[0]
    target_inputs = dict(target.get("inputs") or {})
    target_inputs.update({key: settings[key] for key in ("width", "height", "length") if key in settings})
    # The immutable native H3 Registry graph may omit optional inputs from its
    # API representation.  The live MiniMaxH3ImageToVideo schema owns both
    # slots as optional, so materialize them only in this applied request graph
    # before binding the two operator-controlled frames.
    target_inputs.setdefault("first_frame", None)
    target_inputs.setdefault("last_frame", None)
    if isinstance(settings.get("prompt"), str) and settings["prompt"].strip():
        target_inputs["prompt"] = settings["prompt"].strip()
    bound[f"__codex_fl2va_first_{target_id}"] = {"class_type": "LoadImage", "inputs": {"image": first_name}}
    bound[f"__codex_fl2va_last_{target_id}"] = {"class_type": "LoadImage", "inputs": {"image": last_name}}
    target_inputs["first_frame"] = [f"__codex_fl2va_first_{target_id}", 0]
    target_inputs["last_frame"] = [f"__codex_fl2va_last_{target_id}", 0]
    target["inputs"] = target_inputs
    noise_nodes = [node for node in bound.values() if isinstance(node, dict) and node.get("class_type") == "RandomNoise"]
    if len(noise_nodes) == 1:
        noise_nodes[0].setdefault("inputs", {})["noise_seed"] = int(seed)
    return bound


def _history_output(payload: Any) -> dict[str, str]:
    if not isinstance(payload, dict):
        raise PreflightBlocked("ComfyUI history payloadが不正です")
    outputs = payload.get("outputs")
    if not isinstance(outputs, dict):
        raise PreflightBlocked("ComfyUI historyにoutputがありません")
    for node_id, node in outputs.items():
        if not isinstance(node, dict):
            continue
        for key in ("videos", "video", "gifs"):
            values = node.get(key)
            if isinstance(values, dict):
                values = [values]
            if isinstance(values, list) and values and isinstance(values[0], dict):
                item = values[0]
                filename = str(item.get("filename") or "")
                if not filename or any(token in filename for token in ("/", "\\", "..")):
                    continue
                return {"node_id": str(node_id), "filename": filename, "subfolder": str(item.get("subfolder") or ""), "type": str(item.get("type") or "output")}
    raise PreflightBlocked("ComfyUI historyにvideo outputがありません")


def _probe_video(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise PreflightBlocked("ffprobeがなくoutput metadataを検証できません")
    try:
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,width,height,r_frame_rate,nb_read_frames",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PreflightBlocked("ffprobeに失敗しました") from exc
    if result.returncode != 0:
        raise PreflightBlocked("ffprobeがComfy outputを拒否しました")
    try:
        payload = json.loads(result.stdout)
        stream = payload["streams"][0]
        numerator, denominator = (int(item) for item in str(stream["r_frame_rate"]).split("/", 1))
        fps = numerator / denominator
        duration_ms = round(float(payload["format"]["duration"]) * 1000)
        codec = str(stream["codec_name"]).lower()
        codec = {"hevc": "h265"}.get(codec, codec)
        if codec not in {"h264", "h265", "vp9", "av1", "prores", "webm"}:
            codec = "other"
        return {
            "mime_type": "video/mp4",
            "codec": codec,
            "width": int(stream["width"]),
            "height": int(stream["height"]),
            "frame_count": int(stream["nb_read_frames"]),
            "fps": fps,
            "duration_ms": duration_ms,
        }
    except (KeyError, TypeError, ValueError, ZeroDivisionError, IndexError) as exc:
        raise PreflightBlocked("ffprobe metadataが不完全です") from exc


def _poll_history(base_url: str, prompt_id: str, *, timeout_seconds: float = 1_200.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        status, payload = _http_json(base_url, f"/history/{prompt_id}", timeout=30)
        if status == 200 and isinstance(payload, dict):
            item = payload.get(prompt_id) if prompt_id in payload else payload
            if isinstance(item, dict):
                status_data = item.get("status") if isinstance(item.get("status"), dict) else {}
                name = str(status_data.get("status_str") or status_data.get("status") or "").lower()
                if name in SUCCESS_STATUSES or status_data.get("completed") is True:
                    return item
                if name in {"error", "failed", "canceled", "cancelled"}:
                    raise PreflightBlocked("ComfyUI FL2VA実行が失敗しました")
        time.sleep(2)
    raise PreflightBlocked("ComfyUI FL2VA実行がtimeoutしました")


def execute(
    *,
    base_url: str,
    graph_path: Path,
    registry_evidence_path: Path,
    output_root: Path,
    work_root: Path,
    config: Mapping[str, Any] | None = None,
    seed: int = 7310401,
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Submit one explicit FL2VA smoke and return a verified receipt."""

    settings = dict(
        settings
        or {
            "width": 1344,
            "height": 768,
            "length": 39,
            "fps": 24,
            "duration_ms": 1625,
            "codec": "h264",
            "prompt": "[Shot 1] A neutral studio test scene with soft light and gentle camera motion.",
        }
    )
    bundle = _load_json(registry_evidence_path)
    selector = bundle.get("selector")
    workflow = bundle.get("workflow_version")
    evidence = bundle.get("evidence")
    if not isinstance(selector, dict) or not isinstance(workflow, dict) or not isinstance(evidence, dict):
        raise PreflightBlocked("authoritative FL2VA evidence bundleが不完全です")
    if not _static_registry_evidence_ok(bundle):
        raise PreflightBlocked("authoritative FL2VA registry pinが不完全です")
    graph = _load_json(graph_path)
    source_graph_hash = _graph_hash(graph)
    expected_graph_hash = str(_bundle_evidence_value(bundle, "compiled_graph_hash", "compiled_graph_checksum", "graph_checksum") or "")
    workflow_graph_hash = str(workflow.get("compiled_graph_hash") or "")
    if not expected_graph_hash or source_graph_hash != expected_graph_hash or source_graph_hash != workflow_graph_hash:
        raise PreflightBlocked("原graph hashがWorkflowVersion/registry evidenceと一致しません")
    graph_models = _graph_model_filenames(graph)
    expected_model_filename = _bundle_model_filename(bundle)
    if len(graph_models) != 1 or not expected_model_filename or graph_models[0] != expected_model_filename:
        raise PreflightBlocked("graphのUNETLoader model filenameがregistry pinと一致しません")
    object_status, object_info = _http_json(base_url, "/object_info")
    if object_status != 200 or expected_model_filename not in _live_unet_names(object_info):
        raise PreflightBlocked("live ComfyUI model enumが選択FL2VA modelを含みません")
    model_checksum = str(_bundle_evidence_value(bundle, "model_checksum", "model_sha256") or "")
    comfy_root = Path(output_root)
    model_path = _find_model_file(config or {}, comfy_root, expected_model_filename)
    if model_path is None:
        raise PreflightBlocked("選択FL2VA model fileをruntime model rootで確認できません")
    if _sha256_file(model_path) != model_checksum:
        raise PreflightBlocked("選択FL2VA model file SHAがregistry pinと一致しません")
    first, last, input_sha = _neutral_frames(work_root)
    first_name = _upload_image(base_url, first)
    last_name = _upload_image(base_url, last)
    bound = _bind_graph(graph, first_name=first_name, last_name=last_name, seed=seed, settings=settings)
    applied_graph_hash = _graph_hash(bound)
    status, submitted = _http_post_bytes(
        base_url,
        "/prompt",
        json.dumps({"prompt": bound}, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
        content_type="application/json",
    )
    if status not in {200, 201} or not isinstance(submitted, dict) or not isinstance(submitted.get("prompt_id"), str):
        raise PreflightBlocked("ComfyUI FL2VA prompt submitに失敗しました")
    prompt_id = str(submitted["prompt_id"])
    history = _poll_history(base_url, prompt_id)
    output_ref = _history_output(history)
    query = urlencode(output_ref)
    status, output_bytes = _http_bytes(base_url, f"/view?{query}")
    if status != 200 or not output_bytes:
        raise PreflightBlocked("ComfyUI output ingestに失敗しました")
    validation_dir = _validation_output_dir(output_root).resolve()
    validation_dir.mkdir(parents=True, exist_ok=True)
    output_path = validation_dir / f"fl2va-{prompt_id}.mp4"
    output_path.write_bytes(output_bytes)
    output_metadata = _probe_video(output_path)
    output_sha = hashlib.sha256(output_bytes).hexdigest()
    proof = {
        **evidence,
        "status": "verified",
        "receipt_status": "succeeded",
        "receipt_id": prompt_id,
        "mode": FL2VA_MODE,
        "input_sha256": input_sha,
        "output_sha256": output_sha,
        "output_metadata": output_metadata,
        "gpu_device": evidence.get("gpu_device") or "cuda:0",
        "gpu_profile": evidence.get("gpu_profile") or "fl2va-gpu",
        "model_filename": expected_model_filename,
        "source_graph_hash": source_graph_hash,
        "applied_graph_hash": applied_graph_hash,
        "pinned_settings": dict(settings),
        "seed": int(seed),
    }
    selector_for_check = dict(selector)
    selector_for_check["evidence"] = {**dict(selector.get("evidence") or {}), **proof}
    try:
        bundle_kind = str(bundle.get("bundle_kind") or "production_registry")
        if bundle_kind == "operator_validation_candidate":
            dto = verify_fl2va_operator_evidence(selector=selector_for_check, workflow_version=workflow, raw=proof)
        else:
            dto = verify_fl2va_registry_evidence(selector=selector_for_check, workflow_version=workflow, evidence=proof)
    except (VideoModeEvidenceError, TypeError, ValueError) as exc:
        raise PreflightBlocked(f"FL2VA registry proofが実行と一致しません（{type(exc).__name__}）") from exc
    return {
        "schema_version": "fl2va-runtime-receipt.v1",
        "status": "verified",
        "result": "PASS",
        "mode": FL2VA_MODE,
        "receipt_id": dto.receipt_id,
        "selector_id": dto.selector_id,
        "workflow_version_id": dto.workflow_version_id,
        "compiled_graph_hash": dto.compiled_graph_hash,
        "model_id": dto.model_id,
        "model_filename": dto.model_filename,
        "model_checksum": dto.model_checksum,
        "node_pins": list(dto.node_pins),
        "input_sha256": dict(dto.input_sha256),
        "output_sha256": dto.output_sha256,
        "output_metadata": dto.output_metadata.model_dump(mode="json"),
        "gpu_device": dto.gpu_device,
        "gpu_profile": dto.gpu_profile,
        "seed": int(seed),
        "settings": settings,
        "source_graph_hash": source_graph_hash,
        "applied_graph_hash": applied_graph_hash,
        "pinned_settings": settings,
        "evidence_kind": "operator_runtime_receipt" if str(bundle.get("bundle_kind") or "production_registry") == "operator_validation_candidate" else "production_registry_receipt",
        "production_eligible": str(bundle.get("bundle_kind") or "production_registry") != "operator_validation_candidate",
        "secret_free": True,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="runtime config JSON")
    parser.add_argument("--comfy-url", default=None, help="ComfyUI URL（省略時はruntime config）")
    parser.add_argument("--registry-evidence", type=Path, default=None, help="server pinまたはoperator候補bundle JSON")
    parser.add_argument("--graph", type=Path, default=None, help="WorkflowVersionと同一のAPI graph JSON")
    parser.add_argument("--output-root", type=Path, default=None, help="明示したComfyUI portable root。既定はruntime configのcomfy_root")
    parser.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT, help="neutral frame用の.local作業領域")
    parser.add_argument("--receipt", type=Path, default=None, help="sanitized結果を書き出す任意のreceipt path")
    parser.add_argument("--execute", action="store_true", help="明示的にGPU submitを実行する（通常は指定しない）")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    comfy_url = str(args.comfy_url or os.environ.get("GENERATION_STUDIO_COMFY_URL") or "http://127.0.0.1:8188")
    try:
        runtime_config = _load_json(args.config)
    except PreflightBlocked:
        runtime_config = {}
    output_root = args.output_root or Path(str(runtime_config.get("comfy_root") or REPO_ROOT))
    preflight_result = preflight(
        config_path=args.config,
        comfy_url=comfy_url,
        registry_evidence_path=args.registry_evidence,
    )
    payload: dict[str, Any] = preflight_result.payload()
    if args.execute:
        if preflight_result.blockers:
            payload["execute"] = "preflightで阻害"
        elif args.graph is None or args.registry_evidence is None:
            payload["status"] = "BLOCKED"
            payload["result"] = "BLOCKED"
            payload["blockers"] = ["--executeには--graphと--registry-evidenceが必要です"]
        else:
            try:
                payload = execute(
                    base_url=comfy_url,
                    graph_path=args.graph,
                    registry_evidence_path=args.registry_evidence,
                    output_root=output_root,
                    work_root=args.work_root,
                    config=runtime_config,
                )
            except (PreflightBlocked, OSError, ValueError) as exc:
                payload = {
                    "schema_version": "fl2va-runtime-receipt.v1",
                    "status": "BLOCKED",
                    "result": "BLOCKED",
                    "blockers": [str(exc)],
                    "secret_free": True,
                }
    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.receipt.with_suffix(args.receipt.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.receipt)
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0 if payload.get("result") in {"PASS", "BLOCKED", "NOT_RUN"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
