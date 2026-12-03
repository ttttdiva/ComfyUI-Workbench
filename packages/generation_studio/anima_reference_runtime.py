"""外部Anima runtimeの診断と明示的なモデル配置。ComfyUI本体は更新しない。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

from .anima_reference import (
    ANYTEST_ID, INPAINT_ID, INPAINT_FILENAME, INPAINT_DOWNLOAD_URL,
    INPAINT_SHA256, INPAINT_SIZE, AnimaReferenceError,
    attest_inpaint_reference, inspect_reference,
)

MAX_HEADER = 8 * 1024 * 1024
MAX_OBJECT_INFO = 32 * 1024 * 1024


class RuntimePreparationError(ValueError):
    pass


def file_facts(path: Path) -> dict[str, Any]:
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise RuntimePreparationError("Model file has no safetensors header.")
        header_length = struct.unpack("<Q", prefix)[0]
        if not 2 <= header_length <= MAX_HEADER or header_length > before.st_size - 8:
            raise RuntimePreparationError("Model header size is invalid.")
        header = handle.read(header_length)
        if len(header) != header_length:
            raise RuntimePreparationError("Model header is incomplete.")
        try:
            decoded = json.loads(header)
            metadata = decoded.get("__metadata__", {})
        except (ValueError, AttributeError, UnicodeDecodeError) as exc:
            raise RuntimePreparationError("Model header is not valid JSON.") from exc
        if not isinstance(metadata, dict):
            raise RuntimePreparationError("Model metadata is not an object.")
        digest.update(prefix)
        digest.update(header)
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise RuntimePreparationError("Model changed while being verified.")
    return {
        "sha256": digest.hexdigest(), "bytes": after.st_size,
        "cond_in_channels": metadata.get("lllite.cond_in_channels"),
        "inpaint_masked_input": metadata.get("lllite.inpaint_masked_input"),
    }


def verify_download(path: Path, *, expected_sha256: str = INPAINT_SHA256, expected_size: int = INPAINT_SIZE) -> dict[str, Any]:
    facts = file_facts(path)
    if facts["sha256"] != expected_sha256 or facts["bytes"] != expected_size:
        raise RuntimePreparationError("Model size/checksum mismatch; no existing file was overwritten.")
    if str(facts["cond_in_channels"]) != "4" or str(facts["inpaint_masked_input"]).casefold() != "true":
        raise RuntimePreparationError("Expected 4-channel masked-input inpainting weights.")
    return facts


def download_missing_model(
    destination: Path,
    *,
    opener: Callable[..., Any] = urlopen,
    expected_sha256: str = INPAINT_SHA256,
    expected_size: int = INPAINT_SIZE,
) -> dict[str, Any]:
    """検証後に新規名として公開。既存ファイルや同時作成ファイルは上書きしない。"""
    if destination.exists() or destination.is_symlink():
        return {"action": "reused", **verify_download(destination, expected_sha256=expected_sha256, expected_size=expected_size)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".anima-download-", suffix=".part", dir=destination.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as output:
            with opener(INPAINT_DOWNLOAD_URL, timeout=60) as response:
                count = 0
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > expected_size:
                        raise RuntimePreparationError("Download exceeded the supported model size.")
                    output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        facts = verify_download(temporary, expected_sha256=expected_sha256, expected_size=expected_size)
        # replace()は同時作成された既存modelを上書きするため使用しない。
        try:
            os.link(temporary, destination)
        except FileExistsError:
            return {"action": "reused_after_race", **verify_download(destination, expected_sha256=expected_sha256, expected_size=expected_size)}
        return {"action": "downloaded", **facts}
    finally:
        temporary.unlink(missing_ok=True)


def capabilities_from_object_info(object_info: Mapping[str, Any]) -> Any:
    from .comfy import comfy_combo_values
    inputs: dict[str, tuple[str, ...]] = {}
    enums: dict[str, dict[str, tuple[str, ...]]] = {}
    for name, node in object_info.items():
        if not isinstance(node, Mapping):
            continue
        fields = node.get("input", {})
        if not isinstance(fields, Mapping):
            continue
        combined: dict[str, Any] = {}
        for kind in ("required", "optional"):
            group = fields.get(kind, {})
            if isinstance(group, Mapping):
                combined.update(group)
        inputs[name] = tuple(combined)
        for key, value in combined.items():
            choices = comfy_combo_values(value)
            if choices:
                enums.setdefault(name, {})[key] = choices
    return SimpleNamespace(
        available=True, node_classes=tuple(object_info), node_inputs=inputs, node_input_enums=enums,
        server_version="runtime-diagnostic",
        object_info_hash=hashlib.sha256(json.dumps(object_info, sort_keys=True).encode()).hexdigest(),
    )


def read_object_info(base_url: str, *, opener: Callable[..., Any] = urlopen) -> Mapping[str, Any]:
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise RuntimePreparationError("Use the configured ComfyUI base URL without credentials, query, or fragment.")
    with opener(base_url.rstrip("/") + "/object_info", timeout=30) as response:
        data = response.read(MAX_OBJECT_INFO + 1)
    if len(data) > MAX_OBJECT_INFO:
        raise RuntimePreparationError("The ComfyUI inventory is too large.")
    decoded = json.loads(data)
    if not isinstance(decoded, dict):
        raise RuntimePreparationError("The ComfyUI inventory is not an object.")
    return decoded


def resolve_ui_root(root: Path) -> Path:
    root = root.expanduser().resolve(strict=True)
    ui = root / "ComfyUI" if (root / "ComfyUI").is_dir() else root
    if not (ui / "folder_paths.py").is_file():
        raise RuntimePreparationError("The specified root is not a ComfyUI installation.")
    return ui


def diagnose(ui_root: Path, object_info: Mapping[str, Any]) -> tuple[dict[str, Any], Any]:
    # 既存adapterの検索順・extra_model_paths解釈を再利用する。
    from .comfy import ComfyCapabilities, comfy_model_patch_attestation, reconstruct_model_patch_search_roots

    raw = capabilities_from_object_info(object_info)
    caps = ComfyCapabilities(**vars(raw))
    environ = {**os.environ, "GENERATION_STUDIO_COMFY_ROOT": str(ui_root)}
    roots = reconstruct_model_patch_search_roots(environ=environ)
    report: dict[str, Any] = {
        "runtime_generated": False,
        "object_info_hash": caps.object_info_hash,
        "model_search_roots": [str(path) for path in roots],
        "profiles": {},
    }
    for patch_id in (ANYTEST_ID, INPAINT_ID):
        ready = inspect_reference(caps, patch_id)
        state = {
            "node_and_enum_ready": ready.ready,
            "reason": ready.reason, "message": ready.message,
            "file_attested": False,
        }
        if ready.ready and patch_id == INPAINT_ID:
            try:
                attest_inpaint_reference(caps, lambda name: comfy_model_patch_attestation(caps, name, environ=environ))
                state["file_attested"] = True
            except AnimaReferenceError as exc:
                state.update(reason=exc.reason, message=exc.message)
        report["profiles"][patch_id] = state
    for node, field, filename in (
        ("CLIPLoader", "clip_name", "qwen_3_06b_base.safetensors"),
        ("VAELoader", "vae_name", "qwen_image_vae.safetensors"),
    ):
        report[filename] = filename in caps.node_input_enums.get(node, {}).get(field, ())
    report["anima_checkpoints"] = [
        value for value in caps.node_input_enums.get("UNETLoader", {}).get("unet_name", ())
        if "anima" in value.casefold()
    ]
    base_nodes = {"UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage"}
    report["missing_base_nodes"] = sorted(base_nodes - set(caps.node_classes))
    report["inpaint_reference_preflight"] = bool(
        not report["missing_base_nodes"]
        and report["profiles"][INPAINT_ID]["file_attested"]
        and report["qwen_3_06b_base.safetensors"]
        and report["qwen_image_vae.safetensors"]
        and report["anima_checkpoints"]
    )
    return report, caps


def export_workflow(path: Path, caps: Any, *, checkpoint: str, reference_name: str, ui_root: Path) -> None:
    """Studioと同じbinderで、live enumに一致するAPI-format workflowを出力する。"""
    from .image_workflows import build_anima_image_graph, build_lavender_core_image_graph, bind_anima_image_graph
    from .image_profile_rules import anima_profile_for_checkpoint, ANIMA_LAVENDER_WORKFLOW

    if reference_name not in caps.node_input_enums.get("LoadImage", {}).get("image", ()):
        raise RuntimePreparationError("Upload the reference to ComfyUI first and use its exact LoadImage name.")
    if checkpoint not in caps.node_input_enums.get("UNETLoader", {}).get("unet_name", ()) or "anima" not in checkpoint.casefold():
        raise RuntimePreparationError("Choose an exact live Anima checkpoint.")
    # CLI processだけの設定。サーバーconfigや他の環境変数ファイルは書き換えない。
    previous = os.environ.get("GENERATION_STUDIO_COMFY_ROOT")
    os.environ["GENERATION_STUDIO_COMFY_ROOT"] = str(ui_root)
    try:
        graph = bind_anima_image_graph(
            build_lavender_core_image_graph() if (profile := anima_profile_for_checkpoint(checkpoint)) is not None and profile.workflow == ANIMA_LAVENDER_WORKFLOW else build_anima_image_graph(),
            selection={"executor_kind": "comfy", "model_id": checkpoint, "provider_model_id": checkpoint},
            settings={"prompt": "kneeling", "reference_mode": "anima_lllite", "reference_patch_id": INPAINT_ID, "denoise": 1.0},
            capabilities=caps, reference_image_name=reference_name,
        )
    finally:
        if previous is None:
            os.environ.pop("GENERATION_STUDIO_COMFY_ROOT", None)
        else:
            os.environ["GENERATION_STUDIO_COMFY_ROOT"] = previous
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(graph, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="外部Anima参照環境を診断。既定ではファイル変更・生成なし。")
    parser.add_argument("--comfy-root", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8188")
    parser.add_argument("--apply", action="store_true", help="不足modelの配置・workflow出力を明示許可")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--export-workflow", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--reference-name")
    args = parser.parse_args(argv)
    if args.export_workflow and (not args.checkpoint or not args.reference_name):
        parser.error("--export-workflow requires --checkpoint and --reference-name")
    try:
        ui = resolve_ui_root(args.comfy_root)
        info = read_object_info(args.url)
        report, caps = diagnose(ui, info)
        if args.download_missing:
            from .comfy import reconstruct_model_patch_search_roots, resolve_comfy_model_patch_enum_file
            roots = reconstruct_model_patch_search_roots(environ={**os.environ, "GENERATION_STUDIO_COMFY_ROOT": str(ui)})
            ready = inspect_reference(caps, INPAINT_ID)
            if ready.reason == "anima_reference_model_ambiguous":
                raise RuntimePreparationError(ready.message)
            winner = resolve_comfy_model_patch_enum_file(ready.patch_name or INPAINT_FILENAME, roots)
            external_roots = tuple(root for root in roots if root.is_dir() and not root.resolve().is_relative_to((ui / "models").resolve()))
            anima_roots = tuple(root for root in external_roots if "anima" in {part.casefold() for part in root.parts})
            if winner is None and not anima_roots:
                raise RuntimePreparationError("Configure an external Anima model_patches root before downloading.")
            destination = winner or anima_roots[0] / INPAINT_FILENAME
            if args.apply:
                report["model_preparation"] = download_missing_model(destination)
                # これは生成検証ではない。Comfyの実inventoryも再取得して照合する。
                updated, caps = diagnose(ui, read_object_info(args.url))
                report.update(updated)
            else:
                report["planned_model_destination"] = str(destination)
                report["model_preparation"] = "dry_run"
        if args.export_workflow:
            if args.apply:
                export_workflow(args.export_workflow, caps, checkpoint=args.checkpoint, reference_name=args.reference_name, ui_root=ui)
                report["workflow_export"] = "created_api_format"
            else:
                report["workflow_export"] = "dry_run"
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["inpaint_reference_preflight"] else 2
    except (OSError, ValueError, TypeError) as exc:
        # HTTP例外に含まれるproxy/credential URL等はログへ出さない。
        message = str(exc) if isinstance(exc, (RuntimePreparationError, AnimaReferenceError)) else type(exc).__name__
        print(json.dumps({"error": message, "runtime_generated": False}, ensure_ascii=False), file=sys.stderr)
        return 2
