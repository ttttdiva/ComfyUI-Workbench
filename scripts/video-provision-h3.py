"""Provision the verified local MiniMax H3 workflow for Video Studio.

The production video registry is deliberately empty on a fresh database.  This
operator script promotes one *already verified* H3 workflow/render profile
into the Video capability tables after checking the live ComfyUI inventory and
the immutable PostgreSQL workflow row.  It never creates a synthetic graph or
marks an unavailable provider as verified.

The script is idempotent for its server-owned IDs and writes a redacted
receipt under ``artifacts/runtime``.  Credentials are read from the local
runtime config only and are never printed or persisted in the receipt.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from generation_studio.database import create_engine as create_studio_engine
from generation_studio.models import (
    Project,
    RenderProfileRecord,
    VideoCapabilityRecord,
    VideoProfileRecord,
    WorkflowVersion,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "runtime" / "generation-studio" / "config.json"
DEFAULT_RECEIPT = REPO_ROOT / "artifacts" / "runtime" / "video-h3-provision-20260903.json"

# These IDs are the server-owned selector/profile/workflow already exercised by
# the H3 runtime receipts.  The script validates every relation before writing
# the additive Video registry rows.
H3_SELECTOR_ID = "wsl_oTtBPtgXr7pXyhQn9roKI16B"
H3_WORKFLOW_VERSION_ID = "wfv_UOE1g6LClmRsC90J7baedSZ_"
H3_WORKFLOW_DEFINITION_ID = "wfd_e8pXbq_eiY3ZjGxWtdRrbcTZ"
H3_RENDER_PROFILE_ID = "rpf_7MEAKAG0QIF3aCs1SuPyukWj"
H3_VIDEO_PROFILE_ID = "vpf_h3_formal_20260903"
H3_CAPABILITY_PREFIX = "vcap_h3_t2va_20260903"
H3_MODEL_ID = "gmd_h3_formal_20260903"
H3_ADAPTER_ID = "wad_h3_native_20260903"

H3_NODE_CLASSES = {"MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"}
H3_REQUIRED_NODES = {"MiniMaxH3ImageToVideo", "MiniMaxH3SigmaShift", "VAEDecode", "VAEDecodeAudio"}


def _load_config(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise RuntimeError("runtime config is not an object")
    database = raw.get("database")
    if not isinstance(database, dict):
        raise RuntimeError("runtime config has no database block")
    required = ("user", "password", "host", "port", "name", "workspace_id", "project_id")
    if any(not database.get(key) for key in required[:5]) or any(not raw.get(key) for key in required[5:]):
        raise RuntimeError("runtime config is incomplete")
    return raw


def _database_url(config: dict[str, Any]) -> str:
    database = config["database"]
    password = str(database["password"])
    # ``create_engine`` accepts the asyncpg URL used by the launcher.  Avoid
    # logging this value; it contains a credential by design.
    from urllib.parse import quote

    return (
        f"postgresql+asyncpg://{database['user']}:{quote(password, safe='')}@"
        f"{database['host']}:{database['port']}/{database['name']}"
    )


def _http_json(url: str, *, timeout: float = 15.0) -> tuple[int, Any]:
    request = Request(url, headers={"Accept": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            status = int(response.status)
            payload = json.loads(response.read().decode("utf-8"))
            return status, payload
    except (OSError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"runtime HTTP preflight failed: {type(exc).__name__}") from exc


def _git_state() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--short"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "working_tree_dirty": None}
    return {"commit": commit, "working_tree_dirty": bool(status.strip())}


def _graph_node_classes(graph: Any) -> set[str]:
    if not isinstance(graph, dict) or not graph:
        raise RuntimeError("H3 workflow compiled graph is empty")
    classes: set[str] = set()
    for node_id, node in graph.items():
        if not isinstance(node_id, str) or not isinstance(node, dict) or not isinstance(node.get("class_type"), str):
            raise RuntimeError("H3 workflow compiled graph has an invalid node")
        classes.add(str(node["class_type"]))
    return classes


def _check_live_comfy(config: dict[str, Any]) -> dict[str, Any]:
    host = str(config.get("comfy_host") or "127.0.0.1")
    port = int(config.get("comfy_port") or 8188)
    base = f"http://{host}:{port}"
    system_status, system = _http_json(f"{base}/system_stats")
    object_status, object_info = _http_json(f"{base}/object_info")
    if system_status != 200 or object_status != 200 or not isinstance(object_info, dict):
        raise RuntimeError("ComfyUI health/object_info preflight failed")
    devices = system.get("devices") if isinstance(system, dict) else None
    device_names = [str(item.get("name")) for item in devices if isinstance(item, dict) and item.get("name")]
    if not any("RTX 5090" in item for item in device_names):
        raise RuntimeError("RTX5090 device is not present in the live ComfyUI inventory")
    missing = sorted(name for name in H3_REQUIRED_NODES if name not in object_info)
    if missing:
        raise RuntimeError("live ComfyUI is missing required H3 nodes")
    required_model_inputs = {
        "UNETLoader": ("unet_name", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        "CLIPLoader": ("clip_name", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
        "VAELoader": ("vae_name", "minimax_h3_video_vae_fp16.safetensors"),
    }
    missing_models: list[str] = []
    for node_name, (input_name, model_name) in required_model_inputs.items():
        required = object_info.get(node_name, {}).get("input", {}).get("required", {})
        values = required.get(input_name) if isinstance(required, dict) else None
        options = values[0] if isinstance(values, list) and values and isinstance(values[0], list) else values
        if not isinstance(options, (list, tuple)) or model_name not in options:
            missing_models.append(model_name)
    if missing_models:
        raise RuntimeError("live ComfyUI H3 model enums are incomplete")
    return {
        "base_url": base,
        "system_stats_http": system_status,
        "object_info_http": object_status,
        "comfyui_version": (system.get("system") or {}).get("comfyui_version") if isinstance(system, dict) else None,
        "device_names": device_names,
        "required_nodes_present": sorted(H3_REQUIRED_NODES),
        "required_model_enums": sorted(set(required_model_inputs.values())),
    }


async def _upsert_registry(config: dict[str, Any], *, dry_run: bool) -> dict[str, Any]:
    database = config["database"]
    engine = create_studio_engine(_database_url(config))
    factory: async_sessionmaker[AsyncSession] = async_sessionmaker(engine, expire_on_commit=False)
    workspace_id = str(config["workspace_id"])
    project_id = str(config["project_id"])
    try:
        async with factory() as session:
            project = await session.scalar(
                select(Project).where(Project.id == project_id, Project.workspace_id == workspace_id)
            )
            workflow = await session.scalar(
                select(WorkflowVersion).where(
                    WorkflowVersion.id == H3_WORKFLOW_VERSION_ID,
                    WorkflowVersion.definition_id == H3_WORKFLOW_DEFINITION_ID,
                    WorkflowVersion.workspace_id == workspace_id,
                    WorkflowVersion.project_id == project_id,
                )
            )
            profile = await session.scalar(
                select(RenderProfileRecord).where(
                    RenderProfileRecord.id == H3_RENDER_PROFILE_ID,
                    RenderProfileRecord.workspace_id == workspace_id,
                    RenderProfileRecord.project_id == project_id,
                )
            )
            if project is None or workflow is None or profile is None:
                raise RuntimeError("scoped H3 workflow/render profile is not present")
            if not bool(workflow.immutable) or not bool(profile.enabled) or profile.verification != "verified":
                raise RuntimeError("H3 workflow/render profile is not verified")
            graph = dict(workflow.compiled_graph_json or {})
            classes = _graph_node_classes(graph)
            native = classes.intersection(H3_NODE_CLASSES)
            if native != {"MiniMaxH3ImageToVideo"}:
                raise RuntimeError("selected H3 workflow is not the certified T2VA topology")
            if not H3_REQUIRED_NODES.issubset(classes):
                raise RuntimeError("selected H3 workflow lacks required decode/topology nodes")

            profile_payload = {
                "id": H3_VIDEO_PROFILE_ID,
                "workspace_id": workspace_id,
                "project_id": project_id,
                "label": "MiniMax H3 T2VA (formal local)",
                "purpose": "video_prompt",
                "workflow_selector_id": H3_SELECTOR_ID,
                "workflow_version_id": H3_WORKFLOW_VERSION_ID,
                "render_profile_id": H3_RENDER_PROFILE_ID,
                "generation_model_ids_json": [H3_MODEL_ID],
                "adapter_ids_json": [H3_ADAPTER_ID],
                "pipeline_preset_ids_json": [],
                "supported_binding_roles_json": [],
                "supported_codecs_json": ["h264"],
                "supports_audio": True,
                "supports_poster": True,
                "verification": "verified",
                "enabled": True,
            }
            capability_names = ("text_to_video", "poster_generation", "cancel", "retry")
            capability_payloads = [
                {
                    "id": f"{H3_CAPABILITY_PREFIX}_{index:02d}",
                    "workspace_id": workspace_id,
                    "project_id": project_id,
                    "name": name,
                    "label": name.replace("_", " ").title(),
                    "kind": "feature",
                    "enabled": True,
                    "verification": "verified",
                    "workflow_selector_ids_json": [H3_SELECTOR_ID],
                    "workflow_version_ids_json": [H3_WORKFLOW_VERSION_ID],
                    "render_profile_ids_json": [H3_RENDER_PROFILE_ID],
                    "generation_model_ids_json": [H3_MODEL_ID],
                    "adapter_ids_json": [H3_ADAPTER_ID],
                    "pipeline_preset_ids_json": [],
                    "supported_binding_roles_json": [],
                    "observed_at": datetime.now(timezone.utc),
                }
                for index, name in enumerate(capability_names, start=1)
            ]
            if not dry_run:
                existing_profile = await session.scalar(select(VideoProfileRecord).where(VideoProfileRecord.id == H3_VIDEO_PROFILE_ID))
                if existing_profile is None:
                    session.add(VideoProfileRecord(**profile_payload))
                else:
                    if (existing_profile.workspace_id, existing_profile.project_id) != (workspace_id, project_id):
                        raise RuntimeError("existing Video profile ID belongs to another scope")
                    for key, value in profile_payload.items():
                        if key not in {"id", "workspace_id", "project_id"}:
                            setattr(existing_profile, key, value)
                for payload in capability_payloads:
                    existing = await session.scalar(select(VideoCapabilityRecord).where(VideoCapabilityRecord.id == payload["id"]))
                    if existing is None:
                        session.add(VideoCapabilityRecord(**payload))
                    else:
                        if (existing.workspace_id, existing.project_id) != (workspace_id, project_id):
                            raise RuntimeError("existing Video capability ID belongs to another scope")
                        for key, value in payload.items():
                            if key not in {"id", "workspace_id", "project_id"}:
                                setattr(existing, key, value)
                await session.commit()
            return {
                "scope": {"workspace_id": workspace_id, "project_id": project_id},
                "workflow": {
                    "workflow_definition_id": workflow.definition_id,
                    "workflow_version_id": workflow.id,
                    "version": workflow.version,
                    "definition_hash": workflow.definition_hash,
                    "compiled_graph_hash": workflow.compiled_graph_hash,
                    "compiler_version": workflow.compiler_version,
                    "native_node_classes": sorted(native),
                    "graph_node_count": len(graph),
                },
                "render_profile_id": profile.id,
                "selector_id": H3_SELECTOR_ID,
                "video_profile_id": H3_VIDEO_PROFILE_ID,
                "capability_ids": [item["id"] for item in capability_payloads],
                "dry_run": dry_run,
            }
    finally:
        await engine.dispose()


async def _run(config_path: Path, receipt_path: Path, *, dry_run: bool) -> dict[str, Any]:
    config = _load_config(config_path)
    comfy = _check_live_comfy(config)
    registry = await _upsert_registry(config, dry_run=dry_run)
    result = {
        "schema_version": "1.0",
        "kind": "generation-studio-video-h3-provision",
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "sanitization": {
            "credentials_tokens_database_url": "not recorded",
            "raw_graph": "not recorded; immutable graph hashes only",
        },
        "runtime": {"comfy": comfy, "database": {"reachable": True, "port": int(config["database"]["port"])}} ,
        "registry": registry,
        "source": _git_state(),
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(receipt_path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--dry-run", action="store_true", help="check runtime/registry without writing Video rows")
    args = parser.parse_args()
    try:
        result = asyncio.run(_run(args.config.resolve(), args.receipt.resolve(), dry_run=args.dry_run))
    except Exception as exc:
        # Keep failures actionable but never echo a DSN, credential, path from
        # a provider, or raw Comfy graph into the operator terminal.
        print(json.dumps({"status": "BLOCKED", "reason": type(exc).__name__, "message": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps({"status": result["status"], "receipt": str(args.receipt.resolve()), "dry_run": args.dry_run}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
