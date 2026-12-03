"""Append one live H3 UNET to explicitly selected verified Video profiles.

The Video registry stores opaque generation-model IDs while immutable workflow
graphs may carry a historical loader default.  This operator tool resolves an
explicit model filename against the dedicated H3 directory and live ComfyUI
UNET enum, then updates only verified MiniMax H3 Video profile/capability
allowlists.  The worker re-binds the immutable graph at execution time through
that opaque ID, so the browser never receives a filesystem path.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from generation_studio.comfy import HttpComfyAdapter, comfy_h3_unet_options
from generation_studio.database import create_engine
from generation_studio.h3_execution import validate_native_h3_graph_contract
from generation_studio.models import (
    VideoCapabilityRecord,
    VideoProfileRecord,
    WorkflowVersion,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "runtime" / "generation-studio" / "config.json"
DEFAULT_RECEIPT = REPO_ROOT / "artifacts" / "runtime" / "video-h3-model-selection.json"


def _load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or not isinstance(value.get("database"), dict):
        raise TypeError("runtime config is incomplete")
    return value


def _database_url(config: dict[str, Any]) -> str:
    from urllib.parse import quote

    database = config["database"]
    return (
        f"postgresql+asyncpg://{database['user']}:{quote(str(database['password']), safe='')}@"
        f"{database['host']}:{database['port']}/{database['name']}"
    )


async def _resolve_live_model(config: dict[str, Any], model_name: str):
    host = str(config.get("comfy_host") or "127.0.0.1")
    port = int(config.get("comfy_port") or 8188)
    adapter = HttpComfyAdapter(f"http://{host}:{port}", allowed_hosts={host})
    capabilities = await adapter.capabilities()
    env = {"GENERATION_STUDIO_COMFY_ROOT": str(config.get("comfy_root") or "")}
    options = comfy_h3_unet_options(capabilities, environ=env)
    matches = [item for item in options if item.label == model_name]
    if len(matches) != 1:
        raise RuntimeError("selected H3 model is not a unique live H3 inventory entry")
    return matches[0]


async def _bind(
    config: dict[str, Any],
    model_name: str,
    *,
    dry_run: bool,
    profile_ids: list[str],
    conditioning: str,
) -> dict[str, Any]:
    """Append a model only to explicitly selected, compatible profiles.

    Shared capability rows may gain the ID, but unselected profiles retain
    their own model allowlists. Empty capability lists grant no capability.
    """
    requested = set(profile_ids)
    if (
        not requested
        or len(requested) != len(profile_ids)
        or any(not x.strip() or x != x.strip() for x in profile_ids)
    ):
        raise RuntimeError("unique explicit profile IDs are required")
    classes = {"ref2va": "MiniMaxH3ReferenceToVideo", "fl2va": "MiniMaxH3ImageToVideo"}
    if conditioning not in classes:
        raise RuntimeError("explicit H3 conditioning is required")
    option = await _resolve_live_model(config, model_name)
    engine = create_engine(_database_url(config))
    factory: async_sessionmaker[AsyncSession] = async_sessionmaker(engine, expire_on_commit=False)
    workspace_id, project_id = str(config["workspace_id"]), str(config["project_id"])
    updated_capabilities: set[str] = set()
    try:
        async with factory() as session:
            all_profiles = list(
                (
                    await session.scalars(
                        select(VideoProfileRecord)
                        .where(
                            VideoProfileRecord.workspace_id == workspace_id,
                            VideoProfileRecord.project_id == project_id,
                            VideoProfileRecord.enabled.is_(True),
                            VideoProfileRecord.verification == "verified",
                        )
                        .with_for_update()
                    )
                ).all()
            )
            profiles = [p for p in all_profiles if str(p.id) in requested]
            if {str(p.id) for p in profiles} != requested:
                raise RuntimeError("a requested profile is missing, disabled or unverified")
            capabilities = list(
                (
                    await session.scalars(
                        select(VideoCapabilityRecord)
                        .where(
                            VideoCapabilityRecord.workspace_id == workspace_id,
                            VideoCapabilityRecord.project_id == project_id,
                            VideoCapabilityRecord.enabled.is_(True),
                            VideoCapabilityRecord.verification == "verified",
                        )
                        .with_for_update()
                    )
                ).all()
            )
            changes: dict[str, Any] = {}
            profile_changes: list[tuple[Any, list[str]]] = []
            for profile in profiles:
                workflow = await session.scalar(
                    select(WorkflowVersion).where(
                        WorkflowVersion.id == profile.workflow_version_id,
                        WorkflowVersion.workspace_id == workspace_id,
                        WorkflowVersion.project_id == project_id,
                    )
                )
                if workflow is None or not workflow.immutable:
                    raise RuntimeError("profile workflow is missing or mutable")
                graph = workflow.compiled_graph_json
                if validate_native_h3_graph_contract(graph):
                    raise RuntimeError("profile does not have a valid native H3 graph")
                found = (
                    {n.get("class_type") for n in graph.values() if isinstance(n, dict)}
                    if isinstance(graph, dict)
                    else set()
                )
                if found.intersection(classes.values()) != {classes[conditioning]}:
                    raise RuntimeError("profile conditioning does not match explicit scope")
                old_models = list(profile.generation_model_ids_json or ())
                if not old_models:
                    raise RuntimeError("profile model allowlist is empty; refusing to narrow it")
                matching = []
                for capability in capabilities:
                    models = list(capability.generation_model_ids_json or ())
                    if (
                        str(profile.workflow_selector_id)
                        in (capability.workflow_selector_ids_json or ())
                        and str(profile.workflow_version_id)
                        in (capability.workflow_version_ids_json or ())
                        and str(profile.render_profile_id)
                        in (capability.render_profile_ids_json or ())
                        and bool(set(old_models) & set(models))
                    ):
                        matching.append(capability)
                if not matching:
                    raise RuntimeError("profile has no matching verified capability")
                for capability in matching:
                    # An empty profile model list is unrestricted by the
                    # resolver; adding a shared capability would otherwise
                    # enable this model for that unselected profile as well.
                    for other in all_profiles:
                        if (
                            str(other.id) not in requested
                            and not other.generation_model_ids_json
                            and str(other.workflow_selector_id)
                            in (capability.workflow_selector_ids_json or ())
                            and str(other.workflow_version_id)
                            in (capability.workflow_version_ids_json or ())
                            and str(other.render_profile_id)
                            in (capability.render_profile_ids_json or ())
                        ):
                            raise RuntimeError(
                                "shared capability has an unrestricted unselected profile"
                            )
                    changes[str(capability.id)] = capability
                profile_changes.append((profile, old_models))
            for profile, old_models in profile_changes:
                if not dry_run and option.model_id not in old_models:
                    profile.generation_model_ids_json = [*old_models, option.model_id]
            for cap_id, capability in changes.items():
                updated_capabilities.add(cap_id)
                models = list(capability.generation_model_ids_json)
                if not dry_run and option.model_id not in models:
                    capability.generation_model_ids_json = [*models, option.model_id]
            if not dry_run:
                await session.commit()
    finally:
        await engine.dispose()
    return {
        "schema_version": "1.0",
        "kind": "generation-studio-h3-model-selection",
        "observed_at": datetime.now(UTC).isoformat(),
        "model": {"id": option.model_id, "label": option.label},
        "profiles": sorted(requested),
        "capabilities": sorted(updated_capabilities),
        "conditioning": conditioning,
        "dry_run": dry_run,
    }


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    config = _load_config(args.config.resolve())
    result = await _bind(
        config,
        args.model_name,
        dry_run=args.dry_run,
        profile_ids=args.profile_id,
        conditioning=args.conditioning,
    )
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--model-name", required=True, help="Exact live H3 UNET enum label")
    parser.add_argument(
        "--profile-id",
        action="append",
        required=True,
        help="Explicit verified Video profile ID; repeat for each target",
    )
    parser.add_argument("--conditioning", choices=("ref2va", "fl2va"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        result = asyncio.run(_run(args))
    except Exception as exc:  # noqa: BLE001 - operator boundary must redact unexpected failures
        print(
            json.dumps(
                {
                    "status": "BLOCKED",
                    "reason": type(exc).__name__,
                    "message": str(exc) if type(exc) is RuntimeError else "operation failed",
                },
                ensure_ascii=False,
            )
        )
        return 2
    print(json.dumps({"status": "PASS", **result}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
