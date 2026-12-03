"""Native H3 Seamless の immutable variant と無効 profile を準備する。"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROLES = {"T2VA": [], "I2VA": ["first_frame"], "FL2VA": ["first_frame", "last_frame"]}


def _helper():
    spec = importlib.util.spec_from_file_location("native_stage_existing_scope", ROOT / "scripts" / "video-provision-fl2va.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("既存認証 helper がありません")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _candidate_ids(scope, args):
    # Scope と公式 identity に固定し、再試行による別 profile 作成を防ぐ。
    value = [scope.workspace_id, scope.project_id, args.official_workflow_id,
             args.official_render_id, args.official_video_id, args.official_hash, args.mode]
    epoch = getattr(args, "candidate_epoch", None)
    if epoch not in (None, "provider-float-v2"):
        raise ValueError("未対応の candidate epoch")
    if epoch:
        value.append(epoch)
    token = hashlib.sha256(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()[:24]
    return "rpf_h3vae_" + token, "vpf_h3vae_" + token, "h3-native-vae-" + token


async def inspect_plan(session, scope, args):
    """検証済み source と既存候補を read-only で検査する。"""
    from sqlalchemy import select
    from generation_studio.h3_native_vae_operator import build_native_registration, _matches_official_capability
    from generation_studio.h3_video_vae import resolve_official_native_source
    from generation_studio.models import WorkflowVersion, VideoProfileRecord, RenderProfileRecord, VideoCapabilityRecord
    from generation_studio.workflow import _assert_immutable_hashes
    from generation_studio.core import _workflow_selector_id

    if args.mode not in ROLES:
        raise ValueError("未対応の native mode")
    if not scope.can_admin():
        raise ValueError("管理者 scope が必要です")
    official = await resolve_official_native_source(session, scope, workflow_version_id=args.official_workflow_id,
        render_profile_id=args.official_render_id, expected_hash=args.official_hash)
    video = await session.scalar(select(VideoProfileRecord).where(VideoProfileRecord.id == args.official_video_id,
        VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id))
    roles = ROLES[args.mode]
    if (video is None or video.enabled is not True or video.verification != "verified"
            or video.workflow_version_id != official.id or video.render_profile_id != args.official_render_id
            or not set(roles).issubset(set(video.supported_binding_roles_json or []))):
        raise ValueError("公式 video profile または role が一致しません")
    original_render = await session.get(RenderProfileRecord, args.official_render_id)
    official_capability_ids = set(original_render.capability_ids_json or [])
    if not official_capability_ids:
        scoped_capabilities = (await session.scalars(select(VideoCapabilityRecord).where(
            VideoCapabilityRecord.workspace_id == scope.workspace_id,
            VideoCapabilityRecord.project_id == scope.project_id))).all()
        official_capability_ids = {c.id for c in scoped_capabilities if _matches_official_capability(c, video)}
    plan = build_native_registration(official, official_render_profile_id=args.official_render_id, mode=args.mode)
    render_id, video_id, key = _candidate_ids(scope, args)
    from types import SimpleNamespace
    epoch_args = SimpleNamespace(**{**vars(args), "candidate_epoch": "provider-float-v2"})
    _, epoch_video_id, _ = _candidate_ids(scope, epoch_args)
    epoch_profile = await session.scalar(select(VideoProfileRecord).where(
        VideoProfileRecord.id == epoch_video_id, VideoProfileRecord.workspace_id == scope.workspace_id,
        VideoProfileRecord.project_id == scope.project_id))
    epoch_version_id = epoch_profile.workflow_version_id if epoch_profile is not None else None
    rows = (await session.scalars(select(WorkflowVersion).where(
        WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id))).all()
    matches = []
    for row in rows:
        if getattr(args, "candidate_epoch", None):
            if row.id != epoch_version_id:
                continue
        elif row.id == epoch_version_id:
            continue
        bindings = (row.studio_definition_json or {}).get("runtime_bindings") or {}
        if (bindings.get("video_vae_id") != "seamless_anime"
                or bindings.get("native_h3_official_workflow_version_id") != official.id
                or bindings.get("native_h3_official_render_profile_id") != args.official_render_id
                or bindings.get("native_h3_mode") != args.mode):
            continue
        _assert_immutable_hashes(row)
        if (row.immutable is not True or row.compiled_graph_hash != plan["graph_hash"]
                or row.compiled_graph_json != plan["api_graph"] or row.studio_definition_json != plan["definition"]):
            raise ValueError("既存 variant が正規候補と一致しません")
        matches.append(row)
    if epoch_profile is not None and getattr(args, "candidate_epoch", None) and not matches:
        raise ValueError("epoch profile の variant が正規候補と一致しません")
    if len(matches) > 1:
        raise ValueError("同一 variant が複数存在します")
    existing = None
    if matches:
        row = matches[0]
        profiles = (await session.scalars(select(VideoProfileRecord).where(
            VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id,
            VideoProfileRecord.workflow_version_id == row.id))).all()
        if len(profiles) > 1:
            raise ValueError("同一 variant の video profile が複数存在します")
        if profiles:
            pv = profiles[0]
            pr = await session.get(RenderProfileRecord, pv.render_profile_id)
            selector = _workflow_selector_id(row.id, pv.render_profile_id)
            disabled = (pr is not None and pr.enabled is False and pv.enabled is False
                        and pr.verification == pv.verification == "unverified"
                        and pr.capability_ids_json == [])
            promoted = (pr is not None and pr.enabled is True and pv.enabled is True
                        and pr.verification == pv.verification == "verified"
                        and isinstance(pr.capability_ids_json, list) and bool(pr.capability_ids_json)
                        and set(pr.capability_ids_json).issubset(official_capability_ids)
                        and isinstance((pr.evidence_json or {}).get("h3_vae_runtime_proof"), dict))
            if (not (disabled or promoted) or pr.workspace_id != scope.workspace_id or pr.project_id != scope.project_id
                    or pr.workflow_version_id != row.id or pv.workflow_selector_id != selector
                    or (pr.evidence_json or {}).get("native_h3_official_video_profile_id") != args.official_video_id
                    or (pr.evidence_json or {}).get("h3_vae_proven_roles") != roles
                    or pv.supported_binding_roles_json != roles
                    or pr.required_models_json != plan["definition"]["required_models"]
                    or pr.required_custom_nodes_json != original_render.required_custom_nodes_json
                    or any(getattr(pv, field) != getattr(video, field) for field in
                        ("purpose", "generation_model_ids_json", "adapter_ids_json", "pipeline_preset_ids_json",
                         "supported_codecs_json", "supports_audio", "supports_poster"))):
                raise ValueError("既存 profile が候補と一致しません")
            existing = {"workflow_version_id": row.id, "render_profile_id": pr.id,
                        "video_profile_id": pv.id, "selector_id": selector,
                        "render_enabled": pr.enabled, "video_enabled": pv.enabled,
                        "render_verification": pr.verification, "video_verification": pv.verification}
    return plan, matches[0].id if matches else None, existing, render_id, video_id, key


async def run(factory, registry, scope, args):
    from generation_studio.h3_native_vae_operator import stage_native_variant
    async with factory() as session:
        plan, version_id, existing, render_id, video_id, key = await inspect_plan(session, scope, args)
    result = {"status": "ALREADY_EXISTS" if existing else "READY_TO_STAGE", "mode": args.mode,
              "video_vae_id": "seamless_anime", "official_workflow_id": args.official_workflow_id,
              "official_render_id": args.official_render_id, "official_video_id": args.official_video_id,
              "official_graph_hash": args.official_hash, "variant_graph_hash": plan["graph_hash"],
              "roles": ROLES[args.mode], "existing": existing,
              "planned_render_id": render_id, "planned_video_id": video_id}
    if not args.stage or existing:
        return result
    if not scope.can_admin():
        raise ValueError("stage には管理者 scope が必要です")
    if version_id is None:
        registered = await registry.create_definition(scope, {"definition": plan["definition"], "api_graph": plan["api_graph"]}, idempotency_key=key)
        if registered.get("compiled_graph_hash") != plan["graph_hash"]:
            raise ValueError("Registry graph hash が候補と一致しません")
        version_id = registered["workflow_version_id"]
    async with factory() as session, session.begin():
        staged = await stage_native_variant(session, scope, official_workflow_id=args.official_workflow_id,
            official_render_id=args.official_render_id, official_video_id=args.official_video_id,
            official_hash=args.official_hash, mode=args.mode, workflow_id=version_id,
            render_id=render_id, video_id=video_id, proven_roles=ROLES[args.mode])
    return {**result, **staged, "workflow_version_id": version_id,
            "render_profile_id": render_id, "video_profile_id": video_id}


async def from_config(args):
    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.workflow import PostgresWorkflowRegistry
    helper = _helper()
    config = helper._load_runtime_config(args.config)
    if (not isinstance(config.get("api_host"), str) or not config["api_host"].strip()
            or type(config.get("api_port")) is not int or not 1 <= config["api_port"] <= 65535):
        raise ValueError("config に明示的な API host と port が必要です")
    config, scope = helper._server_issued_scope(args.config, require_write=args.stage)
    engine = create_engine(helper._database_url(config))
    try:
        factory = create_session_factory(engine)
        return await run(factory, PostgresWorkflowRegistry(factory), scope, args)
    finally:
        await engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=tuple(ROLES))
    for flag in ("official-workflow-id", "official-render-id", "official-video-id", "official-hash"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--stage", action="store_true", help="immutable variant と disabled profile を登録する")
    parser.add_argument("--candidate-epoch", choices=("provider-float-v2",), default=None,
                        help="既存候補を保持する明示的な新 epoch")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(from_config(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
