"""H3 Turbo の immutable 候補、technical Run、検証済み profile を操作する。"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages"), str(ROOT)]


def _helper(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError("既存 operator helper がありません")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ids(scope, args):
    identity = [scope.workspace_id, scope.project_id, args.source_workflow_id,
                args.source_render_id, args.source_video_id, args.source_hash, args.mode]
    token = hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:24]
    return "rpf_h3turbo_" + token, "vpf_h3turbo_" + token, "h3-turbo-" + token


def _comfy_url(config):
    host, port = config.get("comfy_host"), config.get("comfy_port")
    if not isinstance(host, str) or not host.strip() or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("明示された Comfy host / port がありません")
    return f"http://{host}:{port}"


async def stage(factory, registry, scope, args):
    from sqlalchemy import select
    from generation_studio.h3_turbo_operator import _parent, _contract, stage_turbo_variant
    from generation_studio.h3_turbo_registry import build_turbo_definition
    from generation_studio.h3_turbo import BASE_MODEL_FILENAME
    from generation_studio.comfy import comfy_unet_model_id
    from generation_studio.models import RenderProfileRecord, VideoProfileRecord, WorkflowVersion
    from generation_studio.core import _workflow_selector_id
    if not scope.can_admin():
        raise ValueError("管理者 scope が必要です")
    render_id, video_id, key = _ids(scope, args)
    async with factory() as session:
        source, _, source_video = await _parent(session, scope, workflow_id=args.source_workflow_id,
            render_id=args.source_render_id, video_id=args.source_video_id, source_hash=args.source_hash)
        roles = [] if args.mode == "T2VA" else ["first_frame"]
        model = comfy_unet_model_id(BASE_MODEL_FILENAME)
        profiles = (await session.scalars(select(VideoProfileRecord).where(
            VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id,
            VideoProfileRecord.workflow_version_id == source.id, VideoProfileRecord.render_profile_id == args.source_render_id,
            VideoProfileRecord.enabled.is_(True), VideoProfileRecord.verification == "verified"))).all()
        matches = [p for p in profiles if p.supported_binding_roles_json == roles and model in (p.generation_model_ids_json or [])]
        if len(matches) != 1 or matches[0].id != source_video.id:
            raise ValueError("公式 source の model / role profile が一意ではありません")
        definition = build_turbo_definition(source=source, source_render_profile_id=args.source_render_id, mode=args.mode)
    # Registry の idempotency が定義の再実行を同じ version に束ねる。
    registered = await registry.create_definition(scope, {"studio_definition": definition.model_dump(mode="json")}, idempotency_key=key)
    workflow_id = registered["workflow_version_id"]
    if registered["compiled_graph_hash"] != args.source_hash:
        raise ValueError("Registry graph hash が source と一致しません")
    async with factory() as session, session.begin():
        render = await session.scalar(select(RenderProfileRecord).where(RenderProfileRecord.id == render_id,
            RenderProfileRecord.workspace_id == scope.workspace_id, RenderProfileRecord.project_id == scope.project_id))
        video = await session.scalar(select(VideoProfileRecord).where(VideoProfileRecord.id == video_id,
            VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id))
        if render is not None or video is not None:
            source, _, source_video = await _parent(session, scope, workflow_id=args.source_workflow_id,
                render_id=args.source_render_id, video_id=args.source_video_id, source_hash=args.source_hash)
            workflow = await session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == workflow_id,
                WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id))
            selector = _workflow_selector_id(workflow_id, render_id)
            if (workflow is None or render is None or video is None or render.workflow_version_id != workflow_id
                    or video.workflow_version_id != workflow_id or video.render_profile_id != render_id
                    or video.workflow_selector_id != selector
                    or (render.evidence_json or {}).get("turbo_source_video_profile_id") != args.source_video_id):
                raise ValueError("既存 Turbo 候補が一致しません")
            _contract(workflow, source, source_video, source_render_id=args.source_render_id,
                selector=selector, render_id=render_id, video_id=video_id, mode=args.mode)
            result = {"status": "ALREADY_STAGED", "selector_id": selector}
        else:
            result = await stage_turbo_variant(session, scope, source_workflow_id=args.source_workflow_id,
                source_render_id=args.source_render_id, source_video_id=args.source_video_id,
                source_hash=args.source_hash, mode=args.mode, workflow_id=workflow_id,
                render_id=render_id, video_id=video_id)
    return {**result, "workflow_version_id": workflow_id, "render_profile_id": render_id, "video_profile_id": video_id}


async def enqueue(factory, registry, scope, adapter, storage, args):
    from generation_studio.h3_turbo_bootstrap import create_turbo_technical_run
    from generation_studio.repository import PostgresRunRepository
    result = await registry.validate(scope, args.workflow_id, adapter=adapter)
    if result.get("preflight") != "ready":
        raise ValueError("Registry preflight が ready ではありません")
    settings = json.loads(args.media_settings.read_text(encoding="utf-8-sig"))
    if not isinstance(settings, dict):
        raise ValueError("media settings は object で指定してください")
    assets = ([{"role": "first_frame", "source_type": "asset", "source_id": args.first_asset}]
              if args.mode == "I2VA" else [])
    prompt = args.prompt_file.read_text(encoding="utf-8-sig") if args.prompt_file else args.prompt
    async with factory() as session, session.begin():
        run = await create_turbo_technical_run(session, scope, workflow_id=args.workflow_id,
            render_id=args.render_id, video_id=args.video_id, model_id=args.model_id,
            asset_bindings=assets, prompt=prompt, seed=args.seed, media_settings=settings,
            idempotency_key=args.idempotency_key, asset_store=PostgresRunRepository(session),
            storage=storage, steps=args.steps)
    return {"status": "QUEUED", "run_id": run.run_id}


async def verify_promote(factory, registry, scope, adapter, storage, args):
    from sqlalchemy import select
    from generation_studio.comfy import OutputReference
    from generation_studio.h3_turbo_operator import promote_turbo_variant
    from generation_studio.models import Run, WorkflowVersion, RenderProfileRecord
    from generation_studio.video import PostgresVideoWorkflowRegistry
    async with factory() as session:
        run = await session.scalar(select(Run).where(Run.id == args.run_id,
            Run.workspace_id == scope.workspace_id, Run.project_id == scope.project_id))
        workflow = await session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == args.workflow_id,
            WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id))
        if (run is None or workflow is None or run.status != "succeeded" or not run.prompt_id
                or (run.request_json or {}).get("workflow_version_id") != args.workflow_id
                or (run.request_json or {}).get("purpose") != "h3_turbo_proof"
                or (run.request_json or {}).get("model_id") != args.model_id):
            raise ValueError("対象 Turbo technical Run が完了していません")
        prompt_id, source_hash, graph = run.prompt_id, workflow.compiled_graph_hash, workflow.compiled_graph_json
    nodes = [key for key, node in graph.items() if isinstance(node, dict) and node.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
    if len(nodes) != 1:
        raise ValueError("対象 output node が不明です")
    node_id = nodes[0]
    history = await adapter.history(prompt_id)
    # 既存 native operator と同じ安全な output 参照検証を使う。
    item = _helper("turbo_native_technical_operator", "video-native-fl2va-technical-run.py")._certified_video_output(prompt_id, history, node_id)
    ref = {"node_id": node_id, "filename": item.filename, "subfolder": item.subfolder, "type": item.file_type}
    payload = await adapter.fetch_output(OutputReference(prompt_id, node_id, item.filename, item.subfolder, "output"))
    if not payload:
        raise ValueError("対象 output bytes がありません")
    evidence = {"prompt_id": prompt_id, "source_hash": source_hash, "compiled_graph_hash": source_hash,
                "output_reference": ref, "output_sha256": hashlib.sha256(payload).hexdigest()}
    await registry.verify(scope, args.workflow_id, evidence, adapter=adapter,
                          idempotency_key=args.idempotency_key + ":verify", _technical_storage=storage)
    async with factory() as session, session.begin():
        render = await session.scalar(select(RenderProfileRecord).where(RenderProfileRecord.id == args.render_id,
            RenderProfileRecord.workspace_id == scope.workspace_id, RenderProfileRecord.project_id == scope.project_id))
        if render is not None and render.enabled is True and render.verification == "verified":
            if (render.workflow_version_id != args.workflow_id
                    or (render.evidence_json or {}).get("turbo_technical_run_id") != args.run_id
                    or (render.evidence_json or {}).get("turbo_output_sha256") != evidence["output_sha256"]):
                raise ValueError("既存昇格の proof が一致しません")
            result = {"status": "ALREADY_PROMOTED", "selector_id": (render.evidence_json or {}).get("selector_id")}
        else:
            result = await promote_turbo_variant(session, scope, workflow_id=args.workflow_id,
                render_id=args.render_id, video_id=args.video_id, adapter=adapter, storage=storage)
        @asynccontextmanager
        async def same_session():
            yield session
        allow = {item.strip() for item in os.environ.get("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "").split(",") if item.strip()}
        selected = await PostgresVideoWorkflowRegistry(same_session, allowed_selector_ids=allow).resolve_video_selector(
            scope, result["selector_id"], workflow_version_id=args.workflow_id, model_id=args.model_id)
        if (selected.render_profile_id != args.render_id or selected.evidence.get("h3_turbo") is not True
                or (selected.evidence.get("turbo_registry") or {}).get("profile_id") != args.video_id):
            raise ValueError("昇格後 Registry readback が一致しません")
    return result


async def from_config(args):
    from generation_studio.comfy import HttpComfyAdapter
    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.storage import CasStorage
    from generation_studio.workflow import PostgresWorkflowRegistry
    helper = _helper("turbo_existing_auth", "video-provision-fl2va.py")
    config, scope = helper._server_issued_scope(args.config, require_write=True)
    engine = create_engine(helper._database_url(config))
    try:
        factory = create_session_factory(engine)
        registry = PostgresWorkflowRegistry(factory)
        if args.action == "stage":
            return await stage(factory, registry, scope, args)
        cas_root = config.get("cas_root")
        if not isinstance(cas_root, str) or not Path(cas_root).is_dir():
            raise ValueError("既存 CAS root がありません")
        adapter, storage = HttpComfyAdapter(_comfy_url(config)), CasStorage(cas_root)
        if args.action == "enqueue":
            return await enqueue(factory, registry, scope, adapter, storage, args)
        comfy_root = config.get("comfy_root")
        if not isinstance(comfy_root, str) or not Path(comfy_root).is_dir():
            raise ValueError("既存 Comfy root がありません")
        old_root = os.environ.get("GENERATION_STUDIO_COMFY_ROOT")
        os.environ["GENERATION_STUDIO_COMFY_ROOT"] = comfy_root
        try:
            return await verify_promote(factory, registry, scope, adapter, storage, args)
        finally:
            if old_root is None:
                os.environ.pop("GENERATION_STUDIO_COMFY_ROOT", None)
            else:
                os.environ["GENERATION_STUDIO_COMFY_ROOT"] = old_root
    finally:
        await engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "runtime" / "generation-studio" / "config.json")
    sub = parser.add_subparsers(dest="action", required=True)
    stage_parser = sub.add_parser("stage")
    for flag in ("source-workflow-id", "source-render-id", "source-video-id", "source-hash"):
        stage_parser.add_argument("--" + flag, required=True)
    stage_parser.add_argument("--mode", required=True, choices=("T2VA", "I2VA"))
    enqueue_parser = sub.add_parser("enqueue")
    verify_parser = sub.add_parser("verify-promote")
    for target in (enqueue_parser, verify_parser):
        for flag in ("workflow-id", "render-id", "video-id", "model-id", "idempotency-key"):
            target.add_argument("--" + flag, required=True)
    enqueue_parser.add_argument("--mode", required=True, choices=("T2VA", "I2VA"))
    enqueue_parser.add_argument("--first-asset")
    prompts = enqueue_parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file", type=Path)
    enqueue_parser.add_argument("--seed", type=int, required=True)
    enqueue_parser.add_argument("--steps", type=int, default=6)
    enqueue_parser.add_argument("--media-settings", type=Path, required=True)
    verify_parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if args.action == "enqueue" and ((args.mode == "I2VA") != bool(args.first_asset)):
        parser.error("I2VA のみ first-asset が必要です")
    print(json.dumps(asyncio.run(from_config(args)), ensure_ascii=False))


if __name__ == "__main__":
    main()
