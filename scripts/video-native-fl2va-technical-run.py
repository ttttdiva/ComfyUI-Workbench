"""Native FL2VA variant の初回 technical Run を既存 queue に登録する。"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _shared_operator():
    spec = importlib.util.spec_from_file_location("fl2va_existing_operator", ROOT / "scripts" / "video-provision-fl2va.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("既存認証 helper がありません")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _comfy_url(config):
    host, port = config.get("comfy_host"), config.get("comfy_port")
    if not isinstance(host, str) or not host.strip() or type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("明示された Comfy host / port がありません")
    return f"http://{host}:{port}"


def _certified_video_output(prompt_id, history, node_id):
    """最終 node の安全な動画参照を identity 単位で一意に選ぶ。"""
    from generation_studio.video_media import VideoOutputReference, _safe_reference_component

    outputs = history.get("outputs") if isinstance(history, dict) else None
    node = outputs.get(node_id) if isinstance(outputs, dict) else None
    if not isinstance(node, dict):
        raise ValueError("対象 output node が history にありません")
    candidates = {}
    for key in ("videos", "gifs", "video", "images"):
        values = node.get(key, [])
        if isinstance(values, dict):
            values = [values]
        if not isinstance(values, list):
            raise ValueError("history 出力形式が不正です")
        for entry in values:
            if not isinstance(entry, dict):
                raise ValueError("history 出力参照が不正です")
            filename, subfolder = entry.get("filename"), entry.get("subfolder", "")
            _safe_reference_component(filename, "filename", allow_nested=True)
            _safe_reference_component(subfolder, "subfolder", allow_nested=True)
            if entry.get("type", "output") != "output" or not (subfolder == "codex_validation" or subfolder.startswith("codex_validation/")):
                raise ValueError("history 出力先が不正です")
            suffix = Path(filename).suffix.lower()
            if suffix == ".png" and key == "images":
                continue
            if suffix not in {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".mpeg", ".mpg", ".ogv"}:
                raise ValueError("未対応の history 出力形式です")
            reference = VideoOutputReference.from_history_entry(prompt_id, node_id, entry)
            if reference is None:
                raise ValueError("history 出力が動画ではありません")
            candidates[(reference.filename, reference.subfolder, reference.file_type)] = reference
    if len(candidates) != 1:
        raise ValueError("対象 history の検証出力が一意ではありません")
    return next(iter(candidates.values()))


async def create_technical_run(args, helper):
    """Registry preflight 後に scoped technical Run と予約を同一 transaction で作成。"""
    from generation_studio.comfy import HttpComfyAdapter
    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.h3_native_fl2va_bootstrap import create_native_fl2va_technical_run, create_native_h3_technical_run
    from generation_studio.repository import PostgresRunRepository
    from generation_studio.storage import CasStorage
    from generation_studio.workflow import PostgresWorkflowRegistry

    config, scope = helper._server_issued_scope(args.config, require_write=True)
    cas_root = config.get("cas_root")
    if not isinstance(cas_root, str) or not Path(cas_root).is_dir():
        raise ValueError("既存 CAS root がありません")
    storage = CasStorage(cas_root)
    engine = create_engine(helper._database_url(config))
    factory = create_session_factory(engine)
    adapter = HttpComfyAdapter(_comfy_url(config))
    try:
        result = await PostgresWorkflowRegistry(factory).validate(scope, args.workflow_id, adapter=adapter)
        if result.get("preflight") != "ready":
            raise ValueError("Registry preflight が ready ではありません")
        settings = json.loads(args.media_settings.read_text(encoding="utf-8-sig"))
        if not isinstance(settings, dict):
            raise ValueError("media settings は object で指定してください")
        roles = {"T2VA": (), "I2VA": (("first_frame", args.first_asset),),
                 "FL2VA": (("first_frame", args.first_asset), ("last_frame", args.last_asset))}[args.mode]
        assets = [{"role": role, "source_type": "asset", "source_id": asset_id} for role, asset_id in roles]
        prompt = args.prompt_file.read_text(encoding="utf-8-sig") if args.prompt_file else args.prompt
        async with factory() as session, session.begin():
            create = create_native_fl2va_technical_run if args.mode == "FL2VA" else create_native_h3_technical_run
            extra = {} if args.mode == "FL2VA" else {"mode": args.mode}
            run = await create(session, scope, workflow_id=args.workflow_id,
                render_id=args.render_id, video_id=args.video_id, model_id=args.model_id,
                asset_bindings=assets, prompt=prompt, seed=args.seed, media_settings=settings,
                idempotency_key=args.idempotency_key, asset_store=PostgresRunRepository(session), storage=storage, **extra)
        return {"status": "QUEUED", "run_id": run.run_id}
    finally:
        await engine.dispose()


async def verify_and_promote(args, helper):
    """完了した同一 scoped Run の history から Registry verify と候補昇格を行う。"""
    from contextlib import asynccontextmanager
    import hashlib
    from sqlalchemy import select
    from generation_studio.comfy import HttpComfyAdapter, OutputReference
    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.h3_native_vae_operator import promote_native_variant
    from generation_studio.models import Run, WorkflowVersion
    from generation_studio.storage import CasStorage
    from generation_studio.video import PostgresVideoWorkflowRegistry
    from generation_studio.video_media import VideoProbePolicy
    from generation_studio.workflow import PostgresWorkflowRegistry
    from apps.worker.runner import StudioWorker
    import os

    config, scope = helper._server_issued_scope(args.config, require_write=True)
    cas_root = config.get("cas_root")
    comfy_root = config.get("comfy_root")
    if not isinstance(cas_root, str) or not Path(cas_root).is_dir() or not isinstance(comfy_root, str) or not Path(comfy_root).is_dir():
        raise ValueError("既存 CAS / Comfy root がありません")
    storage = CasStorage(cas_root)
    engine = create_engine(helper._database_url(config))
    factory = create_session_factory(engine)
    adapter = HttpComfyAdapter(_comfy_url(config))
    old_root = os.environ.get("GENERATION_STUDIO_COMFY_ROOT")
    os.environ["GENERATION_STUDIO_COMFY_ROOT"] = comfy_root
    try:
        async with factory() as session:
            run = await session.scalar(select(Run).where(Run.id == args.run_id,
                Run.workspace_id == scope.workspace_id, Run.project_id == scope.project_id))
            workflow = await session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == args.workflow_id,
                WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id))
            if (run is None or workflow is None or run.status != "succeeded" or not run.prompt_id
                    or (run.request_json or {}).get("workflow_version_id") != args.workflow_id
                    or not ((run.request_json or {}).get("h3_native_fl2va_technical") if args.mode == "FL2VA" else
                            (run.request_json or {}).get("h3_native_technical"))
                    or (run.request_json or {}).get("h3_mode") != args.mode):
                raise ValueError("対象 technical Run が完了していません")
            prompt_id, source_hash = run.prompt_id, workflow.compiled_graph_hash
            graph = workflow.compiled_graph_json
        nodes = [key for key, node in graph.items() if isinstance(node, dict) and node.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
        if len(nodes) != 1:
            raise ValueError("対象 output node が不明です")
        node_id = nodes[0]
        history = await adapter.history(prompt_id)
        item = _certified_video_output(prompt_id, history, node_id)
        ref = {"node_id": node_id, "filename": item.filename, "subfolder": item.subfolder, "type": item.file_type}
        payload = await adapter.fetch_output(OutputReference(prompt_id, node_id, ref["filename"], ref["subfolder"], "output"))
        if not payload:
            raise ValueError("対象 output bytes がありません")
        evidence = {"prompt_id": prompt_id, "source_hash": source_hash, "compiled_graph_hash": source_hash,
                    "output_reference": ref, "output_sha256": hashlib.sha256(payload).hexdigest()}
        registry = PostgresWorkflowRegistry(factory)
        await registry.verify(scope, args.workflow_id, evidence, adapter=adapter,
                              idempotency_key=args.idempotency_key + ":verify")
        async def probe(data):
            return await StudioWorker._probe_video_with_ffprobe(None, data, {"mime_type": "video/mp4"},
                policy=VideoProbePolicy(require_poster=False))
        async with factory() as session, session.begin():
            result = await promote_native_variant(session, scope, workflow_id=args.workflow_id, render_id=args.render_id,
                video_id=args.video_id, adapter=adapter, probe_output=probe, storage=storage)
            @asynccontextmanager
            async def same_session():
                yield session
            allow = {item.strip() for item in os.environ.get("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "").split(",") if item.strip()}
            selected = await PostgresVideoWorkflowRegistry(same_session, allowed_selector_ids=allow).resolve_video_selector(
                scope, result["selector_id"], workflow_version_id=args.workflow_id, model_id=args.model_id)
            if selected.render_profile_id != args.render_id or selected.evidence.get("h3_mode") != args.mode:
                raise ValueError("昇格後 Registry readback が一致しません")
        return result
    finally:
        await engine.dispose()
        if old_root is None:
            os.environ.pop("GENERATION_STUDIO_COMFY_ROOT", None)
        else:
            os.environ["GENERATION_STUDIO_COMFY_ROOT"] = old_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "runtime" / "generation-studio" / "config.json")
    for flag in ("workflow-id", "render-id", "video-id", "model-id", "idempotency-key"):
        parser.add_argument("--" + flag, required=True)
    for flag in ("first-asset", "last-asset", "prompt"):
        parser.add_argument("--" + flag)
    parser.add_argument("--mode", choices=("T2VA", "I2VA", "FL2VA"), default="FL2VA")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--promote-run", dest="run_id", help="完了済み technical Run を verify して昇格する")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--media-settings", type=Path)
    args = parser.parse_args()
    if not args.run_id and ((args.mode in {"I2VA", "FL2VA"} and not args.first_asset)
                            or (args.mode == "FL2VA" and not args.last_asset)
                            or (args.mode == "T2VA" and (args.first_asset or args.last_asset))
                            or (args.mode == "I2VA" and args.last_asset)
                            or bool(args.prompt) == bool(args.prompt_file)
                            or args.seed is None or args.media_settings is None):
        parser.error("mode に合う Asset、prompt または prompt-file、seed、media settings が必要です")
    action = verify_and_promote if args.run_id else create_technical_run
    print(json.dumps(asyncio.run(action(args, _shared_operator())), ensure_ascii=False))


if __name__ == "__main__":
    main()
