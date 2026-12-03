"""公式 H3 alias の初回 proof と profile bridge を操作する。"""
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
        raise RuntimeError("operator helper unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def enqueue(factory, registry, scope, adapter, args):
    from generation_studio.h3_official_alias_proof import (
        _server_pin,
        create_official_alias_technical_run,
    )
    if not scope.can_admin() or not scope.project_id:
        raise ValueError("project administrator required")
    settings = json.loads(args.media_settings.read_text(encoding="utf-8-sig"))
    if not isinstance(settings, dict):
        raise TypeError("media settings must be an object")
    prompt = args.prompt_file.read_text(encoding="utf-8-sig")
    # validate は capability を commit する。先に正式 helper の全 guard を
    # rollback 専用 transaction で通し、不正入力で capability を更新しない。
    async with factory() as session, session.begin() as transaction:
        pin = await _server_pin(session, scope, args.workflow_id)
        if pin.graph_hash != args.graph_hash:
            raise ValueError("candidate graph pin mismatch")
        await create_official_alias_technical_run(session, scope, pin=pin, model_id=args.model_id,
            prompt=prompt, seed=args.seed, media_settings=settings, idempotency_key=args.run_key)
        await transaction.rollback()
    result = await registry.validate(scope, args.workflow_id, adapter=adapter)
    if result.get("preflight") != "ready":
        raise ValueError("Registry preflight not ready")
    async with factory() as session, session.begin():
        pin = await _server_pin(session, scope, args.workflow_id)
        if pin.graph_hash != args.graph_hash:
            raise ValueError("candidate graph pin mismatch")
        run = await create_official_alias_technical_run(session, scope, pin=pin, model_id=args.model_id,
            prompt=prompt, seed=args.seed, media_settings=settings, idempotency_key=args.run_key)
    return {"status": "QUEUED", "workflow_version_id": pin.version_id, "run_id": run.run_id}


async def verify_bridge(factory, registry, scope, adapter, storage, args):
    from generation_studio.comfy import OutputReference
    from generation_studio.h3_official_alias_profiles import bridge_official_alias_profiles
    from generation_studio.h3_official_alias_proof import (
        _server_pin,
        get_official_alias_technical_proof,
    )
    from generation_studio.models import Run
    from generation_studio.video import PostgresVideoWorkflowRegistry
    from sqlalchemy import select
    if not scope.can_admin() or not scope.project_id:
        raise ValueError("project administrator required")
    proof = await get_official_alias_technical_proof(factory, scope, version_id=args.workflow_id,
        run_id=args.run_id, run_key=args.run_key)
    async with factory() as session:
        pin = await _server_pin(session, scope, args.workflow_id)
        run = await session.scalar(select(Run).where(Run.id == args.run_id,
            Run.workspace_id == scope.workspace_id, Run.project_id == scope.project_id))
        if (pin.graph_hash != args.graph_hash or proof["compiled_graph_hash"] != args.graph_hash
                or run is None or run.status != "succeeded" or not run.prompt_id
                or (run.request_json or {}).get("model_id") != args.model_id):
            raise ValueError("candidate or successful Run mismatch")
        prompt_id, graph = run.prompt_id, proof["compiled_graph"]
    nodes = [key for key, node in graph.items() if isinstance(node, dict)
             and node.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
    if len(nodes) != 1:
        raise ValueError("output node ambiguous")
    node_id = nodes[0]
    history = await adapter.history(prompt_id)
    item = _helper("alias_native_output", "video-native-fl2va-technical-run.py")._certified_video_output(prompt_id, history, node_id)
    ref = {"node_id": node_id, "filename": item.filename, "subfolder": item.subfolder, "type": item.file_type}
    payload = await adapter.fetch_output(OutputReference(prompt_id, node_id, item.filename, item.subfolder, "output"))
    if not payload:
        raise ValueError("output bytes missing")
    evidence = {"prompt_id": prompt_id, "source_hash": pin.graph_hash, "compiled_graph_hash": pin.graph_hash,
                "output_reference": ref, "output_sha256": hashlib.sha256(payload).hexdigest()}
    await registry.verify(scope, args.workflow_id, evidence, adapter=adapter,
                          idempotency_key=args.verify_key, _storage=storage)
    async with factory() as session, session.begin():
        result = await bridge_official_alias_profiles(session, scope, workflow_id=args.workflow_id,
            render_id=args.render_id, video_id=args.video_id, adapter=adapter, storage=storage)
        @asynccontextmanager
        async def same_session():
            yield session
        allow = {x.strip() for x in os.environ.get("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "").split(",") if x.strip()}
        selected = await PostgresVideoWorkflowRegistry(same_session, allowed_selector_ids=allow).resolve_video_selector(
            scope, result["selector_id"], workflow_version_id=args.workflow_id, model_id=args.model_id)
        if (selected.render_profile_id != args.render_id or result["model_id"] != args.model_id
                or not selected.evidence.get("supported_codecs")):
            raise ValueError("profile readback mismatch")
    return {"status": "BRIDGED", **result, "run_id": args.run_id, "output_sha256": evidence["output_sha256"]}


async def recover_output(factory, scope, args):
    """既存の alias proof 出力だけを通常 worker の回収対象にする。"""
    from generation_studio.h3_official_alias_proof import _server_pin
    from generation_studio.models import Run
    from generation_studio.repository import PostgresRunStore
    from sqlalchemy import select

    if not scope.can_admin() or not scope.project_id:
        raise ValueError("project administrator required")
    async with factory() as session:
        pin = await _server_pin(session, scope, args.workflow_id)
        request = await session.scalar(select(Run.request_json).where(
            Run.id == args.run_id, Run.workspace_id == scope.workspace_id,
            Run.project_id == scope.project_id,
        ))
        if (pin.graph_hash != args.graph_hash or not isinstance(request, dict)
                or request.get("workflow_version_id") != args.workflow_id):
            raise ValueError("candidate or Run mismatch")
    run = await PostgresRunStore(factory).resume_h3_official_alias_output(
        scope, args.run_id, args.prompt_id, args.recovery_key, args.expected_sha256,
    )
    return {"status": run.status.value, "run_id": run.run_id, "prompt_id": run.prompt_id}


async def from_config(args):
    from generation_studio.comfy import HttpComfyAdapter
    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.storage import CasStorage
    from generation_studio.workflow import PostgresWorkflowRegistry
    helper = _helper("alias_auth", "video-provision-fl2va.py")
    native = _helper("alias_native_config", "video-native-fl2va-technical-run.py")
    config, scope = helper._server_issued_scope(args.config, require_write=True)
    if not scope.can_admin() or not scope.project_id:
        raise ValueError("project administrator required")
    if args.action == "recover-output":
        engine = create_engine(helper._database_url(config))
        try:
            return await recover_output(create_session_factory(engine), scope, args)
        finally:
            await engine.dispose()
    url = native._comfy_url(config)
    cas_root, comfy_root = config.get("cas_root"), config.get("comfy_root")
    if not isinstance(cas_root, str) or not Path(cas_root).is_dir():
        raise ValueError("CAS root missing")
    if args.action == "verify-bridge" and (not isinstance(comfy_root, str) or not Path(comfy_root).is_dir()):
        raise ValueError("Comfy root missing")
    engine = create_engine(helper._database_url(config))
    try:
        factory = create_session_factory(engine)
        registry, adapter = PostgresWorkflowRegistry(factory), HttpComfyAdapter(url)
        if args.action == "enqueue":
            return await enqueue(factory, registry, scope, adapter, args)
        old_root = os.environ.get("GENERATION_STUDIO_COMFY_ROOT")
        os.environ["GENERATION_STUDIO_COMFY_ROOT"] = comfy_root
        try:
            return await verify_bridge(factory, registry, scope, adapter, CasStorage(cas_root), args)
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
    enqueue_parser = sub.add_parser("enqueue")
    verify_parser = sub.add_parser("verify-bridge")
    recover_parser = sub.add_parser("recover-output")
    for target in (enqueue_parser, verify_parser):
        for flag in ("workflow-id", "graph-hash", "model-id", "run-key"):
            target.add_argument("--" + flag, required=True)
    enqueue_parser.add_argument("--mode", choices=("T2VA",), required=True)
    enqueue_parser.add_argument("--prompt-file", type=Path, required=True)
    enqueue_parser.add_argument("--seed", type=int, required=True)
    enqueue_parser.add_argument("--media-settings", type=Path, required=True)
    for flag in ("run-id", "render-id", "video-id", "verify-key"):
        verify_parser.add_argument("--" + flag, required=True)
    for flag in ("workflow-id", "graph-hash", "run-id", "prompt-id", "recovery-key", "expected-sha256"):
        recover_parser.add_argument("--" + flag, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(asyncio.run(from_config(args)), ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001 - operator 境界では例外本文を出さない
        print(json.dumps({"status": "ERROR", "error_type": type(exc).__name__}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
