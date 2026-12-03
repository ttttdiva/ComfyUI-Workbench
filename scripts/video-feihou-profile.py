"""FeiHou 固定候補の Registry 登録と無効 profile 作成。"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import re
from dataclasses import replace
from pathlib import Path

from generation_studio.comfy import HttpComfyAdapter, _decode_comfy_mapping
from generation_studio.database import create_engine, create_session_factory
from generation_studio.h3_feihou_registry import (
    build_feihou_definition,
    promote_feihou_variant,
    stage_feihou_variant,
    validate_feihou_dependencies,
)
from generation_studio.workflow import PostgresWorkflowRegistry, WorkflowRegistry, canonical_json

ROOT = Path(__file__).resolve().parents[1]
from generation_studio.h3_feihou_runtime import INTENT_DIR, check_dependencies, recheck_dependencies


def _intent_path(key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", key):
        raise ValueError("8～64文字の proof key が必要です")
    return INTENT_DIR / (key + ".json")


def _read_intent(path, *, version_id, graph_hash):
    intent = json.loads(path.read_text(encoding="utf8"))
    if (not isinstance(intent, dict) or intent.get("workflow_version_id") != version_id
            or intent.get("graph_hash") != graph_hash or intent.get("state") != "submitted"
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(intent.get("prompt_id") or ""))):
        raise ValueError("submitted FeiHou proof intent mismatch or uncertain submission")
    return intent


async def _require_staged(factory, scope, workflow_id, render_id, video_id, compiled):
    from generation_studio.models import RenderProfileRecord, VideoProfileRecord, WorkflowVersion
    from sqlalchemy import select
    async with factory() as session:
        async def row(cls, key):
            return await session.scalar(select(cls).where(cls.id == key, cls.workspace_id == scope.workspace_id,
                cls.project_id == scope.project_id))
        workflow, render, video = await row(WorkflowVersion, workflow_id), await row(RenderProfileRecord, render_id), await row(VideoProfileRecord, video_id)
        if (workflow is None or workflow.immutable is not True or workflow.definition_hash != compiled.definition_hash
                or workflow.compiled_graph_hash != compiled.compiled_graph_hash or workflow.compiled_graph_json != compiled.compiled_graph
                or workflow.studio_definition_json != compiled.definition.model_dump(mode="json")
                or render is None or video is None or render.enabled is not False or video.enabled is not False
                or render.verification != "unverified" or video.verification != "unverified"
                or render.workflow_version_id != workflow_id or video.workflow_version_id != workflow_id or video.render_profile_id != render_id):
            raise ValueError("exact disabled FeiHou profile must be staged before proof")


def _probe():
    source = ROOT / "scripts" / "video-provision-h3-relay.py"
    spec = importlib.util.spec_from_file_location("feihou_relay_probe", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("trusted probe unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.make_hidden_video_probe()


async def run(args):
    spec = importlib.util.spec_from_file_location("feihou_scope_helper", ROOT / "scripts" / "video-provision-fl2va.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("scope helper unavailable")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    config, scope = helper._server_issued_scope(args.config, require_write=True)
    host, port = config.get("comfy_host") or "127.0.0.1", int(config.get("comfy_port") or 8188)
    if host not in ("localhost", "127.0.0.1") or port != 8188:
        raise ValueError("only local Comfy is supported")
    adapter = HttpComfyAdapter(f"http://{host}:{port}")
    info = _decode_comfy_mapping(await adapter._request("GET", "/object_info"), "/object_info")
    options = {"model": args.model, "text_encoder_name": args.encoder, "video_vae_name": args.video_vae,
                   "audio_vae_name": args.audio_vae, "latent_upscaler_name": args.upscaler}
    definition = build_feihou_definition(info, **options)
    compiled = WorkflowRegistry().register(definition)
    # PostgreSQL Registry and provider history hash UTF-8 canonical JSON;
    # the in-memory fake's graph hash uses escaped non-ASCII JSON instead.
    compiled = replace(compiled, compiled_graph_hash=hashlib.sha256(canonical_json(compiled.compiled_graph).encode()).hexdigest())
    engine = create_engine(helper._database_url(config))
    try:
        factory = create_session_factory(engine)
        registry = PostgresWorkflowRegistry(factory)
        if args.action == "register":
            payload = {**definition.model_dump(mode="json"), "api_graph": compiled.compiled_graph}
            version = await registry.create_definition(scope, payload,
                idempotency_key="feihou-register-" + compiled.definition_hash)
            if version.get("definition_hash") != compiled.definition_hash or version.get("compiled_graph_hash") != compiled.compiled_graph_hash:
                raise ValueError("registered hashes do not match candidate")
            return {key: version[key] for key in ("workflow_version_id", "workflow_definition_id", "definition_hash",
                "compiled_graph_hash", "immutable", "verification", "active") if key in version}
        if args.action == "stage":
            if not args.workflow_version_id:
                raise ValueError("--workflow-version-id required")
            token = hashlib.sha256(args.workflow_version_id.encode()).hexdigest()[:20]
            async with factory() as session, session.begin():
                return await stage_feihou_variant(session, scope, object_info=info, **options,
                    workflow_id=args.workflow_version_id, render_id="rpf_feihou_" + token, video_id="vpf_feihou_" + token)
        if not args.workflow_version_id:
            raise ValueError("--workflow-version-id required")
        path = _intent_path(args.proof_key)
        token = hashlib.sha256(args.workflow_version_id.encode()).hexdigest()[:20]
        render_id, video_id = "rpf_feihou_" + token, "vpf_feihou_" + token
        await _require_staged(factory, scope, args.workflow_version_id, render_id, video_id, compiled)
        binding = definition.runtime_bindings["feihou"]
        if args.action == "run-proof":
            INTENT_DIR.mkdir(parents=True, exist_ok=True)
            fingerprints = await check_dependencies(binding, config)
            validate_feihou_dependencies(fingerprints, args.model)
            preflight = await registry.validate(scope, args.workflow_version_id, adapter=adapter)
            if preflight.get("preflight") != "ready":
                raise ValueError("FeiHou Registry preflight is not ready")
            queue = await adapter.queue()
            if not isinstance(queue, dict) or queue.get("queue_running") != [] or queue.get("queue_pending") != []:
                raise ValueError("Comfy queue is busy or unavailable")
            intent = {"state": "submitting", "workflow_version_id": args.workflow_version_id,
                      "graph_hash": compiled.compiled_graph_hash, "dependency_fingerprints": fingerprints}
            with path.open("x", encoding="utf8") as stream:
                json.dump(intent, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            submitted = await adapter.submit_utility(compiled.compiled_graph,
                client_id="prn_" + hashlib.sha256(args.proof_key.encode()).hexdigest()[:24])
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", submitted.prompt_id):
                raise ValueError("submission outcome uncertain; reconcile the retained intent")
            intent.update(state="submitted", prompt_id=submitted.prompt_id)
            with path.open("w", encoding="utf8") as stream:
                json.dump(intent, stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            return {"status": "SUBMITTED", "prompt_id": submitted.prompt_id, "proof_key": args.proof_key}
        intent = _read_intent(path, version_id=args.workflow_version_id, graph_hash=compiled.compiled_graph_hash)
        if args.action in ("verify", "verify-promote"):
            history = await adapter.history(intent["prompt_id"])
            status = history.get("status") if isinstance(history, dict) else None
            if not isinstance(status, dict) or status.get("completed") is not True:
                return {"status": "PENDING", "prompt_id": intent["prompt_id"]}
            fingerprints = await check_dependencies(binding, config)
            validate_feihou_dependencies(fingerprints, args.model)
            if fingerprints != intent.get("dependency_fingerprints"):
                raise ValueError("dependencies changed since submission")
            evidence = {"prompt_id": intent["prompt_id"], "source_hash": compiled.compiled_graph_hash,
                        "compiled_graph_hash": compiled.compiled_graph_hash}
            verified = await registry.verify(scope, args.workflow_version_id, evidence, adapter=adapter,
                idempotency_key="feihou-verify-" + args.proof_key)
            if args.action == "verify":
                return {key: verified[key] for key in ("workflow_version_id", "definition_hash", "compiled_graph_hash",
                    "immutable", "verification", "active", "evidence") if key in verified}
        if args.action in ("promote", "verify-promote"):
            async def dependencies(pin):
                if args.action == "verify-promote":
                    await asyncio.to_thread(recheck_dependencies, pin, fingerprints, config)
                    result = fingerprints
                else:
                    result = await check_dependencies(pin, config)
                if result != intent.get("dependency_fingerprints"):
                    raise ValueError("dependencies changed since submission")
                return result
            async with factory() as session, session.begin():
                result = await promote_feihou_variant(session, scope, object_info=info, **options,
                    workflow_id=args.workflow_version_id, render_id=render_id, video_id=video_id,
                    adapter=adapter, check_dependencies=dependencies, probe_output=_probe())
            path.unlink()
            try:
                INTENT_DIR.rmdir()
            except OSError:
                pass
            return result
        raise ValueError("unsupported action")
    finally:
        await engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "stage", "run-proof", "verify", "promote", "verify-promote"))
    parser.add_argument("--model", required=True, choices=("v0.6-bf16", "v0.6-int8-convrot-v2"))
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--video-vae", required=True)
    parser.add_argument("--audio-vae", required=True)
    parser.add_argument("--upscaler", required=True)
    parser.add_argument("--workflow-version-id")
    parser.add_argument("--proof-key")
    parser.add_argument("--config", type=Path, default=ROOT / "runtime/generation-studio/config.json")
    print(json.dumps(asyncio.run(run(parser.parse_args())), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
