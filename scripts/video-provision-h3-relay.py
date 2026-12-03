"""H3 Relayの未昇格Registry候補を生成するCPU専用operator。"""
from __future__ import annotations

import argparse
import json
from datetime import UTC
from pathlib import Path

from generation_studio.comfy import comfy_unet_model_id
from generation_studio.h3_relay import (
    BASE_RECIPE_ID,
    LANCZOS_RECIPE_ID,
    RECIPE_ID,
    candidate_workflow_definition,
    validate_candidate_metadata,
    validate_relay_candidate,
)
from generation_studio.workflow import WorkflowRegistry, validate_api_graph


def build_registration(method: str, hires: bool, *, upscaler: str = "animesr", video_vae_id: str = "official") -> dict:
    if method not in ("h3", "h3_fast_tail") or type(hires) is not bool or video_vae_id not in ("official", "seamless_anime"):
        raise ValueError("未対応の生成方式、高解像度設定または動画VAEです")
    if upscaler not in ("animesr", "lanczos") or (not hires and upscaler != "animesr"):
        raise ValueError("未対応のupscalerです")
    recipe_id = (LANCZOS_RECIPE_ID if upscaler == "lanczos" else RECIPE_ID) if hires else BASE_RECIPE_ID
    definition = candidate_workflow_definition(recipe_id=recipe_id, method=method, video_vae_id=video_vae_id)
    graph = validate_api_graph(definition.graph_template, allow_empty=False)
    record = WorkflowRegistry().register(definition)
    if record.compiled_graph != graph:
        raise ValueError("Registry候補のgraphが一致しません")
    model_id = comfy_unet_model_id(graph["1"]["inputs"]["unet_name"])
    return {
        "status": "unverified", "enabled": False,
        "definition_hash": record.definition_hash,
        "compiled_graph_hash": record.compiled_graph_hash,
        "registration_payload": {**definition.model_dump(mode="json"), "api_graph": graph},
        "profile": {"purpose": "video_prompt", "generation_method": method,
                    "relay_hires": hires, "generation_model_ids": [model_id],
                    "supported_codecs": ["h264"], "supports_audio": True,
                    "verification": "unverified", "enabled": False},
    }


async def register_candidate(registry, scope, *, method: str, hires: bool, upscaler: str = "animesr", video_vae_id: str = "official") -> dict:
    """既存Registry APIのみを呼び、未検証profile案を返す。昇格は行わない。"""
    plan = build_registration(method, hires, upscaler=upscaler, video_vae_id=video_vae_id)
    key = f"h3-relay-{method}-{int(hires)}-{plan['compiled_graph_hash'][:16]}"
    version = await registry.create_definition(scope, plan["registration_payload"], idempotency_key=key)
    if (version.get("compiled_graph_hash") != plan["compiled_graph_hash"]
            or version.get("definition_hash") != plan["definition_hash"]):
        raise ValueError("Registryが返した定義またはgraph hashが候補と一致しません")
    return {"version": version, "profile": plan["profile"]}


async def inspect_registered_candidate(registry, scope, *, version_id: str, method: str,
                                       hires: bool, upscaler: str = "animesr", video_vae_id: str = "official") -> dict:
    """Read back a scoped Registry version without promoting or writing it."""
    plan = build_registration(method, hires, upscaler=upscaler, video_vae_id=video_vae_id)
    version = await registry.get_version(scope, version_id)
    bindings = plan["registration_payload"]["runtime_bindings"]
    recipe_id = bindings["candidate_recipe_id"]
    if (not isinstance(version, dict) or version.get("workflow_version_id") != version_id
            or version.get("immutable") is not True
            or version.get("compiled_graph_hash") != plan["compiled_graph_hash"]
            or version.get("definition_hash") != plan["definition_hash"]):
        raise ValueError("登録済み候補のidentityまたはhashが一致しません")
    definition = version.get("studio_definition")
    if not isinstance(definition, dict):
        raise TypeError("登録済み候補の定義がありません")
    validate_candidate_metadata(definition.get("runtime_bindings"), recipe_id=recipe_id, method=method, video_vae_id=video_vae_id)
    validate_relay_candidate(version.get("compiled_graph"), recipe_id=recipe_id, method=method, video_vae_id=video_vae_id)
    expected_definition = {key: value for key, value in plan["registration_payload"].items() if key != "api_graph"}
    if json.dumps(definition, sort_keys=True, allow_nan=False) != json.dumps(expected_definition, sort_keys=True, allow_nan=False):
        raise ValueError("登録済み候補の定義が一致しません")
    return {"status": "CANDIDATE_MATCHED", "workflow_version_id": version_id,
            "compiled_graph_hash": plan["compiled_graph_hash"],
            "promotion_supported": False,
            "reason": "Registryの固定hash gateと両出力・依存readbackの統合が未完了です"}



REGISTERED_VERSIONS = {
    ("h3", False): "wfv_Y9rWfnJrQgC0T-dOkT8VhPe1",
    ("h3_fast_tail", False): "wfv_azLC_9_f-ndmxMKS4aN2BMID",
    ("h3", True): "wfv_ZjQHu1H_ykL0jxYgGcuywK8p",
    ("h3_fast_tail", True): "wfv_CdpfsXDDLfVCGM_uPfh9zQ39",
}


def is_supported_version(method: str, hires: bool, version_id: str, video_vae_id: str) -> bool:
    import re
    if method not in ("h3", "h3_fast_tail") or type(hires) is not bool:
        return False
    if video_vae_id == "official":
        return REGISTERED_VERSIONS.get((method, hires)) == version_id
    return (video_vae_id == "seamless_anime" and isinstance(version_id, str)
            and re.fullmatch(r"wfv_[A-Za-z0-9_-]{8,60}", version_id) is not None
            and version_id not in REGISTERED_VERSIONS.values())


async def stage_candidate(session, scope, *, method: str, hires: bool, version_id: str, read_only: bool = False, video_vae_id: str = "official") -> dict:
    """同一scopeの固定versionに無効profileだけを追加。transactionは呼出元が所有。"""
    import hashlib

    from generation_studio.core import _workflow_selector_id
    from generation_studio.models import RenderProfileRecord, VideoProfileRecord, WorkflowVersion
    from generation_studio.workflow import _assert_immutable_hashes
    from sqlalchemy import select

    plan = build_registration(method, hires, video_vae_id=video_vae_id)
    if not scope.can_admin() or not is_supported_version(method, hires, version_id, video_vae_id):
        raise ValueError("管理者scopeまたは固定versionが不一致です")
    workflow = await session.scalar(select(WorkflowVersion).where(
        WorkflowVersion.id == version_id, WorkflowVersion.workspace_id == scope.workspace_id,
        WorkflowVersion.project_id == scope.project_id).with_for_update())
    if workflow is None or workflow.immutable is not True:
        raise ValueError("固定workflowがありません")
    _assert_immutable_hashes(workflow)
    semantic = workflow.studio_definition_json or {}
    expected = {key: value for key, value in plan["registration_payload"].items() if key != "api_graph"}
    if (workflow.definition_hash != plan["definition_hash"] or workflow.compiled_graph_hash != plan["compiled_graph_hash"]
            or workflow.compiled_graph_json != plan["registration_payload"]["api_graph"]
            or json.dumps(semantic, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True, allow_nan=False)):
        raise ValueError("登録versionが固定候補と一致しません")
    token = hashlib.sha256(version_id.encode()).hexdigest()[:20]
    render_id, video_id = "rpf_h3relay_" + token, "vpf_h3relay_" + token
    selector_id = _workflow_selector_id(version_id, render_id)
    existing_render = await session.scalar(select(RenderProfileRecord).where(RenderProfileRecord.id == render_id).with_for_update())
    existing_video = await session.scalar(select(VideoProfileRecord).where(VideoProfileRecord.id == video_id).with_for_update())
    if existing_render is not None or existing_video is not None:
        if (existing_render is None or existing_video is None
                or existing_render.workspace_id != scope.workspace_id or existing_video.workspace_id != scope.workspace_id
                or existing_render.project_id != scope.project_id or existing_video.project_id != scope.project_id
                or existing_render.workflow_version_id != version_id or existing_video.workflow_version_id != version_id
                or existing_video.workflow_selector_id != selector_id or existing_video.render_profile_id != render_id
                or existing_render.enabled is not False or existing_video.enabled is not False
                or existing_render.verification != "unverified" or existing_video.verification != "unverified"
                or existing_render.required_models_json != plan["registration_payload"]["required_models"]
                or existing_render.required_custom_nodes_json != plan["registration_payload"]["required_custom_nodes"]
                or existing_render.capability_ids_json != [] or existing_video.pipeline_preset_ids_json != []
                or existing_video.purpose != "video_prompt" or existing_video.supported_codecs_json != ["h264"]
                or existing_video.supports_audio is not True or existing_video.supports_poster is not True
                or existing_video.generation_model_ids_json != plan["profile"]["generation_model_ids"]
                or existing_video.adapter_ids_json != ["wad_h3_native_20260906"]
                or existing_video.supported_binding_roles_json != []
                or existing_render.evidence_json != {"source": "h3_relay_operator_candidate", "compiled_graph_hash": plan["compiled_graph_hash"], "selector_id": selector_id}):
            raise ValueError("既存profileが同じ未検証候補ではありません")
        status = "ALREADY_STAGED_DISABLED"
    else:
        if read_only:
            raise ValueError("staged candidate is missing")
        session.add(RenderProfileRecord(id=render_id, workspace_id=scope.workspace_id, project_id=scope.project_id,
            label="H3 Relay candidate", workflow_version_id=version_id,
            required_models_json=plan["registration_payload"]["required_models"],
            required_custom_nodes_json=plan["registration_payload"]["required_custom_nodes"], capability_ids_json=[],
            enabled=False, verification="unverified", evidence_json={"source": "h3_relay_operator_candidate", "compiled_graph_hash": plan["compiled_graph_hash"], "selector_id": selector_id}))
        session.add(VideoProfileRecord(id=video_id, workspace_id=scope.workspace_id, project_id=scope.project_id,
            label="H3 Relay candidate", purpose="video_prompt", workflow_selector_id=selector_id,
            workflow_version_id=version_id, render_profile_id=render_id, generation_model_ids_json=plan["profile"]["generation_model_ids"],
            adapter_ids_json=["wad_h3_native_20260906"], pipeline_preset_ids_json=[], supported_binding_roles_json=[],
            supported_codecs_json=["h264"], supports_audio=True, supports_poster=True, verification="unverified", enabled=False))
        status = "STAGED_DISABLED_UNVERIFIED"
    return {"status": status, "workflow_version_id": version_id, "render_profile_id": render_id,
            "video_profile_id": video_id, "selector_id": selector_id}


async def stage_from_config(config_path: Path, *, method: str, hires: bool, version_id: str, video_vae_id: str = "official") -> dict:
    import importlib.util

    from generation_studio.database import create_engine, create_session_factory

    if not is_supported_version(method, hires, version_id, video_vae_id):
        raise ValueError("固定versionが不一致です")
    spec = importlib.util.spec_from_file_location("relay_scope_stage", Path(__file__).resolve().parent / "video-provision-fl2va.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("既存scope helperを読み込めません")
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    config, scope = helper._server_issued_scope(config_path, require_write=True)
    engine = create_engine(helper._database_url(config))
    try:
        async with create_session_factory(engine)() as session, session.begin():
            return await stage_candidate(session, scope, method=method, hires=hires, version_id=version_id, video_vae_id=video_vae_id)
    finally:
        await engine.dispose()


async def check_proof_from_config(config_path: Path, *, method: str, hires: bool, version_id: str) -> dict:
    """指定versionの所有proofだけをread-only再照合。昇格しない。"""
    import importlib.util

    from generation_studio.comfy import HttpComfyAdapter
    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.h3_relay_runtime import collect_known_relay_proof
    from generation_studio.workflow import PostgresWorkflowRegistry

    if REGISTERED_VERSIONS.get((method, hires)) != version_id or hires is not True:
        raise ValueError("固定Relay versionまたは所有proofがありません")
    spec = importlib.util.spec_from_file_location("relay_scope_readback", Path(__file__).resolve().parent / "video-provision-fl2va.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("既存scope helperを読み込めません")
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    config, scope = helper._server_issued_scope(config_path, require_write=False)
    host, port = config.get("comfy_host") or "127.0.0.1", int(config.get("comfy_port") or 8188)
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("Comfy readbackはloopbackだけを許可します")
    engine = create_engine(helper._database_url(config))
    try:
        registry = PostgresWorkflowRegistry(create_session_factory(engine))
        version = await registry.get_version(scope, version_id)
        adapter = HttpComfyAdapter(f"http://{host}:{port}")
        return await collect_known_relay_proof(version, method=method, hires=hires, adapter=adapter)
    finally:
        await engine.dispose()

async def register_from_config(config_path: Path, *, method: str, hires: bool, upscaler: str, video_vae_id: str = "official") -> dict:
    """明示呼出時だけ既存server scopeとRegistryを使って未検証版を登録する。"""
    import importlib.util

    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.workflow import PostgresWorkflowRegistry

    build_registration(method, hires, upscaler=upscaler, video_vae_id=video_vae_id)
    helper_path = Path(__file__).resolve().parent / "video-provision-fl2va.py"
    spec = importlib.util.spec_from_file_location("relay_existing_scope_helper", helper_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("既存のserver scope helperを読み込めません")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    config, scope = helper._server_issued_scope(config_path, require_write=True)
    engine = create_engine(helper._database_url(config))
    try:
        registry = PostgresWorkflowRegistry(create_session_factory(engine))
        return await register_candidate(registry, scope, method=method, hires=hires, upscaler=upscaler, video_vae_id=video_vae_id)
    finally:
        await engine.dispose()



def technical_receipt_path(proof_key: str) -> Path:
    import re
    if not isinstance(proof_key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", proof_key):
        raise ValueError("invalid proof key")
    return Path(__file__).resolve().parents[1] / ".runtime" / "qa" / "h3-relay-A-20261103" / "technical-proof" / (proof_key + ".json")



def make_hidden_video_probe():
    """Reuse the worker's trusted probe while hiding its Windows subprocess."""
    import subprocess
    import types

    from generation_studio.video_media import VideoProbePolicy

    from apps.worker.runner import StudioWorker

    class HiddenSubprocess:
        PIPE = subprocess.PIPE
        SubprocessError = subprocess.SubprocessError
        CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        @staticmethod
        def run(*args, **kwargs):
            kwargs["creationflags"] = kwargs.get("creationflags", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
            kwargs["cwd"] = str(Path(__file__).resolve().parents[1])
            return subprocess.run(*args, check=kwargs.pop("check", False), **kwargs)

    original = StudioWorker._probe_video_with_ffprobe
    namespace = dict(original.__globals__)
    namespace["subprocess"] = HiddenSubprocess
    probe_fn = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)
    probe_fn.__kwdefaults__ = original.__kwdefaults__

    async def probe(payload):
        return await probe_fn(None, payload, {"mime_type": "video/mp4"}, policy=VideoProbePolicy(require_poster=False))

    return probe


def promotion_digest(*, method: str, hires: bool, version_id: str, proof_key: str, video_vae_id: str = "official") -> str:
    from generation_studio.domain import body_digest
    plan = build_registration(method, hires, video_vae_id=video_vae_id)
    return body_digest({"version_id": version_id, "method": method, "hires": hires,
                        "proof_key": proof_key, "source_hash": plan["compiled_graph_hash"]})


async def promote_candidate(session, scope, *, method: str, hires: bool, version_id: str,
                            adapter, intent: dict, proof_key: str, config: dict, idempotency_key: str, video_vae_id: str = "official", probe_output=None) -> dict:
    """Enable only the exact staged candidate after rechecking the Registry smoke."""
    import re
    from collections.abc import Mapping

    from generation_studio.core import _workflow_selector_id
    from generation_studio.h3_relay_runtime import (
        check_technical_dependencies,
        collect_technical_proof,
    )
    from generation_studio.models import (
        RenderProfileRecord,
        VideoCapabilityRecord,
        VideoProfileRecord,
        WorkflowCapability,
        WorkflowDefinition,
        WorkflowVersion,
    )
    from generation_studio.workflow import PostgresWorkflowRegistry
    from sqlalchemy import select

    if not scope.can_admin() or not is_supported_version(method, hires, version_id, video_vae_id):
        raise ValueError("invalid scope or version")
    if not isinstance(idempotency_key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{8,128}", idempotency_key):
        raise ValueError("invalid idempotency key")
    plan = build_registration(method, hires, video_vae_id=video_vae_id)
    digest = promotion_digest(method=method, hires=hires, version_id=version_id, proof_key=proof_key, video_vae_id=video_vae_id)
    registry = PostgresWorkflowRegistry(None)
    replay = await registry._replay(session, scope, idempotency_key, "h3_relay_promotion", digest)
    if replay is not None:
        return replay
    await registry._load_version(session, scope, version_id, lock=True)
    staged = await stage_candidate(session, scope, method=method, hires=hires, version_id=version_id, read_only=True, video_vae_id=video_vae_id)
    async def scoped(cls, identifier):
        return await session.scalar(select(cls).where(cls.id == identifier, cls.workspace_id == scope.workspace_id,
            cls.project_id == scope.project_id).with_for_update())
    workflow = await scoped(WorkflowVersion, version_id)
    definition = await scoped(WorkflowDefinition, workflow.definition_id)
    render = await scoped(RenderProfileRecord, staged["render_profile_id"])
    video = await scoped(VideoProfileRecord, staged["video_profile_id"])
    smoke = await session.scalar(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == version_id,
        WorkflowCapability.capability == "runtime_smoke").with_for_update())
    if (definition is None or definition.active_version_id != version_id or smoke is None or smoke.available is not True
            or not isinstance(smoke.evidence_json, Mapping) or smoke.evidence_json.get("status") != "verified"):
        raise ValueError("verified active Registry smoke is required")
    checked = await collect_technical_proof(adapter=adapter, intent=intent, version_id=version_id,
        source_hash=plan["compiled_graph_hash"], method=method, hires=hires, proof_key=proof_key, video_vae_id=video_vae_id)
    if any(smoke.evidence_json.get(k) != checked[k] for k in checked):
        raise ValueError("Registry smoke differs from live proof")
    hashes = await check_technical_dependencies(config, hires=hires, method=method, video_vae_id=video_vae_id)
    selector_id = _workflow_selector_id(version_id, staged["render_profile_id"])
    names = ["text_to_video", "poster_generation", "cancel", "retry"]
    capabilities = list((await session.scalars(select(VideoCapabilityRecord).where(
        VideoCapabilityRecord.workspace_id == scope.workspace_id, VideoCapabilityRecord.project_id == scope.project_id,
        VideoCapabilityRecord.name.in_(names)).with_for_update())).all())
    if (len(capabilities) != len(names) or {row.name for row in capabilities} != set(names)
            or any(row.enabled is not True or row.verification != "verified" for row in capabilities)):
        raise ValueError("verified video capabilities are incomplete")
    vae_proof = None
    if video_vae_id == "seamless_anime":
        from generation_studio.h3_vae_runtime_proof import verify_relay_vae_runtime_proof
        vae_proof = await verify_relay_vae_runtime_proof(
            recipe_id=plan["registration_payload"]["runtime_bindings"]["candidate_recipe_id"], method=method,
            video_vae_id=video_vae_id, workflow_version_id=version_id, render_profile_id=render.id,
            source_graph=workflow.compiled_graph_json, runtime_bindings=plan["registration_payload"]["runtime_bindings"],
            smoke=smoke.evidence_json, adapter=adapter, probe_output=probe_output)
    for row in capabilities:
        for field, addition in (("workflow_selector_ids_json", selector_id), ("workflow_version_ids_json", version_id),
            ("render_profile_ids_json", render.id), ("generation_model_ids_json", plan["profile"]["generation_model_ids"][0]),
            ("adapter_ids_json", "wad_h3_native_20260906")):
            setattr(row, field, list(dict.fromkeys([*(getattr(row, field) or []), addition])))
    render.capability_ids_json = [row.id for row in capabilities]
    render.evidence_json = {**render.evidence_json, "source": "h3_relay_operator_runtime", "relay_runtime_proof": checked,
                            "dependency_sha256": hashes}
    if vae_proof is not None:
        render.evidence_json = {**render.evidence_json, "h3_vae_runtime_proof": vae_proof}
    render.enabled = video.enabled = True
    render.verification = video.verification = "verified"
    result = {"status": "PROMOTED", "selector_id": selector_id, "workflow_version_id": version_id,
              "video_profile_id": video.id, "render_profile_id": render.id, "prompt_id": checked["prompt_id"],
              "output_sha256": checked["output_sha256"]}
    session.add(registry._idempotency_row(scope, idempotency_key, digest, "h3_relay_promotion", result))
    await session.flush()
    return result


async def technical_operator(args, *, promote: bool) -> dict:
    import asyncio
    import importlib.util
    import os
    import re
    from contextlib import asynccontextmanager
    from datetime import datetime

    from generation_studio.comfy import HttpComfyAdapter
    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.h3_relay_runtime import (
        check_technical_capabilities,
        check_technical_dependencies,
        collect_technical_proof,
        submit_technical_proof,
        update_intent,
        validate_fresh_version,
    )
    from generation_studio.video import PostgresVideoWorkflowRegistry
    from generation_studio.workflow import PostgresWorkflowRegistry

    if not is_supported_version(args.method, args.hires, args.workflow_version_id, args.video_vae) or args.upscaler != "animesr":
        raise ValueError("fixed registered version mismatch")
    path = technical_receipt_path(args.proof_key)
    spec = importlib.util.spec_from_file_location("relay_scope_technical", Path(__file__).resolve().parent / "video-provision-fl2va.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("scope helper unavailable")
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    config, scope = helper._server_issued_scope(args.config, require_write=True)
    if not scope.can_admin():
        raise ValueError("administrator scope required")
    host, port = config.get("comfy_host") or "127.0.0.1", int(config.get("comfy_port") or 8188)
    if host not in ("localhost", "127.0.0.1") or port != 8188:
        raise ValueError("unknown Comfy endpoint")
    adapter = HttpComfyAdapter(f"http://{host}:{port}")
    engine = create_engine(helper._database_url(config)); factory = create_session_factory(engine)
    registry = PostgresWorkflowRegistry(factory)
    previous_root = os.environ.get("GENERATION_STUDIO_COMFY_ROOT")
    comfy_root = config.get("comfy_root")
    if not isinstance(comfy_root, str) or not comfy_root:
        await engine.dispose()
        raise ValueError("normal Comfy root is required")
    os.environ["GENERATION_STUDIO_COMFY_ROOT"] = comfy_root
    try:
        version = await registry.get_version(scope, args.workflow_version_id)
        validate_fresh_version(version, version_id=args.workflow_version_id, method=args.method, hires=args.hires, video_vae_id=args.video_vae)
        replay = None
        async with factory() as session, session.begin():
            if promote:
                if not isinstance(args.idempotency_key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{8,100}", args.idempotency_key):
                    raise ValueError("invalid idempotency key")
                digest = promotion_digest(method=args.method, hires=args.hires, version_id=args.workflow_version_id, proof_key=args.proof_key, video_vae_id=args.video_vae)
                replay = await registry._replay(session, scope, args.idempotency_key, "h3_relay_promotion", digest)
            if replay is None:
                await stage_candidate(session, scope, method=args.method, hires=args.hires, version_id=args.workflow_version_id, read_only=True, video_vae_id=args.video_vae)
        check_technical_capabilities(await adapter.capabilities(), method=args.method, hires=args.hires, video_vae_id=args.video_vae)
        dependency_hashes = await check_technical_dependencies(config, hires=args.hires, method=args.method, video_vae_id=args.video_vae)
        plan = build_registration(args.method, args.hires, video_vae_id=args.video_vae); source_hash = plan["compiled_graph_hash"]
        if not promote:
            if not path.exists():
                queue = await adapter.queue()
                if (not isinstance(queue, dict) or not isinstance(queue.get("queue_running"), list)
                        or not isinstance(queue.get("queue_pending"), list) or queue["queue_running"] or queue["queue_pending"]):
                    raise ValueError("Comfy queue is busy or unavailable")
            intent = await submit_technical_proof(adapter=adapter, path=path, version_id=args.workflow_version_id,
                source_hash=source_hash, method=args.method, hires=args.hires, proof_key=args.proof_key, video_vae_id=args.video_vae)
            print(json.dumps({"status": "SUBMITTED" if intent["state"] == "submitted" else "RECHECKING_COMPLETED", "prompt_id": intent["prompt_id"], "proof_key": args.proof_key}), flush=True)
            deadline = asyncio.get_running_loop().time() + 1800
            while True:
                history = await adapter.history(intent["prompt_id"])
                status = history.get("status") if isinstance(history, dict) else None
                if isinstance(status, dict) and status.get("completed") is True:
                    break
                if isinstance(status, dict) and status.get("status_str") in ("error", "failed"):
                    raise ValueError("Comfy proof failed; intent is retained")
                if asyncio.get_running_loop().time() >= deadline:
                    return {"status": "PENDING", "prompt_id": intent["prompt_id"], "proof_key": args.proof_key}
                await asyncio.sleep(5)
            media = {}
            evidence = await collect_technical_proof(adapter=adapter, intent=intent, version_id=args.workflow_version_id,
                source_hash=source_hash, method=args.method, hires=args.hires, proof_key=args.proof_key, details=media, video_vae_id=args.video_vae)
            intent.update(state="completed", evidence=evidence, media=media, dependency_sha256=dependency_hashes, completed_at_utc=datetime.now(UTC).isoformat()); update_intent(path, intent)
            return {"status": "PROOF_RECHECKED", "proof_key": args.proof_key, **evidence}
        intent = json.loads(path.read_text(encoding="utf8"))
        if intent.get("state") != "completed":
            raise ValueError("completed proof required")
        media = {}
        evidence = await collect_technical_proof(adapter=adapter, intent=intent, version_id=args.workflow_version_id,
            source_hash=source_hash, method=args.method, hires=args.hires, proof_key=args.proof_key, details=media, video_vae_id=args.video_vae)
        if (intent.get("evidence") != evidence or intent.get("media") != media
                or intent.get("dependency_sha256") != dependency_hashes):
            raise ValueError("proof receipt differs from live output")
        if replay is None:
            validation = await registry.validate(scope, args.workflow_version_id, adapter=adapter)
            if validation.get("preflight") != "ready":
                raise ValueError("workflow preflight blocked")
            await registry.verify(scope, args.workflow_version_id, evidence, adapter=adapter, idempotency_key=args.idempotency_key + ":verify")
        probe_output = make_hidden_video_probe()
        async with factory() as session, session.begin():
            result = await promote_candidate(session, scope, method=args.method, hires=args.hires, version_id=args.workflow_version_id,
                adapter=adapter, intent=intent, proof_key=args.proof_key, config=config, idempotency_key=args.idempotency_key, video_vae_id=args.video_vae, probe_output=probe_output)
            @asynccontextmanager
            async def same_session():
                yield session
            allowed = {x.strip() for x in os.environ.get("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "").split(",") if x.strip()}
            selectors = PostgresVideoWorkflowRegistry(same_session, allowed_selector_ids=allowed)
            selected = await selectors.resolve_video_selector(scope, result["selector_id"], workflow_version_id=args.workflow_version_id,
                model_id=plan["profile"]["generation_model_ids"][0], adapter_id="wad_h3_native_20260906")
            candidate = selected.evidence.get("h3_candidate") or {}
            canvas = candidate.get("verified_canvas") or {}
            if (selected.evidence.get("profile_id") != result["video_profile_id"] or candidate.get("generation_method") != args.method
                    or candidate.get("relay_hires") is not args.hires or candidate.get("variant_group") != "h3_t2va_960x544_124f"
                    or canvas != {"width": 960, "height": 544, "frame_count": 124, "fps": 24,
                                  "final_width": 1920 if args.hires else 960, "final_height": 1088 if args.hires else 544}
                    or selected.evidence.get("video_vae_id", "official") != args.video_vae
                    or (selected.evidence.get("defaults") or {}).get("denoise") != 1.0):
                raise ValueError("post-promotion selector readback mismatch")
            return result
    finally:
        await engine.dispose()
        if previous_root is None:
            os.environ.pop("GENERATION_STUDIO_COMFY_ROOT", None)
        else:
            os.environ["GENERATION_STUDIO_COMFY_ROOT"] = previous_root

def main() -> None:
    parser = argparse.ArgumentParser(description="未昇格のH3候補payloadを標準出力に表示する")
    parser.add_argument("--method", choices=("h3", "h3_fast_tail"), required=True)
    parser.add_argument("--hires", action="store_true")
    parser.add_argument("--upscaler", choices=("animesr", "lanczos"), default="animesr")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--register", action="store_true", help="未検証workflow versionを登録")
    action.add_argument("--stage", action="store_true", help="固定versionの無効profileをstage")
    action.add_argument("--check-proof", action="store_true", help="所有Relay proofをread-only再照合")
    action.add_argument("--run-proof", action="store_true", help="固定技術proofを送信・回収")
    action.add_argument("--promote", action="store_true", help="検証済み固定proofを照合して昇格")
    parser.add_argument("--proof-key")
    parser.add_argument("--idempotency-key")
    parser.add_argument("--video-vae", choices=("official", "seamless_anime"), default="official")
    parser.add_argument("--workflow-version-id")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "runtime" / "generation-studio" / "config.json")
    args = parser.parse_args()
    if args.run_proof or args.promote:
        import asyncio
        if not args.workflow_version_id or not args.proof_key or (args.promote and not args.idempotency_key):
            parser.error("--run-proof/--promoteには固定versionとproof-keyが必要です。promoteにはidempotency-keyも必要です")
        result = asyncio.run(technical_operator(args, promote=args.promote))
    elif args.register:
        import asyncio
        result = asyncio.run(register_from_config(args.config, method=args.method, hires=args.hires, upscaler=args.upscaler, video_vae_id=args.video_vae))
    elif args.stage:
        import asyncio
        if args.upscaler != "animesr" or not args.workflow_version_id:
            parser.error("--stageには固定AnimeSR version IDが必要です")
        result = asyncio.run(stage_from_config(args.config, method=args.method, hires=args.hires, version_id=args.workflow_version_id, video_vae_id=args.video_vae))
    elif args.check_proof:
        import asyncio
        if args.video_vae != "official" or args.upscaler != "animesr" or not args.workflow_version_id:
            parser.error("--check-proofには固定AnimeSR version IDが必要です")
        result = asyncio.run(check_proof_from_config(args.config, method=args.method, hires=args.hires, version_id=args.workflow_version_id))
    else:
        result = build_registration(args.method, args.hires, upscaler=args.upscaler, video_vae_id=args.video_vae)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
