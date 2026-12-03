"""Pika登録payloadを構築し、明示時のみdisabled profileをstageする。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from generation_studio.comfy import comfy_unet_model_id
from generation_studio.pika_h3_flex import MODE_ROLES, build_pika_vae_variant, validate_pika_profile
from generation_studio.h3_video_vae import OFFICIAL, SEAMLESS_ANIME
from generation_studio.workflow import WorkflowDefinitionInput, validate_api_graph

ROOT = Path(__file__).resolve().parents[1]


def build_registration(mode: str, video_vae_id: str = OFFICIAL) -> dict:
    if mode not in MODE_ROLES:
        raise ValueError("unknown Pika mode")
    family = "ref2va" if mode == "RF2VA" else "fl2va"
    graph = json.loads((ROOT / "workflows" / f"pika-h3-flex-{family}-candidate_api.json").read_text(encoding="utf-8"))
    graph = build_pika_vae_variant(graph, "RF2VA" if mode == "RF2VA" else "FL2VA", video_vae_id=video_vae_id)
    validate_api_graph(graph, allow_empty=False)
    model = graph["1"]["inputs"]["unet_name"]
    model_id = comfy_unet_model_id(model)
    contract = validate_pika_profile(graph, mode, list(MODE_ROLES[mode]), model_id, video_vae_id=video_vae_id)
    definition = WorkflowDefinitionInput(
        name=f"Pika H3 Flex {mode}",
        description="候補。実loaderとGPU検証が完了するまで利用不可。480pは未対応。Ref2VAは画像または動画1件。",
        input_slots=("prompt", *MODE_ROLES[mode]), output_slots=("video",),
        required_models=(model, graph["2"]["inputs"]["lora_name"], graph["3"]["inputs"]["clip_name"], graph["4"]["inputs"]["vae_name"], graph["5"]["inputs"]["vae_name"]),
        runtime_bindings={"pika_h3_mode": mode, **({"video_vae_id": video_vae_id} if video_vae_id != OFFICIAL else {})}, graph_template=graph,
    )
    return {
        "status": "unverified", "enabled": False,
        "registration_payload": {**definition.model_dump(mode="json"), "api_graph": graph},
        "profile": {"label": f"Pika H3 Flex {mode}", "purpose": "video_prompt", "generation_model_ids": [model_id], "supported_binding_roles": list(MODE_ROLES[mode]), "supported_codecs": ["h264"], "supports_audio": True, "verification": "unverified", "enabled": False},
        "contract": contract,
    }


async def stage_candidate(session, scope, *, mode: str, workflow_version_id: str, render_profile_id: str, video_profile_id: str, adapter_id: str, video_vae_id: str = OFFICIAL) -> dict:
    """登録済みimmutable workflowにdisabled profileを追加する。commitは呼出元が所有。"""
    import re

    from generation_studio.core import _workflow_selector_id
    from generation_studio.models import RenderProfileRecord, VideoProfileRecord, WorkflowVersion
    from sqlalchemy import select

    for value, prefix in ((workflow_version_id, "wfv_"), (render_profile_id, "rpf_"), (video_profile_id, "vpf_"), (adapter_id, "wad_")):
        if not re.fullmatch(prefix + r"[A-Za-z0-9_-]{8,60}", value):
            raise ValueError("Pika operator identity is invalid")
    plan = build_registration(mode, video_vae_id)
    workflow = await session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == workflow_version_id, WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id).with_for_update())
    if workflow is None or workflow.immutable is not True or workflow.compiled_graph_hash != plan["contract"]["graph_hash"] or workflow.compiled_graph_json != plan["registration_payload"]["api_graph"]:
        raise ValueError("registered Pika workflow does not match the immutable candidate")
    definition = workflow.studio_definition_json or {}
    if ((definition.get("runtime_bindings") or {}) != plan["registration_payload"]["runtime_bindings"]
            or definition.get("required_models") != plan["registration_payload"]["required_models"]):
        raise ValueError("registered Pika workflow mode does not match")
    for cls, identifier in ((RenderProfileRecord, render_profile_id), (VideoProfileRecord, video_profile_id)):
        if await session.scalar(select(cls).where(cls.id == identifier)) is not None:
            raise ValueError("Pika candidate profile identity already exists")
    selector_id = _workflow_selector_id(workflow_version_id, render_profile_id)
    profile = plan["profile"]
    session.add(RenderProfileRecord(id=render_profile_id, workspace_id=scope.workspace_id, project_id=scope.project_id, label=profile["label"], workflow_version_id=workflow_version_id, required_models_json=plan["registration_payload"]["required_models"], required_custom_nodes_json=[], capability_ids_json=[], enabled=False, verification="unverified", evidence_json={"pika_h3": plan["contract"], "selector_id": selector_id}))
    session.add(VideoProfileRecord(id=video_profile_id, workspace_id=scope.workspace_id, project_id=scope.project_id, label=profile["label"], purpose="video_prompt", workflow_selector_id=selector_id, workflow_version_id=workflow_version_id, render_profile_id=render_profile_id, generation_model_ids_json=profile["generation_model_ids"], adapter_ids_json=[adapter_id], pipeline_preset_ids_json=[], supported_binding_roles_json=profile["supported_binding_roles"], supported_codecs_json=["h264"], supports_audio=True, supports_poster=True, verification="unverified", enabled=False))
    return {"selector_id": selector_id, "workflow_version_id": workflow_version_id, "render_profile_id": render_profile_id, "video_profile_id": video_profile_id, "status": "STAGED_DISABLED_UNVERIFIED"}



async def promote_candidate(session, scope, *, mode: str, workflow_version_id: str,
                            render_profile_id: str, video_profile_id: str, adapter_id: str,
                            adapter, probe_output, lora_file, idempotency_key: str, video_vae_id: str = OFFICIAL) -> dict:
    """Recheck a Registry proof and atomically enable exactly the staged rows.

    A direct Comfy success or a caller's verified flag is not a Registry proof.
    The immutable runtime_smoke row must already exist and be verified. No
    transport reservation or successful history is fabricated by this operator.
    Caller owns the transaction, including the selector readback before commit.
    """
    import re
    from collections.abc import Mapping

    from generation_studio.core import _workflow_selector_id
    from generation_studio.domain import body_digest, opaque_id
    from generation_studio.models import (RenderProfileRecord, VideoCapabilityRecord,
        VideoProfileRecord, WorkflowCapability, WorkflowDefinition, WorkflowVersion)
    from generation_studio.pika_h3_flex import verify_pika_runtime_proof
    from generation_studio.workflow import PostgresWorkflowRegistry, _assert_immutable_hashes
    from sqlalchemy import select

    if not scope.can_admin():
        raise ValueError("Pika promotion requires an administrator")
    identities = ((workflow_version_id, "wfv_"), (render_profile_id, "rpf_"),
                  (video_profile_id, "vpf_"), (adapter_id, "wad_"))
    if any(not isinstance(value, str) or not re.fullmatch(prefix + r"[A-Za-z0-9_-]{8,60}", value)
           for value, prefix in identities):
        raise ValueError("Pika operator identity is invalid")
    if not isinstance(idempotency_key, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{8,128}", idempotency_key):
        raise ValueError("Pika promotion requires a safe Idempotency-Key")
    plan = build_registration(mode, video_vae_id)
    expected_hash = plan["contract"]["graph_hash"]
    digest = body_digest({"mode": mode, "workflow_version_id": workflow_version_id,
        "render_profile_id": render_profile_id, "video_profile_id": video_profile_id,
        "adapter_id": adapter_id, "compiled_graph_hash": expected_hash, **({"video_vae_id": video_vae_id} if video_vae_id != OFFICIAL else {})})
    registry = PostgresWorkflowRegistry(None)
    replay = await registry._replay(session, scope, idempotency_key, "pika_promotion", digest)
    if replay is not None:
        return replay

    async def scoped(cls, identifier):
        return await session.scalar(select(cls).where(cls.id == identifier,
            cls.workspace_id == scope.workspace_id, cls.project_id == scope.project_id).with_for_update())

    workflow = await scoped(WorkflowVersion, workflow_version_id)
    if workflow is None or workflow.immutable is not True:
        raise ValueError("Pika workflow must be immutable")
    _assert_immutable_hashes(workflow)
    if (workflow.compiled_graph_hash != expected_hash
            or workflow.compiled_graph_json != plan["registration_payload"]["api_graph"]
            or (workflow.studio_definition_json.get("runtime_bindings") or {}) != plan["registration_payload"]["runtime_bindings"]
            or workflow.studio_definition_json.get("required_models") != plan["registration_payload"]["required_models"]):
        raise ValueError("Pika workflow does not match the fixed candidate")
    definition = await scoped(WorkflowDefinition, workflow.definition_id)
    render = await scoped(RenderProfileRecord, render_profile_id)
    video = await scoped(VideoProfileRecord, video_profile_id)
    smoke = await session.scalar(select(WorkflowCapability).where(
        WorkflowCapability.workflow_version_id == workflow_version_id,
        WorkflowCapability.capability == "runtime_smoke").with_for_update())
    if (definition is None or definition.active_version_id != workflow_version_id
            or smoke is None or smoke.available is not True
            or not isinstance(smoke.evidence_json, Mapping)
            or smoke.evidence_json.get("status") != "verified"):
        raise ValueError("Pika requires an active workflow and verified Registry runtime proof")
    selector_id = _workflow_selector_id(workflow_version_id, render_profile_id)
    expected_model = plan["profile"]["generation_model_ids"]
    if (render is None or video is None or render.enabled or video.enabled
            or render.verification != "unverified" or video.verification != "unverified"
            or render.workflow_version_id != workflow_version_id
            or render.required_models_json != plan["registration_payload"]["required_models"]
            or render.required_custom_nodes_json or render.capability_ids_json
            or (render.evidence_json or {}).get("pika_h3") != plan["contract"]
            or (render.evidence_json or {}).get("selector_id") != selector_id
            or video.workflow_version_id != workflow_version_id
            or video.workflow_selector_id != selector_id or video.render_profile_id != render_profile_id
            or video.generation_model_ids_json != expected_model or video.adapter_ids_json != [adapter_id]
            or video.pipeline_preset_ids_json or video.purpose != "video_prompt"
            or video.supported_binding_roles_json != plan["profile"]["supported_binding_roles"]
            or video.supported_codecs_json != ["h264"]
            or video.supports_audio is not True or video.supports_poster is not True):
        raise ValueError("Pika staged candidate rows were modified or already promoted")
    checked = await verify_pika_runtime_proof(mode=mode, smoke=smoke.evidence_json,
        adapter=adapter, probe_output=probe_output, lora_file=lora_file,
        video_vae_id=video_vae_id, source_graph=workflow.compiled_graph_json)
    # Expose only the exercised RF role. Image proof cannot certify video input.
    proven_roles = checked["roles"]
    if mode == "FL2VA":
        from generation_studio.video_mode_evidence import verify_fl2va_registry_evidence
        strict = smoke.evidence_json.get("video_mode_evidence")
        if not isinstance(strict, Mapping):
            raise ValueError("Pika FL2VA requires its strict dual-frame Registry receipt")
        dto = verify_fl2va_registry_evidence(selector={**strict, "selector_id": selector_id,
            "workflow_version_id": workflow_version_id, "model_id": expected_model[0], "verified": True},
            workflow_version={"id": workflow_version_id, "immutable": True,
                "compiled_graph_hash": expected_hash}, evidence=strict)
        if dto.output_sha256 != checked["output_sha256"]:
            raise ValueError("Pika FL2VA strict output differs from the rechecked output")
    capability_names = ["poster_generation", "cancel", "retry"]
    capability_names.append("text_to_video" if mode == "T2VA" else
        "video_to_video" if proven_roles == ["reference_video"] else "image_to_video")
    capabilities = list((await session.scalars(select(VideoCapabilityRecord).where(
        VideoCapabilityRecord.workspace_id == scope.workspace_id,
        VideoCapabilityRecord.project_id == scope.project_id,
        VideoCapabilityRecord.name.in_(capability_names)).with_for_update())).all())
    if ({row.name for row in capabilities} != set(capability_names)
            or any(row.enabled is not True or row.verification != "verified" for row in capabilities)):
        raise ValueError("Existing verified video capabilities are incomplete")
    def union(existing, addition):
        return list(dict.fromkeys([*(existing or []), *addition]))
    for row in capabilities:
        for field, values in (("workflow_selector_ids_json", [selector_id]),
                ("workflow_version_ids_json", [workflow_version_id]),
                ("render_profile_ids_json", [render_profile_id]),
                ("generation_model_ids_json", expected_model), ("adapter_ids_json", [adapter_id])):
            setattr(row, field, union(getattr(row, field), values))
        row.supported_binding_roles_json = union(row.supported_binding_roles_json, proven_roles)
    render.capability_ids_json = [row.id for row in capabilities]
    render.evidence_json = {**render.evidence_json, "source": "pika_operator_runtime",
        "compiled_graph_hash": expected_hash, "pika_runtime_proof": checked}
    render.enabled = video.enabled = True
    render.verification = video.verification = "verified"
    if mode == "RF2VA":
        video.supported_binding_roles_json = proven_roles
    result = {"status": "PROMOTED", "selector_id": selector_id,
        "workflow_version_id": workflow_version_id, "render_profile_id": render_profile_id,
        "video_profile_id": video_profile_id, "mode": mode, "supported_binding_roles": proven_roles,
        "output_sha256": checked["output_sha256"], "prompt_id": checked["prompt_id"]}
    session.add(registry._idempotency_row(scope, idempotency_key, digest, "pika_promotion", result))
    await session.flush()
    return result


async def _promote_database(args, helper):
    import os
    from contextlib import asynccontextmanager
    from generation_studio.comfy import HttpComfyAdapter
    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.video import PostgresVideoWorkflowRegistry
    from generation_studio.video_media import VideoProbePolicy
    from generation_studio.workflow import PostgresWorkflowRegistry
    from apps.worker.runner import StudioWorker

    config, scope = helper._server_issued_scope(args.config, require_write=True)
    comfy_root = config.get("comfy_root")
    if not isinstance(comfy_root, str) or not comfy_root.strip():
        raise ValueError("Pika promotion requires the normal supplier Comfy root")
    previous_root = os.environ.get("GENERATION_STUDIO_COMFY_ROOT")
    os.environ["GENERATION_STUDIO_COMFY_ROOT"] = comfy_root
    engine = create_engine(helper._database_url(config))
    factory = create_session_factory(engine)
    host, port = config.get("comfy_host") or "127.0.0.1", int(config.get("comfy_port") or 8188)
    adapter = HttpComfyAdapter(f"http://{host}:{port}")
    async def probe(payload):
        return await StudioWorker._probe_video_with_ffprobe(None, payload,
            {"mime_type": "video/mp4"}, policy=VideoProbePolicy(require_poster=False))
    try:
        workflow_registry = PostgresWorkflowRegistry(factory)
        validation = await workflow_registry.validate(scope,
            args.workflow_version_id, adapter=adapter)
        if validation.get("preflight") != "ready":
            raise ValueError("Pika live node/model preflight is blocked")
        if args.verify_proof:
            evidence = json.loads(args.verify_proof.read_text(encoding="utf-8-sig"))
            keys = {"prompt_id", "source_hash", "compiled_graph_hash", "output_reference", "output_sha256"}
            if not isinstance(evidence, dict) or set(evidence) != keys:
                raise ValueError("Pika verify proof must contain only the five runtime evidence fields")
            await workflow_registry.verify(scope, args.workflow_version_id, evidence,
                adapter=adapter, idempotency_key=args.idempotency_key + ":verify")
        async with factory() as session, session.begin():
            result = await promote_candidate(session, scope, mode=args.mode,
                workflow_version_id=args.workflow_version_id, render_profile_id=args.render_profile_id,
                video_profile_id=args.video_profile_id, adapter_id=args.adapter_id,
                adapter=adapter, probe_output=probe, lora_file=args.lora_file,
                idempotency_key=args.idempotency_key, video_vae_id=args.video_vae)
            @asynccontextmanager
            async def same_session():
                yield session
            allowed = {x.strip() for x in os.environ.get("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "").split(",") if x.strip()}
            registry = PostgresVideoWorkflowRegistry(same_session, allowed_selector_ids=allowed)
            selected = await registry.resolve_video_selector(scope, result["selector_id"],
                workflow_version_id=args.workflow_version_id,
                model_id=build_registration(args.mode, args.video_vae)["profile"]["generation_model_ids"][0],
                adapter_id=args.adapter_id)
            if selected.evidence.get("profile_id") != args.video_profile_id or selected.evidence.get("pika_h3", {}).get("mode") != args.mode:
                raise ValueError("Pika post-promotion Registry readback failed")
            return result
    finally:
        await engine.dispose()
        if previous_root is None:
            os.environ.pop("GENERATION_STUDIO_COMFY_ROOT", None)
        else:
            os.environ["GENERATION_STUDIO_COMFY_ROOT"] = previous_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(MODE_ROLES), required=True)
    parser.add_argument("--video-vae", choices=(OFFICIAL, SEAMLESS_ANIME), default=OFFICIAL)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--stage", action="store_true", help="登録済みworkflowにdisabled candidateのみ追加")
    action.add_argument("--promote", action="store_true", help="verified Registry proofを再検証し候補だけを有効化")
    parser.add_argument("--lora-file", type=Path)
    parser.add_argument("--idempotency-key")
    parser.add_argument("--verify-proof", type=Path, help="同じimmutable版の正規Registry verifyに渡す最小receipt JSON")
    parser.add_argument("--config", type=Path, default=ROOT / "runtime" / "generation-studio" / "config.json")
    parser.add_argument("--workflow-version-id")
    parser.add_argument("--render-profile-id")
    parser.add_argument("--video-profile-id")
    parser.add_argument("--adapter-id")
    args = parser.parse_args()
    if not (args.stage or args.promote):
        print(json.dumps(build_registration(args.mode, args.video_vae), ensure_ascii=False, indent=2))
        return
    if not all((args.workflow_version_id, args.render_profile_id, args.video_profile_id, args.adapter_id)):
        parser.error("--stageにはworkflow/render/video/adapterの各IDが必要です")
    if args.promote and (not args.lora_file or not args.idempotency_key):
        parser.error("--promoteには--lora-fileと--idempotency-keyが必要です")
    import asyncio
    import importlib.util

    from generation_studio.database import create_engine, create_session_factory

    spec = importlib.util.spec_from_file_location("pika_existing_fl2va_operator", ROOT / "scripts" / "video-provision-fl2va.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("既存operator helperを読み込めません")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)

    async def stage():
        config, scope = helper._server_issued_scope(args.config, require_write=True)
        engine = create_engine(helper._database_url(config))
        try:
            async with create_session_factory(engine)() as session, session.begin():
                return await stage_candidate(session, scope, mode=args.mode, workflow_version_id=args.workflow_version_id, render_profile_id=args.render_profile_id, video_profile_id=args.video_profile_id, adapter_id=args.adapter_id, video_vae_id=args.video_vae)
        finally:
            await engine.dispose()

    result = asyncio.run(_promote_database(args, helper) if args.promote else stage())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
