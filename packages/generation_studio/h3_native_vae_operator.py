"""Native H3 VAE variant の Registry staging と証拠付き昇格。"""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from typing import Any

from .h3_video_vae import (OFFICIAL, SEAMLESS_ANIME, build_native_vae_variant,
    native_graph_hash, resolve_official_native_source, validate_bound_native_vae_variant,
    validate_native_vae_variant, video_vae_filename)


def build_native_registration(official: Any, *, official_render_profile_id: str,
                              mode: str, video_vae_id: str = SEAMLESS_ANIME) -> dict[str, Any]:
    """同 scope の検証済み公式 row から immutable 登録 payload を作る。"""
    if video_vae_id != SEAMLESS_ANIME:
        raise ValueError("native variant requires seamless_anime")
    source = official.compiled_graph_json
    expected = official.compiled_graph_hash
    graph = build_native_vae_variant(source, official_graph_hash=expected, mode=mode, video_vae_id=video_vae_id)
    definition = deepcopy(official.studio_definition_json)
    if not isinstance(definition, dict) or definition.get("runtime_bindings"):
        raise ValueError("native official runtime bindings are not empty")
    required = definition.get("required_models")
    if (not isinstance(required, list) or required.count(video_vae_filename(OFFICIAL)) > 1
            or video_vae_filename(video_vae_id) in required):
        raise ValueError("native official required models are ambiguous")
    # 旧 FL2VA は UNet のみ登録している。公式 graph の loader は上の
    # build_native_vae_variant が検証済みなので、variant に不足分だけ加える。
    definition["required_models"] = [video_vae_filename(video_vae_id) if x == video_vae_filename(OFFICIAL) else x for x in required]
    if video_vae_filename(OFFICIAL) not in required:
        definition["required_models"].append(video_vae_filename(video_vae_id))
    definition["runtime_bindings"] = {"video_vae_id": video_vae_id, "native_h3_mode": mode,
        "native_h3_official_workflow_version_id": official.id,
        "native_h3_official_render_profile_id": official_render_profile_id,
        "native_h3_official_graph_hash": expected}
    definition["graph_template"] = graph
    return {"definition": definition, "api_graph": graph, "graph_hash": native_graph_hash(graph)}


async def _rows(session: Any, scope: Any, workflow_id: str, render_id: str, video_id: str):
    from sqlalchemy import select
    from .models import WorkflowVersion, RenderProfileRecord, VideoProfileRecord
    async def scoped(cls, identifier):
        return await session.scalar(select(cls).where(cls.id == identifier,
            cls.workspace_id == scope.workspace_id, cls.project_id == scope.project_id).with_for_update())
    return (await scoped(WorkflowVersion, workflow_id), await scoped(RenderProfileRecord, render_id),
            await scoped(VideoProfileRecord, video_id))


async def stage_native_variant(session: Any, scope: Any, *, official_workflow_id: str,
        official_render_id: str, official_video_id: str, official_hash: str, mode: str,
        workflow_id: str, render_id: str, video_id: str, proven_roles: list[str]) -> dict[str, str]:
    """既登録 immutable variant に disabled profile を作る。commit は caller 所有。"""
    import re
    from sqlalchemy import select
    from .models import WorkflowVersion, RenderProfileRecord, VideoProfileRecord
    from .core import _workflow_selector_id
    from .workflow import _assert_immutable_hashes
    if not scope.can_admin():
        raise ValueError("native staging requires administrator")
    for value, prefix in ((workflow_id, "wfv_"), (render_id, "rpf_"), (video_id, "vpf_")):
        if not isinstance(value, str) or not re.fullmatch(prefix + r"[A-Za-z0-9_-]{8,60}", value):
            raise ValueError("invalid native candidate identity")
    official = await resolve_official_native_source(session, scope, workflow_version_id=official_workflow_id,
        render_profile_id=official_render_id, expected_hash=official_hash)
    _, original_render, original_video = await _rows(session, scope, official_workflow_id, official_render_id, official_video_id)
    if (original_video is None or original_video.enabled is not True or original_video.verification != "verified"
            or original_video.workflow_version_id != official_workflow_id or original_video.render_profile_id != official_render_id):
        raise ValueError("native official video profile is not verified")
    valid_roles = {"T2VA": set(), "I2VA": {"first_frame"}, "L2VA": {"last_frame"},
                   "FL2VA": {"first_frame", "last_frame"},
                   "RF2VA": {"reference_picture", "reference_video", "reference_audio"}}
    if (mode not in valid_roles or not isinstance(proven_roles, list) or len(set(proven_roles)) != len(proven_roles)
            or not set(proven_roles).issubset(valid_roles[mode])
            or (mode != "RF2VA" and set(proven_roles) != valid_roles[mode])
            or (mode == "RF2VA" and not proven_roles)
            or not set(proven_roles).issubset(set(original_video.supported_binding_roles_json or []))):
        raise ValueError("native candidate roles are invalid")
    plan = build_native_registration(official, official_render_profile_id=official_render_id, mode=mode)
    candidate = await session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == workflow_id,
        WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id).with_for_update())
    if candidate is None or candidate.immutable is not True:
        raise ValueError("native variant must be registered immutable")
    _assert_immutable_hashes(candidate)
    if (candidate.compiled_graph_json != plan["api_graph"] or candidate.compiled_graph_hash != plan["graph_hash"]
            or candidate.studio_definition_json != plan["definition"]):
        raise ValueError("native variant differs from canonical registration")
    for cls, identifier in ((RenderProfileRecord, render_id), (VideoProfileRecord, video_id)):
        if await session.scalar(select(cls).where(cls.id == identifier)) is not None:
            raise ValueError("native candidate identity already exists")
    selector = _workflow_selector_id(workflow_id, render_id)
    common = {"workspace_id": scope.workspace_id, "project_id": scope.project_id}
    session.add(RenderProfileRecord(id=render_id, label=original_render.label + " Seamless Anime", workflow_version_id=workflow_id,
        required_models_json=plan["definition"]["required_models"], required_custom_nodes_json=original_render.required_custom_nodes_json,
        capability_ids_json=[], enabled=False, verification="unverified",
        evidence_json={"selector_id": selector, "h3_vae_proven_roles": proven_roles, "native_h3_official_video_profile_id": official_video_id}, **common))
    session.add(VideoProfileRecord(id=video_id, label=original_video.label + " Seamless Anime", purpose=original_video.purpose,
        workflow_selector_id=selector, workflow_version_id=workflow_id, render_profile_id=render_id,
        generation_model_ids_json=original_video.generation_model_ids_json, adapter_ids_json=original_video.adapter_ids_json,
        pipeline_preset_ids_json=original_video.pipeline_preset_ids_json, supported_binding_roles_json=proven_roles,
        supported_codecs_json=original_video.supported_codecs_json, supports_audio=original_video.supports_audio,
        supports_poster=original_video.supports_poster, verification="unverified", enabled=False, **common))
    return {"status": "STAGED_DISABLED_UNVERIFIED", "selector_id": selector}


def _verify_fl2va_proof(*, smoke: Mapping[str, Any], selector: str, workflow_id: str,
                        source_hash: str, model_ids: list[str], output_sha256: str) -> dict[str, Any]:
    """FL2VA の両 frame を variant と同じ出力で検証した receipt を要求する。"""
    from .video_mode_evidence import verify_fl2va_registry_evidence
    strict = smoke.get("video_mode_evidence") if isinstance(smoke, Mapping) else None
    if not isinstance(strict, Mapping) or not isinstance(model_ids, list) or len(model_ids) != 1:
        raise ValueError("native FL2VA requires strict Registry receipt and model")
    dto = verify_fl2va_registry_evidence(
        selector={**strict, "selector_id": selector, "workflow_version_id": workflow_id,
                  "model_id": model_ids[0], "verified": True},
        workflow_version={"id": workflow_id, "immutable": True, "compiled_graph_hash": source_hash},
        evidence=strict)
    if dto.output_sha256 != output_sha256:
        raise ValueError("native FL2VA output differs from verified output")
    return dto.model_dump(mode="json")


def _matches_official_capability(capability: Any, video: Any) -> bool:
    """既存 selector 解決と同じ scope 内の公式 capability 関連を確認する。"""
    if capability.enabled is not True or capability.verification != "verified":
        return False
    pairs = (([video.workflow_selector_id], capability.workflow_selector_ids_json),
             ([video.workflow_version_id], capability.workflow_version_ids_json),
             ([video.render_profile_id], capability.render_profile_ids_json),
             (video.generation_model_ids_json, capability.generation_model_ids_json),
             (video.adapter_ids_json, capability.adapter_ids_json))
    return all(required and available and set(required).issubset(set(available)) for required, available in pairs)


async def promote_native_variant(session: Any, scope: Any, *, workflow_id: str, render_id: str,
                                 video_id: str, adapter: Any, probe_output: Any, storage: Any = None) -> dict[str, str]:
    """同版 Registry smoke、実履歴、探索順 weight と role を再検証し昇格。"""
    from sqlalchemy import select
    from .core import _workflow_selector_id
    from .models import WorkflowCapability, WorkflowDefinition, VideoCapabilityRecord, VideoProfileRecord
    from .workflow import _assert_immutable_hashes
    from .h3_vae_runtime_proof import verify_h3_vae_runtime_proof
    if not scope.can_admin():
        raise ValueError("native promotion requires administrator")
    if not callable(probe_output):
        raise ValueError("native promotion requires a trusted video probe")
    workflow, render, video = await _rows(session, scope, workflow_id, render_id, video_id)
    if workflow is None or workflow.immutable is not True or render is None or video is None:
        raise ValueError("native staged candidate missing")
    _assert_immutable_hashes(workflow)
    bindings = workflow.studio_definition_json.get("runtime_bindings") or {}
    keys = {"video_vae_id", "native_h3_mode", "native_h3_official_workflow_version_id", "native_h3_official_render_profile_id", "native_h3_official_graph_hash"}
    if not isinstance(bindings, Mapping) or set(bindings) != keys or bindings["video_vae_id"] != SEAMLESS_ANIME:
        raise ValueError("invalid native variant metadata")
    official = await resolve_official_native_source(session, scope,
        workflow_version_id=bindings["native_h3_official_workflow_version_id"],
        render_profile_id=bindings["native_h3_official_render_profile_id"], expected_hash=bindings["native_h3_official_graph_hash"])
    mode = bindings["native_h3_mode"]
    plan = build_native_registration(official, official_render_profile_id=bindings["native_h3_official_render_profile_id"], mode=mode)
    selector = _workflow_selector_id(workflow_id, render_id)
    roles = (render.evidence_json or {}).get("h3_vae_proven_roles")
    official_video_id = (render.evidence_json or {}).get("native_h3_official_video_profile_id")
    original_video = await session.scalar(select(VideoProfileRecord).where(VideoProfileRecord.id == official_video_id,
        VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id).with_for_update())
    if (original_video is None or original_video.enabled is not True or original_video.verification != "verified"
            or original_video.workflow_version_id != official.id
            or original_video.render_profile_id != bindings["native_h3_official_render_profile_id"]
            or any(getattr(video, field) != getattr(original_video, field) for field in
                   ("purpose", "generation_model_ids_json", "adapter_ids_json", "pipeline_preset_ids_json",
                    "supported_codecs_json", "supports_audio", "supports_poster"))):
        raise ValueError("native official video profile changed")
    if (workflow.compiled_graph_json != plan["api_graph"] or workflow.compiled_graph_hash != plan["graph_hash"]
            or workflow.studio_definition_json != plan["definition"] or render.enabled or video.enabled
            or render.verification != "unverified" or video.verification != "unverified"
            or render.workflow_version_id != workflow_id or video.workflow_version_id != workflow_id
            or video.render_profile_id != render_id or video.workflow_selector_id != selector
            or (render.evidence_json or {}).get("selector_id") != selector
            or not isinstance(roles, list) or roles != video.supported_binding_roles_json
            or not set(roles).issubset(set(original_video.supported_binding_roles_json or []))
            or render.required_models_json != plan["definition"]["required_models"] or render.capability_ids_json):
        raise ValueError("native staged candidate was modified")
    definition = await session.scalar(select(WorkflowDefinition).where(WorkflowDefinition.id == workflow.definition_id,
        WorkflowDefinition.workspace_id == scope.workspace_id, WorkflowDefinition.project_id == scope.project_id).with_for_update())
    smoke = await session.scalar(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == workflow_id,
        WorkflowCapability.capability == "runtime_smoke").with_for_update())
    if definition is None or definition.active_version_id != workflow_id or smoke is None or smoke.available is not True:
        raise ValueError("native variant requires active verified Registry smoke")
    source = workflow.compiled_graph_json
    outputs = [k for k, v in source.items() if v.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
    if len(outputs) != 1:
        raise ValueError("native output ambiguous")
    trusted_unet = None
    if mode in {"T2VA", "I2VA", "FL2VA"}:
        from .workflow import _initial_proof_payload
        from .h3_native_fl2va_proof import resolve_trusted_native_model
        initial_row = await session.scalar(select(WorkflowCapability).where(
            WorkflowCapability.workflow_version_id == workflow_id,
            WorkflowCapability.capability == "runtime_initial_proof").with_for_update())
        initial = _initial_proof_payload(initial_row, workflow_id)
        trusted_unet = await resolve_trusted_native_model(session, scope, workflow_id=workflow_id,
            initial_proof=initial, source_hash=workflow.compiled_graph_hash,
            output_sha256=str((smoke.evidence_json or {}).get("output_sha256") or ""), adapter=adapter)
    def validate_source(graph):
        validate_native_vae_variant(graph, official.compiled_graph_json, official_graph_hash=official.compiled_graph_hash,
                                    mode=mode, video_vae_id=SEAMLESS_ANIME)
    def validate_bound(graph):
        validate_bound_native_vae_variant(graph, source, mode=mode, video_vae_id=SEAMLESS_ANIME, proven_roles=roles, expected_unet_name=trusted_unet)
    proof = await verify_h3_vae_runtime_proof(mode=mode, video_vae_id=SEAMLESS_ANIME, workflow_version_id=workflow_id,
        render_profile_id=render_id, source_graph=source, smoke=smoke.evidence_json, adapter=adapter,
        final_output_node=outputs[0], validate_source=validate_source, validate_bound=validate_bound,
        probe_output=probe_output)
    if mode in {"T2VA", "I2VA"}:
        from .h3_native_fl2va_proof import verify_native_technical_run
        await verify_native_technical_run(session=session, scope=scope, storage=storage, source_graph=source,
            smoke=smoke.evidence_json, proof=proof, selector=selector, workflow_id=workflow_id,
            render_id=render_id, model_ids=video.generation_model_ids_json, mode=mode, adapter=adapter, trusted_unet_name=trusted_unet)
    strict_fl2va = None
    if mode == "FL2VA":
        from .h3_native_fl2va_proof import produce_native_fl2va_receipt
        from .video_mode_evidence import verify_fl2va_registry_evidence
        official_smoke = await session.scalar(select(WorkflowCapability).where(
            WorkflowCapability.workflow_version_id == official.id,
            WorkflowCapability.capability == "runtime_smoke").with_for_update())
        official_receipt = (official_smoke.evidence_json or {}).get("video_mode_evidence") if official_smoke is not None and official_smoke.available is True else None
        if not isinstance(official_receipt, Mapping) or len(video.generation_model_ids_json) != 1:
            raise ValueError("verified official FL2VA model pin missing")
        original_dto = verify_fl2va_registry_evidence(
            selector={**official_receipt, "selector_id": _workflow_selector_id(official.id, bindings["native_h3_official_render_profile_id"]),
                      "workflow_version_id": official.id, "model_id": video.generation_model_ids_json[0], "verified": True},
            workflow_version={"id": official.id, "immutable": True, "compiled_graph_hash": official.compiled_graph_hash},
            evidence=official_receipt)
        strict_fl2va = await produce_native_fl2va_receipt(session=session, scope=scope, storage=storage,
            source_graph=source, smoke=smoke.evidence_json,
            proof=proof, selector=selector, workflow_id=workflow_id, render_id=render_id,
            model_ids=video.generation_model_ids_json, expected_model_sha256=original_dto.model_checksum,
            adapter=adapter, probe_output=probe_output, trusted_unet_name=trusted_unet)
        strict_fl2va = _verify_fl2va_proof(smoke={"video_mode_evidence": strict_fl2va}, selector=selector,
            workflow_id=workflow_id, source_hash=workflow.compiled_graph_hash,
            model_ids=video.generation_model_ids_json, output_sha256=proof["output_sha256"])
    original_render = await session.scalar(select(type(render)).where(type(render).id == bindings["native_h3_official_render_profile_id"],
        type(render).workspace_id == scope.workspace_id, type(render).project_id == scope.project_id).with_for_update())
    ids = original_render.capability_ids_json or []
    query = select(VideoCapabilityRecord).where(VideoCapabilityRecord.workspace_id == scope.workspace_id,
        VideoCapabilityRecord.project_id == scope.project_id)
    if ids:
        query = query.where(VideoCapabilityRecord.id.in_(ids))
    capabilities = list((await session.scalars(query.with_for_update())).all())
    if ids:
        if len(capabilities) != len(ids) or any(c.enabled is not True or c.verification != "verified" for c in capabilities):
            raise ValueError("native verified capabilities missing")
    else:
        capabilities = [c for c in capabilities if _matches_official_capability(c, original_video)]
        if not capabilities:
            raise ValueError("native verified capabilities missing")
    # A narrower RF proof must not grant the original profile's untested input capabilities.
    allowed_names = {"poster_generation", "cancel", "retry"}
    if mode == "T2VA":
        allowed_names.add("text_to_video")
    if mode in {"I2VA", "L2VA", "FL2VA"} or "reference_picture" in roles:
        allowed_names.add("image_to_video")
    if "reference_video" in roles:
        allowed_names.add("video_to_video")
    capabilities = [c for c in capabilities if c.name in allowed_names]
    if not any(c.name in {"text_to_video", "image_to_video", "video_to_video"} for c in capabilities):
        raise ValueError("native proof has no matching verified generation capability")
    ids = [c.id for c in capabilities]
    for capability in capabilities:
        for field, values in (("workflow_selector_ids_json", [selector]), ("workflow_version_ids_json", [workflow_id]),
                ("render_profile_ids_json", [render_id]), ("generation_model_ids_json", video.generation_model_ids_json),
                ("adapter_ids_json", video.adapter_ids_json), ("supported_binding_roles_json", roles)):
            setattr(capability, field, list(dict.fromkeys([*(getattr(capability, field) or []), *values])))
    render.capability_ids_json = ids
    if strict_fl2va is not None:
        smoke.evidence_json = {**smoke.evidence_json, "video_mode_evidence": strict_fl2va}
    render.evidence_json = {**render.evidence_json, "h3_vae_runtime_proof": proof,
        **({"video_mode_evidence": strict_fl2va} if strict_fl2va is not None else {})}
    render.enabled = video.enabled = True
    render.verification = video.verification = "verified"
    await session.flush()
    return {"status": "PROMOTED", "selector_id": selector, "output_sha256": proof["output_sha256"]}
