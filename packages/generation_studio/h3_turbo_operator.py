"""Scoped operator for staging and promoting a derived H3 Turbo profile.

No transaction is committed here. The caller owns the Registry transaction and
must have registered the immutable definition returned by build_turbo_definition.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .comfy import comfy_unet_model_id
from .h3_turbo import BASE_MODEL_FILENAME
from .h3_turbo_registry import TURBO_BINDING_KEYS, build_turbo_definition, validate_turbo_registry_contract
from .h3_video_vae import resolve_official_native_source


async def _rows(session: Any, scope: Any, workflow_id: str, render_id: str, video_id: str):
    from sqlalchemy import select
    from .models import WorkflowVersion, RenderProfileRecord, VideoProfileRecord
    async def scoped(cls, identifier):
        return await session.scalar(select(cls).where(cls.id == identifier,
            cls.workspace_id == scope.workspace_id, cls.project_id == scope.project_id).with_for_update())
    return (await scoped(WorkflowVersion, workflow_id), await scoped(RenderProfileRecord, render_id),
            await scoped(VideoProfileRecord, video_id))


def _identity(value: object, prefix: str) -> bool:
    return isinstance(value, str) and re.fullmatch(prefix + r"[A-Za-z0-9_-]{8,60}", value) is not None


async def _parent(session: Any, scope: Any, *, workflow_id: str, render_id: str,
                  video_id: str, source_hash: str):
    from sqlalchemy import select
    from .models import WorkflowDefinition
    source = await resolve_official_native_source(session, scope, workflow_version_id=workflow_id,
        render_profile_id=render_id, expected_hash=source_hash)
    definition = await session.scalar(select(WorkflowDefinition).where(
        WorkflowDefinition.id == source.definition_id,
        WorkflowDefinition.workspace_id == scope.workspace_id,
        WorkflowDefinition.project_id == scope.project_id).with_for_update())
    if definition is None or definition.active_version_id != source.id:
        raise ValueError("Turbo source is not the active Registry version")
    _, render, video = await _rows(session, scope, workflow_id, render_id, video_id)
    if render is None or video is None:
        raise ValueError("Turbo source profile missing")
    return source, render, video


def _contract(workflow: Any, source: Any, source_video: Any, *, source_render_id: str,
              selector: str, render_id: str, video_id: str, mode: str):
    model = comfy_unet_model_id(BASE_MODEL_FILENAME)
    roles = [] if mode == "T2VA" else ["first_frame"] if mode == "I2VA" else None
    if roles is None:
        raise ValueError("unsupported Turbo mode")
    canonical = build_turbo_definition(source=source, source_render_profile_id=source_render_id, mode=mode)
    if workflow.studio_definition_json != canonical.model_dump(mode="json"):
        raise ValueError("Turbo definition differs from canonical source")
    evidence = validate_turbo_registry_contract(workflow=workflow, source=source, source_profile=source_video,
        source_render_profile_id=source_render_id, selector_id=selector, render_profile_id=render_id,
        profile_id=video_id, model_id=model, roles=roles)
    return canonical, model, roles, evidence


async def stage_turbo_variant(session: Any, scope: Any, *, source_workflow_id: str,
        source_render_id: str, source_video_id: str, source_hash: str, mode: str,
        workflow_id: str, render_id: str, video_id: str) -> dict[str, str]:
    """Stage an already immutable Registry definition, with disabled profiles."""
    from sqlalchemy import select
    from .core import _workflow_selector_id
    from .models import WorkflowVersion, RenderProfileRecord, VideoProfileRecord
    if not scope.can_admin():
        raise ValueError("Turbo staging requires administrator")
    if not all(_identity(v, p) for v, p in ((workflow_id, "wfv_"), (render_id, "rpf_"), (video_id, "vpf_"))):
        raise ValueError("invalid Turbo candidate identity")
    source, source_render, source_video = await _parent(session, scope, workflow_id=source_workflow_id,
        render_id=source_render_id, video_id=source_video_id, source_hash=source_hash)
    workflow = await session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == workflow_id,
        WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id).with_for_update())
    if workflow is None:
        raise ValueError("Turbo immutable workflow missing")
    selector = _workflow_selector_id(workflow_id, render_id)
    canonical, model, roles, _ = _contract(workflow, source, source_video, source_render_id=source_render_id,
        selector=selector, render_id=render_id, video_id=video_id, mode=mode)
    for cls, identifier in ((RenderProfileRecord, render_id), (VideoProfileRecord, video_id)):
        if await session.scalar(select(cls).where(cls.id == identifier)) is not None:
            raise ValueError("Turbo candidate identity already exists")
    # Selector lookup rejects an ambiguous source; reject it at staging too.
    profiles = (await session.scalars(select(VideoProfileRecord).where(
        VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id,
        VideoProfileRecord.workflow_version_id == source_workflow_id, VideoProfileRecord.render_profile_id == source_render_id,
        VideoProfileRecord.enabled.is_(True), VideoProfileRecord.verification == "verified"))).all()
    matches = [p for p in profiles if list(p.supported_binding_roles_json or []) == roles
               and model in (p.generation_model_ids_json or [])]
    if len(matches) != 1 or matches[0].id != source_video_id:
        raise ValueError("Turbo source profile absent or ambiguous")
    common = {"workspace_id": scope.workspace_id, "project_id": scope.project_id}
    session.add(RenderProfileRecord(id=render_id, label=source_render.label + " Turbo", workflow_version_id=workflow_id,
        required_models_json=list(canonical.required_models), required_custom_nodes_json=list(source_render.required_custom_nodes_json or []),
        capability_ids_json=[], enabled=False, verification="unverified",
        evidence_json={"selector_id": selector, "turbo_source_video_profile_id": source_video_id}, **common))
    session.add(VideoProfileRecord(id=video_id, label=source_video.label + " Turbo", purpose=source_video.purpose,
        workflow_selector_id=selector, workflow_version_id=workflow_id, render_profile_id=render_id,
        generation_model_ids_json=[model], adapter_ids_json=list(source_video.adapter_ids_json or []),
        pipeline_preset_ids_json=list(source_video.pipeline_preset_ids_json or []), supported_binding_roles_json=roles,
        supported_codecs_json=list(source_video.supported_codecs_json or []), supports_audio=source_video.supports_audio,
        supports_poster=source_video.supports_poster, verification="unverified", enabled=False, **common))
    await session.flush()
    return {"status": "STAGED_DISABLED_UNVERIFIED", "selector_id": selector}

async def promote_turbo_variant(session: Any, scope: Any, *, workflow_id: str, render_id: str,
                                video_id: str, adapter: Any, storage: Any) -> dict[str, str]:
    """Recheck target smoke, actual history and scoped technical Run before promotion."""
    from sqlalchemy import select
    from .core import _workflow_selector_id
    from .models import WorkflowCapability, WorkflowDefinition, VideoCapabilityRecord, VideoProfileRecord, Run
    from .workflow import _initial_proof_payload, _verify_runtime_evidence
    from .h3_turbo_proof import verify_turbo_technical_run
    from .h3_native_vae_operator import _matches_official_capability
    if not scope.can_admin():
        raise ValueError("Turbo promotion requires administrator")
    workflow, render, video = await _rows(session, scope, workflow_id, render_id, video_id)
    if workflow is None or render is None or video is None:
        raise ValueError("Turbo staged candidate missing")
    bindings = (workflow.studio_definition_json or {}).get("runtime_bindings")
    if not isinstance(bindings, Mapping) or set(bindings) != TURBO_BINDING_KEYS:
        raise ValueError("invalid Turbo definition metadata")
    source_video_id = (render.evidence_json or {}).get("turbo_source_video_profile_id")
    source, source_render, source_video = await _parent(session, scope,
        workflow_id=bindings["turbo_source_workflow_version_id"], render_id=bindings["turbo_source_render_profile_id"],
        video_id=source_video_id, source_hash=bindings["turbo_source_graph_hash"])
    selector = _workflow_selector_id(workflow_id, render_id)
    canonical, model, roles, _ = _contract(workflow, source, source_video,
        source_render_id=source_render.id, selector=selector, render_id=render_id,
        video_id=video_id, mode=bindings["turbo_mode"])
    if (render.enabled is not False or video.enabled is not False or render.verification != "unverified"
            or video.verification != "unverified" or render.workflow_version_id != workflow_id
            or video.workflow_version_id != workflow_id or video.render_profile_id != render_id
            or video.workflow_selector_id != selector or (render.evidence_json or {}).get("selector_id") != selector
            or render.required_models_json != list(canonical.required_models)
            or render.required_custom_nodes_json != list(source_render.required_custom_nodes_json or [])
            or render.capability_ids_json or video.generation_model_ids_json != [model]
            or video.supported_binding_roles_json != roles
            or any(getattr(video, key) != getattr(source_video, key) for key in
                   ("purpose", "adapter_ids_json", "pipeline_preset_ids_json", "supported_codecs_json", "supports_audio", "supports_poster"))):
        raise ValueError("Turbo staged candidate was modified")
    profiles = (await session.scalars(select(VideoProfileRecord).where(
        VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id,
        VideoProfileRecord.workflow_version_id == source.id, VideoProfileRecord.render_profile_id == source_render.id,
        VideoProfileRecord.enabled.is_(True), VideoProfileRecord.verification == "verified").with_for_update())).all()
    matches = [p for p in profiles if list(p.supported_binding_roles_json or []) == roles
               and model in (p.generation_model_ids_json or [])]
    if len(matches) != 1 or matches[0].id != source_video.id:
        raise ValueError("Turbo source profile absent or ambiguous")
    definition = await session.scalar(select(WorkflowDefinition).where(WorkflowDefinition.id == workflow.definition_id,
        WorkflowDefinition.workspace_id == scope.workspace_id, WorkflowDefinition.project_id == scope.project_id).with_for_update())
    rows = list((await session.scalars(select(WorkflowCapability).where(
        WorkflowCapability.workflow_version_id == workflow_id,
        WorkflowCapability.capability.in_(["runtime_smoke", "runtime_initial_proof"])).with_for_update())).all())
    smoke_rows = [r for r in rows if r.capability == "runtime_smoke"]
    initial_rows = [r for r in rows if r.capability == "runtime_initial_proof"]
    if (definition is None or definition.active_version_id != workflow_id or len(smoke_rows) != 1
            or smoke_rows[0].available is not True or len(initial_rows) != 1):
        raise ValueError("Turbo target requires active runtime smoke")
    smoke = smoke_rows[0].evidence_json
    initial = _initial_proof_payload(initial_rows[0], workflow_id)
    if (not isinstance(smoke, Mapping) or smoke.get("status") != "verified" or initial.get("state") != "verified"
            or initial.get("prompt_id") != smoke.get("prompt_id")
            or smoke.get("source_hash") != workflow.compiled_graph_hash
            or smoke.get("compiled_graph_hash") != workflow.compiled_graph_hash
            or initial.get("graph_hash") != smoke.get("provider_graph_hash")
            or not re.fullmatch(r"[0-9a-f]{64}", str(smoke.get("output_sha256") or ""))):
        raise ValueError("Turbo target smoke receipt mismatch")
    pin = initial.get("binding") or {}
    if (pin.get("kind") != "turbo_technical" or pin.get("render_profile_id") != render_id
            or pin.get("video_profile_id") != video_id or pin.get("selector_id") != selector
            or pin.get("model_id") != model or pin.get("mode") != bindings["turbo_mode"]):
        raise ValueError("Turbo technical proof scope mismatch")
    run = await session.scalar(select(Run).where(Run.id == initial.get("run_id"),
        Run.workspace_id == scope.workspace_id, Run.project_id == scope.project_id).with_for_update())
    if run is None:
        raise ValueError("Turbo technical Run missing")
    history = await adapter.history(initial["prompt_id"])
    await verify_turbo_technical_run(session, scope, storage, workflow_id=workflow_id, initial=initial,
        source_graph=workflow.compiled_graph_json, runtime_bindings=bindings, history=history,
        output_sha256=smoke["output_sha256"], adapter=adapter)
    # Re-read the exact final output via the existing /view verifier; the
    # verified reservation is replayed as submitted for this read-only check.
    checked = await _verify_runtime_evidence({"compiled_graph_hash": workflow.compiled_graph_hash,
        "studio_definition": workflow.studio_definition_json}, smoke, adapter, scope=scope,
        initial_proof={**initial, "state": "submitted"}, turbo_checked=True)
    if checked.get("output_sha256") != smoke["output_sha256"]:
        raise ValueError("Turbo runtime output changed")
    ids = source_render.capability_ids_json or []
    query = select(VideoCapabilityRecord).where(VideoCapabilityRecord.workspace_id == scope.workspace_id,
        VideoCapabilityRecord.project_id == scope.project_id)
    if ids:
        query = query.where(VideoCapabilityRecord.id.in_(ids))
    capabilities = list((await session.scalars(query.with_for_update())).all())
    if ids:
        if len(capabilities) != len(ids) or any(not _matches_official_capability(c, source_video) for c in capabilities):
            raise ValueError("Turbo source verified capabilities missing")
    else:
        capabilities = [c for c in capabilities if _matches_official_capability(c, source_video)]
    allowed = {"poster_generation", "cancel", "retry", "text_to_video" if not roles else "image_to_video"}
    capabilities = [c for c in capabilities if c.name in allowed]
    if not any(c.name == ("text_to_video" if not roles else "image_to_video") for c in capabilities):
        raise ValueError("Turbo generation capability missing")
    for capability in capabilities:
        for field, values in (("workflow_selector_ids_json", [selector]), ("workflow_version_ids_json", [workflow_id]),
                ("render_profile_ids_json", [render_id]), ("generation_model_ids_json", [model]),
                ("adapter_ids_json", video.adapter_ids_json), ("supported_binding_roles_json", roles)):
            setattr(capability, field, list(dict.fromkeys([*(getattr(capability, field) or []), *values])))
    render.capability_ids_json = [c.id for c in capabilities]
    render.evidence_json = {**render.evidence_json, "turbo_technical_run_id": run.id,
        "turbo_output_sha256": smoke["output_sha256"]}
    render.enabled = video.enabled = True
    render.verification = video.verification = "verified"
    await session.flush()
    return {"status": "PROMOTED", "selector_id": selector, "output_sha256": smoke["output_sha256"]}
