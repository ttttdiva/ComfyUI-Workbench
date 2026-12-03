"""Scoped native FL2VA 初回技術 Run の一回限りの admission。"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .domain import MembershipRole, opaque_id
from .repository import PostgresRunRepository, body_digest
from .workflow import (_assert_immutable_hashes, _initial_proof_payload,
    _normalize_initial_proof_binding, _is_runtime_verified, WorkflowDefinitionInput,
    WorkflowVersionRecord, build_manifest)


async def create_native_fl2va_technical_run(session: Any, scope: Any, *, workflow_id: str,
        render_id: str, video_id: str, model_id: str, asset_bindings: list[dict[str, Any]],
        prompt: str, seed: int, media_settings: Mapping[str, Any], idempotency_key: str,
        asset_store: Any, storage: Any):
    """管理者が staged candidate と実 Asset を固定して Run と予約を同一 transaction に作る。

    commit/rollback は呼出側が所有する。前提の Registry validate は呼出側で実行する。
    """
    from sqlalchemy import select
    from .core import _workflow_selector_id
    from .h3_execution import validate_h3_video_settings
    from .h3_native_fl2va_proof import resolve_fl2va_asset_pair
    from .h3_native_vae_operator import build_native_registration
    from .h3_video_vae import resolve_official_native_source
    from .models import (WorkflowVersion, WorkflowDefinition, WorkflowCapability,
                         RenderProfileRecord, VideoProfileRecord, ExecutionManifest as ExecutionManifestRow, Run)
    from .video import VideoMediaSettings
    if not scope.can_admin() or scope.project_id is None:
        raise ValueError("technical proof requires project administrator")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
        raise ValueError("technical proof prompt invalid")
    media = VideoMediaSettings.model_validate(media_settings).model_dump(mode="json")
    validate_h3_video_settings(media, {"seed": seed})
    pins = await resolve_fl2va_asset_pair(store=asset_store, storage=storage, scope=scope,
                                          asset_bindings=asset_bindings)
    def scoped(cls, id):
        return select(cls).where(cls.id == id, cls.workspace_id == scope.workspace_id,
                                 cls.project_id == scope.project_id).with_for_update()
    version = await session.scalar(scoped(WorkflowVersion, workflow_id))
    render = await session.scalar(scoped(RenderProfileRecord, render_id))
    video = await session.scalar(scoped(VideoProfileRecord, video_id))
    if version is None or render is None or video is None or version.immutable is not True:
        raise ValueError("technical candidate missing")
    _assert_immutable_hashes(version)
    definition = await session.scalar(scoped(WorkflowDefinition, version.definition_id))
    rows = list((await session.scalars(select(WorkflowCapability).where(
        WorkflowCapability.workflow_version_id == workflow_id).with_for_update())).all())
    binding = (version.studio_definition_json or {}).get("runtime_bindings") or {}
    expected_keys = {"video_vae_id", "native_h3_mode", "native_h3_official_workflow_version_id",
                     "native_h3_official_render_profile_id", "native_h3_official_graph_hash"}
    if (definition is None or definition.active_version_id == workflow_id or _is_runtime_verified(rows)
            or set(binding) != expected_keys or binding.get("video_vae_id") != "seamless_anime"
            or binding.get("native_h3_mode") != "FL2VA"):
        raise ValueError("technical candidate state invalid")
    official = await resolve_official_native_source(session, scope,
        workflow_version_id=binding["native_h3_official_workflow_version_id"],
        render_profile_id=binding["native_h3_official_render_profile_id"],
        expected_hash=binding["native_h3_official_graph_hash"])
    plan = build_native_registration(official, official_render_profile_id=binding["native_h3_official_render_profile_id"], mode="FL2VA")
    selector = _workflow_selector_id(workflow_id, render_id)
    if (version.studio_definition_json != plan["definition"] or version.compiled_graph_json != plan["api_graph"]
            or version.compiled_graph_hash != plan["graph_hash"] or render.workflow_version_id != workflow_id
            or render.enabled or render.verification != "unverified" or video.enabled or video.verification != "unverified"
            or video.workflow_version_id != workflow_id or video.render_profile_id != render_id
            or video.workflow_selector_id != selector or video.generation_model_ids_json != [model_id]
            or set(video.supported_binding_roles_json or []) != {"first_frame", "last_frame"}
            or (render.evidence_json or {}).get("h3_vae_proven_roles") != video.supported_binding_roles_json
            or render.required_models_json != plan["definition"]["required_models"]):
        raise ValueError("technical candidate differs from staged canonical variant")
    normalized_assets = [{"role": role, "source_type": "asset", "source_id": pins[role]["asset_id"],
                          "source_checksum": pins[role]["checksum"]} for role in ("first_frame", "last_frame")]
    proof_id = opaque_id("h3proof")
    request = {"purpose": "h3_native_fl2va_proof", "output_kind": "video", "video_mode": "FL2VA",
        "h3_mode": "FL2VA", "h3_video_vae": "seamless_anime", "workflow_version_id": workflow_id,
        "video_selector_id": selector, "model_id": model_id, "prompt": prompt,
        "named_inputs": {"seed": seed}, "media_settings": media, "asset_bindings": normalized_assets,
        "input_bindings": normalized_assets, "input_asset_ids": [p["source_id"] for p in normalized_assets],
        "h3_native_fl2va_technical": {"proof_id": proof_id, "run_key": idempotency_key}}
    existing = next((row for row in rows if row.capability == "runtime_initial_proof"), None)
    if existing is not None:
        receipt = _initial_proof_payload(existing, workflow_id)
        existing_run = await PostgresRunRepository(session).get_run_by_idempotency(scope, idempotency_key)
        if existing_run is None or receipt["binding"].get("run_key") != idempotency_key:
            raise ValueError("technical proof already reserved")
        # Reuse the original server-issued proof identity for exact replay comparison.
        request["h3_native_fl2va_technical"]["proof_id"] = receipt["proof_id"]
        if body_digest(request) != receipt["binding"].get("request_digest"):
            raise ValueError("technical proof idempotency conflict")
        return existing_run
    proof_binding = _normalize_initial_proof_binding({"kind": "native_fl2va_technical", "run_key": idempotency_key,
        "render_profile_id": render_id, "video_profile_id": video_id, "selector_id": selector, "model_id": model_id,
        "request_digest": body_digest(request), "first_asset_id": pins["first_frame"]["asset_id"],
        "first_checksum": pins["first_frame"]["checksum"], "last_asset_id": pins["last_frame"]["asset_id"],
        "last_checksum": pins["last_frame"]["checksum"]})
    session.add(WorkflowCapability(id=opaque_id("wfc"), workflow_version_id=workflow_id,
        capability="runtime_initial_proof", available=False,
        evidence_json={"proof_id": proof_id, "state": "reserved", "binding": proof_binding}))
    run = await PostgresRunRepository(session).create_run(scope, request, idempotency_key)
    record = WorkflowVersionRecord(definition_id=version.definition_id, version_id=version.id, version=version.version,
        definition_hash=version.definition_hash, compiled_graph_hash=version.compiled_graph_hash,
        compiler_version=version.compiler_version, definition=WorkflowDefinitionInput.model_validate(version.studio_definition_json),
        compiled_graph=dict(version.compiled_graph_json))
    manifest = build_manifest(scope=scope, run_id=run.run_id, record=record, prompt=prompt, seed=seed,
                              input_asset_ids=tuple(request["input_asset_ids"]))
    await PostgresRunRepository(session)._ensure_workflow_refs(scope, manifest)
    session.add(ExecutionManifestRow(id=manifest.manifest_id, run_id=run.run_id, workspace_id=scope.workspace_id,
        project_id=scope.project_id, workflow_definition_id=manifest.workflow_definition_id,
        workflow_version_id=manifest.workflow_version_id, workflow_hash=manifest.workflow_hash,
        compiled_graph_hash=manifest.compiled_graph_hash, compiler_version=manifest.compiler_version,
        prompt_pin_json=None, manifest_json=manifest.model_dump(mode="json"), immutable=True))
    (await session.get(Run, run.run_id)).manifest_id = manifest.manifest_id
    return run

async def get_native_fl2va_technical_proof(session_factory: Any, scope: Any, version_id: str, *,
                                            run_id: str, run_key: str) -> dict[str, Any]:
    """Worker が Run・予約・immutable source の一致を毎回確認する。"""
    from sqlalchemy import select
    from .models import (WorkflowVersion, WorkflowDefinition, WorkflowCapability,
                         RenderProfileRecord, VideoProfileRecord, ExecutionManifest as ExecutionManifestRow, Run)
    from .h3_native_vae_operator import build_native_registration
    from .h3_video_vae import resolve_official_native_source
    if scope.project_id is None or (not scope.can_admin() and scope.role != MembershipRole.WORKER):
        raise ValueError("technical proof access denied")
    async with session_factory() as session:
        def scoped(cls, id):
            return select(cls).where(cls.id == id, cls.workspace_id == scope.workspace_id, cls.project_id == scope.project_id)
        version = await session.scalar(scoped(WorkflowVersion, version_id))
        run = await session.scalar(scoped(Run, run_id))
        if version is None or run is None or run.idempotency_key != run_key:
            raise ValueError("technical proof Run mismatch")
        rows = list((await session.scalars(select(WorkflowCapability).where(
            WorkflowCapability.workflow_version_id == version_id,
            WorkflowCapability.capability == "runtime_initial_proof"))).all())
        if len(rows) != 1:
            raise ValueError("technical proof reservation missing")
        receipt = _initial_proof_payload(rows[0], version_id)
        pin = receipt["binding"]
        request = run.request_json or {}
        if (pin.get("kind") != "native_fl2va_technical" or pin.get("run_key") != run_key
                or pin.get("request_digest") != body_digest(request)
                or request.get("h3_native_fl2va_technical") != {"proof_id": receipt["proof_id"], "run_key": run_key}
                or receipt.get("run_id") not in (None, run_id)
                or request.get("purpose") != "h3_native_fl2va_proof"
                or request.get("workflow_version_id") != version_id or request.get("h3_mode") != "FL2VA"
                or request.get("h3_video_vae") != "seamless_anime" or request.get("model_id") != pin["model_id"]
                or request.get("video_selector_id") != pin["selector_id"]):
            raise ValueError("technical proof request mismatch")
        expected_assets = [{"role": role, "source_type": "asset", "source_id": pin[prefix + "_asset_id"],
                            "source_checksum": pin[prefix + "_checksum"]}
                           for role, prefix in (("first_frame", "first"), ("last_frame", "last"))]
        if (request.get("asset_bindings") != expected_assets or request.get("input_bindings") != expected_assets
                or request.get("input_asset_ids") != [item["source_id"] for item in expected_assets]):
            raise ValueError("technical proof assets mismatch")
        render = await session.scalar(scoped(RenderProfileRecord, pin["render_profile_id"]))
        video = await session.scalar(scoped(VideoProfileRecord, pin["video_profile_id"]))
        manifest = await session.scalar(select(ExecutionManifestRow).where(ExecutionManifestRow.run_id == run_id,
            ExecutionManifestRow.workspace_id == scope.workspace_id, ExecutionManifestRow.project_id == scope.project_id))
        definition = await session.scalar(scoped(WorkflowDefinition, version.definition_id))
        if (not version.immutable or definition is None or manifest is None or not manifest.immutable
                or run.manifest_id != manifest.id or manifest.workflow_version_id != version_id
                or manifest.compiled_graph_hash != version.compiled_graph_hash or render is None or video is None
                or render.workflow_version_id != version_id or video.workflow_version_id != version_id
                or video.render_profile_id != render.id or video.workflow_selector_id != pin["selector_id"]
                or video.generation_model_ids_json != [pin["model_id"]]
                or set(video.supported_binding_roles_json or []) != {"first_frame", "last_frame"}
                or (receipt["state"] != "verified" and (render.enabled or video.enabled))):
            raise ValueError("technical proof candidate mismatch")
        _assert_immutable_hashes(version)
        runtime = (version.studio_definition_json or {}).get("runtime_bindings") or {}
        if (runtime.get("video_vae_id") != "seamless_anime" or runtime.get("native_h3_mode") != "FL2VA"):
            raise ValueError("technical proof source metadata mismatch")
        official = await resolve_official_native_source(session, scope,
            workflow_version_id=runtime["native_h3_official_workflow_version_id"],
            render_profile_id=runtime["native_h3_official_render_profile_id"],
            expected_hash=runtime["native_h3_official_graph_hash"])
        plan = build_native_registration(official, official_render_profile_id=runtime["native_h3_official_render_profile_id"], mode="FL2VA")
        if (version.studio_definition_json != plan["definition"] or version.compiled_graph_json != plan["api_graph"]
                or version.compiled_graph_hash != plan["graph_hash"]):
            raise ValueError("technical proof source mismatch")
        return {"definition_id": version.definition_id, "workflow_definition_id": version.definition_id,
            "version_id": version.id, "workflow_version_id": version.id, "workspace_id": scope.workspace_id,
            "project_id": scope.project_id, "version": version.version, "definition_hash": version.definition_hash,
            "compiled_graph_hash": version.compiled_graph_hash, "compiler_version": version.compiler_version,
            "definition": version.studio_definition_json, "compiled_graph": version.compiled_graph_json,
            "immutable": True, "active": receipt["state"] == "verified", "initial_runtime_proof": receipt}


async def create_native_h3_technical_run(session: Any, scope: Any, *, workflow_id: str,
        render_id: str, video_id: str, model_id: str, mode: str, asset_bindings: list[dict[str, Any]],
        prompt: str, seed: int, media_settings: Mapping[str, Any], idempotency_key: str,
        asset_store: Any, storage: Any):
    """管理者が staged candidate と実 Asset を固定して Run と予約を同一 transaction に作る。

    commit/rollback は呼出側が所有する。前提の Registry validate は呼出側で実行する。
    """
    from sqlalchemy import select
    from .core import _workflow_selector_id
    from .h3_execution import validate_h3_video_settings
    from .h3_native_fl2va_proof import resolve_native_technical_assets
    from .h3_native_vae_operator import build_native_registration
    from .h3_video_vae import resolve_official_native_source
    from .models import (WorkflowVersion, WorkflowDefinition, WorkflowCapability,
                         RenderProfileRecord, VideoProfileRecord, ExecutionManifest as ExecutionManifestRow, Run)
    from .video import VideoMediaSettings
    if mode not in {"T2VA", "I2VA"}:
        raise ValueError("unsupported native technical mode")
    roles = {"T2VA": (), "I2VA": ("first_frame",)}[mode]
    if not scope.can_admin() or scope.project_id is None:
        raise ValueError("technical proof requires project administrator")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
        raise ValueError("technical proof prompt invalid")
    media = VideoMediaSettings.model_validate(media_settings).model_dump(mode="json")
    validate_h3_video_settings(media, {"seed": seed})
    pins = await resolve_native_technical_assets(store=asset_store, storage=storage, scope=scope,
                                          asset_bindings=asset_bindings, mode=mode)
    def scoped(cls, id):
        return select(cls).where(cls.id == id, cls.workspace_id == scope.workspace_id,
                                 cls.project_id == scope.project_id).with_for_update()
    version = await session.scalar(scoped(WorkflowVersion, workflow_id))
    render = await session.scalar(scoped(RenderProfileRecord, render_id))
    video = await session.scalar(scoped(VideoProfileRecord, video_id))
    if version is None or render is None or video is None or version.immutable is not True:
        raise ValueError("technical candidate missing")
    _assert_immutable_hashes(version)
    definition = await session.scalar(scoped(WorkflowDefinition, version.definition_id))
    rows = list((await session.scalars(select(WorkflowCapability).where(
        WorkflowCapability.workflow_version_id == workflow_id).with_for_update())).all())
    binding = (version.studio_definition_json or {}).get("runtime_bindings") or {}
    expected_keys = {"video_vae_id", "native_h3_mode", "native_h3_official_workflow_version_id",
                     "native_h3_official_render_profile_id", "native_h3_official_graph_hash"}
    if (definition is None or definition.active_version_id == workflow_id or _is_runtime_verified(rows)
            or set(binding) != expected_keys or binding.get("video_vae_id") != "seamless_anime"
            or binding.get("native_h3_mode") != mode):
        raise ValueError("technical candidate state invalid")
    official = await resolve_official_native_source(session, scope,
        workflow_version_id=binding["native_h3_official_workflow_version_id"],
        render_profile_id=binding["native_h3_official_render_profile_id"],
        expected_hash=binding["native_h3_official_graph_hash"])
    plan = build_native_registration(official, official_render_profile_id=binding["native_h3_official_render_profile_id"], mode=mode)
    selector = _workflow_selector_id(workflow_id, render_id)
    if (version.studio_definition_json != plan["definition"] or version.compiled_graph_json != plan["api_graph"]
            or version.compiled_graph_hash != plan["graph_hash"] or render.workflow_version_id != workflow_id
            or render.enabled or render.verification != "unverified" or video.enabled or video.verification != "unverified"
            or video.workflow_version_id != workflow_id or video.render_profile_id != render_id
            or video.workflow_selector_id != selector or video.generation_model_ids_json != [model_id]
            or set(video.supported_binding_roles_json or []) != set(roles)
            or (render.evidence_json or {}).get("h3_vae_proven_roles") != video.supported_binding_roles_json
            or render.required_models_json != plan["definition"]["required_models"]):
        raise ValueError("technical candidate differs from staged canonical variant")
    normalized_assets = [{"role": role, "source_type": "asset", "source_id": pins[role]["asset_id"],
                          "source_checksum": pins[role]["checksum"]} for role in roles]
    proof_id = opaque_id("h3proof")
    request = {"purpose": "h3_native_vae_proof", "output_kind": "video", "video_mode": mode,
        "h3_mode": mode, "h3_video_vae": "seamless_anime", "workflow_version_id": workflow_id,
        "video_selector_id": selector, "model_id": model_id, "prompt": prompt,
        "named_inputs": {"seed": seed}, "media_settings": media, "asset_bindings": normalized_assets,
        "input_bindings": normalized_assets, "input_asset_ids": [p["source_id"] for p in normalized_assets],
        "h3_native_technical": {"proof_id": proof_id, "run_key": idempotency_key}}
    existing = next((row for row in rows if row.capability == "runtime_initial_proof"), None)
    if existing is not None:
        receipt = _initial_proof_payload(existing, workflow_id)
        existing_run = await PostgresRunRepository(session).get_run_by_idempotency(scope, idempotency_key)
        if existing_run is None or receipt["binding"].get("run_key") != idempotency_key:
            raise ValueError("technical proof already reserved")
        # Reuse the original server-issued proof identity for exact replay comparison.
        request["h3_native_technical"]["proof_id"] = receipt["proof_id"]
        if body_digest(request) != receipt["binding"].get("request_digest"):
            raise ValueError("technical proof idempotency conflict")
        return existing_run
    proof_binding = _normalize_initial_proof_binding({"kind": "native_h3_technical", "run_key": idempotency_key,
        "render_profile_id": render_id, "video_profile_id": video_id, "selector_id": selector, "model_id": model_id,
        "request_digest": body_digest(request), "mode": mode, "assets": [
            {"role": role, "asset_id": pins[role]["asset_id"], "checksum": pins[role]["checksum"]} for role in roles]})
    session.add(WorkflowCapability(id=opaque_id("wfc"), workflow_version_id=workflow_id,
        capability="runtime_initial_proof", available=False,
        evidence_json={"proof_id": proof_id, "state": "reserved", "binding": proof_binding}))
    run = await PostgresRunRepository(session).create_run(scope, request, idempotency_key)
    record = WorkflowVersionRecord(definition_id=version.definition_id, version_id=version.id, version=version.version,
        definition_hash=version.definition_hash, compiled_graph_hash=version.compiled_graph_hash,
        compiler_version=version.compiler_version, definition=WorkflowDefinitionInput.model_validate(version.studio_definition_json),
        compiled_graph=dict(version.compiled_graph_json))
    manifest = build_manifest(scope=scope, run_id=run.run_id, record=record, prompt=prompt, seed=seed,
                              input_asset_ids=tuple(request["input_asset_ids"]))
    await PostgresRunRepository(session)._ensure_workflow_refs(scope, manifest)
    session.add(ExecutionManifestRow(id=manifest.manifest_id, run_id=run.run_id, workspace_id=scope.workspace_id,
        project_id=scope.project_id, workflow_definition_id=manifest.workflow_definition_id,
        workflow_version_id=manifest.workflow_version_id, workflow_hash=manifest.workflow_hash,
        compiled_graph_hash=manifest.compiled_graph_hash, compiler_version=manifest.compiler_version,
        prompt_pin_json=None, manifest_json=manifest.model_dump(mode="json"), immutable=True))
    (await session.get(Run, run.run_id)).manifest_id = manifest.manifest_id
    return run


async def get_native_h3_technical_proof(session_factory: Any, scope: Any, version_id: str, *,
                                            run_id: str, run_key: str) -> dict[str, Any]:
    """Worker が Run・予約・immutable source の一致を毎回確認する。"""
    from sqlalchemy import select
    from .models import (WorkflowVersion, WorkflowDefinition, WorkflowCapability,
                         RenderProfileRecord, VideoProfileRecord, ExecutionManifest as ExecutionManifestRow, Run)
    from .h3_native_vae_operator import build_native_registration
    from .h3_video_vae import resolve_official_native_source
    if scope.project_id is None or (not scope.can_admin() and scope.role != MembershipRole.WORKER):
        raise ValueError("technical proof access denied")
    async with session_factory() as session:
        def scoped(cls, id):
            return select(cls).where(cls.id == id, cls.workspace_id == scope.workspace_id, cls.project_id == scope.project_id)
        version = await session.scalar(scoped(WorkflowVersion, version_id))
        run = await session.scalar(scoped(Run, run_id))
        if version is None or run is None or run.idempotency_key != run_key:
            raise ValueError("technical proof Run mismatch")
        rows = list((await session.scalars(select(WorkflowCapability).where(
            WorkflowCapability.workflow_version_id == version_id,
            WorkflowCapability.capability == "runtime_initial_proof"))).all())
        if len(rows) != 1:
            raise ValueError("technical proof reservation missing")
        receipt = _initial_proof_payload(rows[0], version_id)
        pin = receipt["binding"]
        request = run.request_json or {}
        mode = pin.get("mode")
        if mode not in {"T2VA", "I2VA"}:
            raise ValueError("unsupported native technical mode")
        roles = {"T2VA": (), "I2VA": ("first_frame",)}[mode]
        if (pin.get("kind") != "native_h3_technical" or pin.get("run_key") != run_key
                or pin.get("request_digest") != body_digest(request)
                or request.get("h3_native_technical") != {"proof_id": receipt["proof_id"], "run_key": run_key}
                or receipt.get("run_id") not in (None, run_id)
                or request.get("purpose") != "h3_native_vae_proof"
                or request.get("workflow_version_id") != version_id or request.get("h3_mode") != mode
                or request.get("h3_video_vae") != "seamless_anime" or request.get("model_id") != pin["model_id"]
                or request.get("video_selector_id") != pin["selector_id"]):
            raise ValueError("technical proof request mismatch")
        assets = pin.get("assets")
        if not isinstance(assets, list) or [item.get("role") for item in assets if isinstance(item, dict)] != list(roles):
            raise ValueError("technical proof asset roles mismatch")
        expected_assets = [{"role": item["role"], "source_type": "asset", "source_id": item["asset_id"],
                            "source_checksum": item["checksum"]} for item in assets]
        if (request.get("asset_bindings") != expected_assets or request.get("input_bindings") != expected_assets
                or request.get("input_asset_ids") != [item["source_id"] for item in expected_assets]):
            raise ValueError("technical proof assets mismatch")
        render = await session.scalar(scoped(RenderProfileRecord, pin["render_profile_id"]))
        video = await session.scalar(scoped(VideoProfileRecord, pin["video_profile_id"]))
        manifest = await session.scalar(select(ExecutionManifestRow).where(ExecutionManifestRow.run_id == run_id,
            ExecutionManifestRow.workspace_id == scope.workspace_id, ExecutionManifestRow.project_id == scope.project_id))
        definition = await session.scalar(scoped(WorkflowDefinition, version.definition_id))
        if (not version.immutable or definition is None or manifest is None or not manifest.immutable
                or run.manifest_id != manifest.id or manifest.workflow_version_id != version_id
                or manifest.compiled_graph_hash != version.compiled_graph_hash or render is None or video is None
                or render.workflow_version_id != version_id or video.workflow_version_id != version_id
                or video.render_profile_id != render.id or video.workflow_selector_id != pin["selector_id"]
                or video.generation_model_ids_json != [pin["model_id"]]
                or set(video.supported_binding_roles_json or []) != set(roles)
                or (receipt["state"] != "verified" and (render.enabled or video.enabled))):
            raise ValueError("technical proof candidate mismatch")
        _assert_immutable_hashes(version)
        runtime = (version.studio_definition_json or {}).get("runtime_bindings") or {}
        if (runtime.get("video_vae_id") != "seamless_anime" or runtime.get("native_h3_mode") != mode):
            raise ValueError("technical proof source metadata mismatch")
        official = await resolve_official_native_source(session, scope,
            workflow_version_id=runtime["native_h3_official_workflow_version_id"],
            render_profile_id=runtime["native_h3_official_render_profile_id"],
            expected_hash=runtime["native_h3_official_graph_hash"])
        plan = build_native_registration(official, official_render_profile_id=runtime["native_h3_official_render_profile_id"], mode=mode)
        if (version.studio_definition_json != plan["definition"] or version.compiled_graph_json != plan["api_graph"]
                or version.compiled_graph_hash != plan["graph_hash"]):
            raise ValueError("technical proof source mismatch")
        return {"definition_id": version.definition_id, "workflow_definition_id": version.definition_id,
            "version_id": version.id, "workflow_version_id": version.id, "workspace_id": scope.workspace_id,
            "project_id": scope.project_id, "version": version.version, "definition_hash": version.definition_hash,
            "compiled_graph_hash": version.compiled_graph_hash, "compiler_version": version.compiler_version,
            "definition": version.studio_definition_json, "compiled_graph": version.compiled_graph_json,
            "immutable": True, "active": receipt["state"] == "verified", "initial_runtime_proof": receipt}
