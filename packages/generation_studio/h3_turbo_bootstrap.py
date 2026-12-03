"""Turbo derived initial proof: scoped durable Run and fenced submission."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from uuid import UUID

from sqlalchemy import select

from .domain import MembershipRole, opaque_id
from .models import (WorkflowVersion, WorkflowDefinition, WorkflowCapability, RenderProfileRecord,
                     VideoProfileRecord, ExecutionManifest as ManifestRow, Run, OutputVersion)
from .repository import PostgresRunRepository, body_digest
from .workflow import (_assert_immutable_hashes, _initial_proof_payload, _is_runtime_verified,
                       _normalize_initial_proof_binding, WorkflowDefinitionInput,
                       WorkflowVersionRecord, build_manifest)


def _scoped(cls, scope, ident, *, lock=False):
    query = select(cls).where(cls.id == ident, cls.workspace_id == scope.workspace_id,
                              cls.project_id == scope.project_id)
    return query.with_for_update() if lock else query


async def _candidate(session, scope, workflow_id, render_id, video_id, model_id, *, lock=False):
    from .core import _workflow_selector_id
    from .h3_turbo_registry import (TURBO_BINDING_KEYS, build_turbo_definition,
                                    validate_turbo_registry_contract)
    from .h3_video_vae import resolve_official_native_source
    version = await session.scalar(_scoped(WorkflowVersion, scope, workflow_id, lock=lock))
    render = await session.scalar(_scoped(RenderProfileRecord, scope, render_id, lock=lock))
    video = await session.scalar(_scoped(VideoProfileRecord, scope, video_id, lock=lock))
    if version is None or render is None or video is None or not version.immutable:
        raise ValueError('Turbo technical candidate missing')
    _assert_immutable_hashes(version)
    definition = await session.scalar(_scoped(WorkflowDefinition, scope, version.definition_id, lock=lock))
    q = select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == workflow_id)
    rows = list((await session.scalars(q.with_for_update() if lock else q)).all())
    binding = (version.studio_definition_json or {}).get('runtime_bindings') or {}
    if definition is None or set(binding) != TURBO_BINDING_KEYS or binding.get('turbo_mode') not in ('T2VA', 'I2VA'):
        raise ValueError('Turbo candidate metadata invalid')
    mode = binding['turbo_mode']
    roles = [] if mode == 'T2VA' else ['first_frame']
    source = await resolve_official_native_source(session, scope,
        workflow_version_id=binding['turbo_source_workflow_version_id'],
        render_profile_id=binding['turbo_source_render_profile_id'], expected_hash=binding['turbo_source_graph_hash'])
    source_definition = await session.scalar(_scoped(WorkflowDefinition, scope, source.definition_id, lock=lock))
    if source_definition is None or source_definition.active_version_id != source.id:
        raise ValueError('Turbo certified source version is not active')
    source_profiles = list((await session.scalars(select(VideoProfileRecord).where(
        VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id,
        VideoProfileRecord.workflow_version_id == source.id,
        VideoProfileRecord.render_profile_id == binding['turbo_source_render_profile_id']))).all())
    matches = [p for p in source_profiles if p.enabled is True and p.verification == 'verified'
               and p.supported_binding_roles_json == roles and p.generation_model_ids_json == [model_id]]
    if len(matches) != 1:
        raise ValueError('Turbo certified source Video profile missing or ambiguous')
    selector = _workflow_selector_id(workflow_id, render_id)
    evidence = validate_turbo_registry_contract(workflow=version, source=source, source_profile=matches[0],
        source_render_profile_id=binding['turbo_source_render_profile_id'], selector_id=selector,
        render_profile_id=render_id, profile_id=video_id, model_id=model_id, roles=roles)
    expected = build_turbo_definition(source=source, source_render_profile_id=binding['turbo_source_render_profile_id'], mode=mode)
    if (version.studio_definition_json != expected.model_dump(mode='json') or
            render.workflow_version_id != workflow_id or video.workflow_version_id != workflow_id or
            video.render_profile_id != render_id or video.workflow_selector_id != selector or
            video.generation_model_ids_json != [model_id] or video.supported_binding_roles_json != roles or
            render.required_models_json != version.studio_definition_json['required_models']):
        raise ValueError('Turbo technical candidate differs from canonical source')
    return version, definition, rows, render, video, evidence['turbo_registry'], roles


async def _original_request(session, scope, run):
    request = run.request_json or {}
    fields = {'output_asset_ids', 'output_version_ids', 'related_asset_ids'} & set(request)
    if not fields:
        if run.status == 'succeeded':
            raise ValueError('successful proof lacks output linkage')
        return request
    if run.status != 'succeeded':
        raise ValueError('unfinished proof has output linkage')
    primary = await session.scalar(_scoped(OutputVersion, scope, run.output_version_id))
    if primary is None:
        raise ValueError('proof primary output missing')
    from .h3_native_fl2va_proof import _reserved_request_without_outputs
    return await _reserved_request_without_outputs(session, scope, run, request, primary.checksum)


def _check_manifest(manifest, run, version, binding):
    if (manifest is None or not manifest.immutable or run.manifest_id != manifest.id or
        manifest.run_id != run.id or manifest.workspace_id != run.workspace_id or
        manifest.project_id != run.project_id or manifest.workflow_definition_id != version.definition_id or
        manifest.workflow_version_id != version.id or manifest.workflow_hash != version.definition_hash or
        manifest.compiled_graph_hash != version.compiled_graph_hash or manifest.compiler_version != version.compiler_version or
        manifest.prompt_pin_json is not None or body_digest(manifest.manifest_json) != binding.get('manifest_digest')):
        raise ValueError('Turbo proof manifest mismatch')


async def create_turbo_technical_run(session, scope, *, workflow_id, render_id, video_id, model_id,
        asset_bindings, prompt, seed, media_settings, idempotency_key, asset_store, storage, steps=6):
    """Caller owns transaction; admission and Run/manifest reservation commit together."""
    from .h3_execution import validate_h3_video_settings
    from .h3_native_fl2va_proof import resolve_native_technical_assets
    from .h3_turbo import ALLOWED_STEPS
    from .video import VideoMediaSettings
    if not scope.can_admin() or scope.project_id is None:
        raise ValueError('Turbo proof requires project administrator')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000 or type(steps) is not int or steps not in ALLOWED_STEPS:
        raise ValueError('Turbo proof prompt or steps invalid')
    media = VideoMediaSettings.model_validate(media_settings).model_dump(mode='json')
    validate_h3_video_settings(media, {'seed': seed})
    version, definition, rows, render, video, registry, roles = await _candidate(
        session, scope, workflow_id, render_id, video_id, model_id, lock=True)
    mode = registry['mode']
    pins = await resolve_native_technical_assets(store=asset_store, storage=storage, scope=scope,
                                                   asset_bindings=asset_bindings, mode=mode)
    assets = [{'role': role, 'source_type': 'asset', 'source_id': pins[role]['asset_id'],
               'source_checksum': pins[role]['checksum']} for role in roles]
    settings = {'steps': steps, 'strength': 1.0, 'low_vram': False}
    existing = [row for row in rows if row.capability == 'runtime_initial_proof']
    if len(existing) > 1:
        raise ValueError('duplicate Turbo proof reservation')
    receipt = _initial_proof_payload(existing[0], workflow_id) if existing else None
    proof_id = receipt['proof_id'] if receipt else opaque_id('h3proof')
    request = {'purpose': 'h3_turbo_proof', 'output_kind': 'video', 'video_mode': mode, 'h3_mode': mode,
        'workflow_version_id': workflow_id, 'video_selector_id': registry['selector_id'], 'model_id': model_id,
        'generation_method': 'h3_turbo', 'relay_hires': False, 'h3_turbo_settings': settings,
        'compiled_graph_hash': version.compiled_graph_hash, 'h3_turbo_registry': registry,
        'prompt': prompt, 'named_inputs': {'seed': seed}, 'media_settings': media, 'asset_bindings': assets,
        'input_bindings': assets, 'input_asset_ids': [item['source_id'] for item in assets],
        'h3_turbo_technical': {'proof_id': proof_id, 'run_key': idempotency_key}}
    repo = PostgresRunRepository(session)
    if receipt:
        run = await repo.get_run_by_idempotency(scope, idempotency_key)
        row = await session.get(Run, run.run_id) if run else None
        manifest = await session.get(ManifestRow, row.manifest_id) if row and row.manifest_id else None
        if row is None or receipt.get('run_id') != row.id or receipt['binding'].get('run_key') != idempotency_key or receipt['binding'].get('request_digest') != body_digest(request) or row.request_digest != body_digest(request) or await _original_request(session, scope, row) != request:
            raise ValueError('Turbo proof reservation conflict')
        _check_manifest(manifest, row, version, receipt['binding'])
        await _get_in_session(session, scope, workflow_id, run_id=row.id, run_key=idempotency_key)
        return run
    if definition.active_version_id == workflow_id or _is_runtime_verified(rows) or render.enabled or video.enabled or render.verification != 'unverified' or video.verification != 'unverified':
        raise ValueError('Turbo candidate is not staged')
    binding = {'kind': 'turbo_technical', 'run_key': idempotency_key, 'render_profile_id': render_id,
        'video_profile_id': video_id, 'selector_id': registry['selector_id'], 'model_id': model_id,
        'request_digest': body_digest(request), 'manifest_digest': '0' * 64, 'mode': mode,
        'assets': [{'role': role, 'asset_id': pins[role]['asset_id'], 'checksum': pins[role]['checksum']} for role in roles]}
    capability = WorkflowCapability(id='wfc_' + hashlib.sha256(('turbo-proof:' + workflow_id).encode()).hexdigest()[:32],
        workflow_version_id=workflow_id, capability='runtime_initial_proof', available=False,
        evidence_json={'proof_id': proof_id, 'state': 'reserved', 'binding': binding})
    session.add(capability)
    await session.flush()
    run = await repo.create_run(scope, request, idempotency_key)
    record = WorkflowVersionRecord(definition_id=version.definition_id, version_id=version.id, version=version.version,
        definition_hash=version.definition_hash, compiled_graph_hash=version.compiled_graph_hash,
        compiler_version=version.compiler_version, definition=WorkflowDefinitionInput.model_validate(version.studio_definition_json),
        compiled_graph=dict(version.compiled_graph_json))
    manifest = build_manifest(scope=scope, run_id=run.run_id, record=record, prompt=prompt, seed=seed,
                              input_asset_ids=tuple(request['input_asset_ids']))
    binding['manifest_digest'] = body_digest(manifest.model_dump(mode='json'))
    capability.evidence_json = {'proof_id': proof_id, 'state': 'reserved', 'run_id': run.run_id,
                                'binding': _normalize_initial_proof_binding(binding)}
    await repo._ensure_workflow_refs(scope, manifest)
    session.add(ManifestRow(id=manifest.manifest_id, run_id=run.run_id, workspace_id=scope.workspace_id,
        project_id=scope.project_id, workflow_definition_id=manifest.workflow_definition_id,
        workflow_version_id=manifest.workflow_version_id, workflow_hash=manifest.workflow_hash,
        compiled_graph_hash=manifest.compiled_graph_hash, compiler_version=manifest.compiler_version,
        prompt_pin_json=None, manifest_json=manifest.model_dump(mode='json'), immutable=True))
    (await session.get(Run, run.run_id)).manifest_id = manifest.manifest_id
    return run


async def _get_in_session(session, scope, version_id, *, run_id, run_key):
    if scope.project_id is None or (not scope.can_admin() and scope.role != MembershipRole.WORKER):
        raise ValueError('Turbo proof access denied')
    run = await session.scalar(_scoped(Run, scope, run_id))
    q = select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == version_id,
                                         WorkflowCapability.capability == 'runtime_initial_proof')
    rows = list((await session.scalars(q)).all())
    if run is None or len(rows) != 1 or run.idempotency_key != run_key:
        raise ValueError('Turbo proof reservation missing')
    receipt = _initial_proof_payload(rows[0], version_id)
    pin = receipt['binding']
    version, definition, caps, render, video, registry, roles = await _candidate(session, scope, version_id,
        pin['render_profile_id'], pin['video_profile_id'], pin['model_id'])
    request = await _original_request(session, scope, run)
    manifest = await session.scalar(_scoped(ManifestRow, scope, run.manifest_id))
    _check_manifest(manifest, run, version, pin)
    if (pin.get('kind') != 'turbo_technical' or pin.get('run_key') != run_key or
        pin.get('request_digest') != body_digest(request) or run.request_digest != body_digest(request) or
        receipt.get('run_id') != run_id or request.get('purpose') != 'h3_turbo_proof' or
        request.get('h3_turbo_technical') != {'proof_id': receipt['proof_id'], 'run_key': run_key} or
        request.get('h3_turbo_registry') != registry or request.get('workflow_version_id') != version_id or
        request.get('model_id') != pin['model_id'] or request.get('video_selector_id') != pin['selector_id'] or
        request.get('h3_mode') != pin['mode'] or pin['mode'] != registry['mode'] or
        request.get('compiled_graph_hash') != version.compiled_graph_hash or
        request.get('asset_bindings') != [{'role': item['role'], 'source_type': 'asset', 'source_id': item['asset_id'], 'source_checksum': item['checksum']} for item in pin['assets']] or
        [item['role'] for item in pin['assets']] != roles or request.get('input_bindings') != request.get('asset_bindings') or
        request.get('input_asset_ids') != [item['source_id'] for item in request['asset_bindings']]):
        raise ValueError('Turbo proof Run mismatch')
    if receipt['state'] != 'verified' and (definition.active_version_id == version_id or _is_runtime_verified(caps) or render.enabled or video.enabled or render.verification != 'unverified' or video.verification != 'unverified'):
        raise ValueError('Turbo proof candidate state changed')
    if receipt['state'] == 'verified':
        staged_profiles = (not render.enabled and not video.enabled and render.verification == 'unverified'
                           and video.verification == 'unverified')
        promoted_profiles = (render.enabled is True and video.enabled is True and render.verification == 'verified'
                             and video.verification == 'verified')
        if (definition.active_version_id != version_id or not _is_runtime_verified(caps)
                or not (staged_profiles or promoted_profiles)):
            raise ValueError('Turbo verified proof state changed')
    return {'definition_id': version.definition_id, 'workflow_definition_id': version.definition_id,
        'version_id': version.id, 'workflow_version_id': version.id, 'workspace_id': scope.workspace_id,
        'project_id': scope.project_id, 'version': version.version, 'definition_hash': version.definition_hash,
        'compiled_graph_hash': version.compiled_graph_hash, 'compiler_version': version.compiler_version,
        'definition': version.studio_definition_json, 'compiled_graph': version.compiled_graph_json,
        'immutable': True, 'active': receipt['state'] == 'verified', 'initial_runtime_proof': receipt,
        'turbo_registry': registry}


async def get_turbo_technical_proof(session_factory, scope, version_id, *, run_id, run_key):
    async with session_factory() as session:
        return await _get_in_session(session, scope, version_id, run_id=run_id, run_key=run_key)


async def reserve_turbo_submission(store, registry, scope, lease, *, version_id, proof_id, run_key, graph_hash, prompt_id,
                                   pre_submit_evidence, turbo_execution_receipt):
    """Fence Run and bind transport UUID plus actual transformed graph in one transaction."""
    factory = getattr(store, 'session_factory', None)
    if not callable(factory) or factory is not getattr(registry, 'session_factory', None):
        raise ValueError('Turbo Run and Registry must share a session factory')
    if not isinstance(graph_hash, str) or not re.fullmatch(r'[0-9a-f]{64}', graph_hash):
        raise ValueError('Turbo graph hash invalid')
    if not isinstance(prompt_id, str) or str(UUID(prompt_id)) != prompt_id:
        raise ValueError('Turbo prompt UUID invalid')
    if not isinstance(pre_submit_evidence, dict) or pre_submit_evidence.get('provider_graph_hash') != graph_hash:
        raise ValueError('Turbo pre-submit graph hash mismatch')
    if not isinstance(turbo_execution_receipt, dict) or turbo_execution_receipt.get('compiled_graph_hash') != graph_hash:
        raise ValueError('Turbo execution receipt graph hash mismatch')
    async with factory() as session:
        async with session.begin():
            repo = PostgresRunRepository(session, getattr(store, 'lease_seconds', 30))
            run = await repo._fenced_run(scope, lease.run_id, lease.worker_id, lease.fencing_token)
            if run.status != 'running' or run.prompt_id is not None or run.cancel_requested:
                raise ValueError('Turbo Run is not eligible for submission')
            # Lock version before receipt; same ordering as admission.
            await session.scalar(_scoped(WorkflowVersion, scope, version_id, lock=True))
            proofs = list((await session.scalars(select(WorkflowCapability).where(
                WorkflowCapability.workflow_version_id == version_id,
                WorkflowCapability.capability == 'runtime_initial_proof').with_for_update())).all())
            record = await _get_in_session(session, scope, version_id, run_id=lease.run_id, run_key=run_key)
            receipt = record['initial_runtime_proof']
            if len(proofs) != 1 or receipt['state'] != 'reserved' or receipt['proof_id'] != proof_id:
                raise ValueError('Turbo proof reservation changed')
            await repo.record_fl2va_pre_submit(scope, lease.run_id, lease.worker_id, lease.fencing_token,
                                                pre_submit_evidence)
            await repo.record_h3_turbo_execution_receipt(scope, lease.run_id, lease.worker_id, lease.fencing_token,
                                                          turbo_execution_receipt)
            proofs[0].evidence_json = {'proof_id': proof_id, 'state': 'submitting',
                'binding': receipt['binding'], 'run_id': lease.run_id, 'graph_hash': graph_hash}
            await session.flush()
            return await repo.set_prompt_id(scope, lease.run_id, lease.worker_id, lease.fencing_token, prompt_id)
