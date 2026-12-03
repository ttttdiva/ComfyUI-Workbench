"""Official alias T2VA profile bridge. Caller owns the transaction and trusted adapter/storage."""
from __future__ import annotations

import re
import hashlib

# Server-owned native Comfy adapter metadata, matching video-provision-fl2va.py.
NATIVE_ADAPTER_ID = "wad_h3_native_20260906"
from collections.abc import Mapping

async def bridge_official_alias_profiles(session, scope, *, workflow_id, render_id, video_id,
                                         adapter, storage):
    from sqlalchemy import select
    from .models import (Project, WorkflowVersion, WorkflowDefinition, WorkflowCapability,
                         RenderProfileRecord, VideoProfileRecord, VideoCapabilityRecord, Run, OutputVersion, Asset)
    from .comfy import comfy_unet_model_id
    from .core import _workflow_selector_id
    from .h3_turbo import BASE_MODEL_FILENAME
    from .h3_official_alias_proof import (_server_pin, _load, verify_official_alias_promotion)
    from .workflow import _initial_proof_payload, _verify_runtime_evidence
    from .h3_native_vae_operator import _matches_official_capability
    from .h3_video_vae import resolve_official_native_source

    if not scope.can_admin() or not scope.project_id or adapter is None or storage is None:
        raise ValueError('scoped administrator and trusted runtime services required')
    for value, prefix in ((workflow_id, 'wfv_'), (render_id, 'rpf_'), (video_id, 'vpf_')):
        if not isinstance(value, str) or not re.fullmatch(prefix + r'[A-Za-z0-9_-]{8,60}', value):
            raise ValueError('invalid identity')
    project = await session.scalar(select(Project).where(Project.id == scope.project_id,
        Project.workspace_id == scope.workspace_id).with_for_update())
    if project is None:
        raise ValueError('scope missing')
    pin = await _server_pin(session, scope, workflow_id)
    version, definition, rows = await _load(session, scope, pin, lock=True)
    if definition.active_version_id != workflow_id:
        raise ValueError('official alias is not active')
    smoke_rows = [r for r in rows if r.capability == 'runtime_smoke']
    initial_rows = [r for r in rows if r.capability == 'runtime_initial_proof']
    if len(smoke_rows) != 1 or len(initial_rows) != 1 or smoke_rows[0].available is not True:
        raise ValueError('official alias proof missing or ambiguous')
    smoke = smoke_rows[0].evidence_json
    initial = _initial_proof_payload(initial_rows[0], workflow_id)
    if (not isinstance(smoke, Mapping) or smoke.get('status') != 'verified'
        or initial.get('state') != 'verified' or initial.get('binding', {}).get('kind') != 'official_alias_technical'
        or initial.get('prompt_id') != smoke.get('prompt_id')
        or smoke.get('source_hash') != pin.graph_hash or smoke.get('compiled_graph_hash') != pin.graph_hash):
        raise ValueError('official alias smoke and technical receipt mismatch')
    output_proof = await verify_official_alias_promotion(session, scope, version_id=workflow_id, receipt=initial,
        evidence=smoke, adapter=adapter, storage=storage, allow_verified=True)
    recovery_evidence = output_proof.get('recovery_evidence')
    if (initial.get('graph_hash') != smoke.get('provider_graph_hash')
            and (not isinstance(recovery_evidence, Mapping)
                 or recovery_evidence.get('provider_graph_hash') != smoke.get('provider_graph_hash'))):
        raise ValueError('official alias smoke and technical receipt mismatch')
    checked = await _verify_runtime_evidence({'workflow_version_id': version.id,
        'compiled_graph_hash': pin.graph_hash, 'compiled_graph': version.compiled_graph_json,
        'definition_hash': version.definition_hash, 'studio_definition': version.studio_definition_json},
        smoke, adapter, scope=scope, initial_proof={**initial, 'state': 'submitted'},
        alias_recovery_evidence=recovery_evidence)
    if checked.get('output_sha256') != smoke.get('output_sha256'):
        raise ValueError('runtime output changed')
    # Select only the actual primary output of the already rechecked proof.
    # Video probe metadata is stored on its scoped Asset, not on the profile.
    output = await session.scalar(select(Asset).join(OutputVersion, OutputVersion.asset_id == Asset.id)
        .join(Run, Run.output_version_id == OutputVersion.id).where(
            Run.id == initial['run_id'], Run.workspace_id == scope.workspace_id, Run.project_id == scope.project_id,
            OutputVersion.run_id == Run.id, OutputVersion.manifest_id == Run.manifest_id,
            OutputVersion.workspace_id == scope.workspace_id, OutputVersion.project_id == scope.project_id,
            OutputVersion.immutable.is_(True), OutputVersion.checksum == smoke['output_sha256'],
            Asset.workspace_id == scope.workspace_id, Asset.project_id == scope.project_id,
            Asset.state == 'ready', Asset.checksum == smoke['output_sha256']).with_for_update())
    probe = (output.metadata_json or {}).get('video_probe') if output is not None and isinstance(output.metadata_json, Mapping) else None
    if (not isinstance(probe, Mapping) or probe.get('checksum') != smoke['output_sha256']
        or probe.get('media_kind') != 'video' or probe.get('mime_type') != output.mime_type
        or probe.get('probe_source') not in {'provider', 'ffprobe', 'fixture'}
        or probe.get('video_codec') not in {'h264', 'h265', 'vp9', 'av1', 'prores', 'webm'}):
        raise ValueError('official alias output codec is not observed')
    codec = probe['video_codec']
    model = comfy_unet_model_id(BASE_MODEL_FILENAME)
    capabilities = list((await session.scalars(select(VideoCapabilityRecord).where(
        VideoCapabilityRecord.workspace_id == scope.workspace_id, VideoCapabilityRecord.project_id == scope.project_id,
        VideoCapabilityRecord.name == 'text_to_video').with_for_update())).all())
    if len(capabilities) > 1:
        raise ValueError('ambiguous T2VA capability')
    fields = ('workflow_selector_ids_json', 'workflow_version_ids_json', 'render_profile_ids_json',
              'generation_model_ids_json', 'adapter_ids_json', 'pipeline_preset_ids_json',
              'supported_binding_roles_json')
    if capabilities:
        capability = capabilities[0]
        if (capability.kind != 'feature' or capability.enabled is not True
            or capability.verification != 'verified'
            or any(not isinstance(getattr(capability, field), list)
                   or any(not isinstance(x, str) or not x for x in getattr(capability, field))
                   or len(set(getattr(capability, field))) != len(getattr(capability, field)) for field in fields)):
            raise ValueError('incompatible T2VA capability')
    else:
        digest = hashlib.sha256((scope.workspace_id + ':' + scope.project_id + ':text_to_video').encode()).hexdigest()[:32]
        capability = VideoCapabilityRecord(id='vcap_' + digest, workspace_id=scope.workspace_id,
            project_id=scope.project_id, name='text_to_video', label='Text to video', kind='feature',
            enabled=True, verification='verified', **{field: [] for field in fields})
        session.add(capability)
        await session.flush()
    selector = _workflow_selector_id(workflow_id, render_id)
    render = await session.get(RenderProfileRecord, render_id)
    video = await session.get(VideoProfileRecord, video_id)
    if (render is None) != (video is None):
        raise ValueError('incomplete profile identity')
    others = list((await session.scalars(select(VideoProfileRecord).where(
        VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id,
        VideoProfileRecord.workflow_version_id == workflow_id).with_for_update())).all())
    if any(v.id != video_id and (v.render_profile_id == render_id or v.workflow_selector_id == selector
           or (v.supported_binding_roles_json == []
               and model in (v.generation_model_ids_json or []))) for v in others):
        raise ValueError('duplicate or conflicting profile')
    evidence = {'source': 'official_alias_t2va_bridge', 'selector_id': selector,
                'workflow_version_id': workflow_id, 'graph_hash': pin.graph_hash,
                'run_id': initial['run_id'], 'output_sha256': smoke['output_sha256'], 'video_codec': codec}
    render_values = dict(workspace_id=scope.workspace_id, project_id=scope.project_id,
        label='Official H3 T2VA', workflow_version_id=workflow_id,
        required_models_json=list(version.studio_definition_json.get('required_models') or []),
        required_custom_nodes_json=list(version.studio_definition_json.get('required_custom_nodes') or []),
        capability_ids_json=[capability.id], evidence_json=evidence, image_execution_binding_json=None)
    video_values = dict(workspace_id=scope.workspace_id, project_id=scope.project_id,
        label='Official H3 T2VA', purpose='video_prompt', workflow_selector_id=selector,
        workflow_version_id=workflow_id, render_profile_id=render_id, generation_model_ids_json=[model],
        adapter_ids_json=[NATIVE_ADAPTER_ID], pipeline_preset_ids_json=[],
        supported_binding_roles_json=[], supported_codecs_json=[codec], supports_audio=False, supports_poster=False)
    if render is None:
        render = RenderProfileRecord(id=render_id, enabled=False, verification='unverified', **{**render_values, 'capability_ids_json': []})
        video = VideoProfileRecord(id=video_id, enabled=False, verification='unverified', **video_values)
        session.add_all([render, video]); await session.flush()
        for field, value in (('workflow_selector_ids_json', selector), ('workflow_version_ids_json', workflow_id),
                             ('render_profile_ids_json', render_id), ('generation_model_ids_json', model),
                             ('adapter_ids_json', NATIVE_ADAPTER_ID)):
            setattr(capability, field, list(dict.fromkeys([*(getattr(capability, field) or []), value])))
        render.capability_ids_json = [capability.id]
        render.enabled = video.enabled = True
        render.verification = video.verification = 'verified'
        await session.flush()
    else:
        if (any(getattr(render, k) != v for k, v in render_values.items())
            or any(getattr(video, k) != v for k, v in video_values.items())
            or render.enabled is not True or video.enabled is not True
            or render.verification != 'verified' or video.verification != 'verified'
            or not _matches_official_capability(capability, video)):
            raise ValueError('existing profile differs from exact replay')
    await resolve_official_native_source(session, scope, workflow_version_id=workflow_id,
        render_profile_id=render_id, expected_hash=pin.graph_hash)
    return {'workflow_version_id': workflow_id, 'render_profile_id': render_id, 'video_profile_id': video_id,
            'selector_id': selector, 'model_id': model, 'adapter_id': NATIVE_ADAPTER_ID}



