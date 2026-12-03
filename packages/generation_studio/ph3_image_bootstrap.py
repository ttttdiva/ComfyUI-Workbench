"""P-H3 初回 proof 用の scoped durable reservation（候補）。"""
from __future__ import annotations
from collections.abc import Mapping
import hashlib
from sqlalchemy import select
from .domain import opaque_id, MembershipRole, ImageExecutionSelection
from .models import WorkflowVersion, WorkflowDefinition, WorkflowCapability, Run, ExecutionManifest as ManifestRow
from .repository import PostgresRunRepository, body_digest
from .workflow import (_assert_immutable_hashes, _initial_proof_payload, _is_runtime_verified,
    _normalize_initial_proof_binding, WorkflowDefinitionInput, WorkflowVersionRecord, build_manifest)
from .ph3_image_bootstrap_contract import require_candidate, build_server_request

async def _original_request(session, scope, run, output_sha256=None):
    request = run.request_json or {}
    fields = {'output_asset_ids', 'output_version_ids', 'related_asset_ids'} & set(request)
    if not fields:
        if run.status == 'succeeded': raise ValueError('successful Run output linkage missing')
        return request
    if run.status != 'succeeded':
        raise ValueError('output links on unfinished Run')
    from .models import OutputVersion
    from .h3_native_fl2va_proof import _reserved_request_without_outputs
    primary = await session.scalar(select(OutputVersion).where(OutputVersion.id == run.output_version_id,
        OutputVersion.workspace_id == scope.workspace_id, OutputVersion.project_id == scope.project_id))
    if primary is None or (output_sha256 is not None and primary.checksum != output_sha256):
        raise ValueError('primary output missing or checksum mismatch')
    return await _reserved_request_without_outputs(session, scope, run, request, primary.checksum)


def _check_manifest(manifest, run, scope, version, request, binding):
    from .domain import ScopeContext
    if manifest is None or not manifest.immutable or run.manifest_id != manifest.id:
        raise ValueError('proof manifest missing')
    data = manifest.manifest_json
    if not isinstance(data, dict) or body_digest(data) != binding.get('manifest_digest'):
        raise ValueError('proof manifest malformed')
    manifest_scope = ScopeContext.model_validate(data.get('scope'))
    if (manifest_scope.workspace_id != scope.workspace_id or manifest_scope.project_id != scope.project_id
            or manifest_scope.principal_id != run.principal_id):
        raise ValueError('proof manifest scope mismatch')
    wvr = WorkflowVersionRecord(definition_id=version.definition_id, version_id=version.id, version=version.version,
        definition_hash=version.definition_hash, compiled_graph_hash=version.compiled_graph_hash,
        compiler_version=version.compiler_version, definition=WorkflowDefinitionInput.model_validate(version.studio_definition_json),
        compiled_graph=dict(version.compiled_graph_json))
    expected = build_manifest(scope=manifest_scope, run_id=run.id, record=wvr, prompt=request['prompt'], seed=request['seed'])
    expected = expected.model_copy(update={'manifest_id': manifest.id, 'created_at': expected.created_at,
        'purpose': 'image_generation', 'image_selection': ImageExecutionSelection.model_validate(request['image_selection'])})
    canonical = expected.model_dump(mode='json')
    canonical['created_at'] = data.get('created_at')
    if (canonical != data or manifest.run_id != run.id or manifest.workflow_definition_id != version.definition_id
            or manifest.workflow_version_id != version.id or manifest.workflow_hash != version.definition_hash
            or manifest.compiled_graph_hash != version.compiled_graph_hash or manifest.compiler_version != version.compiler_version
            or manifest.prompt_pin_json is not None):
        raise ValueError('proof manifest binding mismatch')

async def _load(session, scope, version_id, lock=False):
    def query(cls, ident):
        q=select(cls).where(cls.id==ident, cls.workspace_id==scope.workspace_id, cls.project_id==scope.project_id)
        return q.with_for_update() if lock else q
    version=await session.scalar(query(WorkflowVersion,version_id))
    if version is None: raise ValueError('candidate not found')
    definition=await session.scalar(query(WorkflowDefinition,version.definition_id))
    if definition is None: raise ValueError('definition not found')
    q=select(WorkflowCapability).where(WorkflowCapability.workflow_version_id==version_id)
    if lock: q=q.with_for_update()
    rows=list((await session.scalars(q)).all())
    _assert_immutable_hashes(version)
    record={'workspace_id':version.workspace_id,'project_id':version.project_id,'workflow_version_id':version.id,
        'workflow_definition_id':version.definition_id,'immutable':version.immutable,'active':definition.active_version_id==version.id,
        'verification':'verified' if _is_runtime_verified(rows) else 'unverified',
        'definition_hash':version.definition_hash,'compiled_graph_hash':version.compiled_graph_hash,
        'compiler_version':version.compiler_version,'studio_definition':version.studio_definition_json,'compiled_graph':version.compiled_graph_json}
    return version,definition,rows,record

async def create_ph3_proof(session, scope, *, version_id, expected_hash, idempotency_key):
    """呼出側が transaction/commit を所有。事前 validate と live model 検証が必要。"""
    if not scope.can_admin() or scope.project_id is None: raise ValueError('administrator required')
    version,definition,rows,record=await _load(session,scope,version_id,lock=True)
    if expected_hash != record['compiled_graph_hash']: raise ValueError('hash mismatch')
    existing=[x for x in rows if x.capability=='runtime_initial_proof']
    if len(existing)>1: raise ValueError('duplicate reservation')
    repo=PostgresRunRepository(session)
    if existing:
        receipt=_initial_proof_payload(existing[0],version_id)
        if receipt['state'] != 'verified':
            require_candidate(record,workspace_id=scope.workspace_id,project_id=scope.project_id,version_id=version_id)
        else:
            from .ph3_image_verification import is_ph3_image_verification_candidate
            if not record['immutable'] or not record['active'] or record['verification'] != 'verified' or not is_ph3_image_verification_candidate(record):
                raise ValueError('verified candidate mismatch')
        run=await repo.get_run_by_idempotency(scope,idempotency_key)
        request=build_server_request(record,proof_id=receipt['proof_id'],run_key=idempotency_key)
        row=await session.get(Run,run.run_id) if run is not None else None
        original=await _original_request(session,scope,row) if row is not None else None
        manifest=await session.get(ManifestRow,row.manifest_id) if row is not None and row.manifest_id else None
        if row is not None: _check_manifest(manifest,row,scope,version,request,receipt['binding'])
        if (receipt['binding'].get('kind')!='ph3_image_technical' or receipt['binding'].get('run_key')!=idempotency_key
                or receipt['binding'].get('request_digest')!=body_digest(request) or run is None
                or run.request_digest!=body_digest(request) or original!=request):
            raise ValueError('reservation conflict')
        return run
    require_candidate(record,workspace_id=scope.workspace_id,project_id=scope.project_id,version_id=version_id)
    proof_id=opaque_id('h3proof')
    request=build_server_request(record,proof_id=proof_id,run_key=idempotency_key)
    binding={'kind':'ph3_image_technical','run_key':idempotency_key,'request_digest':body_digest(request),'manifest_digest':'0'*64}
    capability=WorkflowCapability(id='wfc_'+hashlib.sha256(('ph3-proof:'+version_id).encode()).hexdigest()[:32],workflow_version_id=version_id,capability='runtime_initial_proof',available=False,
        evidence_json={'proof_id':proof_id,'state':'reserved','binding':binding})
    session.add(capability)
    # 同一 version の競合は DB の主キーで fail-closed。Run より前に flush。
    await session.flush()
    run=await repo.create_run(scope,request,idempotency_key)
    wvr=WorkflowVersionRecord(definition_id=version.definition_id,version_id=version.id,version=version.version,
        definition_hash=version.definition_hash,compiled_graph_hash=version.compiled_graph_hash,compiler_version=version.compiler_version,
        definition=WorkflowDefinitionInput.model_validate(version.studio_definition_json),compiled_graph=dict(version.compiled_graph_json))
    manifest=build_manifest(scope=scope,run_id=run.run_id,record=wvr,prompt=request['prompt'],seed=request['seed']).model_copy(update={'purpose':'image_generation','image_selection':ImageExecutionSelection.model_validate(request['image_selection'])})
    binding={**binding, 'manifest_digest':body_digest(manifest.model_dump(mode='json'))}
    capability.evidence_json={'proof_id':proof_id,'state':'reserved','binding':_normalize_initial_proof_binding(binding)}
    await repo._ensure_workflow_refs(scope,manifest)
    session.add(ManifestRow(id=manifest.manifest_id,run_id=run.run_id,workspace_id=scope.workspace_id,project_id=scope.project_id,
        workflow_definition_id=manifest.workflow_definition_id,workflow_version_id=manifest.workflow_version_id,
        workflow_hash=manifest.workflow_hash,compiled_graph_hash=manifest.compiled_graph_hash,compiler_version=manifest.compiler_version,
        prompt_pin_json=None,manifest_json=manifest.model_dump(mode='json'),immutable=True))
    (await session.get(Run,run.run_id)).manifest_id=manifest.manifest_id
    return run

async def _get_ph3_proof_in_session(session, scope, version_id, *, run_id, run_key):
    if scope.project_id is None or (not scope.can_admin() and scope.role!=MembershipRole.WORKER): raise ValueError('proof access denied')
    version,definition,rows,record=await _load(session,scope,version_id)
    proofs=[x for x in rows if x.capability=='runtime_initial_proof']
    run=await session.scalar(select(Run).where(Run.id==run_id,Run.workspace_id==scope.workspace_id,Run.project_id==scope.project_id))
    if len(proofs)!=1 or run is None: raise ValueError('proof binding missing')
    receipt=_initial_proof_payload(proofs[0],version_id); binding=receipt['binding']
    manifest=await session.scalar(select(ManifestRow).where(ManifestRow.run_id==run_id,ManifestRow.workspace_id==scope.workspace_id,ManifestRow.project_id==scope.project_id))
    request=build_server_request(record,proof_id=receipt['proof_id'],run_key=run_key)
    original=await _original_request(session,scope,run)
    _check_manifest(manifest,run,scope,version,request,binding)
    if (binding.get('kind')!='ph3_image_technical' or binding.get('run_key')!=run_key or run.idempotency_key!=run_key
            or binding.get('request_digest')!=body_digest(request) or run.request_digest!=body_digest(request)
            or original!=request or receipt.get('run_id') not in (None,run_id)
            or manifest is None or not manifest.immutable or run.manifest_id!=manifest.id
            or manifest.workflow_version_id!=version_id or manifest.compiled_graph_hash!=version.compiled_graph_hash):
        raise ValueError('proof Run binding mismatch')
    if receipt['state']!='verified':
        require_candidate(record,workspace_id=scope.workspace_id,project_id=scope.project_id,version_id=version_id)
    else:
        from .ph3_image_verification import is_ph3_image_verification_candidate
        if not record['immutable'] or not record['active'] or record['verification']!='verified' or not is_ph3_image_verification_candidate(record):
            raise ValueError('verified proof candidate mismatch')
    return record | {'version_id':version_id,'definition_id':version.definition_id,'definition':record['studio_definition'],'initial_runtime_proof':receipt}

async def get_ph3_proof(factory,scope,version_id,*,run_id,run_key):
    """worker は unverified graph をこの厳密な予約照合のみで取得する。"""
    async with factory() as session:
        return await _get_ph3_proof_in_session(session,scope,version_id,run_id=run_id,run_key=run_key)


async def reserve_ph3_submission(store, registry, scope, lease, *, version_id, proof_id, run_key, graph_hash, prompt_id):
    """lease fence 下で reservation と prompt UUID を単一 transaction に固定する。"""
    import re
    from uuid import UUID
    factory = getattr(store, 'session_factory', None)
    if not callable(factory) or factory is not getattr(registry, 'session_factory', None):
        raise ValueError('P-H3 Run and Registry must share a session factory')
    if not isinstance(graph_hash, str) or not re.fullmatch(r'[0-9a-f]{64}', graph_hash):
        raise ValueError('P-H3 graph hash invalid')
    if not isinstance(prompt_id, str) or str(UUID(prompt_id)) != prompt_id:
        raise ValueError('P-H3 prompt UUID invalid')
    async with factory() as session:
        async with session.begin():
            version, _, rows, _ = await _load(session, scope, version_id, lock=True)
            repo = PostgresRunRepository(session, getattr(store, 'lease_seconds', 30))
            run = await repo._fenced_run(scope, lease.run_id, lease.worker_id, lease.fencing_token)
            if run.status != 'running' or run.prompt_id is not None or run.cancel_requested:
                raise ValueError('P-H3 Run is not eligible for initial submission')
            record = await _get_ph3_proof_in_session(session, scope, version_id, run_id=lease.run_id, run_key=run_key)
            receipt = record['initial_runtime_proof']
            if receipt['state'] != 'reserved' or receipt['proof_id'] != proof_id:
                raise ValueError('P-H3 reservation changed')
            proofs = [row for row in rows if row.capability == 'runtime_initial_proof']
            if len(proofs) != 1:
                raise ValueError('P-H3 reservation missing')
            proofs[0].evidence_json = {'proof_id': proof_id, 'state': 'submitting',
                'binding': receipt['binding'], 'run_id': lease.run_id, 'graph_hash': graph_hash}
            await session.flush()
            # repository method uses the same session and only flushes; it never commits.
            return await repo.set_prompt_id(scope, lease.run_id, lease.worker_id, lease.fencing_token, prompt_id)




async def require_succeeded_proof(session, scope, version_id, receipt, *, output_sha256=None, storage=None):
    """成功 Run と manifest、scoped output、CAS 実体を verify transaction 内で照合する。"""
    from .models import Asset, OutputVersion
    run_id=receipt.get('run_id'); binding=receipt.get('binding') or {}
    run=await session.scalar(select(Run).where(Run.id==run_id,Run.workspace_id==scope.workspace_id,Run.project_id==scope.project_id).with_for_update())
    if (run is None or run.status!='succeeded' or run.prompt_id!=receipt.get('prompt_id')
            or run.idempotency_key!=binding.get('run_key') or run.request_digest!=binding.get('request_digest')):
        raise ValueError('proof Run is not successful')
    version,_,_,record=await _load(session,scope,version_id,lock=True)
    request=build_server_request(record,proof_id=receipt.get('proof_id'),run_key=run.idempotency_key)
    original=await _original_request(session,scope,run,output_sha256)
    if original!=request or body_digest(request)!=binding.get('request_digest'):
        raise ValueError('proof request differs')
    manifest=await session.scalar(select(ManifestRow).where(ManifestRow.run_id==run_id,ManifestRow.workspace_id==scope.workspace_id,ManifestRow.project_id==scope.project_id))
    _check_manifest(manifest,run,scope,version,request,binding)
    if not output_sha256 or storage is None: raise ValueError('output evidence and storage required')
    output=await session.scalar(select(OutputVersion).where(OutputVersion.id==run.output_version_id,
        OutputVersion.workspace_id==scope.workspace_id,OutputVersion.project_id==scope.project_id))
    if output is None or output.checksum!=output_sha256: raise ValueError('output missing')
    asset=await session.scalar(select(Asset).where(Asset.id==output.asset_id,Asset.workspace_id==scope.workspace_id,Asset.project_id==scope.project_id))
    if asset is None or asset.state!='ready' or asset.storage_key!=storage.object_key(output_sha256):
        raise ValueError('output asset missing')
    with storage.open(asset.storage_key) as stream:
        digest=hashlib.sha256(); size=0
        while chunk:=stream.read(1024*1024): digest.update(chunk); size+=len(chunk)
    if digest.hexdigest()!=output_sha256 or size!=asset.byte_size: raise ValueError('CAS output differs')
