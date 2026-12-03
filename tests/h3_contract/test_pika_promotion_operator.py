"""CPU-only operator transaction gates, not a live PostgreSQL/GPU proof."""
from __future__ import annotations

import copy
import hashlib
import runpy
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from generation_studio import pika_h3_flex
from generation_studio.core import _workflow_selector_id
from generation_studio.domain import DomainError, MembershipRole, ScopeContext
from generation_studio.models import (RenderProfileRecord, VideoCapabilityRecord,
    VideoProfileRecord, WorkflowCapability, WorkflowDefinition, WorkflowVersion)
from generation_studio.workflow import (PostgresWorkflowRegistry,
    WorkflowDefinitionInput, definition_semantic_payload, canonical_json)

OPS = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts/video-provision-pika.py'))


def fixture(mode='RF2VA'):
    plan = OPS['build_registration'](mode)
    semantic = WorkflowDefinitionInput.model_validate({k:v for k,v in plan['registration_payload'].items() if k != 'api_graph'}).model_dump(mode='json')
    scope = ScopeContext(principal_id='prn_pikatest01', session_id='ses_pikatest01',
        workspace_id='wsp_pikatest01', project_id='prj_pikatest01', role=MembershipRole.OWNER)
    kw = dict(mode=mode, workflow_version_id='wfv_pikatest01', render_profile_id='rpf_pikatest01',
        video_profile_id='vpf_pikatest01', adapter_id='wad_pikatest01', adapter=object(),
        probe_output=object(), lora_file=Path('/not-used-by-mock'), idempotency_key='pika-promote-test01')
    selector = _workflow_selector_id(kw['workflow_version_id'], kw['render_profile_id'])
    workflow = NS(id=kw['workflow_version_id'], definition_id='wfd_pikatest01', immutable=True,
        definition_hash=hashlib.sha256(canonical_json(definition_semantic_payload(WorkflowDefinitionInput.model_validate(semantic))).encode()).hexdigest(),
        compiled_graph_hash=plan['contract']['graph_hash'], compiled_graph_json=plan['registration_payload']['api_graph'], studio_definition_json=semantic)
    definition = NS(active_version_id=workflow.id)
    render = NS(workflow_version_id=workflow.id, required_models_json=plan['registration_payload']['required_models'], required_custom_nodes_json=[], capability_ids_json=[], enabled=False, verification='unverified', evidence_json={'pika_h3':plan['contract'],'selector_id':selector})
    video = NS(workflow_version_id=workflow.id, workflow_selector_id=selector, render_profile_id=kw['render_profile_id'], generation_model_ids_json=plan['profile']['generation_model_ids'], adapter_ids_json=[kw['adapter_id']], pipeline_preset_ids_json=[], purpose='video_prompt', supported_binding_roles_json=list(plan['profile']['supported_binding_roles']), supported_codecs_json=['h264'], supports_audio=True, supports_poster=True, enabled=False, verification='unverified')
    smoke = NS(available=True, evidence_json={'status':'verified','compiled_graph_hash':plan['contract']['graph_hash'], 'source_hash':plan['contract']['graph_hash'], 'prompt_id':'proof01'})
    capabilities = [NS(id='vcp_'+name, name=name, enabled=True, verification='verified',
        workflow_selector_ids_json=['wsl_existing01'], workflow_version_ids_json=['wfv_existing01'], render_profile_ids_json=['rpf_existing01'], generation_model_ids_json=['gmd_existing01'], adapter_ids_json=['wad_existing01'], supported_binding_roles_json=[]) for name in ['poster_generation','cancel','retry','image_to_video']]
    rows = {WorkflowVersion:workflow,WorkflowDefinition:definition,RenderProfileRecord:render,VideoProfileRecord:video,WorkflowCapability:smoke}
    class Session:
        def __init__(self): self.added=[]; self.flushed=False
        async def scalar(self, statement): return rows[statement.column_descriptions[0]['entity']]
        async def scalars(self, statement): return NS(all=lambda:capabilities)
        def add(self, row): self.added.append(row)
        async def flush(self): self.flushed=True
    return NS(plan=plan,scope=scope,kw=kw,workflow=workflow,definition=definition,render=render,video=video,smoke=smoke,capabilities=capabilities,session=Session())


@pytest.fixture
def gates(monkeypatch):
    async def no_replay(*a, **kw): return None
    monkeypatch.setattr(PostgresWorkflowRegistry, '_replay', no_replay)
    async def checked(**kwargs):
        return {'roles':['reference_picture'],'output_sha256':'a'*64,'prompt_id':'proof01'}
    monkeypatch.setattr(pika_h3_flex, 'verify_pika_runtime_proof', checked)


@pytest.mark.asyncio
async def test_promotion_enables_only_proven_role_preserves_existing_capabilities(gates):
    f=fixture()
    result=await OPS['promote_candidate'](f.session,f.scope,**f.kw)
    assert result['status']=='PROMOTED'
    assert f.video.enabled and f.render.enabled
    assert f.video.supported_binding_roles_json==['reference_picture']
    assert f.render.verification==f.video.verification=='verified'
    assert len(f.session.added)==1 and f.session.flushed
    assert all(row.workflow_selector_ids_json[0]=='wsl_existing01' for row in f.capabilities)
    assert all(result['selector_id'] in row.workflow_selector_ids_json for row in f.capabilities)


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', ['no_smoke','unverified_smoke','inactive','graph','changed_profile','enabled','missing_capability','bad_key'])
async def test_promotion_fails_closed_before_enabling(gates,mutation):
    f=fixture()
    if mutation=='no_smoke': f.smoke.available=False
    if mutation=='unverified_smoke': f.smoke.evidence_json={'status':'unverified'}
    if mutation=='inactive': f.definition.active_version_id='wfv_other0001'
    if mutation=='graph': f.workflow.compiled_graph_json=copy.deepcopy(f.workflow.compiled_graph_json);f.workflow.compiled_graph_json['2']['inputs']['strength_model']=0.5
    if mutation=='changed_profile': f.video.adapter_ids_json=['wad_other0001']
    if mutation=='enabled': f.render.enabled=True
    if mutation=='missing_capability': f.capabilities.pop()
    if mutation=='bad_key': f.kw['idempotency_key']='../unsafe'
    with pytest.raises((ValueError, DomainError)):
        await OPS['promote_candidate'](f.session,f.scope,**f.kw)
    assert not f.video.enabled and not f.session.added


@pytest.mark.asyncio
async def test_live_proof_failure_does_not_enable(gates,monkeypatch):
    f=fixture()
    async def failed(**kw): raise ValueError('live history changed')
    monkeypatch.setattr(pika_h3_flex,'verify_pika_runtime_proof',failed)
    with pytest.raises(ValueError,match='live history changed'):
        await OPS['promote_candidate'](f.session,f.scope,**f.kw)
    assert not f.video.enabled and not f.render.enabled and not f.session.added


@pytest.mark.asyncio
async def test_idempotent_replay_never_repeats_live_checks(gates,monkeypatch):
    f=fixture()
    async def replay(*a,**kw): return {'status':'PROMOTED','selector_id':'wsl_replayed01'}
    monkeypatch.setattr(PostgresWorkflowRegistry,'_replay',replay)
    assert (await OPS['promote_candidate'](f.session,f.scope,**f.kw))['selector_id']=='wsl_replayed01'
    assert not f.session.added


@pytest.mark.asyncio
async def test_fl2va_generic_success_is_not_dual_frame_receipt(gates):
    f=fixture('FL2VA')
    with pytest.raises(ValueError,match='strict dual-frame'):
        await OPS['promote_candidate'](f.session,f.scope,**f.kw)
    assert not f.video.enabled and not f.render.enabled


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', [None,'lora','extra_node','wrong_role','wrong_mode','history_hash','incomplete','canvas','generic'])
async def test_registry_verify_accepts_only_fixed_pika_binding(mutation):
    from generation_studio.comfy import _history_provider_graph_hash
    from generation_studio.workflow import _verify_runtime_evidence
    plan=OPS['build_registration']('RF2VA')
    semantic=WorkflowDefinitionInput.model_validate({k:v for k,v in plan['registration_payload'].items() if k!='api_graph'}).model_dump(mode='json')
    bound=copy.deepcopy(plan['registration_payload']['api_graph'])
    bound['6']['inputs'].update(prompt='A non-private technical proof.',width=768,height=1152,length=124)
    bound['6']['inputs']['ref_images.ref_image0']=['__studio_h3_load_ref',0]
    bound['7']['inputs']['noise_seed']=42
    bound['__studio_h3_load_ref']={'class_type':'LoadImage','inputs':{'image':'technical-proof.png'}}
    if mutation=='lora':bound['2']['inputs']['strength_model']=0.8
    if mutation=='extra_node':bound['untrusted']={'class_type':'LoadImage','inputs':{'image':'other.png'}}
    if mutation=='wrong_role':del bound['6']['inputs']['ref_images.ref_image0']
    if mutation=='wrong_mode':semantic['runtime_bindings']['pika_h3_mode']='I2VA'
    if mutation=='canvas':bound['6']['inputs']['width']=512
    if mutation=='generic':semantic['runtime_bindings']={}
    ref={'node_id':'16','filename':'proof.mp4','subfolder':'codex_validation','type':'output'}
    payload=b'\x00\x00\x00\x18ftypisom'+b'\x00'*20
    history={'prompt':[1,'proof01',bound,{},['16']],
        'status':{'completed':mutation!='incomplete','status_str':'success'},
        'outputs':{'16':{'images':[{k:v for k,v in ref.items() if k!='node_id'}]}}}
    history['provider_graph_hash']=_history_provider_graph_hash(history)
    if mutation=='history_hash': history['provider_graph_hash']='0'*64
    class Adapter:
        async def history(self,prompt_id):return history
        async def fetch_output(self,reference):return payload
    evidence={'prompt_id':'proof01','source_hash':plan['contract']['graph_hash'],
        'compiled_graph_hash':plan['contract']['graph_hash'],'output_reference':ref,
        'output_sha256':hashlib.sha256(payload).hexdigest()}
    item={'compiled_graph_hash':plan['contract']['graph_hash'],'studio_definition':semantic}
    if mutation is None:
        result=await _verify_runtime_evidence(item,evidence,Adapter())
        assert result['status']=='verified' and result['dynamic_binding'] is True
        assert result['compiled_graph_hash']!=result['provider_graph_hash']
    else:
        with pytest.raises(DomainError,match='not bound'):
            await _verify_runtime_evidence(item,evidence,Adapter())


@pytest.mark.parametrize("mode", ["T2VA", "I2VA", "L2VA", "FL2VA", "RF2VA"])
def test_registration_stages_only_canonical_vae_variant(mode):
    from generation_studio.h3_video_vae import VIDEO_VAE_FILES
    official = OPS["build_registration"](mode)
    seamless = OPS["build_registration"](mode, "seamless_anime")
    original = official["registration_payload"]["api_graph"]
    variant = copy.deepcopy(seamless["registration_payload"]["api_graph"])
    assert variant["4"]["inputs"]["vae_name"] == VIDEO_VAE_FILES["seamless_anime"]
    assert variant["5"] == original["5"]
    variant["4"]["inputs"]["vae_name"] = original["4"]["inputs"]["vae_name"]
    assert variant == original
    assert seamless["registration_payload"]["runtime_bindings"]["video_vae_id"] == "seamless_anime"
    assert VIDEO_VAE_FILES["seamless_anime"] in seamless["registration_payload"]["required_models"]
    assert seamless["contract"]["graph_hash"] != official["contract"]["graph_hash"]
    with pytest.raises(ValueError):
        OPS["build_registration"](mode, "some-file.safetensors")


@pytest.mark.asyncio
async def test_promote_rejects_mismatched_choice_and_false_metadata(gates):
    f = fixture()
    with pytest.raises(ValueError, match="fixed candidate"):
        await OPS["promote_candidate"](f.session, f.scope, **f.kw, video_vae_id="seamless_anime")
    f.workflow.studio_definition_json["runtime_bindings"]["video_vae_id"] = "seamless_anime"
    with pytest.raises((ValueError, DomainError)):
        await OPS["promote_candidate"](f.session, f.scope, **f.kw)
    assert not f.render.enabled and not f.video.enabled
