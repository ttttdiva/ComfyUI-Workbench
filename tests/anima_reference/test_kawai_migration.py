"""Kawai切替・旧identity保全・新規実行拒否の回帰。実GPUの証明ではない。"""
from generation_studio.anima_reference import (
    ANYTEST_FILENAME, INPAINT_FILENAME, INPAINT_REQUIRED_INPUTS,
    INPAINT_SHA256, LEGACY_INPAINT_FILENAME,
)
from generation_studio.comfy import ComfyCapabilities, ComfyModelPatchAttestation
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.image_profile_rules import ANIMA_MODEL_PROFILES
from generation_studio.image_workflows import build_lavender_core_image_graph

BASE = "anima-base-v1.0.safetensors"
PPP = "pppAnima38BQwen06B_v20.safetensors"
CAT = "animaCatTower_v01.safetensors"
LAVENDER = "anima-light-lavender.safetensors"


def scope():
    return ScopeContext(principal_id="prn_kawaimigration", session_id="ses_kawaimigration", workspace_id="wsp_kawaimigration", project_id="prj_kawaimigration", role=MembershipRole.OWNER)


def caps():
    graph = build_lavender_core_image_graph()
    inputs = {node["class_type"]: tuple(node["inputs"]) for node in graph.values()}
    inputs.update({node: tuple(fields) for node, fields in INPAINT_REQUIRED_INPUTS.items()})
    inputs.update({"ImageToMask": ("image", "channel"), "VAEEncode": ("pixels", "vae"), "SetLatentNoiseMask": ("samples", "mask")})
    return ComfyCapabilities(
        "fixture", "f" * 64, node_classes=tuple(inputs), available=True, node_inputs=inputs,
        node_input_enums={
            "UNETLoader": {"unet_name": tuple(p.filename for p in ANIMA_MODEL_PROFILES)},
            "CLIPLoader": {"clip_name": ("qwen_3_06b_base.safetensors",)},
            "VAELoader": {"vae_name": ("qwen_image_vae.safetensors",)},
            "ModelPatchLoader": {"name": (INPAINT_FILENAME, ANYTEST_FILENAME, LEGACY_INPAINT_FILENAME)},
            "KSampler": {"sampler_name": ("er_sde", "euler", "dpmpp_2m_sde_gpu"), "scheduler": ("simple", "normal", "sgm_uniform")},
        },
    )


def attestation():
    return ComfyModelPatchAttestation(INPAINT_FILENAME, INPAINT_SHA256, 4, True)

# この回帰は復元後sourceで新規作成。過去の未回収36件を再実行したものではない。
from dataclasses import replace
import pytest
from generation_studio.anima_reference import (
    ANYTEST_ID, INPAINT_ID, LEGACY_INPAINT_ID, LEGACY_INPAINT_SHA256,
    AnimaReferenceError, reject_retired_inpaint_request, reject_retired_inpaint_graph,
)
from generation_studio.body_repair import BodyRepairRunLineage
from generation_studio.domain import InvalidTransition, RunStatus, body_digest
from generation_studio.image_catalog import ImageCatalogRegistry, body_repair_anima_selection_id, deterministic_image_id
from generation_studio.image_workflows import ImageWorkflowBindingError, bind_anima_image_graph, build_anima_image_graph
from generation_studio.queue import InMemoryRunQueue
from generation_studio.workflow import WorkflowRegistry, WorkflowDefinitionInput, InMemoryWorkflowRegistry
from tests.backend.test_body_repair_revision_contract import _lineage

@pytest.mark.parametrize('patch,sha', [(LEGACY_INPAINT_ID, LEGACY_INPAINT_SHA256), (INPAINT_ID, INPAINT_SHA256)])
def test_lineage_keeps_exact_recorded_pair(patch, sha):
    value = {**_lineage(), 'inpaint_patch_id': patch, 'inpaint_patch_sha256': sha}
    parsed = BodyRepairRunLineage.model_validate(value)
    assert parsed.model_dump(mode='json')['inpaint_patch_id'] == patch
    assert parsed.inpaint_patch_sha256 == sha
    if patch == LEGACY_INPAINT_ID:
        with pytest.raises(AnimaReferenceError, match='retired'):
            parsed.require_current_patch()
    else:
        parsed.require_current_patch()

@pytest.mark.parametrize('missing', [('inpaint_patch_id',), ('inpaint_patch_sha256',), ('inpaint_patch_id','inpaint_patch_sha256')])
def test_lineage_missing_identity_stays_unknown_and_cannot_execute(missing):
    value = _lineage()
    for key in missing:
        value.pop(key)
    parsed = BodyRepairRunLineage.model_validate(value)
    for key in missing:
        assert getattr(parsed, key) is None
    with pytest.raises(AnimaReferenceError, match='identity_missing'):
        parsed.require_current_patch()

@pytest.mark.parametrize('patch,sha', [(LEGACY_INPAINT_ID, INPAINT_SHA256), (INPAINT_ID, LEGACY_INPAINT_SHA256)])
def test_lineage_rejects_forged_cross_pairs(patch, sha):
    with pytest.raises(ValueError, match='do not match'):
        BodyRepairRunLineage.model_validate({**_lineage(), 'inpaint_patch_id':patch, 'inpaint_patch_sha256':sha})

@pytest.mark.parametrize('container', ['settings', 'generation_settings', 'image_settings', 'image_selection', 'semantic_image_selection', 'selection'])
def test_all_new_request_aliases_reject_retired(container):
    settings = {'reference_patch_id': LEGACY_INPAINT_ID, 'reference_mode':'none'}
    value = {container: {'settings': settings} if 'selection' in container else settings}
    with pytest.raises(AnimaReferenceError, match='retired'):
        reject_retired_inpaint_request(value)

@pytest.mark.parametrize('name', [LEGACY_INPAINT_FILENAME, 'anime/'+LEGACY_INPAINT_FILENAME, 'anime\\'+LEGACY_INPAINT_FILENAME.upper()])
def test_raw_filename_workflow_rejected_without_opaque_id(name):
    graph = {'1': {'class_type':'ModelPatchLoader', 'inputs':{'name':name}}}
    with pytest.raises(AnimaReferenceError, match='retired'):
        reject_retired_inpaint_graph(graph)
    registry = WorkflowRegistry()
    with pytest.raises(AnimaReferenceError):
        registry.register(WorkflowDefinitionInput(name='legacy', graph_template=graph))
    assert registry._definitions == {}

async def test_queue_replay_keeps_legacy_after_weight_disappears_but_retry_rejects(monkeypatch):
    request = {'prompt':'saved', 'generation_settings':{'reference_patch_id':LEGACY_INPAINT_ID}}
    q = InMemoryRunQueue()
    # Seed a pre-migration record using the old guard behavior, then restore current gate.
    import generation_studio.queue as module
    with monkeypatch.context() as m:
        m.setattr(module, 'reject_retired_inpaint_request', lambda _:None)
        old = await q.create_run(scope(), request, idempotency_key='old-request')
    current_caps = caps()
    current_caps = replace(current_caps, node_input_enums={**current_caps.node_input_enums,'ModelPatchLoader':{'name':(INPAINT_FILENAME,)}})
    assert LEGACY_INPAINT_FILENAME not in current_caps.node_input_enums['ModelPatchLoader']['name']
    replay = await q.create_run(scope(), request, idempotency_key='old-request')
    assert not replay.created and replay.run.request_json == old.run.request_json
    assert body_digest(replay.run.request_json) == body_digest(request)
    q._runs[old.run.run_id].status = RunStatus.FAILED
    with pytest.raises(InvalidTransition) as exc:
        await q.retry(scope(), old.run.run_id)
    assert isinstance(exc.value.__cause__, AnimaReferenceError)
    assert exc.value.__cause__.reason == 'anima_inpaint_retired'
    with pytest.raises(AnimaReferenceError):
        await q.create_run(scope(), request, idempotency_key='new-request')

async def test_workflow_replay_and_saved_version_preserve_retired_graph(monkeypatch):
    import generation_studio.workflow as module
    graph = {'1':{'class_type':'ModelPatchLoader','inputs':{'name':LEGACY_INPAINT_FILENAME}}}
    payload = {'name':'saved legacy','graph_template':graph}
    registry = InMemoryWorkflowRegistry()
    with monkeypatch.context() as m:
        m.setattr(module,'reject_retired_inpaint_graph',lambda _:None)
        old = await registry.create_definition(scope(),payload,idempotency_key='legacy-workflow')
    replay = await registry.create_definition(scope(),payload,idempotency_key='legacy-workflow')
    assert replay == old
    assert replay['compiled_graph']['1']['inputs']['name'] == LEGACY_INPAINT_FILENAME
    with pytest.raises(AnimaReferenceError):
        await registry.create_definition(scope(),payload,idempotency_key='new-workflow')


def test_base_selection_independent_and_ppp_kawai_reference_enabled():
    registry = ImageCatalogRegistry(capabilities=caps())
    current = registry.resolve(body_repair_anima_selection_id())
    old = registry.resolve(deterministic_image_id('ims', f'comfyui-local:anima-cat-tower:{CAT}'))
    assert current.provider_model_id == BASE and old.provider_model_id == CAT
    assert current.settings['reference_patch_id'] == INPAINT_ID
    assert old.settings['reference_patch_id'] == ANYTEST_ID
    assert [p.filename for p in ANIMA_MODEL_PROFILES if p.kawai_inpaint_supported] == [PPP, BASE]
    assert not next(p for p in ANIMA_MODEL_PROFILES if p.filename == BASE).compatibility_verified
    ppp_profile = next(p for p in ANIMA_MODEL_PROFILES if p.filename == PPP)
    assert not ppp_profile.reference_supported and not ppp_profile.lora_supported
    assert not ppp_profile.compatibility_verified
    ppp = registry.resolve(deterministic_image_id('ims', f'comfyui-local:anima-ppp:{PPP}'))
    assert ppp.settings['reference_patch_id'] == INPAINT_ID


@pytest.mark.parametrize('checkpoint,family', [(BASE, 'anima-base-v1'), (PPP, 'anima-ppp')])
def test_kawai_catalog_allows_reference_attachment_and_rejects_other_roles(checkpoint, family):
    from fastapi import HTTPException

    from apps.api.main import _validate_image_attachment_roles
    registry = ImageCatalogRegistry(capabilities=caps())
    selection_id = deterministic_image_id('ims', f'comfyui-local:{family}:{checkpoint}')
    selected = registry.resolve(selection_id).model_dump(mode='json')
    _validate_image_attachment_roles(selected, {'ast_kawaireference': 'reference'}, max_reference_assets=1)
    for role in ['base', 'mask', 'vibe']:
        with pytest.raises(HTTPException) as caught:
            _validate_image_attachment_roles(selected, {'ast_kawaireference': role}, max_reference_assets=1)
        assert caught.value.status_code == 422
    missing = replace(caps(), node_input_enums={**caps().node_input_enums, 'ModelPatchLoader': {'name': (ANYTEST_FILENAME,)}})
    registry.snapshot(capabilities=missing)
    unavailable = registry.resolve(selection_id).model_dump(mode='json')
    with pytest.raises(HTTPException):
        _validate_image_attachment_roles(unavailable, {'ast_kawaireference': 'reference'}, max_reference_assets=0)
    registry.snapshot(capabilities=caps())
    restored = registry.resolve(selection_id).model_dump(mode='json')
    _validate_image_attachment_roles(restored, {'ast_kawaireference': 'reference'}, max_reference_assets=1)


@pytest.mark.parametrize('checkpoint', [BASE, PPP])
def test_ordinary_reference_uses_fresh_latent_black_condition_mask(monkeypatch, checkpoint):
    import generation_studio.image_workflows as module
    monkeypatch.setattr(module,'comfy_model_patch_attestation',lambda *_:attestation())
    graph = bind_anima_image_graph(build_anima_image_graph(), selection={'executor_kind':'comfy','model_id':checkpoint,'provider_model_id':checkpoint}, settings={'reference_mode':'anima_lllite','reference_patch_id':INPAINT_ID}, capabilities=caps(), reference_image_name='source.png')
    assert graph['6']['class_type'] == 'EmptyLatentImage'
    assert graph['7']['inputs']['latent_image'] == ['6',0]
    assert graph['7']['inputs']['denoise'] == 1
    assert graph['13']['class_type'] == 'SolidMask' and graph['13']['inputs']['value'] == 0
    assert graph['12']['inputs']['mask'] == ['13',0]


def test_ppp_still_rejects_unqualified_anytest_reference():
    with pytest.raises(ImageWorkflowBindingError, match='Any-test reference'):
        bind_anima_image_graph(build_anima_image_graph(), selection={'executor_kind':'comfy','model_id':PPP,'provider_model_id':PPP}, settings={'reference_mode':'anima_lllite','reference_patch_id':ANYTEST_ID}, capabilities=caps(), reference_image_name='source.png')


def test_lavender_reference_allocates_unused_ids_and_keeps_cfg_chain(monkeypatch):
    import generation_studio.image_workflows as module
    from generation_studio.image_profile_rules import anima_profile_for_checkpoint
    original = anima_profile_for_checkpoint(LAVENDER)
    # Exercise graph mechanics without claiming product/runtime qualification.
    monkeypatch.setattr(module,'anima_profile_for_checkpoint',lambda _:replace(original,reference_supported=True))
    monkeypatch.setattr(module,'anima_inventory_matches',lambda *_:(LAVENDER,))
    graph = bind_anima_image_graph(build_lavender_core_image_graph(), selection={'executor_kind':'comfy','model_id':LAVENDER,'provider_model_id':LAVENDER}, settings={'reference_mode':'anima_lllite','reference_patch_id':ANYTEST_ID}, capabilities=caps(), reference_image_name='source.png')
    assert graph['10']['class_type'] == 'CFGZeroStar'
    assert graph['13']['class_type'] == 'AnimaLLLiteApply'
    assert graph['13']['inputs']['model'] == ['10',0]
    assert graph['7']['inputs']['model'] == ['13',0]


def test_runtime_diagnostic_reuses_modern_combo_parser():
    from generation_studio.anima_reference_runtime import capabilities_from_object_info
    inventory = {'ModelPatchLoader':{'input':{'required':{'name':['COMBO',{'options':[INPAINT_FILENAME]}]}}}}
    assert capabilities_from_object_info(inventory).node_input_enums['ModelPatchLoader']['name'] == (INPAINT_FILENAME,)

async def test_preexisting_queued_kohya_run_fails_without_submission(monkeypatch, tmp_path):
    from unittest.mock import AsyncMock
    from apps.worker.runner import StudioWorker, WorkerConfig
    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.storage import CasStorage
    import generation_studio.queue as queue_module

    queue = InMemoryRunQueue()
    request = {'prompt': 'saved', 'generation_settings': {'reference_patch_id': LEGACY_INPAINT_ID}}
    with monkeypatch.context() as patch:
        patch.setattr(queue_module, 'reject_retired_inpaint_request', lambda _: None)
        created = await queue.create_run(scope(), request, idempotency_key='already-queued-kohya')
    adapter = FakeComfyAdapter()
    adapter.submit = AsyncMock()
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope(), WorkerConfig('wrk_retired_kohya'))
    assert await worker.run_once() == created.run.run_id
    after = await queue.get_run(scope(), created.run.run_id)
    assert after.status == RunStatus.QUARANTINED
    assert after.quarantine_reason == 'anima_inpaint_retired'
    assert after.request_json == request
    adapter.submit.assert_not_called()
