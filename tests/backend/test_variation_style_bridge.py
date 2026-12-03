"""実V2 solver/store/worker契約の統合。Provider通信とDBはfake境界。"""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from apps.api.image_generation_contracts import ImageGenerationSemanticRequest
from apps.api.variation_program_routes import (
    PromptProgramPreviewRequest, _compile_preview_plans, _plan_combinations,
)
from apps.api.variation_style_bridge import WorkbenchStyleBridge, mapping
from apps.worker.runner import _variation_lineage
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.variation_program import (
    builtin_direct_compose_program_input, builtin_prompt_schema_input,
)
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore
from generation_studio.variation_style import StyleComparisonCreate, StyleSubmit, StyleError
from generation_studio.variation_style_service import StyleComparisonService
from generation_studio.variation_style_store import InMemoryStyleComparisonStore


@pytest.fixture
async def integrated():
    scope = ScopeContext(principal_id='prn_stylebridge', session_id='ses_stylebridge',
                         workspace_id='wsp_stylebridge', project_id='prj_stylebridge',
                         role=MembershipRole.OWNER)
    store = InMemoryPromptProgramStore()
    program = await store.create_program(scope, builtin_direct_compose_program_input().model_dump(mode='json'), idempotency_key='style-test-program')
    schema = await store.create_schema(scope, builtin_prompt_schema_input().model_dump(mode='json'), idempotency_key='style-test-schema')
    rows = []
    for role, label, text, metadata in [
        ('character', 'Alpha', 'alpha person', {'kind':'character'}),
        ('character', 'Beta', 'beta person', {'kind':'character'}),
        ('pose', 'Two people', 'standing side by side', {'kind':'pose','party_size':2}),
        ('situation', 'Scene', '{talking|waiting}', {'kind':'generic'}),
        ('composition', 'Geometry', 'eye level view', {'kind':'generic'}),
        ('style', 'Watercolor', 'watercolor texture', {'kind':'generic'}),
        ('style', 'Ink', 'ink lines', {'kind':'generic'}),
    ]:
        rows.append(await store.create_component(scope, {'role_id':role, 'namespace_path':f'{role}/{label.lower().replace(" ", "-")}', 'label':label, 'template_source':text, 'default_category':'positive', 'metadata':metadata}, idempotency_key=f'style-component-{len(rows)}'))
    fragment = await store.create_component(scope, {'component_kind':'fragment','namespace_path':'snippets/common-choice','label':'Common choice','template_source':'{morning|evening}', 'default_category':'positive','metadata':{'kind':'generic'}}, idempotency_key='style-common-fragment')
    selection = {'image_model_selection_id':'ims_synthetic123', 'label':'Synthetic Comfy',
                 'renderer_target':'stable_diffusion',
                 'structured_capabilities':{'multi_character':True,'max_character_prompts':3,
                     'character_positioning':True,'per_character_negative_prompt':True,
                     'character_region_fallback':True}}
    async def prepare(payload, current_scope, **kwargs):
        assert current_scope == scope
        value = payload.model_dump(mode='json')
        value.update(executor_kind='comfy', provider_id='comfy', image_selection=deepcopy(selection))
        value['generation_settings'] = {**value.get('generation_settings',{}), 'width':512, 'height':512}
        return value
    async def get_selection(_):
        return deepcopy(selection)
    jobs, calls, lineages = {}, [], []
    async def enqueue(payload, *, idempotency_key, current_scope, server_provenance):
        if idempotency_key not in jobs:
            validated = _variation_lineage({**payload, 'variation_lineage':server_provenance})
            lineages.append(validated)
            calls.append(deepcopy(payload))
            jobs[idempotency_key] = {'run_id':f'run_style_test_{len(jobs)}','status':'succeeded'}
        return deepcopy(jobs[idempotency_key])
    async def lookup(current_scope, *, run_id=None, idempotency_key=None):
        return deepcopy(jobs.get(idempotency_key) if idempotency_key else next((j for j in jobs.values() if j['run_id']==run_id),None))
    overrides = []
    for i, row in enumerate(rows[:5]):
        overrides.append({'stage_id':row['role_id'], **({'slot_index':i} if row['role_id']=='character' else {}), 'mode':'fixed', 'fixed_component_revision_id':row['latest_revision_id']})
    payload = PromptProgramPreviewRequest(
        image_request=ImageGenerationSemanticRequest(prompt='fixed base', negative_prompt='fixed negative', image_model_selection_id=selection['image_model_selection_id'], width=512, height=512, size_preset_id='custom', accept_metered_generation=True,
            prompt_fragments=({'component_id':fragment['component_id'],'component_revision_id':fragment['latest_revision_id']},)),
        program_revision_id=program['latest_revision']['program_revision_id'], prompt_schema_revision_id=schema['latest_revision']['schema_revision_id'],
        requested_party_size=2, sample_count=1, master_seed=42, stage_overrides=overrides, idempotency_key='source-style-preview')
    plans = await _compile_preview_plans(store,scope,payload,renderer_target='stable_diffusion')
    combinations = _plan_combinations(plans,payload.image_request,master_seed=42)
    public = payload.image_request.model_dump(mode='json')
    canonical_base = await prepare(payload.image_request, scope)
    saved = await store.save_preview(scope, {**payload.model_dump(mode='json'), 'combinations':combinations}, public_image_request=public,canonical_image_request=canonical_base)
    preview = mapping(await store.get_preview(scope,saved['preview_id']))
    source = mapping(await store.get_combination(scope,preview['preview_id'],preview['combinations'][0]['combination_id']))
    bridge = WorkbenchStyleBridge(program_store=store,preset_store=None,run_store=None,
        prepare=prepare,enqueue=enqueue,lookup=lookup,selection=get_selection,project_job=lambda job:job)
    comparison_store = InMemoryStyleComparisonStore()
    service = StyleComparisonService(comparison_store,bridge)
    def request(**overrides):
        return StyleComparisonCreate(**{'source_preview_id':preview['preview_id'],'source_combination_id':source['combination_id'],
            'styles':[{'component_id':r['component_id'],'component_revision_id':r['latest_revision_id']} for r in rows[-2:]],
            'image_seeds':['0','9223372036854775807'],'idempotency_key':'style-bridge-comparison',**overrides})
    return SimpleNamespace(scope=scope,store=store,service=service,comparison_store=comparison_store,bridge=bridge,
        source=source,preview=preview,request=request,calls=calls,jobs=jobs,lineages=lineages,selection=selection,rows=rows)


async def test_real_v2_bridge_matrix_and_worker_lineage(integrated):
    h=integrated
    result=await h.service.create(h.scope,h.request())
    assert len(result['cells'])==4
    assert [c['style_label'] for c in result['cells']]==['Watercolor','Ink']*2
    assert result['image_seeds']==['0','9223372036854775807']
    assert len({c['combination_id'] for c in result['cells']})==2
    assert h.calls==[]
    plan=await h.comparison_store.get(h.scope,result['comparison_id'])
    assert plan['fixed_snapshot']['combination']==h.source
    for cell in plan['cells']:
        prompt=cell['canonical_request']['prompt']
        assert prompt.count('fixed base')==1
        assert ('morning' in prompt) != ('evening' in prompt)
        assert cell['canonical_request']['image_semantics']['characters']
        assert cell['variation_lineage']['structured_prompt']['slots']==h.source['compiled_plan_json']['structured']['slots']
    submitted=await h.service.submit(h.scope,result['comparison_id'],StyleSubmit(cell_ids=[c['cell_id'] for c in result['cells']],idempotency_key='style-bridge-submit',accept_metered_generation=True))
    assert len(h.calls)==4
    assert [r['seed'] for r in h.calls]==[0,0,9223372036854775807,9223372036854775807]
    assert all(r['seed']==r['generation_settings']['seed']==r['image_selection']['settings']['seed'] for r in h.calls)
    assert [x['style_comparison']['image_seed'] for x in h.lineages]==['0','0','9223372036854775807','9223372036854775807']
    assert all(len(c['attempts'])==1 for c in submitted['cells'])
    again=await h.service.submit(h.scope,result['comparison_id'],StyleSubmit(cell_ids=[c['cell_id'] for c in result['cells']],idempotency_key='style-another-click',accept_metered_generation=True))
    assert len(h.calls)==4 and again==submitted


async def test_real_bridge_reroll_only_one_cell(integrated):
    h=integrated
    result=await h.service.create(h.scope,h.request())
    cell=result['cells'][0]
    first=await h.service.submit(h.scope,result['comparison_id'],StyleSubmit(cell_ids=[cell['cell_id']],idempotency_key='initial-style-one',accept_metered_generation=True))
    initial=first['cells'][0]['attempts'][0]
    same=await h.service.submit(h.scope,result['comparison_id'],StyleSubmit(cell_ids=[cell['cell_id']],action='same_seed',expected_attempt_id=initial['attempt_id'],idempotency_key='same-style-one',accept_metered_generation=True))
    second=same['cells'][0]['attempts'][-1]
    final=await h.service.submit(h.scope,result['comparison_id'],StyleSubmit(cell_ids=[cell['cell_id']],action='new_seed',expected_attempt_id=second['attempt_id'],idempotency_key='new-style-one',accept_metered_generation=True))
    assert [r['seed'] for r in h.calls[:2]]==[0,0]
    assert h.calls[-1]['seed']!=0
    assert final['cells'][0]['attempts'][0]==initial
    assert all(c['attempts']==[] for c in final['cells'][1:])
    assert all(r['prompt']==h.calls[0]['prompt'] for r in h.calls)


async def test_enable_style_clones_without_modifying_program(integrated):
    h=integrated
    before=mapping(await h.store.get_program_revision(h.scope,h.preview['program_revision_id']))
    result=await h.service.enable_program(h.scope,h.preview['program_revision_id'])
    assert result['program_id']
    assert mapping(await h.store.get_program_revision(h.scope,h.preview['program_revision_id']))==before
    clone=mapping(await h.store.get_program(h.scope,result['program_id']))
    assert clone['latest_revision']['stages'][-1]['role_id']=='style'


@pytest.mark.parametrize("target", ["top_seed", "nested_seed", "prompt", "style_member"])
async def test_worker_rejects_tampered_style_run(integrated, target):
    h = integrated
    result = await h.service.create(h.scope, h.request())
    await h.service.submit(h.scope, result["comparison_id"], StyleSubmit(
        cell_ids=[result["cells"][0]["cell_id"]], idempotency_key="tamper-initial", accept_metered_generation=True))
    payload = deepcopy(h.calls[0])
    payload["variation_lineage"] = deepcopy(h.lineages[0])
    if target == "top_seed": payload["seed"] = 1
    if target == "nested_seed": payload["generation_settings"]["seed"] = 1
    if target == "prompt": payload["prompt"] += " changed"
    if target == "style_member": payload["variation_lineage"]["style_comparison"]["style_component_id"] = "vpc_wrongmember"
    with pytest.raises(ValueError):
        _variation_lineage(payload)


async def test_metered_consent_is_per_operation(integrated):
    h = integrated
    h.selection["requires_metered_confirmation"] = True
    result = await h.service.create(h.scope, h.request())
    cid, cell = result["comparison_id"], result["cells"][0]["cell_id"]
    with pytest.raises(StyleError, match="従量課金"):
        await h.service.submit(h.scope, cid, StyleSubmit(cell_ids=[cell], idempotency_key="consent-missing"))
    assert not h.calls
    generated = await h.service.submit(h.scope, cid, StyleSubmit(cell_ids=[cell], action="resume", idempotency_key="consent-explicit", accept_metered_generation=True))
    assert h.calls[0]["accept_metered_generation"] is True
    previous = generated["cells"][0]["attempts"][-1]
    with pytest.raises(StyleError, match="従量課金"):
        await h.service.submit(h.scope, cid, StyleSubmit(cell_ids=[cell], action="new_seed", expected_attempt_id=previous["attempt_id"], idempotency_key="reroll-no-consent"))
    assert len(h.calls) == 1


async def test_saved_style_pin_survives_archive_and_scope_isolation(integrated):
    h = integrated
    result = await h.service.create(h.scope, h.request())
    old = result["cells"][0]
    await h.store.archive_component(h.scope, old["style_component_id"])
    generated = await h.service.submit(h.scope, result["comparison_id"], StyleSubmit(
        cell_ids=[old["cell_id"]], idempotency_key="archived-style-run", accept_metered_generation=True))
    assert generated["cells"][0]["style_revision_id"] == old["style_revision_id"]
    assert "watercolor texture" in h.calls[0]["prompt"]
    other = h.scope.model_copy(update={"principal_id": "prn_another_owner"})
    assert await h.service.list(other) == []
    with pytest.raises(StyleError) as exc:
        await h.service.get(other, result["comparison_id"])
    assert exc.value.status == 404


@pytest.mark.parametrize("binding,code", [
    ({"image_model_selection_id": "ims_othermodel"}, "style_model_conflict"),
    ({"loras": [{"adapter_id": "ila_unavailable1", "checksum": "a" * 64}]}, "style_lora_not_exposed"),
])
async def test_resource_only_style_never_silently_ignores_capability(integrated, binding, code):
    h = integrated
    row = await h.store.create_component(h.scope, {
        "role_id": "style", "namespace_path": "style/resource-only", "label": "Resource only", "template_source": "",
        "metadata": {"kind": "generic", "style_binding": binding}}, idempotency_key="resource-style-component")
    with pytest.raises(StyleError) as exc:
        await h.service.create(h.scope, h.request(styles=[{"component_id":row["component_id"], "component_revision_id":row["latest_revision_id"]}]))
    assert exc.value.code == code
    assert not h.calls


async def test_reference_preservation_requires_actual_structure_reference(integrated):
    h = integrated
    with pytest.raises(StyleError) as exc:
        await h.service.create(h.scope, h.request(preservation="reference"))
    assert exc.value.code == "style_structure_unavailable"
    assert not h.calls


async def test_saved_execution_cannot_silently_follow_catalog_defaults(integrated):
    h = integrated
    result = await h.service.create(h.scope, h.request())
    h.selection["external_model_id"] = "different-model-after-save"
    with pytest.raises(StyleError) as exc:
        await h.service.submit(h.scope, result["comparison_id"], StyleSubmit(
            cell_ids=[result["cells"][0]["cell_id"]], idempotency_key="changed-model-run", accept_metered_generation=True))
    assert exc.value.code == "style_execution_changed"
    assert not h.calls
