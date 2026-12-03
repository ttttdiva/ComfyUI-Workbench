"""シナリオ共有キャラ pin の実関数制御フロー回帰（依存は合成値）。"""
import ast
import asyncio
import copy
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[2]

def load():
    full = (ROOT / "apps/api/main.py").read_text(encoding="utf-8")
    names = {"_shared_character_component_ids", "_queue_scenario_runs"}
    nodes = {n.name: n for n in ast.walk(ast.parse(full))
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names}
    collector = ast.get_source_segment(full, nodes["_shared_character_component_ids"])
    queue = ast.get_source_segment(full, nodes["_queue_scenario_runs"])
    class Model: pass
    class Store:
        def __init__(self): self.rows=[]
        async def create_run(self,scope,body,**kw):
            self.rows.append((copy.deepcopy(body),kw))
            return NS(run_id='real-'+str(len(self.rows)))
    class Service:
        def __init__(self): self.calls=[]; self.linked=True
        async def generation_pins(self,scope,ids):
            self.calls.append(list(ids))
            return [{'component_id':i,'revision':2}] if self.linked and (i:=next(iter(ids),None)) else []
    async def prepare(app,scope,body,**kwargs):
        return {'seed':321,'image_selection':{'engine_id':'comfy','ignored':'drop'},'provider_id':'test','model_id':'test'}
    service=Service(); store=Store()
    env=dict(Any=Any,Mapping=Mapping,ScopeContext=object,AppState=object,BaseModel=Model,
             shared_character_service=service,prepare_canonical_image_run=prepare,
             BFL_IMAGE_PROVIDER_ID='bfl',BFL_IMAGE_MODEL_ID='flux',NOVELAI_PROVIDER_ID='novelai',
             _image_generation_response=lambda r:NS(model_dump=lambda **kw:{'run_id':r.run_id}))
    exec(compile(collector,'actual_collector.py','exec'),env)
    exec(compile(queue,'actual_queue.py','exec'),env)
    return env,service,store

def snapshot():
    def scene(n): return NS(ordinal=n,latest_run=NS(request={'run_id':'provisional','selection':{},'prompt_component_bindings':{'hero':{'component_id':'char'+str(n)}}}))
    return NS(id='s1',scenes=[scene(1),scene(2)])

def test_patched_actual_queue_generate():
    e,s,st=load(); result=asyncio.run(e['_queue_scenario_runs'](snapshot(),object(),NS(run_store=st)))
    assert [b['shared_character_pins'] for b,k in st.rows]==[[{'component_id':'char1','revision':2}],[{'component_id':'char2','revision':2}]]
    assert [r['scene_ordinal'] for r in result]==[1,2]
    assert all('run_id' not in b and b['seed']==321 and 'ignored' not in b['image_selection'] for b,k in st.rows)

def test_patched_actual_queue_regenerate_only_target():
    e,s,st=load(); result=asyncio.run(e['_queue_scenario_runs'](snapshot(),object(),NS(run_store=st),scene_ordinals={2}))
    assert s.calls==[['char2']] and len(st.rows)==1 and result[0]['scene_ordinal']==2
    assert st.rows[0][1]=={'idempotency_key':'scenario:s1:2','enqueue':True}

def test_patched_unlinked():
    e,s,st=load();s.linked=False; snap=snapshot();snap.scenes=snap.scenes[:1]
    snap.scenes[0].latest_run.request['shared_character_pins']=[{'revision':99}]
    asyncio.run(e['_queue_scenario_runs'](snap,object(),NS(run_store=st)))
    assert 'shared_character_pins' not in st.rows[0][0]

def test_nested_binding_v2_resolves():
    e,s,st=load()
    assert e['_shared_character_component_ids']({'prompt_component_bindings':{'hero':{'binding':{'ref':{'componentId':'nested'}}}}})==['nested']


def test_wrappers_recursive_and_dead_end():
    e,_,_=load(); collect=e['_shared_character_component_ids']
    wrappers=('binding','ref','component_ref','componentRef','prompt_component','promptComponent','component','value')
    for wrapper in wrappers:
        assert collect({'prompt_component_bindings':{'hero':{wrapper:{'value':{'componentId':'nested'}}}}})==['nested']
    assert collect({'prompt_component_bindings':{'hero':{'binding':{'invalid':1},'ref':{'component_id':'later'}}}})==['later']
    assert collect({'prompt_component_bindings':{'hero':{'component_revision_id':'rev'}}})==[]


def test_nested_run_positive():
    e,s,st=load(); snap=snapshot(); snap.scenes=snap.scenes[:1]
    snap.scenes[0].latest_run.request['prompt_component_bindings']={'hero':{'binding':{'ref':{'componentId':'nested'}}}}
    asyncio.run(e['_queue_scenario_runs'](snap,object(),NS(run_store=st)))
    assert st.rows[0][0]['shared_character_pins']==[{'component_id':'nested','revision':2}]


def test_legacy_four_sources_unchanged():
    e,_,_=load()
    body={'variation_lineage':{'members':[{'component_id':'a'}],'pinned_fragments':[{'component_id':'b'}]},'prompt_fragment_provenance':[{'component_id':'c'}],'material_bindings':[{'component_id':'d'}]}
    assert e['_shared_character_component_ids'](body)==['a','b','c','d']
