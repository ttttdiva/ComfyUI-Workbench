import asyncio, hashlib, json, time
import httpx, pytest
from generation_studio import ph3_image_runtime as runtime
from generation_studio.comfy import HttpComfyAdapter
from generation_studio import h3_turbo_runtime as turbo

@pytest.fixture
def setup(tmp_path, monkeypatch):
    pins, enums, roots = {}, {}, {}
    for component,(node, field, relative, _, _) in runtime.PH3_IMAGE_ASSETS.items():
        category=runtime._CATEGORIES[component]; root=tmp_path/category; roots[category]=[str(root)]
        name='p-h3-image/'+relative.rsplit('/',1)[-1]; path=root/name; path.parent.mkdir(parents=True,exist_ok=True)
        data=('fake '+component).encode(); path.write_bytes(data)
        pins[component]=(node,field,relative,len(data),hashlib.sha256(data).hexdigest())
        enums.setdefault(node,{}).setdefault(field,[]).append(name)
    monkeypatch.setattr(runtime,'PH3_IMAGE_ASSETS',pins)
    state={'roots':roots,'calls':0,'observes':0,'mode':'ok'}
    def observe(adapter):
        state['observes']+=1; now=int(time.time()); pid=42
        if state['mode']=='restart' and state['observes']>=3: pid=43
        return {'process':{'pid':pid,'started_at':now-30,'instance_sha256':str(pid)},'observed_at':now}
    monkeypatch.setattr(turbo,'observe_windows_comfy',observe)
    class Client:
        def __init__(self, **kw): assert kw['trust_env'] is False and kw['follow_redirects'] is False
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        async def post(self,url,json,headers):
            state['calls']+=1; n=state['calls']; mode=state['mode']; assert url=='/73-internal/ph3-image-roots'
            body={'nonce':json['nonce'],'pid':42,'issued_at':int(time.time()),'roots':{k:list(v) for k,v in roots.items()}}
            if mode=='nonce': body['nonce']='wrong'
            if mode=='pid': body['pid']=43
            if mode=='stale': body['issued_at']-=100
            if mode=='type': body['roots']['vae']='invalid'
            if mode=='relative': body['roots']['vae']=['relative']
            if mode=='changed' and n==2: body['roots']['vae'].append(str(tmp_path/'extra'))
            if mode=='order' and n==2: body['roots']['vae'].reverse()
            if mode=='replace' and n==2: body['roots']['vae']=[str(tmp_path/'other')]
            if mode=='browser': body['browser_payload']={'roots':roots}
            return httpx.Response(302 if mode=='redirect' else 200,json=body)
    monkeypatch.setattr(httpx,'AsyncClient',Client)
    return {'available':True,'node_input_enums':enums}, state

@pytest.mark.asyncio
async def test_ready_and_no_absolute_paths(setup,tmp_path):
    caps,state=setup; result=await runtime.verify_ph3_image_adapter_runtime(HttpComfyAdapter('http://127.0.0.1:8188'),caps)
    assert result['ready'] and result['runtime_roots_attested'] and state['calls']==2
    assert str(tmp_path) not in json.dumps(result)

@pytest.mark.asyncio
@pytest.mark.parametrize('mode',['nonce','pid','stale','type','relative','changed','replace','restart','browser','redirect'])
async def test_bad_probe_fails_closed(setup,mode,tmp_path):
    caps,state=setup; state['mode']=mode
    result=await runtime.verify_ph3_image_adapter_runtime(HttpComfyAdapter('http://127.0.0.1:8188'),caps)
    assert not result['ready'] and not result['runtime_roots_attested']
    assert str(tmp_path) not in json.dumps(result)

@pytest.mark.asyncio
async def test_order_changed(setup,tmp_path):
    caps,state=setup; state['roots']['vae'].append(str(tmp_path/'extra')); state['mode']='order'
    result=await runtime.verify_ph3_image_adapter_runtime(HttpComfyAdapter('http://127.0.0.1:8188'),caps)
    assert not result['ready']

@pytest.mark.asyncio
async def test_shadowing(setup,tmp_path):
    caps,state=setup; old=__import__('pathlib').Path(state['roots']['vae'][0]); other=tmp_path/'other'; state['roots']['vae'].append(str(other))
    for f in old.rglob('*'):
        if f.is_file():
            target=other/f.relative_to(old); target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes(f.read_bytes())
    result=await runtime.verify_ph3_image_adapter_runtime(HttpComfyAdapter('http://127.0.0.1:8188'),caps)
    assert not result['ready'] and result['components']['vae']['reason']=='ambiguous'
