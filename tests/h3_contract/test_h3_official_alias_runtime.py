import asyncio
import hashlib
import tempfile
import time
import unittest
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from generation_studio import h3_official_alias_attestation as hook
from generation_studio import h3_official_alias_runtime as client
from generation_studio import h3_turbo_attestation as integrity

class Folders:
    def __init__(self, roots): self.roots, self.winner = roots, None
    def get_folder_paths(self, category): return list(map(str, self.roots))
    def get_full_path(self, category, name): return str(self.winner or self.roots[0] / name)

class Tests(unittest.TestCase):
    def test_inspect(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); file = root / hook.BASE_NAME; file.write_bytes(b'fixture')
            digest = hashlib.sha256(b'fixture').hexdigest()
            loader = object(); nodes = SimpleNamespace(UNETLoader=loader, NODE_CLASS_MAPPINGS={'UNETLoader':loader}); folders = Folders([root])
            with patch.object(hook, 'BASE_SHA', digest), patch.object(integrity, '_read_lock', return_value=nullcontext()):
                self.assertEqual(hook.inspect_runtime(nodes, folders)['base_sha256'], digest)
                file.write_bytes(b'wrong')
                with self.assertRaises(ValueError): hook.inspect_runtime(nodes, folders)
                file.write_bytes(b'fixture'); nodes.NODE_CLASS_MAPPINGS['UNETLoader'] = object()
                with self.assertRaises(ValueError): hook.inspect_runtime(nodes, folders)
                nodes.NODE_CLASS_MAPPINGS['UNETLoader'] = loader
                other = root / 'other'; other.mkdir(); (other / hook.BASE_NAME).write_bytes(b'fixture')
                folders.roots.append(other)
                with self.assertRaises(ValueError): hook.inspect_runtime(nodes, folders)
                folders.roots.pop(); folders.winner = other / hook.BASE_NAME
                with self.assertRaises(ValueError): hook.inspect_runtime(nodes, folders)
    def test_guard_and_busy(self):
        self.assertEqual(hook._request_nonce(b'{"nonce":"' + b'a'*64 + b'"}'), 'a'*64)
        for raw in (b'{}', b'{"nonce":"x"}', b'{"nonce":"x","nonce":"y"}'):
            with self.assertRaises(ValueError): hook._request_nonce(raw)
        req = SimpleNamespace(transport=SimpleNamespace(get_extra_info=lambda _: ('127.0.0.1', 1)), headers={'Host':'127.0.0.1:8188','X-73-H3-Probe':'1'}, content_type='application/json', content_length=80)
        self.assertTrue(hook._guard(req)); req.headers['Origin'] = 'http://evil'; self.assertFalse(hook._guard(req))
        hook._LOCK.acquire()
        try:
            with self.assertRaises(hook.AttestationError): hook._run_probe('a'*64, None, None)
        finally: hook._LOCK.release()
    def test_transport(self):
        async def run():
            now = int(time.time())
            proc = {'pid':123,'started_at':now-5,'executable_sha256':'1'*64,'endpoint_sha256':'2'*64,'instance_sha256':'3'*64}
            deps = {'base_name':hook.BASE_NAME,'base_sha256':client.BASE_SHA,'loader_roots_sha256':'4'*64,'winner_sha256':'5'*64}
            state = {'deps':deps,'bad_nonce':False,'bad_pid':False}
            class Response:
                content = b'{}'
                def __init__(self, nonce): self.nonce = nonce
                def raise_for_status(self): pass
                def json(self): return {'version':1,'nonce':'0'*64 if state['bad_nonce'] else self.nonce,'pid':999 if state['bad_pid'] else 123,'issued_at':int(time.time()),'dependencies':deepcopy(state['deps'])}
            class HTTP:
                def __init__(self, **kwargs): pass
                async def __aenter__(self): return self
                async def __aexit__(self,*args): pass
                async def post(self, route, json, headers): return Response(json['nonce'])
            def observe(adapter): return {'process':deepcopy(proc),'observed_at':int(time.time())}
            adapter = SimpleNamespace(base_url='http://127.0.0.1:8188')
            with patch.object(client, '_endpoint'), patch.object(client, 'observe_windows_comfy', side_effect=observe), patch.object(client.httpx, 'AsyncClient', HTTP):
                receipt = await client.verify_official_alias_runtime(adapter)
                self.assertEqual(await client.confirm_official_alias_runtime(adapter, receipt), receipt)
                for key, value in [('base_sha256','0'*64),('base_name','wrong'),('winner_sha256','x')]:
                    old = deps[key]; deps[key] = value
                    with self.assertRaises(client.OfficialAliasRuntimeError): await client.verify_official_alias_runtime(adapter)
                    deps[key] = old
                deps['winner_sha256'] = '6'*64
                with self.assertRaises(client.OfficialAliasRuntimeError): await client.confirm_official_alias_runtime(adapter, receipt)
                for key in ('bad_nonce','bad_pid'):
                    state[key] = True
                    with self.assertRaises(client.OfficialAliasRuntimeError): await client.verify_official_alias_runtime(adapter)
                    state[key] = False
                observations = [observe(adapter), observe(adapter)]
                observations[1]['process']['instance_sha256'] = '9'*64
                with patch.object(client, 'observe_windows_comfy', side_effect=observations):
                    with self.assertRaises(client.OfficialAliasRuntimeError): await client.verify_official_alias_runtime(adapter)
                bad = deepcopy(receipt); bad['process']['pid'] = True
                with self.assertRaises(client.OfficialAliasRuntimeError): client.validate_official_alias_runtime_receipt(bad)
        asyncio.run(run())
if __name__ == '__main__': unittest.main()
