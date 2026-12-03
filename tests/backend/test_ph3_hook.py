import asyncio
import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from aiohttp import web

from generation_studio import h3_turbo_attestation as hook

class Routes:
    def __init__(self): self.routes = {}
    def post(self, path):
        def register(fn): self.routes[path] = fn; return fn
        return register

class Request:
    def __init__(self, body=None, *, peer=('127.0.0.1', 1234), host='127.0.0.1:8188', origin=False, header='1', content_type='application/json', length=None):
        self.payload = body if body is not None else json.dumps({'nonce': 'a' * 64}).encode()
        self.headers = {'Host': host, 'X-73-H3-Probe': header}
        if origin: self.headers['Origin'] = 'http://127.0.0.1'
        self.content_type = content_type
        self.content_length = len(self.payload) if length is None else length
        self.transport = types.SimpleNamespace(get_extra_info=lambda _: peer)
    async def read(self): return self.payload

class ProbeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.roots = {key: [os.path.abspath('first'), os.path.abspath('second')] for key in hook.PH3_CATEGORIES}
        self.calls = []
        def get(category): self.calls.append(category); return self.roots[category]
        self.routes = Routes()
        modules = {'folder_paths': types.SimpleNamespace(get_folder_paths=get), 'nodes': types.SimpleNamespace(),
                   'server': types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=self.routes)))}
        with patch.dict(sys.modules, modules): hook._install_route()
        self.probe = self.routes.routes[hook.PH3_ROOTS_ROUTE]

    async def test_snapshot(self):
        response = await self.probe(Request())
        body = json.loads(response.body)
        self.assertEqual(set(body), {'nonce', 'pid', 'issued_at', 'roots'})
        self.assertEqual(body['roots'], self.roots)
        self.assertEqual(self.calls, list(hook.PH3_CATEGORIES))
        self.assertEqual(body['pid'], os.getpid())
        self.assertEqual(response.headers['Cache-Control'], 'no-store')

    async def test_snapshot_observes_order_and_addition(self):
        self.roots['vae'].reverse()
        self.roots['vae'].append(os.path.abspath('third'))
        body = json.loads((await self.probe(Request())).body)
        self.assertEqual(body['roots']['vae'], self.roots['vae'])

    async def test_security_guards(self):
        for kwargs in ({'peer': ('10.0.0.1', 3)}, {'host':'localhost:8188'}, {'origin':True}, {'header':'0'}, {'content_type':'text/plain'}, {'length':129}):
            with self.subTest(kwargs=kwargs), self.assertRaises(web.HTTPForbidden): await self.probe(Request(**kwargs))
        request = Request(); request.content_length = None
        with self.assertRaises(web.HTTPForbidden): await self.probe(request)

    async def test_bad_payload(self):
        bodies = [b'{}', b'{"nonce": 1}', b'{"nonce":"' + b'a'*64 + b'","path":"x"}', b'{"nonce":"x","nonce":"y"}', b'[]', b'invalid']
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(web.HTTPServiceUnavailable): await self.probe(Request(body))

    async def test_invalid_roots(self):
        for value in ([], ['relative'], [None], 'invalid', [os.path.abspath('x') + '\x00']):
            self.roots['vae'] = value
            with self.subTest(value=value), self.assertRaises(web.HTTPServiceUnavailable): await self.probe(Request())

if __name__ == '__main__': unittest.main()

