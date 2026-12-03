"""Qwen roots route と既存 PH3 roots route の guard 回帰試験（fake PromptServer）。

実 Comfy/GPU は使わない。aiohttp 相当の既存 test 方式で両 route の固定
category と guard を確認する。
"""

from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

import pytest
from generation_studio import h3_turbo_attestation as hook

NONCE = b"a" * 64
GOOD_HEADERS = {"Host": "127.0.0.1:8188", "X-73-H3-Probe": "1"}


@pytest.fixture
def installed(tmp_path, monkeypatch):
    paths = {
        "diffusion_models": [str(tmp_path / "diffusion_models")],
        "text_encoders": [str(tmp_path / "text_encoders")],
        "vae": [str(tmp_path / "vae")],
        "loras": [str(tmp_path / "loras")],
    }
    folders = SimpleNamespace(get_folder_paths=lambda key: list(paths[key]))
    handlers = {}

    class Routes:
        def post(self, path):
            def register(function):
                handlers[path] = function
                return function

            return register

    fake_server = SimpleNamespace(
        PromptServer=SimpleNamespace(instance=SimpleNamespace(routes=Routes()))
    )
    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace(NODE_CLASS_MAPPINGS={}))
    monkeypatch.setitem(sys.modules, "folder_paths", folders)
    monkeypatch.setitem(sys.modules, "server", fake_server)
    hook._install_route()
    return handlers, paths


class Transport:
    def __init__(self, host):
        self.host = host

    def get_extra_info(self, _):
        return (self.host, 1234)


class Request:
    def __init__(
        self,
        body=None,
        headers=None,
        host="127.0.0.1",
        content_type="application/json",
        content_length="auto",
    ):
        self._body = body if body is not None else b'{"nonce": "' + NONCE + b'"}'
        self.headers = dict(GOOD_HEADERS) if headers is None else headers
        self.transport = Transport(host)
        self.content_type = content_type
        self.content_length = len(self._body) if content_length == "auto" else content_length

    async def read(self):
        return self._body

    async def json(self):
        return json.loads(self._body)


def test_route_constants_are_fixed():
    assert hook.QWEN_IMAGE21_ROOTS_ROUTE == "/73-internal/qwen-image21-roots"
    assert hook.QWEN_IMAGE21_CATEGORIES == ("diffusion_models", "text_encoders", "vae", "loras")
    assert hook.PH3_ROOTS_ROUTE == "/73-internal/ph3-image-roots"
    assert hook.PH3_CATEGORIES == ("diffusion_models", "text_encoders", "vae")


@pytest.mark.asyncio
async def test_qwen_route_returns_four_categories(installed):
    handlers, paths = installed
    response = await handlers[hook.QWEN_IMAGE21_ROOTS_ROUTE](Request())
    assert response.status == 200
    assert response.headers.get("Cache-Control") == "no-store"
    body = json.loads(response.body)
    assert set(body) == {"nonce", "pid", "issued_at", "roots"}
    assert body["nonce"] == "a" * 64
    assert body["pid"] == os.getpid()
    assert 0 <= int(time.time()) - body["issued_at"] <= 10
    assert set(body["roots"]) == set(hook.QWEN_IMAGE21_CATEGORIES)
    assert body["roots"] == paths


@pytest.mark.asyncio
async def test_ph3_route_still_returns_three_categories(installed):
    handlers, paths = installed
    response = await handlers[hook.PH3_ROOTS_ROUTE](Request())
    assert response.status == 200
    assert response.headers.get("Cache-Control") == "no-store"
    body = json.loads(response.body)
    assert set(body) == {"nonce", "pid", "issued_at", "roots"}
    assert body["nonce"] == "a" * 64
    assert set(body["roots"]) == set(hook.PH3_CATEGORIES)
    assert body["roots"] == {key: paths[key] for key in hook.PH3_CATEGORIES}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", [hook.QWEN_IMAGE21_ROOTS_ROUTE, hook.PH3_ROOTS_ROUTE])
@pytest.mark.parametrize(
    "req",
    [
        Request(headers={**GOOD_HEADERS, "Origin": "http://127.0.0.1:8188"}),
        Request(host="192.0.2.1"),
        Request(headers={"Host": "127.0.0.1:8188"}),
        Request(headers={"Host": "example.invalid:8188", "X-73-H3-Probe": "1"}),
        Request(headers={"Host": "127.0.0.1:8188", "X-73-H3-Probe": "0"}),
        Request(content_type="text/plain"),
        Request(content_length=129),
        Request(content_length=None),
    ],
)
async def test_both_routes_reject_untrusted_probe(installed, route, req):
    from aiohttp import web

    handlers, _ = installed
    with pytest.raises(web.HTTPForbidden):
        await handlers[route](req)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", [hook.QWEN_IMAGE21_ROOTS_ROUTE, hook.PH3_ROOTS_ROUTE])
@pytest.mark.parametrize(
    "body",
    [
        b'{"nonce": "a", "nonce": "b"}',
        b'{"nonce": "a", "path": "/tmp"}',
        b'{"nonce": "a", "category": "loras"}',
        b'{"nonce": "xyz"}',
        b'{"nonce": "' + b"A" * 64 + b'"}',
        b'{"nonce": "' + b"a" * 63 + b'"}',
        b'{"nonce": "bad-secret"}',
        b"not json",
        b"[]",
    ],
)
async def test_both_routes_reject_unknown_body_without_reflection(installed, route, body):
    from aiohttp import web

    handlers, _ = installed
    with pytest.raises(web.HTTPServiceUnavailable) as error:
        await handlers[route](Request(body=body))
    assert b"secret" not in error.value.text.encode()


@pytest.mark.asyncio
async def test_qwen_route_rejects_invalid_loader_roots(tmp_path, monkeypatch):
    from aiohttp import web

    folders = SimpleNamespace(
        get_folder_paths=lambda key: ["relative"] if key == "loras" else [str(tmp_path / key)]
    )
    handlers = {}

    class Routes:
        def post(self, path):
            def register(function):
                handlers[path] = function
                return function

            return register

    fake_server = SimpleNamespace(
        PromptServer=SimpleNamespace(instance=SimpleNamespace(routes=Routes()))
    )
    monkeypatch.setitem(sys.modules, "nodes", SimpleNamespace(NODE_CLASS_MAPPINGS={}))
    monkeypatch.setitem(sys.modules, "folder_paths", folders)
    monkeypatch.setitem(sys.modules, "server", fake_server)
    hook._install_route()
    with pytest.raises(web.HTTPServiceUnavailable):
        await handlers[hook.QWEN_IMAGE21_ROOTS_ROUTE](Request())
    # PH3 route は loras を見ないため同じ folder_paths でも通る。
    response = await handlers[hook.PH3_ROOTS_ROUTE](Request())
    assert response.status == 200
