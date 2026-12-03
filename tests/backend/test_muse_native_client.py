import asyncio
import builtins
import io
import socket
import threading
import traceback

import pytest
from generation_studio.muse_native_client import (
    MuseNativeClient,
    NativeAuth,
    NativeClientError,
    NativeSendNotSent,
)
from generation_studio.muse_native_config import NativeMuseAuthSupplier, NativeMuseConfigMissing
from generation_studio.muse_native_provider import NativeSendUncertain


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError('external access blocked')
    original_socket = socket.socket
    class IsolatedSocket(original_socket):
        def connect(self, address):
            if isinstance(address, tuple) and address[0] in ('127.0.0.1', '::1'):
                return super().connect(address)
            return blocked()
        def connect_ex(self, address):
            return blocked()
        def sendto(self, *args, **kwargs):
            return blocked()
    monkeypatch.setattr(socket, 'socket', IsolatedSocket)
    monkeypatch.setattr(socket, 'create_connection', blocked)
    monkeypatch.setattr(socket, 'getaddrinfo', blocked)
    original = builtins.open
    def guarded(file, *args, **kwargs):
        path = str(file).lower().replace('\\', '/')
        if any(part in path for part in ('41_aoitalk', '80_', '86_')):
            raise AssertionError('external path blocked')
        return original(file, *args, **kwargs)
    monkeypatch.setattr(builtins, 'open', guarded)
    monkeypatch.setattr(io, 'open', guarded)
    original_import = builtins.__import__
    def guarded_import(name, *args, **kwargs):
        if name.startswith(('muse_cli', 'aoitalk')):
            raise AssertionError('external SDK import blocked')
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded_import)


AUTH = NativeAuth('synthetic=cookie-secret', '0123456789abcdef', 'vm-1', 'access-secret', 'hatch-secret')


class FakeGateway:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = []
        self.closed = False
        self.response = {'session_id': 'session-1'}
        self.error = None

    def call_json(self, method, **kwargs):
        self.calls.append((method, kwargs))
        if self.error:
            raise self.error
        return self.response

    def subscribe_json(self, method, **kwargs):
        self.calls.append((method, kwargs))
        if self.error:
            raise self.error
        return []

    def close(self):
        self.closed = True


@pytest.fixture
def setup_client():
    instances = []
    def factory(**kwargs):
        instance = FakeGateway(**kwargs)
        instances.append(instance)
        return instance
    return MuseNativeClient(gateway_factory=factory, timeout=7), instances


async def test_session_and_history_wiring(setup_client):
    client, instances = setup_client
    assert await client.create_session(AUTH) == 'session-1'
    assert instances[0].kwargs == {'cookies': AUTH.cookies, 'vm_id': 'vm-1', 'access_token': 'access-secret', 'hatch_token': 'hatch-secret'}
    assert instances[0].calls == [('session.start', {'body': {'method': '/api/session/start', 'params': {'origin': 'fresh', 'lifecycle': 'persistent'}}, 'timeout': 7})]
    def factory(**kwargs):
        gw = FakeGateway(**kwargs)
        gw.response = {'chat_events': [{'seq': '2', 'event_name': 'message.user', 'payload': '{"display_text":"synthetic"}'}, {'seq': 3, 'payload': {'reply_to_message_id': 'id'}}]}
        instances.append(gw)
        return gw
    client._factory = factory
    events = await client.history(AUTH, 'session-1', limit=10)
    assert events[0]['payload']['display_text'] == 'synthetic'
    assert events[1]['payload']['reply_to_message_id'] == 'id'
    assert instances[-1].calls == [('chat.history', {'body': {'limit': 10, 'session_id': 'session-1'}, 'timeout': 7})]
    assert all(gw.closed for gw in instances)


async def test_send_wiring(setup_client):
    client, instances = setup_client
    await client.send(AUTH, 'session-1', 'synthetic prompt')
    assert instances[0].calls == [('chat.stream', {'body': {'items': [{'type': 'text', 'text': 'synthetic prompt'}], 'node_id': '0123456789abcdef', 'capabilities': {}, 'session_id': 'session-1'}, 'overall_timeout': 7})]
    assert instances[0].closed


@pytest.mark.parametrize('session', ['', ' ', '../x', 'x/y', 'a\n', 'a' * 257, None])
async def test_invalid_session_is_preflight(setup_client, session):
    client, instances = setup_client
    with pytest.raises(NativeSendNotSent):
        await client.send(AUTH, session, 'synthetic')
    with pytest.raises(NativeClientError):
        await client.history(AUTH, session, limit=1)
    assert not instances


async def test_preflight_and_uncertain_sanitize():
    def fail(**kwargs):
        raise RuntimeError('cookie-secret synthetic prompt')
    client = MuseNativeClient(gateway_factory=fail)
    with pytest.raises(NativeSendNotSent) as exc:
        await client.send(AUTH, 'session-1', 'synthetic prompt')
    assert exc.value.__context__ is None
    assert 'secret' not in ''.join(traceback.format_exception(exc.value))
    instances = []
    def factory(**kwargs):
        gw = FakeGateway(**kwargs)
        gw.error = TimeoutError('cookie-secret synthetic prompt')
        instances.append(gw)
        return gw
    client = MuseNativeClient(gateway_factory=factory)
    with pytest.raises(NativeSendUncertain) as exc:
        await client.send(AUTH, 'session-1', 'synthetic prompt')
    assert exc.value.__context__ is None
    assert 'secret' not in ''.join(traceback.format_exception(exc.value))
    assert len(instances) == 1 and len(instances[0].calls) == 1 and instances[0].closed
    assert 'secret' not in repr(AUTH)


async def test_cancellation_does_not_resend_and_eventually_closes():
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()
    calls = []
    class Blocking(FakeGateway):
        def subscribe_json(self, method, **kwargs):
            calls.append(method)
            entered.set()
            release.wait(5)
            return []
        def close(self):
            closed.set()
    client = MuseNativeClient(gateway_factory=Blocking)
    task = asyncio.create_task(client.send(AUTH, 'session-1', 'synthetic'))
    assert await asyncio.to_thread(entered.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    assert await asyncio.to_thread(closed.wait, 2)
    assert calls == ['chat.stream']


async def test_bad_history_response_and_no_sdk_import(setup_client):
    client, instances = setup_client
    with pytest.raises(NativeClientError):
        await client.history(AUTH, 'session-1', limit=1)
    assert instances[0].closed


async def test_title_is_caller_owned_and_validated(setup_client):
    client, instances = setup_client
    assert await client.create_session(AUTH, title='unique-operation-title') == 'session-1'
    assert instances[0].calls[0][1]['body']['params'] == {
        'origin': 'fresh', 'lifecycle': 'persistent', 'title': 'unique-operation-title',
    }
    for title in ('', ' ', 'x' * 257, 1):
        with pytest.raises(NativeClientError):
            await client.create_session(AUTH, title=title)
    assert len(instances) == 1


@pytest.mark.parametrize('node', ['node-1', '0123456789ABCDEf', '0123456789abcde', '', None])
async def test_invalid_node_is_not_sent(setup_client, node):
    client, instances = setup_client
    with pytest.raises(NativeSendNotSent):
        await client.send(NativeAuth('synthetic=cookie', node), 'session-1', 'synthetic')
    assert not instances


async def test_explicit_supplier_and_synthetic_cookie_file(tmp_path, setup_client):
    cookie_file = tmp_path / 'cookie.txt'
    cookie_file.write_text('synthetic=cookie-secret; another=value\n', encoding='utf-8')
    supplier = NativeMuseAuthSupplier(tmp_path, cookie_file='cookie.txt', node_id='0123456789abcdef')
    assert 'cookie' not in repr(supplier)
    auth = supplier()
    assert auth.cookies == 'synthetic=cookie-secret; another=value'
    client, instances = setup_client
    await client.send(auth, 'session-1', 'synthetic')
    assert instances[0].kwargs['cookies'] == auth.cookies
    assert instances[0].closed


def test_supplier_missing_and_invalid_are_sanitized(tmp_path):
    with pytest.raises(NativeMuseConfigMissing) as exc:
        NativeMuseAuthSupplier(tmp_path, cookie_file='cookie-secret', node_id='BAD-secret')
    assert exc.value.__context__ is None
    assert 'secret' not in str(exc.value)
    supplier = NativeMuseAuthSupplier(tmp_path, cookie_file='cookie-secret', node_id='0123456789abcdef')
    with pytest.raises(NativeMuseConfigMissing) as exc:
        supplier()
    assert exc.value.__context__ is None
    assert 'secret' not in ''.join(traceback.format_exception(exc.value))
    (tmp_path / 'cookie-secret').write_text('synthetic=secret\nInjected: secret', encoding='utf-8')
    with pytest.raises(NativeMuseConfigMissing) as exc:
        supplier()
    assert 'secret' not in ''.join(traceback.format_exception(exc.value))

async def test_session_preflight_and_started_failures_are_distinct_and_redacted():
    from generation_studio.muse_native_client import NativeSessionNotCreated, NativeSessionUncertain
    def fail(**kwargs): raise ValueError('synthetic-secret')
    with pytest.raises(NativeSessionNotCreated) as exc:
        await MuseNativeClient(gateway_factory=fail).create_session(AUTH)
    assert exc.value.__context__ is None and 'synthetic-secret' not in ''.join(traceback.format_exception(exc.value))
    class AfterStart(FakeGateway):
        def call_json(self, method, **kwargs):
            self.calls.append((method, kwargs))
            raise ValueError('synthetic-secret')
    with pytest.raises(NativeSessionUncertain) as exc:
        await MuseNativeClient(gateway_factory=AfterStart).create_session(AUTH)
    assert exc.value.__context__ is None and 'synthetic-secret' not in ''.join(traceback.format_exception(exc.value))
    class CloseLoss(FakeGateway):
        def close(self): raise ValueError('synthetic-secret')
    with pytest.raises(NativeSessionUncertain):
        await MuseNativeClient(gateway_factory=CloseLoss).create_session(AUTH)

@pytest.mark.parametrize(('content', 'expected'), [
    ('{"cookies":{"synthetic":"cookie-secret","another":"value"}}',
     'synthetic=cookie-secret; another=value'),
    ('{"synthetic":"cookie-secret","another":"value"}',
     'synthetic=cookie-secret; another=value'),
    ('# Netscape HTTP Cookie File\n.example.test\tTRUE\t/\tFALSE\t0\tsynthetic\tcookie-secret\n',
     'synthetic=cookie-secret'),
])
def test_supplier_supported_synthetic_formats(tmp_path, content, expected):
    path = tmp_path / 'synthetic.txt'
    path.write_text(content, encoding='utf-8')
    supplier = NativeMuseAuthSupplier(tmp_path, cookie_file=path, node_id='0123456789abcdef', vm_id='vm-1')
    auth = supplier()
    assert auth.cookies == expected and auth.vm_id == 'vm-1'
    assert path.read_text(encoding='utf-8') == content


@pytest.mark.parametrize(('content', 'reason'), [
    (b'\xffsecret', 'invalid_encoding'),
    (b'x' * 65537, 'too_large'),
    (b'{"synthetic":"secret\\r\\nInjected: value"}', 'invalid_format'),
    (b'{broken-secret', 'invalid_format'),
    (b'synthetic=secret\r\nInjected: value', 'invalid_format'),
], ids=['encoding', 'size', 'json-crlf', 'json-bad', 'header-crlf'])
def test_supplier_reasons_are_sanitized(tmp_path, content, reason, caplog):
    path = tmp_path / 'path-secret'
    path.write_bytes(content)
    supplier = NativeMuseAuthSupplier(tmp_path, cookie_file=path, node_id='0123456789abcdef')
    with pytest.raises(NativeMuseConfigMissing) as exc:
        supplier()
    assert exc.value.reason_code == reason
    assert exc.value.__context__ is None
    assert 'secret' not in (str(exc.value) + repr(exc.value) + repr(supplier)
                            + ''.join(traceback.format_exception(exc.value)) + caplog.text)


def test_supplier_read_failure_reasons(tmp_path, monkeypatch):
    supplier = NativeMuseAuthSupplier(tmp_path, cookie_file='path-secret', node_id='0123456789abcdef')
    with pytest.raises(NativeMuseConfigMissing) as exc:
        supplier()
    assert exc.value.reason_code == 'missing_file'
    for error, reason in [(PermissionError('secret'), 'read_denied'),
                          (OSError('secret'), 'read_failed')]:
        def fail(*args, _error=error, **kwargs):
            raise _error
        monkeypatch.setattr(type(tmp_path), 'open', fail)
        with pytest.raises(NativeMuseConfigMissing) as exc:
            supplier()
        assert exc.value.reason_code == reason and exc.value.__context__ is None
        assert 'secret' not in ''.join(traceback.format_exception(exc.value)) + repr(exc.value)


def test_config_reason_is_whitelisted():
    exc = NativeMuseConfigMissing('secret')
    assert exc.reason_code == 'invalid_format' and 'secret' not in repr(exc)
