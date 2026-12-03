import asyncio
import importlib
import sys
import uuid

import httpx
import pytest

from generation_studio.shared_local_runtime import (
    SharedLocalRuntimeClient, SharedRuntimeConflict, SharedRuntimeError,
    SharedRuntimeLease, SharedRuntimeUncertain, SharedRuntimeUnavailable,
)


def uid():
    return str(uuid.uuid4())


class Broker:
    def __init__(self):
        self.broker = uid()
        self.tickets = {}
        self.requests = {}
        self.cancelled = set()
        self.calls = []
        self.wait = None
        self.entered = asyncio.Event()
        self.lost = False
        self.bad_endpoint = False
        self.unavailable = False

    async def handle(self, request):
        import json
        data = json.loads(request.content) if request.content else None
        path = request.url.path
        self.calls.append((path, data))
        assert request.url.host == '127.0.0.1' and request.url.port == 47641
        if self.unavailable:
            raise httpx.ConnectError('sensitive', request=request)
        if path == '/v1/capabilities':
            return httpx.Response(200, json={'service': 'aoitalk-shared-local-runtime', 'protocol_version': 1, 'broker_id': self.broker})
        if path == '/v1/status':
            return httpx.Response(200, json={'profiles': []})
        if data['broker_id'] != self.broker:
            return httpx.Response(409, json={'error': 'sensitive'})
        if path == '/v1/acquire':
            assert set(data) == {'client_id', 'client_pid', 'broker_id', 'request_id', 'profile_id', 'kind'}
            assert data['kind'] == 'generation'
            self.entered.set()
            if self.wait:
                await self.wait.wait()
            if data['request_id'] in self.cancelled:
                return httpx.Response(409)
            ticket = uid()
            reply = {'ticket': ticket, 'broker_id': self.broker, 'profile_id': data['profile_id'],
                     'base_url': 'http://evil.example/v1' if self.bad_endpoint else 'http://127.0.0.1:9123/v1',
                     'model': 'served-model', 'runtime': 'strata', 'launch_fingerprint': 'synthetic'}
            self.tickets[ticket] = data['client_id']
            self.requests[data['request_id']] = ticket
            if self.lost:
                raise httpx.ReadError('sensitive', request=request)
            return httpx.Response(200, json=reply)
        if path == '/v1/cancel':
            self.cancelled.add(data['request_id'])
            self.tickets.pop(self.requests.get(data['request_id']), None)
            return httpx.Response(200, json={'cancelled': True})
        if path == '/v1/release':
            if self.tickets.get(data['ticket']) not in (None, data['client_id']):
                return httpx.Response(409)
            self.tickets.pop(data['ticket'], None)
            return httpx.Response(200, json={'released': True})
        if path == '/v1/heartbeat':
            if any(self.tickets.get(t) != data['client_id'] for t in data['tickets']):
                return httpx.Response(409)
            return httpx.Response(200, json={'ok': True})
        raise AssertionError(path)


def run(test):
    asyncio.run(test())


def make(broker):
    http = httpx.AsyncClient(transport=httpx.MockTransport(broker.handle), trust_env=False)
    return SharedLocalRuntimeClient(http_client=http, pid=123), http


async def settle():
    for _ in range(12):
        await asyncio.sleep(0)


def test_wire_parallel_ownership_and_release():
    async def check():
        broker = Broker()
        client, http = make(broker)
        assert await client.status() == {'profiles': []}
        a, b = await asyncio.gather(client.acquire('registered-a', timeout_seconds=1), client.acquire('registered-b', timeout_seconds=1))
        assert isinstance(a, SharedRuntimeLease)
        assert (a.profile_id, a.model, a.runtime, a.base_url) == ('registered-a', 'served-model', 'strata', 'http://127.0.0.1:9123/v1')
        assert a.ticket_id != b.ticket_id and await client.verify(a) and await client.verify(b)
        with pytest.raises(SharedRuntimeConflict):
            await client.release(SharedRuntimeLease(**a.__dict__))
        await client.release(a)
        assert b.ticket_id in broker.tickets and await client.verify(b)
        await client.close()
        assert not broker.tickets
        await http.aclose()
    run(check)


def test_lost_response_is_uncertain_and_cancelled():
    async def check():
        broker = Broker(); broker.lost = True
        client, http = make(broker)
        with pytest.raises(SharedRuntimeUncertain) as error:
            await client.acquire('registered', timeout_seconds=1)
        assert 'sensitive' not in str(error.value)
        await settle()
        assert not broker.tickets
        assert any(path == '/v1/cancel' for path, _ in broker.calls)
        await client.close(); await http.aclose()
    run(check)


def test_timeout_cancel_and_late_reply():
    async def check():
        broker = Broker(); broker.wait = asyncio.Event()
        client, http = make(broker)
        task = asyncio.create_task(client.acquire('registered', timeout_seconds=.03))
        await broker.entered.wait()
        with pytest.raises(SharedRuntimeUncertain):
            await task
        await settle()
        broker.wait.set(); await settle()
        assert not broker.tickets and not client._leases
        await client.close(); await http.aclose()
    run(check)


def test_task_cancellation_and_close_drain_pending():
    async def check():
        broker = Broker(); broker.wait = asyncio.Event()
        client, http = make(broker)
        task = asyncio.create_task(client.acquire('registered', timeout_seconds=2))
        await broker.entered.wait(); task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await client.close(); broker.wait.set(); await settle()
        assert not broker.tickets and not client._leases
        await http.aclose()
    run(check)


def test_invalid_endpoint_cancelled_and_error_redacted():
    async def check():
        broker = Broker(); broker.bad_endpoint = True
        client, http = make(broker)
        with pytest.raises(SharedRuntimeError):
            await client.acquire('registered', timeout_seconds=1)
        await settle()
        assert not broker.tickets
        await client.close(); await http.aclose()
    run(check)


def test_broker_restart_retires_old_and_unknown_verify_is_error():
    async def check():
        broker = Broker(); client, http = make(broker)
        lease = await client.acquire('registered', timeout_seconds=1)
        broker.unavailable = True
        with pytest.raises(SharedRuntimeUnavailable):
            await client.verify(lease)
        broker.unavailable = False; broker.broker = uid(); broker.tickets.clear()
        assert not await client.verify(lease)
        await client.close(); await http.aclose()
    run(check)


def test_batch_conflict_individual_verify_preserves_other_lease():
    async def check():
        broker = Broker(); client, http = make(broker)
        a = await client.acquire('a', timeout_seconds=1)
        b = await client.acquire('b', timeout_seconds=1)
        broker.tickets.pop(a.ticket_id)
        # Restart a single maintenance pass with both tickets present.
        if client._maintenance_task:
            client._maintenance_task.cancel()
            try:
                await client._maintenance_task
            except asyncio.CancelledError:
                pass
        client._maintenance_task = None
        client._maintain(); await settle()
        assert a.ticket_id not in client._leases and b.ticket_id in client._leases
        assert any(path == '/v1/heartbeat' and data['tickets'] == [b.ticket_id] for path, data in broker.calls)
        await client.close(); await http.aclose()
    run(check)


def test_no_external_repo_import_and_origin_validation(monkeypatch):
    import subprocess
    from pathlib import Path
    packages = Path(__file__).resolve().parents[2] / 'packages'
    code = (
        'import sys,importlib;sys.dont_write_bytecode=True;'
        'sys.path.insert(0,' + repr(str(packages)) + ');'
        'sys.path[:]=[p for p in sys.path if not any(x in p.lower() for x in ("41_aoitalk","80_homemcpgateway","86_novel"))];'
        'm=importlib.import_module("generation_studio.shared_local_runtime");'
        'assert m.__file__.lower().startswith(' + repr(str(packages).lower()) + ');'
        'print("independent-import-ok")'
    )
    result = subprocess.run([sys.executable, '-I', '-B', '-c', code], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'independent-import-ok'
    with pytest.raises(ValueError):
        SharedLocalRuntimeClient('http://localhost:47641')
    with pytest.raises(ValueError):
        SharedLocalRuntimeClient('http://127.0.0.1:8083')


def test_failed_cancel_retries_without_forgetting_request():
    async def check():
        broker = Broker(); broker.lost = True
        original = broker.handle
        blocked = True
        async def handler(request):
            nonlocal blocked
            if request.url.path == '/v1/cancel' and blocked:
                raise httpx.ConnectError('private', request=request)
            return await original(request)
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)
        client = SharedLocalRuntimeClient(http_client=http, pid=123)
        with pytest.raises(SharedRuntimeUncertain):
            await client.acquire('registered', timeout_seconds=1)
        await settle()
        assert client._cancel_pending and broker.tickets
        blocked = False
        client._maintain(); await settle()
        assert not client._cancel_pending and not broker.tickets
        await client.close(); await http.aclose()
    run(check)


def test_failed_release_is_retained_and_retried():
    async def check():
        broker = Broker(); original = broker.handle
        blocked = False
        async def handler(request):
            if request.url.path == '/v1/release' and blocked:
                raise httpx.ReadError('private', request=request)
            return await original(request)
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)
        client = SharedLocalRuntimeClient(http_client=http, pid=123)
        lease = await client.acquire('registered', timeout_seconds=1)
        blocked = True
        with pytest.raises(SharedRuntimeUncertain):
            await client.release(lease)
        assert lease.ticket_id in client._release_pending
        blocked = False
        client._maintain(); await settle()
        assert not client._release_pending and lease.ticket_id not in broker.tickets
        await client.close(); await http.aclose()
    run(check)


def test_close_while_acquire_running_never_returns_lease():
    async def check():
        broker = Broker(); broker.wait = asyncio.Event()
        client, http = make(broker)
        task = asyncio.create_task(client.acquire('registered', timeout_seconds=2))
        await broker.entered.wait()
        await client.close()
        broker.wait.set()
        with pytest.raises(SharedRuntimeError):
            await task
        await settle()
        assert not broker.tickets and not client._leases
        await http.aclose()
    run(check)


def test_request_id_reuse_is_rejected():
    async def check():
        broker = Broker(); client, http = make(broker); request_id = uid()
        lease = await client.acquire('registered', timeout_seconds=1, request_id=request_id)
        with pytest.raises(SharedRuntimeConflict):
            await client.acquire('registered', timeout_seconds=1, request_id=request_id)
        await client.release(lease); await client.close(); await http.aclose()
    run(check)


def test_late_old_epoch_cancel_is_retired_only_after_discovery():
    async def check():
        broker = Broker(); broker.wait = asyncio.Event()
        client, http = make(broker)
        task = asyncio.create_task(client.acquire('registered', timeout_seconds=.03))
        await broker.entered.wait()
        with pytest.raises(SharedRuntimeUncertain):
            await task
        old = broker.broker
        broker.broker = uid()
        await client._discover()
        broker.wait.set(); await settle()
        client._maintain(); await settle()
        assert old != client._broker and not client._cancel_pending and not client._leases
        await client.close(); await http.aclose()
    run(check)


def test_invalid_lease_is_not_reported_as_expired():
    async def check():
        broker = Broker(); client, http = make(broker)
        lease = await client.acquire('registered', timeout_seconds=1)
        foreign = SharedRuntimeLease(**lease.__dict__)
        with pytest.raises(SharedRuntimeConflict):
            await client.verify(foreign)
        broker.broker = uid()
        await client._discover()
        assert not await client.verify(lease)
        await client.close(); await http.aclose()
    run(check)


def test_cancellation_after_reply_before_caller_resumes_releases_lease():
    async def check():
        broker = Broker(); client, http = make(broker)
        task = asyncio.create_task(client.acquire('registered', timeout_seconds=2))
        original = client._acquire_finished
        def finish(wire_task):
            original(wire_task)
            task.cancel()
        client._acquire_finished = finish
        with pytest.raises(asyncio.CancelledError):
            await task
        await settle()
        assert not broker.tickets and not client._leases
        await client.close(); await http.aclose()
    run(check)


def test_unknown_runtime_is_rejected_and_owned_acquire_cancelled():
    async def check():
        broker = Broker()
        original = broker.handle
        async def handler(request):
            reply = await original(request)
            if request.url.path == '/v1/acquire':
                data = reply.json()
                data['runtime'] = 'not-a-supported-runtime'
                return httpx.Response(200, json=data)
            return reply
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False)
        client = SharedLocalRuntimeClient(http_client=http, pid=123)
        with pytest.raises(SharedRuntimeError):
            await client.acquire('registered', timeout_seconds=1)
        await settle()
        assert not broker.tickets
        await client.close()
        await http.aclose()
    run(check)
