"""Muse SDK の同期接続を所有する独立した非同期アダプター。"""
from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .muse_native_provider import NativeSendUncertain


class NativeClientError(Exception):
    """秘密値を含まない接続・応答エラー。"""


class NativeSendNotSent(NativeClientError):
    """送信呼出し前に失敗した。"""


class NativeSessionNotCreated(NativeClientError):
    """session.start呼出し前に失敗した。"""


class NativeSessionUncertain(NativeClientError):
    """session.startに入った後で結果を確認できなかった。"""


@dataclass(frozen=True, repr=False)
class NativeAuth:
    cookies: Any = field(repr=False)
    node_id: str = field(repr=False)
    vm_id: str | None = field(default=None, repr=False)
    access_token: str | None = field(default=None, repr=False)
    hatch_token: str | None = field(default=None, repr=False)

    def __repr__(self) -> str:
        return 'NativeAuth(<redacted>)'


def _gateway_factory(**kwargs: Any) -> Any:
    from muse_cli.gateway import Gateway
    return Gateway(**kwargs)


def _identifier(value: Any) -> bool:
    return type(value) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,255}', value) is not None


def _validate_auth(auth: Any) -> None:
    if (not isinstance(auth, NativeAuth) or not isinstance(auth.cookies, str)
            or not auth.cookies or not isinstance(auth.node_id, str)
            or re.fullmatch(r'[0-9a-f]{16}', auth.node_id) is None):
        raise NativeClientError('Muse authentication is unavailable')


def _events(result: Any) -> list[Mapping[str, Any]]:
    if not isinstance(result, Mapping) or not isinstance(result.get('chat_events'), list):
        raise NativeClientError('Muse history response is invalid')
    events = []
    for event in result['chat_events']:
        if not isinstance(event, Mapping):
            raise NativeClientError('Muse history response is invalid')
        event = dict(event)
        payload = event.get('payload')
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (ValueError, TypeError):
                payload = None
            if not isinstance(payload, Mapping):
                raise NativeClientError('Muse history response is invalid')
            event['payload'] = dict(payload)
        events.append(event)
    return events


class MuseNativeClient:
    def __init__(self, *, gateway_factory: Callable[..., Any] | None = None, timeout: int = 30):
        if type(timeout) is not int or not 1 <= timeout <= 300:
            raise ValueError('invalid Muse timeout')
        self._factory = gateway_factory or _gateway_factory
        self._timeout = timeout

    def _run(self, auth: NativeAuth, operation: Callable[[Any], Any], *, mode: str = 'read') -> Any:
        gateway = None
        started = False
        failed = False
        result = None
        try:
            _validate_auth(auth)
            gateway = self._factory(cookies=auth.cookies, vm_id=auth.vm_id,
                                    access_token=auth.access_token, hatch_token=auth.hatch_token)
            started = True
            result = operation(gateway)
        except Exception:  # noqa: BLE001 - SDK failures must never expose credential/body details.
            failed = True
        finally:
            if gateway is not None:
                try:
                    gateway.close()
                except Exception:  # noqa: BLE001 - SDK failures must never expose credential/body details.
                    failed = True
        # SDK exceptions may contain credentials or response bodies: discard the entire chain.
        if failed:
            if mode == 'send' and started:
                raise NativeSendUncertain('Muse send outcome is uncertain')
            if mode == 'send':
                raise NativeSendNotSent('Muse send was not started')
            if mode == 'session' and started:
                raise NativeSessionUncertain('Muse session outcome is uncertain')
            if mode == 'session':
                raise NativeSessionNotCreated('Muse session creation was not started')
            raise NativeClientError('Muse operation failed')
        return result

    async def create_session(self, auth: NativeAuth, *, title: str | None = None) -> str:
        if title is not None and (type(title) is not str or not title.strip() or len(title) > 256):
            raise NativeSessionNotCreated('Muse session title is invalid')
        params = {'origin': 'fresh', 'lifecycle': 'persistent'}
        if title is not None:
            params['title'] = title
        result = await asyncio.to_thread(self._run, auth, lambda gw: gw.call_json(
            'session.start', body={'method': '/api/session/start',
                                   'params': params},
            timeout=self._timeout), mode='session')
        if not isinstance(result, Mapping) or not _identifier(result.get('session_id')):
            raise NativeSessionUncertain('Muse session response is invalid')
        return result['session_id']

    async def history(self, auth: NativeAuth, session_id: str, *, limit: int) -> list[Mapping[str, Any]]:
        if not _identifier(session_id) or type(limit) is not int or not 1 <= limit <= 1000:
            raise NativeClientError('Muse history arguments are invalid')
        result = await asyncio.to_thread(self._run, auth, lambda gw: gw.call_json(
            'chat.history', body={'limit': limit, 'session_id': session_id}, timeout=self._timeout))
        return _events(result)

    async def send(self, auth: NativeAuth, session_id: str, text: str) -> None:
        if not _identifier(session_id) or type(text) is not str or not text:
            raise NativeSendNotSent('Muse send arguments are invalid')
        await asyncio.to_thread(self._run, auth, lambda gw: gw.subscribe_json(
            'chat.stream', body={'items': [{'type': 'text', 'text': text}],
                                 'node_id': auth.node_id, 'capabilities': {},
                                 'session_id': session_id},
            overall_timeout=self._timeout), mode='send')
