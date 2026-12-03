"""公式 alias 観測。信頼された loopback Comfy と設置済み hook を前提とする。"""
from __future__ import annotations
import asyncio
import re
import secrets
import time
from typing import Any
import httpx
from .h3_turbo import BASE_MODEL_FILENAME
from .h3_turbo_runtime import _endpoint, observe_windows_comfy

ISSUER = 'local-official-alias-observer-v1'
BASE_SHA = 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'
ROUTE = '/73-internal/h3-official-alias-attestation'

class OfficialAliasRuntimeError(ValueError):
    """Stable failure type; no request-controlled details are exposed."""

def validate_official_alias_runtime_receipt(receipt: Any) -> dict:
    """観測由来 receipt の形式と固定 alias を検査する。認証器ではない。"""
    def sha(value):
        return type(value) is str and re.fullmatch(r'[0-9a-f]{64}', value) is not None
    if type(receipt) is not dict or set(receipt) != {'issuer', 'ready', 'process', 'dependencies'} or receipt.get('issuer') != ISSUER or receipt.get('ready') is not True:
        raise OfficialAliasRuntimeError('invalid official alias receipt')
    process, deps = receipt['process'], receipt['dependencies']
    if (type(process) is not dict or set(process) != {'pid', 'started_at', 'executable_sha256', 'endpoint_sha256', 'instance_sha256'}
            or type(process['pid']) is not int or process['pid'] <= 0
            or type(process['started_at']) is not int or process['started_at'] <= 0
            or any(not sha(process[k]) for k in ('executable_sha256', 'endpoint_sha256', 'instance_sha256'))
            or type(deps) is not dict or set(deps) != {'base_name', 'base_sha256', 'loader_roots_sha256', 'winner_sha256'}
            or deps['base_name'] != BASE_MODEL_FILENAME or deps['base_sha256'] != BASE_SHA
            or not sha(deps['loader_roots_sha256']) or not sha(deps['winner_sha256'])):
        raise OfficialAliasRuntimeError('invalid official alias receipt')
    return {'issuer': ISSUER, 'ready': True, 'process': dict(process), 'dependencies': dict(deps)}

async def verify_official_alias_runtime(adapter: Any) -> dict:
    """Challenge the direct loopback listener; return only independently proven facts."""
    try:
        _endpoint(adapter)
        before = await asyncio.to_thread(observe_windows_comfy, adapter)
        nonce = secrets.token_hex(32)
        start = time.monotonic()
        async with httpx.AsyncClient(base_url=adapter.base_url, timeout=560, trust_env=False, follow_redirects=False) as client:
            response = await client.post(ROUTE, json={'nonce': nonce}, headers={'X-73-H3-Probe': '1'})
            response.raise_for_status()
            if len(response.content) > 8192:
                raise OfficialAliasRuntimeError('invalid official alias probe')
            body = response.json()
        after = await asyncio.to_thread(observe_windows_comfy, adapter)
        now = int(time.time())
        if (before['process'] != after['process'] or not 0 <= now - before['observed_at'] <= 570 or not 0 <= now - after['observed_at'] <= 5 or time.monotonic() - start > 560):
            raise OfficialAliasRuntimeError('official alias process changed')
        if (type(body) is not dict or set(body) != {'version','nonce','pid','issued_at','dependencies'} or type(body['version']) is not int or body['version'] != 1 or body['nonce'] != nonce or type(body['pid']) is not int or body['pid'] != after['process']['pid'] or type(body['issued_at']) is not int or not 0 <= now - body['issued_at'] <= 10 or body['issued_at'] < after['process']['started_at']):
            raise OfficialAliasRuntimeError('invalid official alias probe')
        return validate_official_alias_runtime_receipt({'issuer': ISSUER, 'ready': True, 'process': after['process'], 'dependencies': body['dependencies']})
    except OfficialAliasRuntimeError:
        raise
    except Exception as exc:
        raise OfficialAliasRuntimeError('official alias runtime unavailable') from exc

async def confirm_official_alias_runtime(adapter: Any, expected_receipt: Any) -> dict:
    """Fresh observation and exact stable-identity/dependency comparison."""
    expected = validate_official_alias_runtime_receipt(expected_receipt)
    actual = await verify_official_alias_runtime(adapter)
    if actual != expected:
        raise OfficialAliasRuntimeError('official alias runtime changed')
    return actual
