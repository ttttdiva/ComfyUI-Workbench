"""公式 alias の Comfy プロセス内観測。明示的な operator 設置が必要。

設置時は信頼済み Python path 上の中立名 package（例: alias_support）に
空の __init__.py と本 module、同じ候補の h3_turbo_attestation.py を置く。
custom_nodes の別 package の __init__.py で
`from alias_support.h3_official_alias_attestation import _install_route` を
実行し、_install_route() を一度呼び、NODE_CLASS_MAPPINGS = {} を公開する。
helper を custom_nodes 名で import すると Turbo route の自動登録が走るため
不可。operator は設置前後にこの二 module と wrapper の SHA-256 を承認値と
照合し、停止中に設置、正規起動後に再照合する。単体コピーは不可。
本観測は信頼された Comfy と hook を前提とし、ロード済みコードや cache の
完全性、検査後のモデル変更、実際の推論を保証しない。
"""
from __future__ import annotations
import asyncio
import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

ROUTE = '/73-internal/h3-official-alias-attestation'
BASE_NAME = 'minimax_h3_fl2va_pruned_int8_convrot.official-comfyorg-e889202c.safetensors'
BASE_SHA = 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'
_LOCK = threading.Lock()

class AttestationError(ValueError):
    pass

def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise AttestationError('invalid request')
        result[k] = v
    return result

def _request_nonce(raw):
    body = json.loads(raw, object_pairs_hook=_unique)
    if type(body) is not dict or set(body) != {'nonce'} or type(body['nonce']) is not str or not re.fullmatch('[0-9a-f]{64}', body['nonce']):
        raise AttestationError('invalid request')
    return body['nonce']

def _guard(request):
    peer = request.transport.get_extra_info('peername') if request.transport else None
    return bool(peer and peer[0] == '127.0.0.1' and re.fullmatch(r'127\.0\.0\.1(?::[0-9]{1,5})?', request.headers.get('Host', ''))
        and 'Origin' not in request.headers and request.headers.get('X-73-H3-Probe') == '1'
        and request.content_type == 'application/json' and request.content_length is not None and 0 < request.content_length <= 128)

def _winner(folder_paths, category, name):
    roots = folder_paths.get_folder_paths(category)
    if not isinstance(roots, (list, tuple)) or not roots or any(not isinstance(x, str) or not os.path.isabs(x) for x in roots):
        raise AttestationError('invalid roots')
    roots = tuple(Path(x).resolve() for x in roots)
    if len({os.path.normcase(str(x)) for x in roots}) != len(roots):
        raise AttestationError('ambiguous roots')
    matches = [p.resolve(strict=True) for root in roots if (p := root / name).is_file()]
    if len(matches) != 1:
        raise AttestationError('ambiguous winner')
    actual = folder_paths.get_full_path(category, name)
    try:
        valid = bool(actual) and Path(actual).resolve(strict=True) == matches[0]
    except OSError:
        valid = False
    if not valid:
        raise AttestationError('wrong winner')
    return roots, matches[0]

def _path_digest(value):
    return hashlib.sha256(os.path.normcase(str(value)).encode("utf-8")).hexdigest()

def inspect_runtime(nodes, folder_paths):
    """既存 native の UNET winner を実 loader の同一 process で観測する。"""
    from . import h3_turbo_attestation as integrity
    # UNETLoader は公式 nodes.py の mapping と同じ object であることを確認。
    # native baseline は class bytecode / cache の pin を要求しない。
    mapping = nodes.NODE_CLASS_MAPPINGS
    if not isinstance(mapping, dict) or mapping.get('UNETLoader') is not getattr(nodes, 'UNETLoader', None) or mapping.get('UNETLoader') is None:
        raise AttestationError('official loader unavailable')
    roots, path = _winner(folder_paths, 'diffusion_models', BASE_NAME)
    with integrity._read_lock(path):
        if _winner(folder_paths, 'diffusion_models', BASE_NAME) != (roots, path):
            raise AttestationError('winner changed')
        digest, _, identity = integrity._read_hash(path, BASE_SHA)
        if (nodes.NODE_CLASS_MAPPINGS is not mapping or mapping.get('UNETLoader') is not nodes.UNETLoader
                or _winner(folder_paths, 'diffusion_models', BASE_NAME) != (roots, path)
                or integrity._identity(path.stat()) != identity):
            raise AttestationError('runtime changed')
    roots_hash = hashlib.sha256(json.dumps([os.path.normcase(str(x)) for x in roots], separators=(',', ':')).encode('utf-8')).hexdigest()
    return {'base_name': BASE_NAME, 'base_sha256': digest,
            'loader_roots_sha256': roots_hash, 'winner_sha256': _path_digest(path)}

def _run_probe(nonce, nodes, folder_paths):
    if not _LOCK.acquire(blocking=False):
        raise AttestationError('busy')
    try:
        from . import h3_turbo_attestation as integrity
        integrity._DEADLINE.value = time.monotonic() + 540
        facts = inspect_runtime(nodes, folder_paths)
        return {"version": 1, "nonce": nonce, "pid": os.getpid(), "issued_at": int(time.time()), "dependencies": facts}
    finally:
        integrity._DEADLINE.value = float('inf')
        _LOCK.release()

def _install_route():
    import folder_paths
    import nodes
    from aiohttp import web
    from server import PromptServer
    @PromptServer.instance.routes.post(ROUTE)
    async def probe(request):
        if not _guard(request):
            raise web.HTTPForbidden()
        try:
            nonce = _request_nonce(await request.read())
            result = await asyncio.wait_for(asyncio.to_thread(_run_probe, nonce, nodes, folder_paths), timeout=550)
            return web.json_response(result, headers={'Cache-Control': 'no-store'})
        except (Exception, asyncio.TimeoutError):
            return web.json_response({'reason': 'attestation_unavailable'}, status=503, headers={'Cache-Control': 'no-store'})

# This module must be installed as part of a package with its reviewed integrity
# helper; standalone copying would invalidate its imports and is not supported.
NODE_CLASS_MAPPINGS = {}
