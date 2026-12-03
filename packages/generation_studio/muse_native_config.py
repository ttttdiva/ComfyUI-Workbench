"""明示的なリポジトリ設定から既存 Muse 認証を供給する。"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .muse_native_client import NativeAuth

_REASONS = frozenset({'missing_file', 'read_denied', 'read_failed', 'invalid_encoding',
                      'invalid_format', 'too_large', 'client_missing'})
_MAX_BYTES = 65536


class NativeMuseConfigMissing(Exception):
    """秘密情報を含まない固定理由を持つ設定エラー。"""

    def __init__(self, reason_code: str = 'invalid_format'):
        self.reason_code = reason_code if reason_code in _REASONS else 'invalid_format'
        super().__init__('native Muse configuration is missing or invalid')


def _cookie_header(raw: str) -> str | None:
    """muse-cli 0.3.2 の対応形式を上限付き入力から変換する。"""
    raw = raw.strip()
    if raw.startswith('{'):
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                return None
            if isinstance(data.get('cookies'), dict):
                data = data['cookies']
            if any(not isinstance(k, str) or not isinstance(v, (str, int, float))
                   or isinstance(v, bool) for k, v in data.items()):
                return None
            cookie = '; '.join(f'{k}={v}' for k, v in data.items())
        except (ValueError, TypeError, RecursionError):
            return None
    elif '\n' in raw or '\r' in raw:
        parts = []
        for line in raw.splitlines():
            if not line or line.startswith('#'):
                continue
            columns = line.split('\t')
            if len(columns) < 7:
                return None
            parts.append(f'{columns[5]}={columns[6]}')
        cookie = '; '.join(parts)
    else:
        cookie = raw
    if not cookie or any(re.fullmatch(
            r"[!#$%&'*+.^_`|~0-9A-Za-z-]+=[^;\s\x00-\x1f\x7f]+", part.strip()
            ) is None for part in cookie.split(';')):
        return None
    return cookie


class NativeMuseAuthSupplier:
    """cookie_file は既存認証ファイルへの明示参照。"""

    def __init__(self, repo_root: str | Path, *, cookie_file: str | Path, node_id: str,
                 vm_id: str | None = None):
        try:
            if (not isinstance(repo_root, (str, Path)) or not str(repo_root)
                    or not isinstance(cookie_file, (str, Path)) or not str(cookie_file)
                    or type(node_id) is not str or re.fullmatch(r'[0-9a-f]{16}', node_id) is None
                    or (vm_id is not None and (type(vm_id) is not str or not vm_id.strip()))):
                raise ValueError
            root = Path(repo_root)
            if not root.is_absolute():
                raise ValueError
            ref = Path(cookie_file)
            self._cookie_file = ref if ref.is_absolute() else root / ref
            self._node_id = node_id
            self._vm_id = vm_id
        except (ValueError, TypeError, OSError):
            root = None
        if root is None:
            raise NativeMuseConfigMissing('invalid_format')

    def __repr__(self) -> str:
        return 'NativeMuseAuthSupplier(<redacted>)'

    def __call__(self) -> NativeAuth:
        reason = None
        raw = b''
        try:
            with self._cookie_file.open('rb') as stream:
                raw = stream.read(_MAX_BYTES + 1)
        except FileNotFoundError:
            reason = 'missing_file'
        except PermissionError:
            reason = 'read_denied'
        except (OSError, ValueError):
            reason = 'read_failed'
        if reason:
            raise NativeMuseConfigMissing(reason)
        if len(raw) > _MAX_BYTES:
            raise NativeMuseConfigMissing('too_large')
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            text = None
        if text is None:
            raise NativeMuseConfigMissing('invalid_encoding')
        cookie = _cookie_header(text)
        if cookie is None:
            raise NativeMuseConfigMissing('invalid_format')
        return NativeAuth(cookies=cookie, node_id=self._node_id, vm_id=self._vm_id)
