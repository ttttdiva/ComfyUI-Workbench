"""BFL key未設定でも通常worker起動を妨げず、公開statusへ秘密を返さない。"""
import pytest
from apps.worker.main import _build_image_provider_registry
from generation_studio.bfl_image_provider import BflImageProvider


@pytest.mark.parametrize('value,expected', [('', False), ('qa-key', True), ('bad key', False), ('x' * 4097, False)])
def test_bfl_worker_credential_status(value, expected):
    assert BflImageProvider(lambda: value).status is expected


def test_worker_registry_without_bfl_key(monkeypatch):
    monkeypatch.delenv('BFL_API_KEY', raising=False)
    registry, selected = _build_image_provider_registry()
    assert registry is not None
    assert selected is not None


def test_worker_registry_registers_exact_bfl_pair(monkeypatch):
    monkeypatch.setenv('BFL_API_KEY', 'qa-key')
    registry, _ = _build_image_provider_registry()
    assert registry.resolve('bfl', 'flux-3-image').status is True


def test_async_key_probe_fails_closed():
    async def resolve():
        return 'qa-key'
    assert BflImageProvider(resolve).status is False
