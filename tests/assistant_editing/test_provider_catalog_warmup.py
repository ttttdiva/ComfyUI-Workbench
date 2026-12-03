"""Assistant の provider 選択前に DeepInfra catalog を温める（実環境 2026-11-04）。"""

import asyncio
from types import SimpleNamespace

from generation_studio.assistant_editing import PromptStoreAssistantPatchGenerator


class _Catalog:
    def __init__(self, snapshot=None, fail=False):
        self.snapshot = snapshot
        self.fail = fail
        self.calls = 0

    def peek(self):
        return self.snapshot

    async def get(self, *, refresh=False):
        self.calls += 1
        if self.fail:
            raise RuntimeError("catalog fetch failed")
        self.snapshot = object()
        return self.snapshot


def _service(catalog, auto_fetch=True):
    service = PromptStoreAssistantPatchGenerator.__new__(PromptStoreAssistantPatchGenerator)
    service.prompt_store = SimpleNamespace(providers=SimpleNamespace(deepinfra_catalog=catalog, deepinfra_catalog_auto_fetch=auto_fetch))
    return service


def test_warmup_fetches_once_when_catalog_is_empty() -> None:
    catalog = _Catalog()
    service = _service(catalog)
    asyncio.run(service._warm_provider_catalog())
    asyncio.run(service._warm_provider_catalog())
    assert catalog.calls == 1


def test_warmup_skips_when_snapshot_exists_or_auto_fetch_disabled() -> None:
    present = _Catalog(snapshot=object())
    asyncio.run(_service(present)._warm_provider_catalog())
    assert present.calls == 0
    disabled = _Catalog()
    asyncio.run(_service(disabled, auto_fetch=False)._warm_provider_catalog())
    assert disabled.calls == 0


def test_warmup_failure_is_left_to_provider_selection() -> None:
    failing = _Catalog(fail=True)
    asyncio.run(_service(failing)._warm_provider_catalog())
    assert failing.calls == 1
