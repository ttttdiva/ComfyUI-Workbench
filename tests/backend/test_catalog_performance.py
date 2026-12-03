import asyncio

import pytest
from generation_studio import image_catalog
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id

from apps.api import main


def test_catalog_snapshot_resolves_model_roots_once(monkeypatch):
    calls = 0

    def roots():
        nonlocal calls
        calls += 1
        return ()

    monkeypatch.setattr(image_catalog, "configured_model_roots", roots)
    image_catalog.ImageCatalogRegistry().snapshot()
    assert calls == 1
    image_catalog.ImageCatalogRegistry().snapshot()
    assert calls == 2


@pytest.mark.parametrize("error", [OSError, ValueError, RuntimeError])
def test_catalog_sidecar_root_errors_fail_closed(monkeypatch, error):
    def roots():
        raise error("fixture")

    monkeypatch.setattr(image_catalog, "configured_model_roots", roots)
    assert image_catalog._model_sidecar_present("fixture.safetensors") is True
    assert image_catalog._model_sidecar_present("fixture.safetensors", roots=roots) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [False, True])
async def test_catalog_singleflight_and_rebuild(monkeypatch, failure):
    calls = 0
    entered = asyncio.Event()
    release = asyncio.Event()

    async def build(_state, *, scope):
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        if failure:
            raise ValueError("catalog fixture")
        return {"items": [scope.workspace_id]}

    monkeypatch.setattr(main, "_build_image_catalog", build)
    monkeypatch.setattr(main, "lora_library_snapshot", lambda **kwargs: {})
    monkeypatch.setattr(main, "with_lora_previews", lambda catalog, entries: catalog)
    app = main.create_app()
    endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/v1/image-generation/catalog")
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), role=MembershipRole.OWNER)
    state = object()
    first = asyncio.create_task(endpoint(state, None, scope))
    await entered.wait()
    second = asyncio.create_task(endpoint(state, None, scope))
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(first, second, return_exceptions=True)
    assert calls == 1
    if failure:
        assert all(isinstance(result, ValueError) and str(result) == "catalog fixture" for result in results)
    else:
        assert results == [{"items": [scope.workspace_id]}] * 2
    await asyncio.sleep(0)
    if failure:
        with pytest.raises(ValueError, match="catalog fixture"):
            await endpoint(state, None, scope)
    else:
        assert await endpoint(state, None, scope) == results[0]
    assert calls == 2

@pytest.mark.asyncio
async def test_catalog_singleflight_survives_waiter_cancellation(monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def build(_state, *, scope):
        nonlocal calls
        calls += 1
        entered.set()
        await release.wait()
        return {"items": [scope.workspace_id]}

    monkeypatch.setattr(main, "_build_image_catalog", build)
    monkeypatch.setattr(main, "lora_library_snapshot", lambda **kwargs: {})
    monkeypatch.setattr(main, "with_lora_previews", lambda catalog, entries: catalog)
    app = main.create_app()
    endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/v1/image-generation/catalog")
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), role=MembershipRole.OWNER)
    state = object()
    first = asyncio.create_task(endpoint(state, None, scope))
    await entered.wait()
    second = asyncio.create_task(endpoint(state, None, scope))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert await second == {"items": [scope.workspace_id]}
    assert calls == 1


def test_catalog_snapshot_reuses_root_error_for_fail_closed_sidecars(monkeypatch):
    calls = 0
    probes = []

    def roots():
        nonlocal calls
        calls += 1
        raise OSError("fixture")

    def recommendation(_model, _resource, *, roots):
        with pytest.raises(OSError, match="fixture"):
            list(roots)
        return None, "recommendation_sidecar_missing"

    original = image_catalog._model_sidecar_present

    def sidecar(model, *, roots):
        result = original(model, roots=roots)
        probes.append(result)
        return result

    monkeypatch.setattr(image_catalog, "configured_model_roots", roots)
    monkeypatch.setattr(image_catalog, "model_recommendation_metadata", recommendation)
    monkeypatch.setattr(image_catalog, "_model_sidecar_present", sidecar)
    image_catalog.ImageCatalogRegistry().snapshot()
    assert calls == 1
    assert probes and all(probes)


@pytest.mark.asyncio
async def test_catalog_refresh_uses_separate_inflight(monkeypatch):
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def build(_state, *, scope, refresh=False):
        calls.append(refresh)
        if not refresh:
            entered.set()
            await release.wait()
        return {"refresh": refresh}

    monkeypatch.setattr(main, "_build_image_catalog", build)
    monkeypatch.setattr(main, "lora_library_snapshot", lambda **kwargs: {})
    monkeypatch.setattr(main, "with_lora_previews", lambda catalog, entries: catalog)
    app = main.create_app()
    endpoint = next(route.endpoint for route in app.routes if getattr(route, "path", None) == "/api/v1/image-generation/catalog")
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), role=MembershipRole.OWNER)
    state = object()
    old = asyncio.create_task(endpoint(state, None, scope))
    await entered.wait()
    assert await endpoint(state, None, scope, True) == {"refresh": True}
    release.set()
    assert await old == {"refresh": False}
    assert calls == [False, True]


@pytest.mark.asyncio
async def test_catalog_fingerprint_and_refresh_control_fetch(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import httpx
    from generation_studio.comfy import HttpComfyAdapter

    calls = 0

    async def handler(request):
        nonlocal calls
        if request.url.path == "/object_info":
            calls += 1
            return httpx.Response(200, request=request, json={})
        return httpx.Response(404, request=request)

    monkeypatch.setattr(main, "configured_lora_roots", lambda: (tmp_path,))
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(handler)) as client:
        state = SimpleNamespace(adapter=HttpComfyAdapter("http://127.0.0.1:8188", client=client))
        await main._refresh_lora_capabilities(state)
        await state.adapter.capabilities()
        await main._refresh_lora_capabilities(state)
        await state.adapter.capabilities()
        assert calls == 1
        (tmp_path / "new.safetensors").touch()
        await main._refresh_lora_capabilities(state)
        await state.adapter.capabilities()
        assert calls == 2
        await main._refresh_lora_capabilities(state, refresh=True)
        await state.adapter.capabilities()
        assert calls == 3
