from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from packages.contracts.validate import _collect_effective_route_methods


def _route(path: str, *methods: str) -> SimpleNamespace:
    return SimpleNamespace(path=path, methods=set(methods))


def _included(
    routes: list[object],
    *,
    prefix: str,
    mapping_context: bool = False,
) -> SimpleNamespace:
    include_context: object
    if mapping_context:
        include_context = {"prefix": prefix}
    else:
        include_context = SimpleNamespace(prefix=prefix)
    return SimpleNamespace(
        original_router=SimpleNamespace(routes=routes),
        include_context=include_context,
    )


def test_effective_routes_expand_nested_included_routers_and_preserve_parameters() -> None:
    leaf = _route("/items/{item_id}", "GET")
    v1 = _included([leaf], prefix="/v1", mapping_context=True)
    api = _included([v1], prefix="/api")

    mounted = _collect_effective_route_methods([api])

    assert mounted == {
        "/api/v1/items/{item_id}": {"GET"},
    }


def test_effective_routes_union_methods_and_dedupe_concrete_and_lazy_routes() -> None:
    direct = _route("/api/v1/items/{item_id}", "GET")
    lazy_get = _route("/items/{item_id}", "GET")
    lazy_post = _route("/items/{item_id}", "POST")
    included = _included([lazy_get, lazy_post], prefix="/api/v1")

    mounted = _collect_effective_route_methods([direct, included])

    assert mounted == {
        "/api/v1/items/{item_id}": {"GET", "POST"},
    }


def test_same_router_can_be_included_under_multiple_prefixes() -> None:
    shared_router = SimpleNamespace(routes=[_route("/items", "GET")])
    first = SimpleNamespace(
        original_router=shared_router,
        include_context=SimpleNamespace(prefix="/first"),
    )
    second = SimpleNamespace(
        original_router=shared_router,
        include_context=SimpleNamespace(prefix="/second"),
    )

    mounted = _collect_effective_route_methods([first, second])

    assert mounted == {
        "/first/items": {"GET"},
        "/second/items": {"GET"},
    }


def test_included_router_cycle_fails_closed() -> None:
    router = SimpleNamespace(routes=[])
    included = SimpleNamespace(
        original_router=router,
        include_context=SimpleNamespace(prefix="/cycle"),
    )
    router.routes.append(included)

    with pytest.raises(RuntimeError, match="cycle detected"):
        _collect_effective_route_methods([included])


def test_real_app_effective_routes_include_presets_and_variation_contracts() -> None:
    from apps.api import main

    mounted = _collect_effective_route_methods(main.app.routes)

    expected = {
        "/api/v1/presets": {"GET", "POST"},
        "/api/v1/variation-components": {"GET", "POST"},
        "/api/v1/variation-components/bulk": {"POST"},
        "/api/v1/variation-programs": {"GET", "POST"},
        "/api/v1/variation-prompt-schemas": {"GET", "POST"},
        "/api/v1/variation-program-previews": {"GET", "POST"},
        "/api/v1/canvases/{canvas_id}/agent/plans/{plan_id}/discard": {"POST"},
    }

    for path, methods in expected.items():
        assert path in mounted
        assert methods <= mounted[path]

    assert not any(path.startswith("/api/v1/variation-candidates") for path in mounted)
    assert not any(path.startswith("/api/v1/variation-previews") for path in mounted)


def test_production_composition_does_not_wire_v1_variation_store() -> None:
    from apps.api import main

    source = Path(main.__file__).read_text(encoding="utf-8")

    assert "variation_store" not in source
    assert "create_variation_router" not in source
    assert "create_variation_program_router" in source
