from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.canvas import (
    CanvasStore,
    InMemoryCanvasStore,
    PostgresCanvasStore,
)
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


class _RejectIndividualHydrationReads:
    """Guard the canonical seam against regressing to three getter calls."""

    async def get_canvas(self, *_args, **_kwargs):
        raise AssertionError("hydration must not call get_canvas")

    async def get_current_revision(self, *_args, **_kwargs):
        raise AssertionError("hydration must not call get_current_revision")

    async def get_layout(self, *_args, **_kwargs):
        raise AssertionError("hydration must not call get_layout")


class _GuardedInMemoryCanvasStore(_RejectIndividualHydrationReads, InMemoryCanvasStore):
    pass


class _GuardedFakePostgresCanvasStore(_RejectIndividualHydrationReads, PostgresCanvasStore):
    pass


def test_canvas_store_hydration_is_the_canonical_base_interface() -> None:
    assert InMemoryCanvasStore.get_hydration is CanvasStore.get_hydration
    assert callable(PostgresCanvasStore.get_hydration)


def test_inmemory_and_fake_postgres_hydration_do_not_use_individual_getters() -> None:
    async def scenario() -> None:
        scope = _scope()
        for store in (
            _GuardedInMemoryCanvasStore(),
            _GuardedFakePostgresCanvasStore(None),
        ):
            document = await store.create_canvas(scope, title="Canonical hydration")
            hydrated_document, hydrated_revision, hydrated_layout = await store.get_hydration(
                scope,
                document.canvas_id,
            )
            assert hydrated_document.current_revision_id == hydrated_revision.revision_id
            assert hydrated_document.current_revision_checksum == hydrated_revision.checksum
            assert hydrated_layout.canvas_id == document.canvas_id
            assert hydrated_layout.revision == 1

    asyncio.run(scenario())


def test_canvas_api_routes_plain_inmemory_store_through_hydration_seam() -> None:
    scope = _scope()
    store = _GuardedInMemoryCanvasStore()
    with TestClient(create_app(scope=scope, canvas_store=store)) as client:
        created = client.post("/api/v1/canvases", json={"title": "API hydration"})
        assert created.status_code == 201
        canvas_id = created.json()["canvas_id"]
        detail = client.get(f"/api/v1/canvases/{canvas_id}")

    assert detail.status_code == 200
    body = detail.json()
    assert body["current_revision_id"] == body["revision"]["revision_id"]
    assert body["current_revision_checksum"] == body["revision"]["checksum"]
