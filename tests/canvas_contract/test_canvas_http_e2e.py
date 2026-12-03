"""HTTP contract coverage for the semantic Canvas/Skill boundary."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from pydantic import ValidationError

import apps.api.main as api_main
from apps.api.main import _canvas_agent_apply_key, create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.assistant_editing import InMemoryAssistantStore
from generation_studio.canvas import (
    CanvasAction,
    CanvasActionRequest,
    CanvasActionResult,
    CanvasDocument,
    CanvasEvent,
    CanvasExecutionDispatcher,
    CanvasGraph,
    CanvasLayout,
    CanvasNode,
    CanvasRevision,
    CanvasStore,
    InMemoryCanvasStore,
    canonical_canvas_checksum,
    reconcile_canvas_bindings,
)
from generation_studio.llm import InMemoryPromptStore, PromptRequest as DurablePromptRequest
from generation_studio.sequence import InMemorySequenceStore, SequenceService
from packages.contracts.validate import _yaml_safe_load_unique


ROOT = Path(__file__).resolve().parents[2]


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


class _CanonicalCanvasFinderPromptStore(InMemoryPromptStore):
    """Injected PromptStore whose finder accepts only the internal key."""

    def __init__(self, public_key: str) -> None:
        super().__init__()
        self.public_key = public_key
        self.finder_calls: list[tuple[str, str]] = []

    async def find_canvas_agent_job_by_idempotency(
        self,
        scope: ScopeContext,
        canvas_id: str,
        idempotency_key: str,
    ):
        expected = self._canvas_job_namespace_key(canvas_id, self.public_key)
        self.finder_calls.append((canvas_id, idempotency_key))
        if idempotency_key != expected:
            raise AssertionError("Canvas Agent finder must receive the internal namespaced key")
        return await super().find_canvas_agent_job_by_idempotency(scope, canvas_id, idempotency_key)


def test_canvas_create_history_layout_and_action_cas() -> None:
    with TestClient(create_app(scope=_scope())) as client:
        created = client.post("/api/v1/canvases", json={"title": "PV Canvas", "brief": "A short brief"})
        assert created.status_code == 201
        body = created.json()
        canvas_id = body["canvas_id"]
        checksum = body["current_revision_checksum"]

        action = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": body["current_revision_id"],
                "expected_revision_checksum": checksum,
                "idempotency_key": "canvas-action-01",
                "payload": {"node": {"kind": "text", "title": "Storyboard"}},
            },
        )
        assert action.status_code == 201
        assert action.json()["revision"]["revision"] == 2

        stale = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": body["current_revision_id"],
                "expected_revision_checksum": checksum,
                "idempotency_key": "canvas-action-02",
                "payload": {"node": {"kind": "text", "title": "Stale"}},
            },
        )
        assert stale.status_code == 409

        layout = client.put(
            f"/api/v1/canvases/{canvas_id}/layout",
            json={"revision": 1, "nodes": {}, "viewport": {"x": 0, "y": 0, "zoom": 1}},
        )
        assert layout.status_code == 200
        assert client.get(f"/api/v1/canvases/{canvas_id}/revisions").status_code == 200


def test_canvas_action_requires_canonical_cas_pins_and_rejects_actor_assertions() -> None:
    with TestClient(create_app(scope=_scope())) as client:
        created = client.post("/api/v1/canvases", json={"title": "Strict action"}).json()
        canvas_id = created["canvas_id"]
        base = {
            "action_type": "add_node",
            "expected_revision_id": created["current_revision_id"],
            "expected_revision_checksum": created["current_revision_checksum"],
            "idempotency_key": "strict-action-01",
            "payload": {"node": {"kind": "text", "title": "Strict"}},
        }
        missing_id = dict(base)
        missing_id.pop("expected_revision_id")
        missing_checksum = dict(base)
        missing_checksum.pop("expected_revision_checksum")
        actor_assertion = {**base, "trigger_by": "agent", "idempotency_key": "strict-action-02"}
        assert client.post(f"/api/v1/canvases/{canvas_id}/actions", json=missing_id).status_code == 422
        assert client.post(f"/api/v1/canvases/{canvas_id}/actions", json=missing_checksum).status_code == 422
        assert client.post(f"/api/v1/canvases/{canvas_id}/actions", json=actor_assertion).status_code == 422

        stale_id = {**base, "expected_revision_id": "cvr_stale_action_1234", "idempotency_key": "strict-action-03"}
        stale_checksum = {**base, "expected_revision_checksum": "0" * 64, "idempotency_key": "strict-action-04"}
        assert client.post(f"/api/v1/canvases/{canvas_id}/actions", json=stale_id).status_code == 409
        assert client.post(f"/api/v1/canvases/{canvas_id}/actions", json=stale_checksum).status_code == 409


def test_storyboard_canvas_action_resolves_scoped_sequence_and_ignores_hints() -> None:
    sequence_store = InMemorySequenceStore()
    sequences = SequenceService(store=sequence_store)
    sequence = sequences.create(
        {
            "id": "seq_http_storyboard_001",
            "title": "HTTP Storyboard",
            "summary": "A canonical storyboard summary",
            "image_model_selection_id": "ims_fake",
            "items": [
                {
                    "item_id": "sqi_http_scene_001",
                    "ordinal": 1,
                    "title": "Arrival",
                    "description": "A quiet arrival",
                    "visual_prompt": "A cat arrives at the tower",
                }
            ],
        }
    )
    canvas_store = InMemoryCanvasStore()
    with TestClient(create_app(scope=_scope(), sequence_store=sequences, canvas_store=canvas_store)) as client:
        created = client.post("/api/v1/canvases", json={"title": "Storyboard conversion"})
        assert created.status_code == 201
        body = created.json()
        action = client.post(
            f"/api/v1/canvases/{body['canvas_id']}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": body["current_revision_id"],
                "expected_revision_checksum": body["current_revision_checksum"],
                "idempotency_key": "storyboard-http-001",
                "payload": {
                    "kind": "text",
                    "title": "Forged title",
                    "instruction": "Forged instruction",
                    "storyboard_source": {
                        "sequence_id": sequence.id,
                        "item_id": "sqi_http_scene_001",
                        "revision": sequence.revision,
                    },
                },
            },
        )
        assert action.status_code == 201
        node = action.json()["revision"]["graph"]["nodes"][0]
        assert node["kind"] == "image"
        assert node["title"] == "Arrival"
        assert node["instruction"] == "A cat arrives at the tower"
        assert node["payload"] == {
            "contract": "storyboard-scene.v1",
            "sequence_id": sequence.id,
            "revision": sequence.revision,
            "item_id": "sqi_http_scene_001",
        }

        stale = client.post(
            f"/api/v1/canvases/{body['canvas_id']}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": action.json()["revision"]["revision_id"],
                "expected_revision_checksum": action.json()["revision"]["checksum"],
                "idempotency_key": "storyboard-http-stale",
                "payload": {
                    "storyboard_source": {
                        "sequence_id": sequence.id,
                        "item_id": "sqi_http_scene_001",
                        "revision": sequence.revision + 1,
                    }
                },
            },
        )
        assert stale.status_code == 409


def test_canvas_action_replay_returns_coherent_current_hydration_after_later_revision() -> None:
    """A response-loss replay must not hydrate an old revision with a new header."""

    with TestClient(create_app(scope=_scope())) as client:
        created = client.post("/api/v1/canvases", json={"title": "Replay hydration"}).json()
        canvas_id = created["canvas_id"]
        first = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": created["current_revision_id"],
                "expected_revision_checksum": created["current_revision_checksum"],
                "idempotency_key": "canvas-replay-r1",
                "payload": {"node": {"kind": "text", "title": "R1"}},
            },
        )
        assert first.status_code == 201
        first_body = first.json()
        first_request = {
            "action_type": "add_node",
            "expected_revision_id": created["current_revision_id"],
            "expected_revision_checksum": created["current_revision_checksum"],
            "idempotency_key": "canvas-replay-r1",
            "payload": {"node": {"kind": "text", "title": "R1"}},
        }
        second = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": first_body["revision"]["revision_id"],
                "expected_revision_checksum": first_body["revision"]["checksum"],
                "idempotency_key": "canvas-replay-r2",
                "payload": {"node": {"kind": "text", "title": "R2"}},
            },
        )
        assert second.status_code == 201
        second_body = second.json()
        assert second_body["revision"]["revision"] == 3

        replay = client.post(f"/api/v1/canvases/{canvas_id}/actions", json=first_request)
        assert replay.status_code == 201
        replay_body = replay.json()
        # The durable winner receipt remains available at the top level, but
        # its historical revision is never paired with the mutable current
        # document.  The browser consumes the separate coherent hydration.
        assert replay_body["revision"]["revision_id"] == first_body["revision"]["revision_id"]
        hydration = replay_body["hydration"]
        assert hydration["canvas"]["current_revision_id"] == hydration["revision"]["revision_id"]
        assert hydration["revision"]["revision"] == 3
        assert hydration["layout"]["revision"] == 1
        assert replay_body["canvas"] == hydration["canvas"]
        assert replay_body["layout"] == hydration["layout"]
        assert replay_body["canvas"]["current_revision_id"] == hydration["revision"]["revision_id"]

        current = client.get(f"/api/v1/canvases/{canvas_id}")
        assert current.status_code == 200
        current_body = current.json()
        layout = client.get(f"/api/v1/canvases/{canvas_id}/layout")
        assert layout.status_code == 200
        assert current_body["canvas"]["current_revision_id"] == current_body["revision"]["revision_id"]
        assert current_body["layout"] == layout.json()
        assert current_body["revision"]["revision"] == 3


def test_canvas_layout_http_contract_is_full_snapshot_and_semantic_event_free() -> None:
    with TestClient(create_app(scope=_scope())) as client:
        created = client.post("/api/v1/canvases", json={"title": "Geometry Canvas"}).json()
        canvas_id = created["canvas_id"]
        added = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": created["current_revision_id"],
                "expected_revision_checksum": created["current_revision_checksum"],
                "idempotency_key": "canvas-layout-geometry-01",
                "payload": {"node": {"kind": "image", "title": "Resizable image"}},
            },
        )
        assert added.status_code == 201
        node_id = added.json()["revision"]["graph"]["nodes"][0]["node_id"]
        semantic_before = client.get(f"/api/v1/canvases/{canvas_id}/revisions").json()
        events_before = client.get(f"/api/v1/canvases/{canvas_id}/events").json()
        payload = {
            "revision": 1,
            "nodes": {node_id: {"x": 30, "y": 40, "width": 512, "height": 320}},
            "viewport": {"x": -80, "y": 24, "zoom": 1.25},
        }
        saved = client.put(f"/api/v1/canvases/{canvas_id}/layout", json=payload)
        assert saved.status_code == 200
        assert saved.json()["revision"] == 2
        assert saved.json()["nodes"][node_id] == {"x": 30.0, "y": 40.0, "width": 512.0, "height": 320.0}
        assert saved.json()["viewport"] == {"x": -80.0, "y": 24.0, "zoom": 1.25}
        assert client.get(f"/api/v1/canvases/{canvas_id}/revisions").json() == semantic_before
        assert client.get(f"/api/v1/canvases/{canvas_id}/events").json() == events_before

        replay_payload = {**payload, "revision": 2}
        replay = client.put(f"/api/v1/canvases/{canvas_id}/layout", json=replay_payload)
        assert replay.status_code == 200
        assert replay.json()["revision"] == 2
        assert replay.json()["updated_at"] == saved.json()["updated_at"]

        stale_payload = deepcopy(payload)
        stale_payload["nodes"][node_id]["width"] = 640
        stale = client.put(f"/api/v1/canvases/{canvas_id}/layout", json=stale_payload)
        assert stale.status_code == 409
        assert client.get(f"/api/v1/canvases/{canvas_id}/layout").json() == saved.json()

        invalid_payloads = (
            {"revision": 2, "nodes": {}},
            {"revision": 2, "nodes": {}, "viewport": {"x": 0, "y": 0}},
            {"revision": 2, "nodes": {node_id: {"x": 0, "y": 0, "width": 0, "height": 100}}, "viewport": {"x": 0, "y": 0, "zoom": 1}},
            {"revision": 2, "nodes": {node_id: {"x": 0, "y": 0, "width": 100001, "height": 100}}, "viewport": {"x": 0, "y": 0, "zoom": 1}},
            {"revision": 2, "nodes": {}, "viewport": {"x": 0, "y": 0, "zoom": 1}, "expected_revision_checksum": created["current_revision_checksum"]},
        )
        for invalid in invalid_payloads:
            assert client.put(f"/api/v1/canvases/{canvas_id}/layout", json=invalid).status_code == 422
        unknown = client.put(
            f"/api/v1/canvases/{canvas_id}/layout",
            json={"revision": 2, "nodes": {"cvn_unknown_geometry": {"x": 0, "y": 0}}, "viewport": {"x": 0, "y": 0, "zoom": 1}},
        )
        assert unknown.status_code == 422
        assert client.get(f"/api/v1/canvases/{canvas_id}/layout").json() == saved.json()


def test_canvas_layout_openapi_schema_accepts_only_bounded_full_snapshots() -> None:
    openapi = _yaml_safe_load_unique((ROOT / "packages/contracts/openapi.yaml").read_text(encoding="utf-8"))
    components = openapi["components"]["schemas"]
    schema = deepcopy(components["CanvasLayoutUpdateRequest"])
    schema["properties"]["nodes"]["additionalProperties"] = components["CanvasNodeLayoutRequest"]
    schema["properties"]["viewport"] = components["CanvasViewportRequest"]
    validator = Draft202012Validator(schema)
    valid = {"revision": 4, "nodes": {"cvn_geometry_12345678": {"x": 10, "y": 20, "width": 512, "height": 320}}, "viewport": {"x": -40, "y": 12, "zoom": 1.2}}
    assert list(validator.iter_errors(valid)) == []
    invalid = (
        {"revision": 4, "nodes": {}},
        {"revision": 4, "nodes": {}, "viewport": {"x": 0, "y": 0}},
        {"revision": 4, "nodes": {"client-node": {"x": 0, "y": 0}}, "viewport": {"x": 0, "y": 0, "zoom": 1}},
        {"revision": 4, "nodes": {"cvn_geometry_12345678": {"x": 0, "y": 0, "width": 0}}, "viewport": {"x": 0, "y": 0, "zoom": 1}},
    )
    assert all(list(validator.iter_errors(payload)) for payload in invalid)


def test_canvas_hydration_enriches_media_routes_without_mutating_semantic_revision() -> None:
    scope = _scope()
    checksum = "d" * 64

    async def resolve(current_scope: ScopeContext, binding):
        assert current_scope.workspace_id == scope.workspace_id
        assert binding.source_id == "ast_media_12345678"
        return {"asset_id": binding.source_id, "checksum": checksum, "mime_type": "image/png"}

    store = InMemoryCanvasStore(source_resolver=resolve)

    async def seed() -> tuple[str, str]:
        canvas = await store.create_canvas(scope, title="Media hydration")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {"action_type": "add_node", "expected_revision_checksum": current.checksum, "idempotency_key": "media-route-add-01", "payload": {"node": {"node_id": "cvn_media_12345678", "kind": "image", "title": "Key image"}}},
        )
        bound = await store.execute_action(
            scope,
            canvas.canvas_id,
            {"action_type": "bind_existing_output", "expected_revision_checksum": added.revision.checksum, "idempotency_key": "media-route-bind-01", "payload": {"node_id": "cvn_media_12345678", "binding": {"source_type": "asset", "source_id": "ast_media_12345678"}}},
        )
        return canvas.canvas_id, bound.revision.checksum

    canvas_id, semantic_checksum = asyncio.run(seed())
    with TestClient(create_app(scope=scope, canvas_store=store)) as client:
        response = client.get(f"/api/v1/canvases/{canvas_id}")
        assert response.status_code == 200
        revision = response.json()["revision"]
        binding = revision["graph"]["nodes"][0]["current_output"]
        assert binding["asset_id"] == "ast_media_12345678"
        assert binding["mime_type"] == "image/png"
        assert binding["preview_url"] == "/api/v1/assets/ast_media_12345678/content"
        assert revision["checksum"] == semantic_checksum
        action = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "update_node",
                "expected_revision_id": (asyncio.run(store.get_current_revision(scope, canvas_id))).revision_id,
                "expected_revision_checksum": semantic_checksum,
                "idempotency_key": "media-route-update-01",
                "payload": {"node_id": "cvn_media_12345678", "changes": {"instruction": "Keep the same image"}},
            },
        )
        assert action.status_code == 201
        action_binding = action.json()["hydration"]["revision"]["graph"]["nodes"][0]["current_output"]
        assert action_binding["preview_url"] == "/api/v1/assets/ast_media_12345678/content"
        semantic_checksum = action.json()["revision"]["checksum"]
    assert asyncio.run(store.get_current_revision(scope, canvas_id)).checksum == semantic_checksum


def test_canvas_detail_get_recovers_terminal_branch_after_same_run_retry() -> None:
    scope = _scope()
    source = {
        "asset_id": "ast_http_retry_source",
        "checksum": "a" * 64,
        "mime_type": "image/png",
        "media": "image",
        "state": "ready",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
    }
    output = {
        "asset_id": "ast_http_retry_output",
        "checksum": "b" * 64,
        "mime_type": "image/png",
        "media": "image",
        "state": "ready",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
    }
    run = SimpleNamespace(
        run_id="run_http_retry_same",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        status="failed",
        output_version_id=None,
        output_asset_ids=(),
    )
    output_reference = {
        "output_version_id": "outv_http_retry_same",
        "asset_id": output["asset_id"],
        "run_id": run.run_id,
        "checksum": output["checksum"],
        "mime_type": output["mime_type"],
        "media": output["media"],
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
    }

    async def resolve(_scope: ScopeContext, binding):
        return source if binding.source_type == "asset" else output_reference

    class RunStore:
        async def get_run(self, _scope: ScopeContext, run_id: str):
            return run if run_id == run.run_id else None

        async def resolve_output_version_reference(self, _scope: ScopeContext, output_version_id: str, **_kwargs):
            return output_reference if output_version_id == output_reference["output_version_id"] else None

    async def dispatch(_scope, _node, **_kwargs):
        return {"run_id": run.run_id}

    store = InMemoryCanvasStore(
        source_resolver=resolve,
        run_store=RunStore(),
        dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch),
    )

    async def seed() -> str:
        canvas = await store.create_canvas(scope, title="HTTP branch retry")
        revision = await store.get_current_revision(scope, canvas.canvas_id)

        async def apply(action_type: str, payload: dict, key: str):
            nonlocal revision
            revision = (
                await store.execute_action(
                    scope,
                    canvas.canvas_id,
                    {
                        "action_type": action_type,
                        "expected_revision_checksum": revision.checksum,
                        "idempotency_key": key,
                        "payload": payload,
                    },
                )
            ).revision

        await apply(
            "add_node",
            {"node": {"node_id": "cvn_http_retry_source", "kind": "asset", "title": "Source"}},
            "http-retry-source-add",
        )
        await apply(
            "bind_existing_output",
            {
                "node_id": "cvn_http_retry_source",
                "binding": {"source_type": "asset", "source_id": source["asset_id"], "source_checksum": source["checksum"]},
            },
            "http-retry-source-bind",
        )
        await apply(
            "add_node",
            {
                "node_id": "cvn_http_retry_child",
                "kind": "image",
                "title": "Child",
                "execution": {"kind": "image", "model_id": "ims_http_retry_model"},
                "branch_source": {"source_node_id": "cvn_http_retry_source", "operation": "variation"},
            },
            "http-retry-child-add",
        )
        await apply("generate_node", {"node_id": "cvn_http_retry_child"}, "http-retry-child-generate")
        events = await reconcile_canvas_bindings(scope, canvas_id=canvas.canvas_id, run_id=run.run_id, store=store)
        assert len(events) == 1
        return canvas.canvas_id

    canvas_id = asyncio.run(seed())
    run.status = "succeeded"
    run.output_version_id = output_reference["output_version_id"]
    run.output_asset_ids = (output["asset_id"],)

    with TestClient(create_app(scope=scope, canvas_store=store)) as client:
        response = client.get(f"/api/v1/canvases/{canvas_id}")
        assert response.status_code == 200
        node = next(item for item in response.json()["revision"]["graph"]["nodes"] if item["node_id"] == "cvn_http_retry_child")
        assert node["status"] == "ready"
        assert node["current_output"]["source_id"] == output_reference["output_version_id"]
        assert not {"branch_terminal_status", "branch_terminal_run_id", "branch_terminal_run"}.intersection(node["payload"])

        revision_id = response.json()["revision"]["revision_id"]
        repeated = client.get(f"/api/v1/canvases/{canvas_id}")
        assert repeated.status_code == 200
        assert repeated.json()["revision"]["revision_id"] == revision_id


def test_canvas_duplicate_http_contract_pins_source_and_replays_after_source_change() -> None:
    with TestClient(create_app(scope=_scope())) as client:
        created = client.post("/api/v1/canvases", json={"title": "Duplicate source"}).json()
        source_id = created["canvas_id"]
        added = client.post(
            f"/api/v1/canvases/{source_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": created["current_revision_id"],
                "expected_revision_checksum": created["current_revision_checksum"],
                "idempotency_key": "duplicate-http-add-01",
                "payload": {"node": {"kind": "image", "title": "Source node"}},
            },
        )
        assert added.status_code == 201
        current = added.json()["revision"]
        layout = client.put(
            f"/api/v1/canvases/{source_id}/layout",
            json={
                "revision": 1,
                "nodes": {current["graph"]["nodes"][0]["node_id"]: {"x": 10, "y": 20}},
                "viewport": {"x": 3, "y": -2, "zoom": 1.1},
            },
        )
        assert layout.status_code == 200
        source_layout = layout.json()
        duplicate_body = {
            "expected_revision_id": current["revision_id"],
            "expected_revision_checksum": current["checksum"],
            "expected_layout_revision": source_layout["revision"],
            "title": "HTTP duplicate",
            "idempotency_key": "duplicate-http-01",
        }
        duplicated = client.post(f"/api/v1/canvases/{source_id}/duplicate", json=duplicate_body)
        assert duplicated.status_code == 201
        target = duplicated.json()
        assert target["canvas_id"] != source_id
        assert target["title"] == "HTTP duplicate"
        assert target["status"] == "active"
        assert target["revision"]["revision"] == 1
        assert target["revision"]["parent_revision_id"] is None
        assert target["layout"]["revision"] == 1
        assert target["layout"]["viewport"] == source_layout["viewport"]
        assert target["revision"]["graph"]["nodes"][0]["node_id"] != current["graph"]["nodes"][0]["node_id"]
        assert target["layout"]["nodes"]

        # Source mutation does not invalidate replay of the duplicate winner.
        source_current = client.get(f"/api/v1/canvases/{source_id}").json()
        advanced = client.post(
            f"/api/v1/canvases/{source_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": source_current["current_revision_id"],
                "expected_revision_checksum": source_current["current_revision_checksum"],
                "idempotency_key": "duplicate-http-advance-01",
                "payload": {"node": {"kind": "text", "title": "Source changed"}},
            },
        )
        assert advanced.status_code == 201
        replay = client.post(f"/api/v1/canvases/{source_id}/duplicate", json=duplicate_body)
        assert replay.status_code == 201
        assert replay.json()["canvas_id"] == target["canvas_id"]
        changed = client.post(
            f"/api/v1/canvases/{source_id}/duplicate",
            json={**duplicate_body, "title": "Changed title"},
        )
        assert changed.status_code == 409
        stale = client.post(
            f"/api/v1/canvases/{source_id}/duplicate",
            json={**duplicate_body, "idempotency_key": "duplicate-http-stale-01"},
        )
        assert stale.status_code == 409


def test_canvas_detail_prefers_atomic_hydration_seam() -> None:
    class AtomicHydrationStore(InMemoryCanvasStore):
        def __init__(self):
            super().__init__()
            self.atomic_calls = 0

        async def get_hydration(self, scope, canvas_id):
            self.atomic_calls += 1
            return await CanvasStore.get_hydration(self, scope, canvas_id)

        async def get_canvas(self, *_args, **_kwargs):
            raise AssertionError("API detail must use atomic hydration")

        async def get_current_revision(self, *_args, **_kwargs):
            raise AssertionError("API detail must use atomic hydration")

        async def get_layout(self, *_args, **_kwargs):
            raise AssertionError("API detail must use atomic hydration")

    scope = _scope()
    store = AtomicHydrationStore()
    with TestClient(create_app(scope=scope, canvas_store=store)) as client:
        created = client.post("/api/v1/canvases", json={"title": "Atomic hydration"})
        assert created.status_code == 201
        canvas_id = created.json()["canvas_id"]
        detail = client.get(f"/api/v1/canvases/{canvas_id}")
        assert detail.status_code == 200
        body = detail.json()
        assert body["current_revision_id"] == body["revision"]["revision_id"]
        assert body["current_revision_checksum"] == body["revision"]["checksum"]
        assert store.atomic_calls == 2


def test_canvas_patch_forwards_expected_checksum_to_store_authority() -> None:
    class RecordingStore(InMemoryCanvasStore):
        def __init__(self):
            super().__init__()
            self.last_update: dict[str, object] = {}

        async def update_canvas(self, scope, canvas_id, payload=None, **kwargs):
            self.last_update = dict(payload or {})
            return await super().update_canvas(scope, canvas_id, payload, **kwargs)

    scope = _scope()
    store = RecordingStore()
    with TestClient(create_app(scope=scope, canvas_store=store)) as client:
        created = client.post("/api/v1/canvases", json={"title": "Before"}).json()
        response = client.patch(
            f"/api/v1/canvases/{created['canvas_id']}",
            json={"title": "After", "expected_revision_checksum": created["current_revision_checksum"]},
        )
        assert response.status_code == 200
        assert response.json()["title"] == "After"
        assert store.last_update["expected_revision_checksum"] == created["current_revision_checksum"]


def test_canvas_payload_rejects_secret_and_raw_path() -> None:
    with TestClient(create_app(scope=_scope())) as client:
        created = client.post("/api/v1/canvases", json={"title": "Safe Canvas"}).json()
        response = client.post(
            f"/api/v1/canvases/{created['canvas_id']}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": created["current_revision_id"],
                "expected_revision_checksum": created["current_revision_checksum"],
                "idempotency_key": "canvas-action-03",
                "payload": {"node": {"kind": "text", "title": "Unsafe", "payload": {"api_key": "secret"}}},
            },
        )
        assert response.status_code == 422


def test_canvas_http_rejects_server_owned_action_state_without_revision() -> None:
    scope = _scope()
    store = InMemoryCanvasStore()
    with TestClient(create_app(scope=scope, canvas_store=store)) as client:
        created = client.post("/api/v1/canvases", json={"title": "Authority"}).json()
        canvas_id = created["canvas_id"]
        checksum = created["current_revision_checksum"]
        revision_id = created["current_revision_id"]
        for index, node in enumerate(
            (
                {"node_id": "cvn_authority_source", "kind": "asset", "title": "Source"},
                {"node_id": "cvn_authority_target", "kind": "image", "title": "Target", "execution": {"kind": "image"}},
            )
        ):
            response = client.post(
                f"/api/v1/canvases/{canvas_id}/actions",
                json={"action_type": "add_node", "expected_revision_id": revision_id, "expected_revision_checksum": checksum, "idempotency_key": f"authority-http-add-{index}", "payload": {"node": node}},
            )
            assert response.status_code == 201
            checksum = response.json()["revision"]["checksum"]
            revision_id = response.json()["revision"]["revision_id"]

        bad = (
            ("add_node", {"node": {"kind": "image", "title": "Injected", "current_output": {"source_type": "asset", "source_id": "ast_foreign_0001"}}}),
            ("add_node", {"node": {"kind": "image", "title": "Injected", "candidates": []}}),
            ("update_node", {"node_id": "cvn_authority_target", "changes": {"current_output": {"source_type": "asset", "source_id": "ast_foreign_0001"}}}),
            ("update_node", {"node_id": "cvn_authority_target", "changes": {"status": "accepted"}}),
            ("update_node", {"node_id": "cvn_authority_target", "changes": {"stale_inputs": []}}),
            ("update_node", {"node_id": "cvn_authority_target", "changes": {"group_id": "cvg_foreign_0001"}}),
            ("connect_nodes", {"edge": {"edge_id": "cve2_authority_edge", "source_node_id": "cvn_authority_source", "target_node_id": "cvn_authority_target", "relation": "reference", "bound_source_id": "ast_foreign_0001"}}),
            ("generate_node", {"node_id": "cvn_authority_target", "run_id": "run_foreign_0001"}),
        )
        baseline = (len(store.actions), sum(map(len, store.events_by_canvas.values())))
        for index, (action_type, payload) in enumerate(bad):
            response = client.post(
                f"/api/v1/canvases/{canvas_id}/actions",
                json={"action_type": action_type, "expected_revision_id": revision_id, "expected_revision_checksum": checksum, "idempotency_key": f"authority-http-reject-{index}", "payload": payload},
            )
            assert response.status_code == 422
            assert client.get(f"/api/v1/canvases/{canvas_id}").json()["current_revision_checksum"] == checksum
            assert (len(store.actions), sum(map(len, store.events_by_canvas.values()))) == baseline


def test_skill_import_uses_progressive_disclosure_without_source_path() -> None:
    with TestClient(create_app(scope=_scope())) as client:
        imported = client.post(
            "/api/v1/skills/import",
            json={
                "skill_md": "---\nname: storyboard\ndescription: Storyboard helper\nallowed-tools:\n  - canvas_action\n---\n# Storyboard\n",
                "idempotency_key": "skill-import-01",
            },
        )
        assert imported.status_code == 201
        body = imported.json()
        assert "source" not in body["skill"]
        assert "body_text" in body["version"]
        listed = client.get("/api/v1/skills")
        assert listed.status_code == 200
        assert listed.json()[0]["name"] == "storyboard"


def test_canvas_agent_job_and_plan_survive_api_restart_and_discard_without_revision() -> None:
    """The shared Prompt/Assistant stores are the restart seam for plans."""

    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    first = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(first) as client:
        created = client.post("/api/v1/canvases", json={"title": "Durable Agent"}).json()
        canvas_id = created["canvas_id"]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "add a brief", "idempotency_key": "canvas-restart-01"},
        )
        assert job.status_code == 202
        body = job.json()
        assert body["job_id"].startswith("pgj_")
        assert body["plan_id"].startswith("cap_")

    # Rebuild the FastAPI application while retaining only the durable store
    # instances; no app.state Canvas Agent map is allowed to carry authority.
    second = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(second) as client:
        assert client.get(f"/api/v1/canvases/{canvas_id}/agent/jobs/{body['job_id']}").status_code == 200
        restored = client.get(f"/api/v1/canvases/{canvas_id}/agent/plans/{body['plan_id']}")
        assert restored.status_code == 200
        assert restored.json()["base_canvas_checksum"] == body["plan"]["base_canvas_checksum"]
        replay = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "add a brief", "idempotency_key": "canvas-restart-01"},
        )
        assert replay.status_code == 202
        assert replay.json()["job_id"] == body["job_id"]
        assert replay.json()["plan_id"] == body["plan_id"]
        assert len(assistant_store.sessions) == 1
        assert len(next(iter(assistant_store.turns.values()))) == 2
        before = client.get(f"/api/v1/canvases/{canvas_id}").json()["current_revision_id"]
        discarded = client.post(f"/api/v1/canvases/{canvas_id}/agent/plans/{body['plan_id']}/discard")
        assert discarded.status_code == 200
        assert discarded.json()["status"] == "discarded"
        after = client.get(f"/api/v1/canvases/{canvas_id}").json()["current_revision_id"]
        assert after == before
        assert client.post(
            f"/api/v1/canvases/{canvas_id}/agent/plans/{body['plan_id']}/apply",
            json={},
        ).status_code == 409


def test_canvas_agent_plan_targets_explicit_multi_selection_and_applies_only_reviewed_actions() -> None:
    """Inline Assistant plans follow the selection, never graph order."""

    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Selected Agent"}).json()
        canvas_id = canvas["canvas_id"]
        first_id = "cvn_canvas_agent_first"
        second_id = "cvn_canvas_agent_second"
        first = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": canvas["current_revision_id"],
                "expected_revision_checksum": canvas["current_revision_checksum"],
                    "idempotency_key": "canvas-select-add-1",
                "payload": {"node": {"node_id": first_id, "kind": "text", "title": "First", "instruction": "before first"}},
            },
        )
        assert first.status_code == 201
        second = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": first.json()["revision"]["revision_id"],
                "expected_revision_checksum": first.json()["revision"]["checksum"],
                    "idempotency_key": "canvas-select-add-2",
                "payload": {"node": {"node_id": second_id, "kind": "text", "title": "Second", "instruction": "before second"}},
            },
        )
        assert second.status_code == 201

        instruction = "Apply this brief to every selected node"
        selected = [second_id, first_id]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={
                "instruction": instruction,
                "selected_node_ids": selected,
                "idempotency_key": "canvas-agent-select-plan-1",
            },
        )
        assert job.status_code == 202
        body = job.json()
        actions = body["plan"]["actions"]
        assert [action["payload"]["node_id"] for action in actions] == selected
        assert [action["payload"]["changes"]["instruction"] for action in actions] == [instruction, instruction]
        assert {action["action_type"] for action in actions} == {"update_node"}
        assert not {action["action_type"] for action in actions} & {"generate_node", "regenerate_node", "run_skill", "apply_agent_plan"}

        applied = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/plans/{body['plan_id']}/apply",
            json={"expected_revision_checksum": body["plan"]["base_canvas_checksum"]},
        )
        assert applied.status_code == 202
        graph = client.get(f"/api/v1/canvases/{canvas_id}").json()["revision"]["graph"]
        by_id = {node["node_id"]: node for node in graph["nodes"]}
        assert by_id[first_id]["instruction"] == instruction
        assert by_id[second_id]["instruction"] == instruction


def test_canvas_agent_selection_rejects_unknown_or_duplicate_node_ids() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Selection validation"}).json()
        canvas_id = canvas["canvas_id"]
        unknown = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "stale selection", "selected_node_ids": ["cvn_missing_selection"], "idempotency_key": "canvas-agent-select-unknown"},
        )
        assert unknown.status_code == 409
        duplicate = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "duplicate selection", "selected_node_ids": ["cvn_missing_selection", "cvn_missing_selection"], "idempotency_key": "canvas-agent-select-duplicate"},
        )
        assert duplicate.status_code == 422
        extra = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "unknown field", "selected_node_ids": [], "not_allowed": True, "idempotency_key": "canvas-agent-select-extra"},
        )
        assert extra.status_code == 422


@pytest.mark.parametrize("field", ["instruction", "prompt"])
def test_canvas_agent_prompt_limit_matches_prompt_request_and_has_no_job_side_effect(field: str) -> None:
    """The Canvas body limit is the durable PromptRequest limit at the HTTP edge."""

    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Prompt limit"}).json()
        schema = client.get("/openapi.json").json()["components"]["schemas"]["CanvasAgentJobCreateRequest"]["properties"]
        assert schema["instruction"]["maxLength"] == 16_000
        assert schema["prompt"]["maxLength"] == 16_000

        response = client.post(
            f"/api/v1/canvases/{canvas['canvas_id']}/agent/jobs",
            json={field: "x" * 16_001, "idempotency_key": f"canvas-prompt-limit-{field}"},
        )
        assert response.status_code == 422
        # Request validation runs before the Canvas Agent service, so neither
        # a PromptJob nor any provider-facing event is allocated.
        assert prompt_store.jobs == {}
        assert prompt_store.drafts == {}
        assert prompt_store.revisions == {}
        assert prompt_store.events == []


def test_canvas_agent_prompt_request_validation_is_mapped_to_clean_422(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server-side PromptRequest mismatch cannot escape as an HTTP 500."""

    with pytest.raises(ValidationError) as captured:
        DurablePromptRequest(media="canvas", request="", idempotency_key="canvas-validation-probe")
    validation_error = captured.value

    class RejectingPromptRequest:
        # The Canvas route feature-detects this field before construction.
        model_fields: dict[str, object] = {}

        def __init__(self, **_kwargs: object) -> None:
            raise validation_error

    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Prompt validation"}).json()
        monkeypatch.setattr(api_main, "PromptRequest", RejectingPromptRequest)
        response = client.post(
            f"/api/v1/canvases/{canvas['canvas_id']}/agent/jobs",
            json={"instruction": "valid body", "idempotency_key": "canvas-validation-422"},
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "invalid_request"
        assert prompt_store.jobs == {}


def test_canvas_agent_same_public_idempotency_key_is_namespaced_per_canvas() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    public_key = "canvas-same-key-01"
    prompt_store = _CanonicalCanvasFinderPromptStore(public_key)
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        first = client.post("/api/v1/canvases", json={"title": "A"}).json()
        second = client.post("/api/v1/canvases", json={"title": "B"}).json()
        a = client.post(
            f"/api/v1/canvases/{first['canvas_id']}/agent/jobs",
            json={"instruction": "same", "idempotency_key": public_key},
        ).json()
        b = client.post(
            f"/api/v1/canvases/{second['canvas_id']}/agent/jobs",
            json={"instruction": "same", "idempotency_key": public_key},
        ).json()
        assert a["job_id"] != b["job_id"]
        assert a["plan_id"] != b["plan_id"]
        assert a["plan"]["canvas_id"] == first["canvas_id"]
        assert b["plan"]["canvas_id"] == second["canvas_id"]
        first_internal = prompt_store._canvas_job_namespace_key(first["canvas_id"], public_key)
        second_internal = prompt_store._canvas_job_namespace_key(second["canvas_id"], public_key)
        assert prompt_store.finder_calls == [
            (first["canvas_id"], first_internal),
            (first["canvas_id"], first_internal),
            (second["canvas_id"], second_internal),
            (second["canvas_id"], second_internal),
        ]


def test_canvas_agent_plan_remains_readable_after_generic_prompt_worker_completion() -> None:
    """Historical PromptRevision is used when a worker advances job.draft_id."""

    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        created = client.post("/api/v1/canvases", json={"title": "Worker plan"}).json()
        canvas_id = created["canvas_id"]
        body = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "worker completion", "idempotency_key": "canvas-worker-01"},
        ).json()
    # The generic PromptStore worker is allowed to finish the durable job;
    # Canvas GET must still recover the immutable typed plan from history.
    asyncio.run(prompt_store.process_next(scope, worker_id="wrk_canvas_test"))
    with TestClient(app) as client:
        assert client.get(f"/api/v1/canvases/{canvas_id}/agent/jobs/{body['job_id']}").status_code == 200
        assert client.get(f"/api/v1/canvases/{canvas_id}/agent/plans/{body['plan_id']}").status_code == 200


def test_canvas_agent_exact_create_replays_after_canvas_advance() -> None:
    """A response-loss retry uses the historical base, not the current pointer."""

    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        created = client.post("/api/v1/canvases", json={"title": "Replay after advance"}).json()
        canvas_id = created["canvas_id"]
        request = {"instruction": "keep this exact plan", "idempotency_key": "canvas-replay-advance-01"}
        first = client.post(f"/api/v1/canvases/{canvas_id}/agent/jobs", json=request)
        assert first.status_code == 202
        winner = first.json()
        current = client.get(f"/api/v1/canvases/{canvas_id}").json()
        advanced = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": current["current_revision_id"],
                "expected_revision_checksum": current["current_revision_checksum"],
                "idempotency_key": "canvas-replay-advance-action-01",
                "payload": {"node": {"kind": "text", "title": "later"}},
            },
        )
        assert advanced.status_code == 201
        replay = client.post(f"/api/v1/canvases/{canvas_id}/agent/jobs", json=request)
        assert replay.status_code == 202
        assert replay.json()["job_id"] == winner["job_id"]
        assert replay.json()["plan_id"] == winner["plan_id"]
        assert replay.json()["prompt_revision_id"] == winner["prompt_revision_id"]


def test_canvas_agent_same_key_changed_body_conflicts_before_provider_probe() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        created = client.post("/api/v1/canvases", json={"title": "Changed body"}).json()
        canvas_id = created["canvas_id"]
        key = "canvas-replay-changed-01"
        first = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "original", "idempotency_key": key},
        )
        assert first.status_code == 202
        # Disable every fake capability after the winner committed.  A changed
        # body must still be a deterministic 409, not a provider 503.
        prompt_store.providers._catalog = [row.model_copy(update={"enabled": False}) for row in prompt_store.providers._catalog]
        conflict = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "mutated", "idempotency_key": key},
        )
        assert conflict.status_code == 409


def test_canvas_agent_legacy_job_get_fallback_keeps_principal_isolation() -> None:
    """Generic PromptStore.get_job fallback must not become an ACL bypass."""

    scope_a = _scope()
    scope_b = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=scope_a.workspace_id,
        project_id=scope_a.project_id,
        role=MembershipRole.EDITOR,
    )
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app_a = create_app(scope=scope_a, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app_a) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Fallback ACL"}).json()
        job = client.post(
            f"/api/v1/canvases/{canvas['canvas_id']}/agent/jobs",
            json={"instruction": "private", "idempotency_key": "fallback-acl-001"},
        ).json()

    # Simulate a legacy injected PromptStore that has only generic get_job;
    # the API fallback must enforce principal equality itself.
    prompt_store.get_canvas_agent_job = None  # type: ignore[attr-defined]
    app_b = create_app(scope=scope_b, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app_b) as client:
        response = client.get(f"/api/v1/canvases/{canvas['canvas_id']}/agent/jobs/{job['job_id']}")
        assert response.status_code == 404


def test_canvas_action_exact_replay_survives_later_semantic_mutation() -> None:
    scope = _scope()
    app = create_app(scope=scope, canvas_store=InMemoryCanvasStore())
    with TestClient(app) as client:
        created = client.post("/api/v1/canvases", json={"title": "Action replay"}).json()
        canvas_id = created["canvas_id"]
        request = {
            "action_type": "add_node",
            "expected_revision_id": created["current_revision_id"],
            "expected_revision_checksum": created["current_revision_checksum"],
            "idempotency_key": "canvas-action-replay-01",
            "payload": {"node": {"kind": "text", "title": "first"}},
        }
        first = client.post(f"/api/v1/canvases/{canvas_id}/actions", json=request)
        assert first.status_code == 201
        current = client.get(f"/api/v1/canvases/{canvas_id}").json()
        assert client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": current["current_revision_id"],
                "expected_revision_checksum": current["current_revision_checksum"],
                "idempotency_key": "canvas-action-replay-advance-01",
                "payload": {"node": {"kind": "text", "title": "second"}},
            },
        ).status_code == 201
        replay = client.post(f"/api/v1/canvases/{canvas_id}/actions", json=request)
        assert replay.status_code == 201
        assert replay.json()["revision"]["revision_id"] == first.json()["revision"]["revision_id"]


def test_canvas_action_replay_uses_only_atomic_hydration_seam() -> None:
    """A replay keeps its historical receipt and hydrates the current view once."""

    scope = _scope()
    canvas_id = opaque_id("cvs")
    base_revision_id = opaque_id("cvr")
    historical_revision_id = opaque_id("cvr")
    current_revision_id = opaque_id("cvr")
    base_node = CanvasNode(node_id=opaque_id("cvn"), kind="text", title="Base")
    historical_node = CanvasNode(node_id=opaque_id("cvn"), kind="text", title="Historical winner")
    current_node = CanvasNode(node_id=opaque_id("cvn"), kind="text", title="Later current")
    base_graph = CanvasGraph(nodes=(base_node,))
    historical_graph = CanvasGraph(nodes=(base_node, historical_node))
    current_graph = CanvasGraph(nodes=(base_node, historical_node, current_node))
    base_revision = CanvasRevision(
        revision_id=base_revision_id,
        canvas_id=canvas_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        revision=1,
        graph=base_graph,
        checksum=canonical_canvas_checksum(canvas_id, None, base_graph),
        created_by="user",
    )
    historical_revision = CanvasRevision(
        revision_id=historical_revision_id,
        canvas_id=canvas_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        revision=2,
        parent_revision_id=base_revision.revision_id,
        graph=historical_graph,
        checksum=canonical_canvas_checksum(canvas_id, base_revision.revision_id, historical_graph),
        created_by="user",
    )
    current_revision = CanvasRevision(
        revision_id=current_revision_id,
        canvas_id=canvas_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        revision=3,
        parent_revision_id=historical_revision.revision_id,
        graph=current_graph,
        checksum=canonical_canvas_checksum(canvas_id, historical_revision.revision_id, current_graph),
        created_by="user",
    )
    document = CanvasDocument(
        canvas_id=canvas_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        title="Replay seam",
        current_revision_id=current_revision.revision_id,
        current_revision_checksum=current_revision.checksum,
    )
    layout = CanvasLayout(canvas_id=canvas_id, revision=1)
    idempotency_key = "canvas-replay-hydration-01"
    winner = CanvasAction(
        canvas_id=canvas_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        actor_type="user",
        action_type="add_node",
        request={
            "action_type": "add_node",
            "expected_revision_checksum": base_revision.checksum,
            "idempotency_key": idempotency_key,
            "payload": {"node": {"kind": "text", "title": "Historical winner"}},
        },
        request_digest="a" * 64,
        base_revision_id=base_revision.revision_id,
        base_revision_checksum=base_revision.checksum,
        result_revision_id=historical_revision.revision_id,
        idempotency_key=idempotency_key,
    )
    event = CanvasEvent(
        canvas_id=canvas_id,
        action_id=winner.action_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        sequence=2,
        event_type="canvas.action.add_node",
        payload={"revision_id": historical_revision.revision_id},
    )
    result = CanvasActionResult(action=winner, revision=historical_revision, event=event)

    class ReplayHydrationStore:
        source_resolver = None

        def __init__(self) -> None:
            self.find_calls = 0
            self.execute_calls = 0
            self.hydration_calls = 0
            self.individual_getter_calls = {"get_canvas": 0, "get_current_revision": 0, "get_layout": 0}

        async def find_action_by_idempotency(self, current_scope, current_canvas_id, key, *, request_digest=None):
            self.find_calls += 1
            assert current_scope == scope
            assert current_canvas_id == canvas_id
            assert key == idempotency_key
            assert isinstance(request_digest, str) and len(request_digest) == 64
            return winner

        async def execute_action(self, current_scope, current_canvas_id, request, *, actor_type="user"):
            self.execute_calls += 1
            assert current_scope == scope
            assert current_canvas_id == canvas_id
            assert request.idempotency_key == idempotency_key
            assert request.expected_revision_checksum == base_revision.checksum
            assert actor_type == "user"
            return result

        async def get_hydration(self, current_scope, current_canvas_id):
            self.hydration_calls += 1
            assert current_scope == scope
            assert current_canvas_id == canvas_id
            return document, current_revision, layout

        async def get_canvas(self, *args, **kwargs):
            self.individual_getter_calls["get_canvas"] += 1
            raise AssertionError("replay must use get_hydration, not get_canvas")

        async def get_current_revision(self, *args, **kwargs):
            self.individual_getter_calls["get_current_revision"] += 1
            raise AssertionError("replay must use get_hydration, not get_current_revision")

        async def get_layout(self, *args, **kwargs):
            self.individual_getter_calls["get_layout"] += 1
            raise AssertionError("replay must use get_hydration, not get_layout")

    store = ReplayHydrationStore()
    request = {
        "action_type": "add_node",
        "expected_revision_id": base_revision.revision_id,
        "expected_revision_checksum": base_revision.checksum,
        "idempotency_key": idempotency_key,
        "payload": {"node": {"kind": "text", "title": "Historical winner"}},
    }
    with TestClient(create_app(scope=scope, canvas_store=store)) as client:
        response = client.post(f"/api/v1/canvases/{canvas_id}/actions", json=request)

    assert response.status_code == 201
    body = response.json()
    assert body["revision"]["revision_id"] == historical_revision.revision_id
    assert body["revision"]["revision"] == 2
    assert body["hydration"]["revision"]["revision_id"] == current_revision.revision_id
    assert body["hydration"]["revision"]["revision"] == 3
    assert body["hydration"]["canvas"]["current_revision_id"] == current_revision.revision_id
    assert body["canvas"] == body["hydration"]["canvas"]
    assert body["layout"] == body["hydration"]["layout"]
    assert store.find_calls == 1
    assert store.execute_calls == 1
    assert store.hydration_calls == 1
    assert store.individual_getter_calls == {"get_canvas": 0, "get_current_revision": 0, "get_layout": 0}


def test_canvas_action_same_key_changed_body_conflicts() -> None:
    scope = _scope()
    app = create_app(scope=scope, canvas_store=InMemoryCanvasStore())
    with TestClient(app) as client:
        created = client.post("/api/v1/canvases", json={"title": "Action conflict"}).json()
        canvas_id = created["canvas_id"]
        body = {
            "action_type": "add_node",
            "expected_revision_id": created["current_revision_id"],
            "expected_revision_checksum": created["current_revision_checksum"],
            "idempotency_key": "canvas-action-conflict-01",
            "payload": {"node": {"kind": "text", "title": "first"}},
        }
        assert client.post(f"/api/v1/canvases/{canvas_id}/actions", json=body).status_code == 201
        body["payload"]["node"]["title"] = "different"
        assert client.post(f"/api/v1/canvases/{canvas_id}/actions", json=body).status_code == 409


def test_canvas_agent_get_reconciles_committed_apply_receipt() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Receipt reconcile"}).json()
        canvas_id = canvas["canvas_id"]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "receipt", "idempotency_key": "receipt-reconcile-01"},
        ).json()
        proposal_id = job["proposal_id"]
        apply_key = _canvas_agent_apply_key(job["plan_id"], scope.principal_id)
        reserved = asyncio.run(
            assistant_store.reserve_canvas_proposal_apply(
                scope,
                proposal_id,
                apply_idempotency_key=apply_key,
            )
        )
        assert reserved.status == "applying"
        canvas_store_result = asyncio.run(
            canvas_store.execute_action(
                scope,
                canvas_id,
                CanvasActionRequest(
                    action_type="apply_agent_plan",
                    expected_revision_checksum=job["plan"]["base_canvas_checksum"],
                    idempotency_key=apply_key,
                    payload={"plan": job["plan"]},
                ),
                actor_type="agent",
            )
        )
        assert canvas_store_result.action.actor_type == "agent"
        restored = client.get(f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}")
        assert restored.status_code == 200
        assert restored.json()["proposal_status"] == "applied"
        assert assistant_store.canvas_proposals[proposal_id].applied_revision_id == canvas_store_result.revision.revision_id


def test_canvas_agent_discard_rejects_inflight_reservation() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Discard applying"}).json()
        canvas_id = canvas["canvas_id"]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "hold", "idempotency_key": "discard-applying-01"},
        ).json()
        asyncio.run(
            assistant_store.reserve_canvas_proposal_apply(
                scope,
                job["proposal_id"],
                apply_idempotency_key=_canvas_agent_apply_key(job["plan_id"], scope.principal_id),
            )
        )
        response = client.post(f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}/discard")
        assert response.status_code == 409
        assert assistant_store.canvas_proposals[job["proposal_id"]].status == "applying"


def test_canvas_agent_stale_apply_releases_reservation_without_receipt() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Stale Apply"}).json()
        canvas_id = canvas["canvas_id"]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "stale", "idempotency_key": "stale-apply-001"},
        ).json()
        current = client.get(f"/api/v1/canvases/{canvas_id}").json()
        assert client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": current["current_revision_id"],
                "expected_revision_checksum": current["current_revision_checksum"],
                "idempotency_key": "stale-apply-advance-01",
                "payload": {"node": {"kind": "text", "title": "advance"}},
            },
        ).status_code == 201
        response = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}/apply",
            json={},
        )
        assert response.status_code == 409
        assert assistant_store.canvas_proposals[job["proposal_id"]].status == "proposed"


def test_canvas_agent_unknown_apply_error_keeps_reservation_applying() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    original_execute = canvas_store.execute_action

    async def fail_unknown(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("simulated Canvas transaction outage")

    canvas_store.execute_action = fail_unknown  # type: ignore[method-assign]
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            canvas = client.post("/api/v1/canvases", json={"title": "Unknown Apply"}).json()
            canvas_id = canvas["canvas_id"]
            job = client.post(
                f"/api/v1/canvases/{canvas_id}/agent/jobs",
                json={"instruction": "unknown", "idempotency_key": "unknown-apply-001"},
            ).json()
            response = client.post(
                f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}/apply",
                json={},
            )
            assert response.status_code == 500
            assert assistant_store.canvas_proposals[job["proposal_id"]].status == "applying"
    finally:
        canvas_store.execute_action = original_execute  # type: ignore[method-assign]


def test_privileged_principal_cannot_take_over_uncommitted_apply_but_reconciles_foreign_receipt() -> None:
    scope_a = _scope()
    scope_b = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=scope_a.workspace_id,
        project_id=scope_a.project_id,
        role=MembershipRole.OWNER,
    )
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app_a = create_app(scope=scope_a, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app_a) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Cross principal apply"}).json()
        canvas_id = canvas["canvas_id"]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "cross principal", "idempotency_key": "cross-apply-001"},
        ).json()
    apply_key_a = _canvas_agent_apply_key(job["plan_id"], scope_a.principal_id)
    asyncio.run(
        assistant_store.reserve_canvas_proposal_apply(
            scope_a,
            job["proposal_id"],
            apply_idempotency_key=apply_key_a,
        )
    )
    app_b = create_app(scope=scope_b, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app_b) as client:
        takeover = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}/apply",
            json={},
        )
        assert takeover.status_code == 409
        assert assistant_store.canvas_proposals[job["proposal_id"]].status == "applying"

    # The original principal commits the action; privileged B may then use
    # the narrow cross-principal receipt seam to reconcile, but does not become
    # the action principal.
    asyncio.run(
        canvas_store.execute_action(
            scope_a,
            canvas_id,
            CanvasActionRequest(
                action_type="apply_agent_plan",
                expected_revision_checksum=job["plan"]["base_canvas_checksum"],
                idempotency_key=apply_key_a,
                payload={"plan": job["plan"]},
            ),
            actor_type="agent",
        )
    )
    with TestClient(app_b) as client:
        reconciled = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}/apply",
            json={},
        )
        assert reconciled.status_code == 202
        assert reconciled.json()["action"]["principal_id"] == scope_a.principal_id
        assert reconciled.json()["action"]["idempotency_key"] == apply_key_a
        assert assistant_store.canvas_proposals[job["proposal_id"]].status == "applied"


def test_apply_discard_fail_closed_when_receipt_reconciliation_seam_is_missing() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    canvas_store.find_canvas_agent_action_result = None  # type: ignore[attr-defined]
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Missing receipt seam"}).json()
        canvas_id = canvas["canvas_id"]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "seam", "idempotency_key": "missing-receipt-seam-01"},
        ).json()
        before = canvas["current_revision_id"]
        apply_response = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}/apply",
            json={},
        )
        assert apply_response.status_code == 503
        assert assistant_store.canvas_proposals[job["proposal_id"]].status == "proposed"
        assert client.get(f"/api/v1/canvases/{canvas_id}").json()["current_revision_id"] == before
        discard_response = client.post(f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}/discard")
        assert discard_response.status_code == 503
        assert assistant_store.canvas_proposals[job["proposal_id"]].status == "proposed"


def test_generic_canvas_action_rejects_agent_apply_bypass() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Agent action boundary"}).json()
        canvas_id = canvas["canvas_id"]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "apply only through proposal", "idempotency_key": "agent-boundary-001"},
        ).json()
        before = client.get(f"/api/v1/canvases/{canvas_id}").json()
        before_actions = len(canvas_store.actions)
        bypass = client.post(
            f"/api/v1/canvases/{canvas_id}/actions",
            json={
                "action_type": "apply_agent_plan",
                "expected_revision_id": before["current_revision_id"],
                "expected_revision_checksum": before["current_revision_checksum"],
                "idempotency_key": "agent-boundary-bypass-01",
                "payload": {"plan": job["plan"]},
            },
        )
        assert bypass.status_code == 403
        after = client.get(f"/api/v1/canvases/{canvas_id}").json()
        assert after["current_revision_id"] == before["current_revision_id"]
        assert len(canvas_store.actions) == before_actions

        for reserved_key in (
            "canvas-agent-apply:reserved-key-01",
            "canvas-agent-plan-cap_reserved-key-01",
        ):
            reserved = client.post(
                f"/api/v1/canvases/{canvas_id}/actions",
                json={
                    "action_type": "add_node",
                    "expected_revision_id": before["current_revision_id"],
                    "expected_revision_checksum": before["current_revision_checksum"],
                    "idempotency_key": reserved_key,
                    "payload": {"node": {"kind": "text", "title": "reserved"}},
                },
            )
            assert reserved.status_code == 403
        assert client.get(f"/api/v1/canvases/{canvas_id}").json()["current_revision_id"] == before["current_revision_id"]
        assert len(canvas_store.actions) == before_actions

        applied = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}/apply",
            json={},
        )
        assert applied.status_code == 202


def test_discard_reconciles_committed_agent_receipt_before_rejecting() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Committed receipt"}).json()
        canvas_id = canvas["canvas_id"]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "apply", "idempotency_key": "receipt-001"},
        ).json()
        apply_key = _canvas_agent_apply_key(job["plan_id"], scope.principal_id)
        apply_request = CanvasActionRequest(
            action_type="apply_agent_plan",
            expected_revision_checksum=job["plan"]["base_canvas_checksum"],
            idempotency_key=apply_key,
            payload={"plan": job["plan"]},
        )
        apply_result = asyncio.run(
            canvas_store.execute_action(scope, canvas_id, apply_request, actor_type="agent")
        )
        action_count = len(canvas_store.actions)
        revision_count = len(canvas_store.revisions[next(iter(canvas_store.revisions))])
        assert assistant_store.canvas_proposals[job["proposal_id"]].status == "proposed"

        discarded = client.post(f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}/discard")
        assert discarded.status_code == 409
        assert discarded.json().get("error", {}).get("code") in {"idempotency_conflict", "domain_error"}
        assert assistant_store.canvas_proposals[job["proposal_id"]].status == "applied"
        assert assistant_store.canvas_proposals[job["proposal_id"]].applied_revision_id == apply_result.revision.revision_id
        assert len(canvas_store.actions) == action_count
        assert len(canvas_store.revisions[next(iter(canvas_store.revisions))]) == revision_count

        # Subsequent reads use the reconciled durable state and do not append
        # another CanvasAction or revision.
        plan_response = client.get(f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}")
        assert plan_response.status_code == 200
        assert plan_response.json()["proposal_status"] == "applied"


def test_get_reconciles_receipt_even_when_proposal_was_already_discarded() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Discarded proposal"}).json()
        canvas_id = canvas["canvas_id"]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "discard race", "idempotency_key": "discarded-001"},
        ).json()
        asyncio.run(assistant_store.discard_canvas_proposal(scope, job["proposal_id"]))
        apply_key = _canvas_agent_apply_key(job["plan_id"], scope.principal_id)
        apply_request = CanvasActionRequest(
            action_type="apply_agent_plan",
            expected_revision_checksum=job["plan"]["base_canvas_checksum"],
            idempotency_key=apply_key,
            payload={"plan": job["plan"]},
        )
        apply_result = asyncio.run(
            canvas_store.execute_action(scope, canvas_id, apply_request, actor_type="agent")
        )
        before_actions = len(canvas_store.actions)
        restored = client.get(f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}")
        assert restored.status_code == 200
        assert restored.json()["proposal_status"] == "applied"
        assert assistant_store.canvas_proposals[job["proposal_id"]].applied_revision_id == apply_result.revision.revision_id
        assert len(canvas_store.actions) == before_actions
        blocked_discard = client.post(f"/api/v1/canvases/{canvas_id}/agent/plans/{job['plan_id']}/discard")
        assert blocked_discard.status_code == 409
        assert assistant_store.canvas_proposals[job["proposal_id"]].status == "applied"


def test_generic_public_prompt_and_assistant_surfaces_hide_canvas_without_side_effects() -> None:
    scope = _scope()
    canvas_store = InMemoryCanvasStore()
    prompt_store = InMemoryPromptStore()
    assistant_store = InMemoryAssistantStore()
    app = create_app(scope=scope, canvas_store=canvas_store, llm_store=prompt_store, assistant_store=assistant_store)
    with TestClient(app) as client:
        canvas = client.post("/api/v1/canvases", json={"title": "Public boundary"}).json()
        canvas_id = canvas["canvas_id"]
        job = client.post(
            f"/api/v1/canvases/{canvas_id}/agent/jobs",
            json={"instruction": "boundary", "idempotency_key": "public-boundary-01"},
        ).json()
        job_id = job["job_id"]
        draft_id = prompt_store.jobs[job_id].draft_id
        revision_id = next(iter(prompt_store.drafts[draft_id].revisions)).revision_id

        listed = client.get("/api/v1/prompt-generation-jobs")
        assert listed.status_code == 200 and all(item["media"] != "canvas" for item in listed.json()["items"])
        assert client.get(f"/api/v1/prompt-generation-jobs/{job_id}").status_code == 404
        assert client.post(f"/api/v1/prompt-generation-jobs/{job_id}/cancel").status_code == 404
        assert prompt_store.jobs[job_id].status == "succeeded"

        assert client.get(f"/api/v1/prompt-drafts/{draft_id}").status_code == 404
        assert client.get(f"/api/v1/prompt-history?prompt_draft_id={draft_id}").status_code == 404
        assert client.get(f"/api/v1/prompt-drafts/{draft_id}/revisions").status_code == 404
        assert client.post(
            f"/api/v1/prompt-drafts/{draft_id}/revisions",
            json={"content": {"positive": "mutate"}, "idempotency_key": "public-edit-01"},
        ).status_code == 404
        assert client.post(
            f"/api/v1/prompt-revisions/{revision_id}/reuse",
            json={"consent": {"approved": True}, "idempotency_key": "public-reuse-01"},
        ).status_code == 404

        assert client.get("/api/v1/workflow-proposals").status_code == 200
        assert client.get("/api/v1/assistant/events").status_code == 200
        events = client.get("/api/v1/assistant/events")
        assert job_id not in events.text

        assert client.get(f"/api/v1/assistant/artifacts/{draft_id}").status_code == 404
        assert client.patch(
            f"/api/v1/assistant/artifacts/{draft_id}",
            json={"label": "mutate"},
        ).status_code == 404
        assert client.post(
            f"/api/v1/assistant/artifacts/{draft_id}/save",
            json={
                "prompt": "mutate",
                "expected_revision_id": revision_id,
                "expected_revision_checksum": "a" * 64,
                "idempotency_key": "public-save-01",
            },
        ).status_code == 404
        assert client.post(
            f"/api/v1/assistant/artifacts/{canvas_id}/start-over",
            json={
                "canonical_prompt": {"positive": "mutate"},
                "expected_revision_id": canvas["current_revision_id"],
                "expected_revision_checksum": "a" * 64,
                "idempotency_key": "public-start-over-01",
            },
        ).status_code == 404
        assert client.post(
            f"/api/v1/assistant/artifacts/{draft_id}/start-over",
            json={
                "canonical_prompt": {"positive": "mutate"},
                "expected_revision_id": revision_id,
                "expected_revision_checksum": "a" * 64,
                "idempotency_key": "public-start-over-02",
            },
        ).status_code == 404
