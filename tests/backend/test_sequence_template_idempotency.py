from __future__ import annotations

import asyncio
import copy
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.sequence_routes import create_sequence_router
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.sequence import InMemorySequenceStore, SequenceConflict, SequenceService, SequenceTemplate
from generation_studio.sequence_postgres import PostgresSequenceService


class SelectionRegistry:
    def resolve(self, selection_id: str):
        return {
            "image_model_selection_id": selection_id,
            "executor_kind": "fake",
            "provider_id": "fake",
            "provider_model_id": "fake-model",
            "settings": {},
        }


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_sequence_00000001",
        session_id="ses_sequence_00000001",
        workspace_id="wsp_sequence_00000001",
        project_id="prj_sequence_00000001",
        role=MembershipRole.OWNER,
    )


def _canvas_row(canvas_id: str, kind: str, payload: dict) -> tuple[object, object]:
    canvas = SimpleNamespace(id=canvas_id, updated_at=datetime.now(timezone.utc))
    revision = SimpleNamespace(
        id=f"cvr_{canvas_id}",
        revision=1,
        graph_json={"nodes": [{"payload": {kind: copy.deepcopy(payload)}}]},
    )
    return canvas, revision


def test_keyed_template_save_and_instantiate_replay_exact_results_and_conflict() -> None:
    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=SelectionRegistry())
    source = service.create({"id": "seq_template_source", "title": "Source", "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_template_source", "title": "Scene"}]})

    template = service.save_as_template(source.id, "Reusable", operation_idempotency_key="save-template-01")
    replay_template = service.save_as_template(source.id, "Reusable", operation_idempotency_key="save-template-01")
    assert replay_template == template
    assert len(service.list_templates()) == 1
    with pytest.raises(SequenceConflict, match="different content"):
        service.save_as_template(source.id, "Changed", operation_idempotency_key="save-template-01")

    instance = service.instantiate_template(template.id, variables={}, operation_idempotency_key="instantiate-template-01")
    replay_instance = service.instantiate_template(template.id, variables={}, operation_idempotency_key="instantiate-template-01")
    assert replay_instance == instance
    assert replay_instance.items[0].item_id == instance.items[0].item_id
    with pytest.raises(SequenceConflict, match="different content"):
        service.instantiate_template(template.id, title="Changed", operation_idempotency_key="instantiate-template-01")

    other_source = service.create({"id": "seq_template_other", "title": "Other", "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_template_other", "title": "Scene"}]})
    with pytest.raises(SequenceConflict, match="different content"):
        service.save_as_template(other_source.id, "Other template", operation_idempotency_key="save-template-01")

    other_template = service.save_as_template(other_source.id, "Other template", operation_idempotency_key="save-template-02")
    with pytest.raises(SequenceConflict, match="different content"):
        service.instantiate_template(other_template.id, operation_idempotency_key="instantiate-template-01")


def test_template_routes_forward_keys_and_map_changed_body_to_409() -> None:
    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=SelectionRegistry())
    app = FastAPI()
    app.include_router(create_sequence_router(service))
    client = TestClient(app)
    created = client.post(
        "/api/v1/sequences",
        json={"id": "seq_template_route", "title": "Route", "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_template_route", "title": "Scene"}]},
    )
    assert created.status_code == 201
    sequence_id = created.json()["id"]

    saved = client.post(
        f"/api/v1/sequences/{sequence_id}/template",
        json={"name": "Route template", "operation_idempotency_key": "route-save-template-01"},
    )
    assert saved.status_code == 201
    replay = client.post(
        f"/api/v1/sequences/{sequence_id}/template",
        json={"name": "Route template", "operation_idempotency_key": "route-save-template-01"},
    )
    assert replay.status_code == 201
    assert replay.json() == saved.json()
    conflict = client.post(
        f"/api/v1/sequences/{sequence_id}/template",
        json={"name": "Changed", "operation_idempotency_key": "route-save-template-01"},
    )
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "idempotency_conflict"

    template_id = saved.json()["id"]
    instantiated = client.post(
        f"/api/v1/sequence-templates/{template_id}/instantiate",
        json={"operation_idempotency_key": "route-instantiate-template-01"},
    )
    assert instantiated.status_code == 201
    replay_instance = client.post(
        f"/api/v1/sequence-templates/{template_id}/instantiate",
        json={"operation_idempotency_key": "route-instantiate-template-01"},
    )
    assert replay_instance.status_code == 201
    assert replay_instance.json() == instantiated.json()
    changed_instance = client.post(
        f"/api/v1/sequence-templates/{template_id}/instantiate",
        json={"title": "Changed", "operation_idempotency_key": "route-instantiate-template-01"},
    )
    assert changed_instance.status_code == 409
    assert changed_instance.json()["detail"]["code"] == "idempotency_conflict"


def test_postgres_template_receipts_replay_after_restart_without_duplicate_canvas_rows() -> None:
    async def scenario() -> None:
        scope = _scope()
        rows: list[tuple[object, object]] = []

        def make_view() -> PostgresSequenceService:
            view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(scope)

            async def scoped_rows(_scope: ScopeContext):
                assert _scope == scope
                return rows

            async def persist(_scope, kind, marker_id, title, payload, existing=None, **kwargs):
                del marker_id, title, existing
                stored = copy.deepcopy(payload)
                if kwargs.get("creation_receipt") is not None:
                    stored["_sequence_creation_receipt"] = dict(kwargs["creation_receipt"])
                rows.append(_canvas_row(f"cvs_{len(rows)}", kind, stored))

            view._rows = scoped_rows  # type: ignore[method-assign]
            view._persist = persist  # type: ignore[method-assign]
            return view

        first = make_view()
        source = first._service.create({"id": "seq_template_pg_source", "title": "Source", "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_template_pg_source", "title": "Scene"}]})
        rows.append(_canvas_row("cvs_source", "generation_sequence", source.model_dump(mode="json")))
        template = await first.save_as_template(source.id, "PG template", operation_idempotency_key="pg-save-template-01")
        instance = await first.instantiate_template(template.id, operation_idempotency_key="pg-instantiate-template-01")
        row_count = len(rows)

        restarted = make_view()
        replay_template = await restarted.save_as_template(source.id, "PG template", operation_idempotency_key="pg-save-template-01")
        replay_instance = await restarted.instantiate_template(template.id, operation_idempotency_key="pg-instantiate-template-01")
        assert replay_template == template
        assert replay_instance == instance
        assert len(rows) == row_count
        with pytest.raises(SequenceConflict, match="different content"):
            await restarted.save_as_template(source.id, "Changed", operation_idempotency_key="pg-save-template-01")
        with pytest.raises(SequenceConflict, match="different content"):
            await restarted.instantiate_template(template.id, title="Changed", operation_idempotency_key="pg-instantiate-template-01")

    asyncio.run(scenario())


def test_postgres_template_instantiate_key_is_scope_global_across_templates() -> None:
    async def scenario() -> None:
        scope = _scope()
        rows: list[tuple[object, object]] = []

        template_a = SequenceTemplate(id="sqt_template_a", name="A", image_model_selection_id="ims_fake", items=(
            {"item_id": "sqi_template_a", "ordinal": 1, "title": "A"},
        ))
        template_b = SequenceTemplate(id="sqt_template_b", name="B", image_model_selection_id="ims_fake", items=(
            {"item_id": "sqi_template_b", "ordinal": 1, "title": "B"},
        ))
        rows.extend([
            _canvas_row("cvs_template_a", "generation_sequence_template", template_a.model_dump(mode="json")),
            _canvas_row("cvs_template_b", "generation_sequence_template", template_b.model_dump(mode="json")),
        ])

        def make_view() -> PostgresSequenceService:
            view = PostgresSequenceService(lambda: None).for_scope(scope)

            async def scoped_rows(_scope: ScopeContext):
                return rows

            async def persist(_scope, kind, marker_id, title, payload, existing=None, **kwargs):
                del marker_id, title, existing
                stored = copy.deepcopy(payload)
                if kwargs.get("creation_receipt") is not None:
                    stored["_sequence_creation_receipt"] = dict(kwargs["creation_receipt"])
                rows.append(_canvas_row(f"cvs_{len(rows)}", kind, stored))

            view._rows = scoped_rows  # type: ignore[method-assign]
            view._persist = persist  # type: ignore[method-assign]
            return view

        # The same raw key is valid for a normal Sequence create because
        # create and template-instantiation use separate deterministic ID
        # namespaces/receipts.
        creator = make_view()
        await creator.create({"title": "Normal", "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_normal_scene", "title": "Scene"}]}, operation_idempotency_key="global-instantiate-01")
        first = await make_view().instantiate_template("sqt_template_a", operation_idempotency_key="global-instantiate-01")
        assert first.items[0].title == "A"
        with pytest.raises(SequenceConflict, match="different content"):
            await make_view().instantiate_template("sqt_template_b", operation_idempotency_key="global-instantiate-01")
        assert len([row for row in rows if PostgresSequenceService._marker(row[1].graph_json) and PostgresSequenceService._marker(row[1].graph_json)[0] == "generation_sequence"]) == 2

    asyncio.run(scenario())


def test_generic_reference_validation_canonicalizes_output_asset_and_rejects_unsupported_mime() -> None:
    class GenericAssetStore:
        async def get_asset(self, scope, asset_id):
            del scope
            if asset_id == "ast_reference_generic":
                return {
                    "asset_id": asset_id,
                    "workspace_id": _scope().workspace_id,
                    "project_id": _scope().project_id,
                    "checksum": "a" * 64,
                    "mime_type": "image/png",
                    "state": "ready",
                }
            return {
                "asset_id": asset_id,
                "workspace_id": _scope().workspace_id,
                "project_id": _scope().project_id,
                "checksum": "b" * 64,
                "mime_type": "application/pdf",
                "state": "ready",
            }

    class OutputStore:
        async def resolve_output_version_reference(self, scope, output_version_id):
            assert scope == _scope()
            return {"output_version_id": output_version_id, "asset_id": "ast_reference_generic", "checksum": "a" * 64}

    async def scenario() -> None:
        captured: list[dict] = []
        view = PostgresSequenceService(
            lambda: None,
            run_store=OutputStore(),
            core_store=GenericAssetStore(),
        ).for_scope(_scope())

        async def mutate(*args, **kwargs):
            captured.append(dict(args[2]))
            return "ok"

        view._mutate = mutate  # type: ignore[method-assign]
        payload = {
            "id": "seq_reference_canonical",
            "image_model_selection_id": "ims_fake",
            "items": [{
                "item_id": "sqi_reference_canonical",
                "title": "Scene",
                "overrides": {"storyboard_reference_bindings": [{"source_type": "output_version", "source_id": "outv_reference_generic"}]},
            }],
        }
        original = copy.deepcopy(payload)
        assert await view.create(payload) == "ok"
        assert payload == original
        binding = captured[0]["items"][0]["overrides"]["storyboard_reference_bindings"][0]
        assert binding["asset_id"] == "ast_reference_generic"
        assert binding["source_checksum"] == "a" * 64

        # The canonicalized payload feeds SequenceService generation so an
        # OutputVersion reference contributes its resolved asset to the Run.
        queued_assets: list[tuple[str, ...]] = []
        service = SequenceService(
            store=InMemorySequenceStore(),
            selection_resolver=SelectionRegistry(),
            run_queue_hook=lambda request: queued_assets.append(tuple(request.input_asset_ids)) or {"status": "queued"},
        )
        sequence = service.create(captured[0]["items"] and captured[0])
        service.generate_item(sequence.id, sequence.items[0].item_id)
        assert queued_assets == [("ast_reference_generic",)]

        unsupported = {
            **payload,
            "id": "seq_reference_unsupported",
            "items": [{**payload["items"][0], "overrides": {"storyboard_reference_bindings": [{"source_type": "asset", "source_id": "ast_unsupported"}]}}],
        }
        with pytest.raises(ValueError, match="MIME type is unsupported"):
            await view.create(unsupported)

    asyncio.run(scenario())


def test_postgres_persist_failure_restores_domain_cache_without_phantom_sequence() -> None:
    async def scenario() -> None:
        scope = _scope()
        view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(scope)
        view._load_scope = lambda _scope: asyncio.sleep(0)  # type: ignore[method-assign]
        view._find = lambda *_args, **_kwargs: asyncio.sleep(0, result=None)  # type: ignore[method-assign]

        async def fail_persist(*_args, **_kwargs):
            raise RuntimeError("canvas unavailable")

        view._persist = fail_persist  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="canvas unavailable"):
            await view.create({"title": "No phantom", "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_no_phantom", "title": "Scene"}]})
        assert view._service.list_sequences() == []

    asyncio.run(scenario())


def test_refresh_projection_conflict_restores_old_revision_for_followup_cas() -> None:
    async def scenario() -> None:
        scope = _scope()
        payload = {
            "id": "seq_refresh_conflict",
            "title": "Refresh",
            "image_model_selection_id": "ims_fake",
            "items": [{"item_id": "sqi_refresh_conflict", "title": "Scene"}],
            "revision": 5,
        }
        row = _canvas_row("cvs_refresh_conflict", "generation_sequence", payload)
        row[1].revision = 5
        view = PostgresSequenceService(lambda: None).for_scope(scope)
        view._rows = lambda _scope: asyncio.sleep(0, result=[row])  # type: ignore[method-assign]

        loaded = view._sequence_projection("generation_sequence", payload["id"], payload)
        refreshed = loaded.model_copy(update={"revision": 6, "title": "Worker refresh"})
        view._service.refresh_runs_async = lambda _sequence_id: asyncio.sleep(0, result=refreshed)  # type: ignore[method-assign]
        persist_calls: list[dict] = []

        async def fail_persist(*args, **kwargs):
            persist_calls.append({"args": args, "kwargs": kwargs})
            raise SequenceConflict("sequence changed; reload before saving")

        view._persist = fail_persist  # type: ignore[method-assign]
        listed = await view.list_sequences()
        assert listed[0].revision == 5
        assert view._service.get(payload["id"]).revision == 5

        with pytest.raises(SequenceConflict, match="reload"):
            await view.update(payload["id"], {"title": "Must conflict"})
        assert persist_calls[-1]["kwargs"]["expected_sequence_revision"] == 5

    asyncio.run(scenario())
