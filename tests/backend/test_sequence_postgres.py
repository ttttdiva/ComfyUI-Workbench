from __future__ import annotations

import asyncio
import copy
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from generation_studio.domain import (
    MembershipRole,
    ScopeContext,
    ScopeViolation,
    body_digest,
)
from generation_studio.sequence import SequenceConflict, SequenceError, normalize_sequence
from generation_studio.sequence_postgres import PostgresSequenceService, _SequenceCreateReplay, _canvas_payload


def test_canvas_payload_preserves_only_typed_frozen_planning_provider():
    from generation_studio.storyboard_planner import StoryboardPlannerRequest

    request = StoryboardPlannerRequest(
        storyboard_id="seq_synthetic", base_revision=7, scene_count=1,
        provider_id="provider_synthetic", model_id="model_synthetic",
        operation_idempotency_key="synthetic-operation",
    ).model_dump(mode="json")
    payload = {
        "id": "seq_synthetic",
        "provenance": {
            "storyboard_automation": {"planning": {"request": request}},
            "other": {"provider_id": "discard", "provider_model_id": "discard",
                      "workflow": {"nodes": []}, "path": "discard", "url": "discard"},
            "nested": {"storyboard_automation": {"planning": {"request": request}}},
        },
    }
    safe = _canvas_payload(payload, kind="generation_sequence")
    graph = json.loads(json.dumps({"nodes": [{"payload": {"generation_sequence": safe}}]}))
    marker = PostgresSequenceService._marker(graph)
    assert marker is not None
    loaded = marker[2]["provenance"]
    frozen = loaded["storyboard_automation"]["planning"]["request"]
    assert frozen == request
    assert (frozen["provider_id"], frozen["model_id"], frozen["operation_idempotency_key"], frozen["base_revision"]) == (
        "provider_synthetic", "model_synthetic", "synthetic-operation", 7,
    )
    assert loaded["other"] == {}
    assert "provider_id" not in loaded["nested"]["storyboard_automation"]["planning"]["request"]
    invalid = copy.deepcopy(payload)
    invalid["provenance"]["storyboard_automation"]["planning"]["request"]["workflow"] = {}
    assert "provider_id" not in _canvas_payload(invalid, kind="generation_sequence")["provenance"]["storyboard_automation"]["planning"]["request"]
    assert "provider_id" not in _canvas_payload(payload, kind="generation_sequence_template")["provenance"]["storyboard_automation"]["planning"]["request"]


def test_compiler_pending_state_roundtrips_without_a_frozen_request():
    from generation_studio.storyboard_automation import StoryboardAutomationService, _config_payload
    from generation_studio.storyboard_planner import StoryboardPlannerRequest
    from tests.backend.test_storyboard_automation_compiler import _request

    request = _request().model_copy(update={"planner_provider_id": "provider_fixture", "planner_model_id": "model_fixture"})
    frozen = StoryboardPlannerRequest(storyboard_id=request.sequence_id, base_revision=1, scene_count=1, provider_id="provider_fixture", model_id="model_fixture", operation_idempotency_key="fixture-operation").model_dump(mode="json")
    compilation = {"status": "pending", "job_ids": ["pgj_one", "pgj_two", "pgj_three"]}
    state = {"sequence_id": request.sequence_id, "operation_idempotency_key": request.operation_idempotency_key, "config": _config_payload(request), "planning": {"status": "applied", "request": frozen, "deadline": "2030-01-01T00:00:00+00:00"}, "prompt_compilation": compilation}
    payload = {"id": request.sequence_id, "provenance": {"storyboard_automation": state}}
    safe = _canvas_payload(payload, kind="generation_sequence")
    marker = PostgresSequenceService._marker(json.loads(json.dumps({"nodes": [{"payload": {"generation_sequence": safe}}]})))
    loaded = marker[2]["provenance"]["storyboard_automation"]
    assert loaded["prompt_compilation"] == compilation
    assert "request" not in loaded["prompt_compilation"]
    assert StoryboardPlannerRequest.model_validate(loaded["planning"]["request"]) == StoryboardPlannerRequest.model_validate(frozen)
    restored = StoryboardAutomationService._state_request(loaded)
    assert (restored.planner_provider_id, restored.planner_model_id) == ("provider_fixture", "model_fixture")


class SelectionRegistry:
    def resolve(self, selection_id: str):
        return {
            "image_model_selection_id": selection_id,
            "engine_id": "ien_fake",
            "family_id": "ifm_fake",
            "model_id": "imd_fake",
            "executor_kind": "remote_image",
            "provider_id": "novelai",
            "provider_model_id": "nai-v5",
            "external_model_id": "nai-diffusion-4-5",
            "settings": {"steps": 8},
        }


class UnavailableSelectionRegistry:
    def resolve(self, selection_id: str):
        raise ValueError(f"selection {selection_id} is unavailable in the stale startup catalog")


class AsyncRunStore:
    def __init__(self) -> None:
        self.rows: dict[str, tuple[str, str]] = {}
        self.loops: list[asyncio.AbstractEventLoop] = []
        self.payloads: list[dict] = []
        self.requests: dict[str, dict] = {}

    async def create_run(self, scope, payload, *, idempotency_key, enqueue=True):
        del scope, enqueue
        self.loops.append(asyncio.get_running_loop())
        body = dict(payload)
        assert "run_id" not in body
        self.payloads.append(body)
        digest = body_digest(body)
        existing = self.rows.get(idempotency_key)
        if existing is not None:
            assert existing[0] == digest
            run_id = existing[1]
            return SimpleNamespace(run=SimpleNamespace(run_id=run_id, status="queued"))
        run_id = "run_canonical_sequence"
        self.rows[idempotency_key] = (digest, run_id)
        self.requests[idempotency_key] = body
        return SimpleNamespace(run=SimpleNamespace(run_id=run_id, status="queued"))

    async def get_run(self, scope, run_id):
        key = next(key for key, row in self.rows.items() if row[1] == run_id)
        return await self.get_run_by_idempotency(scope, key)

    async def get_run_by_idempotency(self, scope, idempotency_key):
        del scope
        row = self.rows.get(idempotency_key)
        if row is None:
            return None
        return SimpleNamespace(
            run_id=row[1],
            status="queued",
            request_digest=row[0],
            request_json=self.requests[idempotency_key],
            output_version_ids=("outv_canonical",),
        )


class RegenerateRunStore:
    def __init__(self) -> None:
        self.rows: dict[str, SimpleNamespace] = {}
        self.create_calls = 0

    async def create_run(self, scope, payload, *, idempotency_key, enqueue=True):
        del scope, enqueue
        self.create_calls += 1
        run_id = f"run_r{self.create_calls}"
        row = SimpleNamespace(
            run_id=run_id,
            status="queued",
            request_digest=body_digest(payload),
            request_json=dict(payload),
            output_version_id=f"outv_r{self.create_calls}",
        )
        self.rows[idempotency_key] = row
        return SimpleNamespace(run=row)

    async def get_run(self, scope, run_id):
        return next(row for row in self.rows.values() if row.run_id == run_id)

    async def get_run_by_idempotency(self, scope, idempotency_key):
        del scope
        return self.rows.get(idempotency_key)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_sequence_00000001",
        session_id="ses_sequence_00000001",
        workspace_id="wsp_sequence_00000001",
        project_id="prj_sequence_00000001",
        role=MembershipRole.OWNER,
    )


def _canvas_row(canvas_id: str, kind: str, payload: dict, *, updated_at: str, revision: int = 1):
    canvas = SimpleNamespace(id=canvas_id, updated_at=datetime.fromisoformat(updated_at).replace(tzinfo=timezone.utc))
    stored = copy.deepcopy(payload)
    return canvas, SimpleNamespace(
        id=f"cvr_{canvas_id}_{revision}",
        revision=revision,
        graph_json={"nodes": [{"payload": {kind: stored}}]},
    )


def _legacy_scenario(*, marker_id: str = "scn_legacy_projection", title: str = "Legacy scenario") -> dict:
    return {
        "id": marker_id,
        "title": title,
        "summary": "legacy summary",
        "image_model_selection_id": "ims_fake_sequence",
        "status": "completed",
        "created_at": "2026-08-20T10:00:00+00:00",
        "updated_at": "2026-08-21T10:00:00+00:00",
        "scenes": [{
            "scene_id": "old-scene-1",
            "ordinal": 1,
            "story": {
                "ordinal": 1,
                "title": "Opening",
                "description": "legacy description",
                "visual_prompt": "legacy prompt",
                "negative_prompt": "",
                "speaker": "Aoi",
                "dialogue": "hello",
                "placement": "bottom",
            },
            "runs": [{
                "run_id": "run_legacy_lineage",
                "scene_id": "old-scene-1",
                "scene_ordinal": 1,
                "status": "succeeded",
                "request": {
                    "run_id": "run_legacy_lineage",
                    "scenario_id": marker_id,
                    "scene_id": "old-scene-1",
                    "scene_ordinal": 1,
                    "image_model_selection_id": "ims_fake_sequence",
                    "selection": {
                        "image_model_selection_id": "ims_fake_sequence",
                        "engine_id": "ien_fake",
                        "family_id": "ifm_fake",
                        "model_id": "imd_fake",
                        "executor_kind": "fake",
                        "settings": {},
                    },
                    "executor_kind": "fake",
                    "prompt": "legacy prompt",
                    "idempotency_key": f"legacy-{marker_id}",
                },
                "outputs": [{
                    "output_version_id": "outv_legacy_lineage",
                    "run_id": "run_legacy_lineage",
                    "asset_id": "ast_legacy_lineage",
                }],
            }],
        }],
    }


def _legacy_situation(*, marker_id: str = "sit_legacy_projection", title: str = "Legacy situation") -> dict:
    return {
        "id": marker_id,
        "title": title,
        "summary": "situation summary",
        "source": "user",
        "story": {
            "title": title,
            "summary": "situation summary",
            "scenes": [{
                "ordinal": 1,
                "title": "Situation scene",
                "description": "situation description",
                "visual_prompt": "situation prompt",
                "negative_prompt": "",
                "speaker": "",
                "dialogue": "hello",
                "placement": "bottom",
            }],
        },
        "revision": 1,
        "created_at": "2026-08-20T10:00:00+00:00",
        "updated_at": "2026-08-21T10:00:00+00:00",
    }


def test_postgres_sequence_run_bridge_stays_on_outer_loop_and_replays_after_canvas_restart():
    async def scenario() -> None:
        run_store = AsyncRunStore()
        initial_payload = {
            "id": "seq_restart_sequence",
            "title": "Restart",
            "image_model_selection_id": "ims_fake_sequence",
            "items": [
                {
                    "item_id": "sqi_restart_item",
                    "title": "Scene",
                    "description": "scene",
                    "visual_prompt": "scene",
                }
            ],
        }

        async def prepare(service: PostgresSequenceService, payload=initial_payload):
            view = service.for_scope(_scope())
            view._load_scope = lambda _scope: asyncio.sleep(0)  # type: ignore[method-assign]
            view._persist = lambda *args, **kwargs: asyncio.sleep(0)  # type: ignore[method-assign]
            view._find = lambda *args, **kwargs: asyncio.sleep(0, result=None)  # type: ignore[method-assign]
            view._service.create(payload)
            return view

        first = await prepare(PostgresSequenceService(lambda: None, selection_resolver=None, run_store=run_store))
        live_resolves: list[str] = []

        async def resolve_live(selection_id: str):
            live_resolves.append(selection_id)
            return SelectionRegistry().resolve(selection_id)

        first.selection_resolver_async = resolve_live
        first_result = await first.generate_item(first._service.get(initial_payload["id"]).id, initial_payload["items"][0]["item_id"], operation_idempotency_key="restart-op-001")

        second = await prepare(PostgresSequenceService(lambda: None, selection_resolver=None, run_store=run_store))
        second.selection_resolver_async = resolve_live
        second_result = await second.generate_item(second._service.get(initial_payload["id"]).id, initial_payload["items"][0]["item_id"], operation_idempotency_key="restart-op-001")

        third = await prepare(PostgresSequenceService(lambda: None, selection_resolver=None, run_store=run_store))
        third_result = await third.generate_item(third._service.get(initial_payload["id"]).id, initial_payload["items"][0]["item_id"], operation_idempotency_key="restart-op-001")
        third_replay = await third.generate_item(third._service.get(initial_payload["id"]).id, initial_payload["items"][0]["item_id"], operation_idempotency_key="restart-op-001")

        assert run_store.loops == [asyncio.get_running_loop()]
        assert live_resolves == ["ims_fake_sequence"]
        assert len(run_store.rows) == 1
        assert first_result.items[0].latest_run.run_id == "run_canonical_sequence"
        assert second_result.items[0].latest_run.run_id == "run_canonical_sequence"
        assert third_result.items[0].latest_run.run_id == "run_canonical_sequence"
        assert third_replay.items[0].latest_run.run_id == "run_canonical_sequence"
        assert third_replay.items[0].latest_run.parent_output_version_ids == ()

        changed_payload = {**initial_payload, "items": [{**initial_payload["items"][0], "visual_prompt": "changed after restart"}]}
        fourth = await prepare(PostgresSequenceService(lambda: None, selection_resolver=None, run_store=run_store), changed_payload)
        with pytest.raises(SequenceConflict, match="different content"):
            await fourth.generate_item(fourth._service.get(initial_payload["id"]).id, initial_payload["items"][0]["item_id"], operation_idempotency_key="restart-op-001")

    asyncio.run(scenario())


def test_postgres_sequence_regenerate_reconciles_r2_and_preserves_r1_parent_lineage():
    async def scenario() -> None:
        run_store = RegenerateRunStore()
        payload = {
            "id": "seq_regenerate_sequence",
            "title": "Regenerate",
            "image_model_selection_id": "ims_fake_sequence",
            "items": [{"item_id": "sqi_regenerate_item", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
        }

        async def bind(service: PostgresSequenceService):
            view = service.for_scope(_scope())
            view._load_scope = lambda _scope: asyncio.sleep(0)  # type: ignore[method-assign]
            view._persist = lambda *args, **kwargs: asyncio.sleep(0)  # type: ignore[method-assign]
            view._find = lambda *args, **kwargs: asyncio.sleep(0, result=None)  # type: ignore[method-assign]
            return view

        first = await bind(PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry(), run_store=run_store))
        sequence = first._service.create(payload)
        first_result = await first.generate_item(sequence.id, payload["items"][0]["item_id"], operation_idempotency_key="r1-operation")
        assert first_result.items[0].latest_run.outputs[0].output_version_id == "outv_r1"
        r2_committed = await first.regenerate_item(sequence.id, payload["items"][0]["item_id"], operation_idempotency_key="r2-operation")
        assert r2_committed.items[0].latest_run.run_id == "run_r2"

        # Canvas persisted only R1; R2 was committed to RunStore before the
        # simulated Canvas persist failure.
        second = await bind(PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry(), run_store=run_store))
        second._service.create(first_result.model_dump(mode="python"))
        r2 = await second.regenerate_item(sequence.id, payload["items"][0]["item_id"], operation_idempotency_key="r2-operation")
        assert r2.items[0].latest_run.run_id == "run_r2"
        assert r2.items[0].latest_run.regeneration_of_run_id == "run_r1"
        assert r2.items[0].latest_run.parent_output_version_ids == ("outv_r1",)
        assert run_store.create_calls == 2
        assert len(r2.items[0].runs) == 2

        replay = await second.regenerate_item(sequence.id, payload["items"][0]["item_id"], operation_idempotency_key="r2-operation")
        assert replay.items[0].latest_run.run_id == "run_r2"
        assert replay.items[0].latest_run.parent_output_version_ids == ("outv_r1",)
        assert run_store.create_calls == 2
        assert len(replay.items[0].runs) == 2
        assert len({run.run_id for run in replay.items[0].runs}) == 2
        assert [output.output_version_id for output in replay.items[0].outputs] == ["outv_r1", "outv_r2"]

        second.selection_resolver = SelectionRegistry()
        unrelated = await second.regenerate_item(sequence.id, payload["items"][0]["item_id"], operation_idempotency_key="r3-operation")
        assert unrelated.items[0].latest_run.run_id == "run_r3"
        replay_after_unrelated = await second.regenerate_item(sequence.id, payload["items"][0]["item_id"], operation_idempotency_key="r2-operation")
        assert len(replay_after_unrelated.items[0].runs) == 3
        assert [run.run_id for run in replay_after_unrelated.items[0].runs] == ["run_r1", "run_r2", "run_r3"]
        assert next(run for run in replay_after_unrelated.items[0].runs if run.run_id == "run_r2").parent_output_version_ids == ("outv_r1",)
        assert run_store.create_calls == 3

    asyncio.run(scenario())


def test_postgres_sequence_refresh_projects_canonical_run_completion_and_asset():
    async def scenario() -> None:
        run_store = RegenerateRunStore()
        payload = {
            "id": "seq_refresh_sequence",
            "title": "Refresh",
            "image_model_selection_id": "ims_fake_sequence",
            "items": [{"item_id": "sqi_refresh_item", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
        }
        view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry(), run_store=run_store).for_scope(_scope())
        view._load_scope = lambda _scope: asyncio.sleep(0)  # type: ignore[method-assign]
        view._persist = lambda *args, **kwargs: asyncio.sleep(0)  # type: ignore[method-assign]
        view._find = lambda *args, **kwargs: asyncio.sleep(0, result=None)  # type: ignore[method-assign]
        sequence = view._service.create(payload)
        queued = await view.generate_item(sequence.id, payload["items"][0]["item_id"], operation_idempotency_key="refresh-operation")
        assert queued.items[0].latest_run.status == "queued"

        row = next(iter(run_store.rows.values()))
        row.status = "succeeded"
        row.output_version_id = "outv_refresh"
        row.output_asset_ids = ("ast_refresh",)

        refreshed = await view._service.refresh_runs_async(sequence.id)
        run = refreshed.items[0].latest_run
        assert run.status == "succeeded"
        assert run.outputs[0].output_version_id == "outv_refresh"
        assert run.outputs[0].asset_id == "ast_refresh"
        assert refreshed.status == "completed"

        replay = await view._service.refresh_runs_async(sequence.id)
        assert replay.revision == refreshed.revision
        assert replay.items[0].latest_run == run

    asyncio.run(scenario())


def test_postgres_sequence_refresh_skips_reconcile_for_terminal_runs():
    """A finished Run is immutable; refreshing must not re-read its receipt.

    Every Storyboard GET calls ``refresh_runs_async``.  Re-reconciling runs that
    already succeeded (with outputs) or failed turns each poll into one Run
    store read per historical run.
    """

    async def scenario() -> None:
        run_store = RegenerateRunStore()
        payload = {
            "id": "seq_refresh_terminal",
            "title": "Refresh terminal",
            "image_model_selection_id": "ims_fake_sequence",
            "items": [
                {"item_id": "sqi_refresh_done", "title": "Done", "description": "scene", "visual_prompt": "scene"},
                {"item_id": "sqi_refresh_failed", "title": "Failed", "description": "scene", "visual_prompt": "scene"},
                {"item_id": "sqi_refresh_active", "title": "Active", "description": "scene", "visual_prompt": "scene"},
            ],
        }
        view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry(), run_store=run_store).for_scope(_scope())
        view._load_scope = lambda _scope: asyncio.sleep(0)  # type: ignore[method-assign]
        view._persist = lambda *args, **kwargs: asyncio.sleep(0)  # type: ignore[method-assign]
        view._find = lambda *args, **kwargs: asyncio.sleep(0, result=None)  # type: ignore[method-assign]
        sequence = view._service.create(payload)
        for item in payload["items"]:
            await view.generate_item(sequence.id, item["item_id"], operation_idempotency_key=f"refresh-{item['item_id']}")
        rows = list(run_store.rows.values())
        assert len(rows) == 3
        rows[0].status = "succeeded"
        rows[0].output_version_id = "outv_refresh_done"
        rows[0].output_asset_ids = ("ast_refresh_done",)
        rows[1].status = "failed"
        rows[2].status = "running"

        first = await view._service.refresh_runs_async(sequence.id)
        statuses = {item.item_id: item.latest_run.status for item in first.items}
        assert statuses == {"sqi_refresh_done": "succeeded", "sqi_refresh_failed": "failed", "sqi_refresh_active": "running"}

        original_hook = view._service.async_run_reconcile_hook
        seen: list[str] = []

        def counting_hook(idempotency_key: str):
            seen.append(idempotency_key)
            return original_hook(idempotency_key)

        view._service.async_run_reconcile_hook = counting_hook
        replay = await view._service.refresh_runs_async(sequence.id)
        active_key = next(item.latest_run.request.idempotency_key for item in first.items if item.item_id == "sqi_refresh_active")
        assert seen == [active_key]
        assert replay.revision == first.revision
        assert replay.items == first.items

    asyncio.run(scenario())


def test_postgres_storyboard_reference_is_resolved_before_durable_write_and_fails_closed():
    class ReferenceStore:
        async def resolve_asset_metadata(self, scope, asset_id):
            assert scope == _scope()
            assert asset_id == "ast_reference01"
            return SimpleNamespace(asset_id=asset_id, checksum="a" * 64)

    async def scenario() -> None:
        payload = {
            "id": "seq_reference_validation",
            "title": "References",
            "image_model_selection_id": "ims_fake_sequence",
            "items": [{
                "item_id": "sqi_reference_validation",
                "title": "Scene",
                "description": "scene",
                "visual_prompt": "scene",
                "overrides": {"storyboard_reference_bindings": [{
                    "source_type": "asset",
                    "source_id": "ast_reference01",
                    "source_checksum": "a" * 64,
                }]},
            }],
        }
        view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry(), run_store=ReferenceStore()).for_scope(_scope())
        calls: list[tuple] = []

        async def mutate(*args, **kwargs):
            calls.append((args, kwargs))
            return "persisted"

        view._mutate = mutate  # type: ignore[method-assign]
        assert await view.create(payload) == "persisted"
        assert len(calls) == 1

        missing = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry(), run_store=object()).for_scope(_scope())
        missing._mutate = mutate  # type: ignore[method-assign]
        with pytest.raises(ScopeViolation, match="resolver is unavailable"):
            await missing.create(payload)
        assert len(calls) == 1

        class MissingReferenceStore:
            async def resolve_asset_metadata(self, scope, asset_id):
                return None

        outside = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry(), run_store=MissingReferenceStore()).for_scope(_scope())
        outside._mutate = mutate  # type: ignore[method-assign]
        with pytest.raises(ScopeViolation, match="outside current scope"):
            await outside.create(payload)
        assert len(calls) == 1

        mismatch = {**payload, "items": [{**payload["items"][0], "overrides": {"storyboard_reference_bindings": [{
            "source_type": "asset",
            "source_id": "ast_reference01",
            "source_checksum": "b" * 64,
        }]}}]}
        with pytest.raises(ScopeViolation, match="checksum"):
            await view.update(payload["id"], mismatch)
        assert len(calls) == 1

    asyncio.run(scenario())


def test_postgres_storyboard_generic_asset_store_accepts_video_audio_and_rejects_foreign_or_missing():
    class GenericAssetStore:
        def __init__(self, rows):
            self.rows = rows
            self.calls: list[tuple[ScopeContext, str]] = []

        async def get_asset(self, scope, asset_id):
            self.calls.append((scope, asset_id))
            row = self.rows.get(asset_id)
            return dict(row) if row is not None else None

    class LegacyImageOnlyStore:
        async def resolve_asset_metadata(self, scope, asset_id):
            raise AssertionError("generic Core asset lookup should take priority")

    scope = _scope()
    checksum_by_id = {
        "ast_generic_image": "a" * 64,
        "ast_generic_video": "b" * 64,
        "ast_generic_audio": "c" * 64,
    }
    rows = {
        asset_id: {
            "asset_id": asset_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": checksum,
            "mime_type": mime_type,
            "state": "ready",
        }
        for (asset_id, checksum), mime_type in zip(
            checksum_by_id.items(),
            ("image/png", "video/mp4", "audio/mpeg"),
        )
    }
    rows["ast_generic_foreign"] = {
        **rows["ast_generic_video"],
        "asset_id": "ast_generic_foreign",
        "workspace_id": "wsp_foreign_00000001",
        "project_id": "prj_foreign_00000001",
    }
    rows["ast_generic_uploading"] = {
        **rows["ast_generic_video"],
        "asset_id": "ast_generic_uploading",
        "checksum": "d" * 64,
        "state": "uploading",
    }
    core_store = GenericAssetStore(rows)
    view = PostgresSequenceService(
        lambda: None,
        selection_resolver=SelectionRegistry(),
        run_store=LegacyImageOnlyStore(),
        core_store=core_store,
    ).for_scope(scope)
    calls: list[tuple] = []

    async def mutate(*args, **kwargs):
        calls.append((args, kwargs))
        return "persisted"

    view._mutate = mutate  # type: ignore[method-assign]

    async def scenario() -> None:
        for asset_id, checksum in checksum_by_id.items():
            payload = {
                "id": f"seq_{asset_id}",
                "title": "Generic references",
                "items": [{
                    "item_id": f"sqi_{asset_id}",
                    "title": "Scene",
                    "description": "scene",
                    "visual_prompt": "scene",
                    "overrides": {"storyboard_reference_bindings": [{
                        "source_type": "asset",
                        "source_id": asset_id,
                        "source_checksum": checksum,
                    }]},
                }],
            }
            assert await view.create(payload) == "persisted"

        assert [asset_id for _scope_value, asset_id in core_store.calls] == list(checksum_by_id)
        assert len(calls) == len(checksum_by_id)

        foreign_payload = {
            "id": "seq_generic_foreign",
            "title": "Foreign reference",
            "items": [{
                "item_id": "sqi_generic_foreign",
                "title": "Scene",
                "description": "scene",
                "visual_prompt": "scene",
                "overrides": {"storyboard_reference_bindings": [{
                    "source_type": "asset",
                    "source_id": "ast_generic_foreign",
                    "source_checksum": rows["ast_generic_foreign"]["checksum"],
                }]},
            }],
        }
        with pytest.raises(ScopeViolation, match="outside current scope"):
            await view.create(foreign_payload)

        not_ready_payload = {
            "id": "seq_generic_uploading",
            "title": "Uploading reference",
            "items": [{
                "item_id": "sqi_generic_uploading",
                "title": "Scene",
                "description": "scene",
                "visual_prompt": "scene",
                "overrides": {"storyboard_reference_bindings": [{
                    "source_type": "asset",
                    "source_id": "ast_generic_uploading",
                    "source_checksum": rows["ast_generic_uploading"]["checksum"],
                }]},
            }],
        }
        with pytest.raises(ValueError, match="not ready"):
            await view.create(not_ready_payload)

        missing_payload = {
            "id": "seq_generic_missing",
            "title": "Missing reference",
            "items": [{
                "item_id": "sqi_generic_missing",
                "title": "Scene",
                "description": "scene",
                "visual_prompt": "scene",
                "overrides": {"storyboard_reference_bindings": [{
                    "source_type": "asset",
                    "source_id": "ast_generic_missing",
                    "source_checksum": "d" * 64,
                }]},
            }],
        }
        with pytest.raises(ScopeViolation, match="outside current scope"):
            await view.create(missing_payload)
        assert len(calls) == len(checksum_by_id)

    asyncio.run(scenario())


def test_postgres_legacy_scenario_and_situation_markers_are_not_sequence_sources():
    async def scenario() -> None:
        rows = [
            _canvas_row("cvs_scenario", "generation_scenario", _legacy_scenario(), updated_at="2026-08-29T10:00:00"),
            _canvas_row("cvs_situation", "generation_situation", _legacy_situation(), updated_at="2026-08-29T11:00:00"),
            _canvas_row(
                "cvs_deleted_situation",
                "generation_situation",
                {**_legacy_situation(marker_id="sit_deleted", title="Deleted"), "source": "deleted"},
                updated_at="2026-08-29T12:00:00",
            ),
        ]
        view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(_scope())

        async def scoped_rows(scope):
            assert scope == _scope()
            return rows

        persisted: list[tuple] = []

        async def persist(*args, **kwargs):
            persisted.append((args, kwargs))

        view._rows = scoped_rows  # type: ignore[method-assign]
        view._persist = persist  # type: ignore[method-assign]

        listed = await view.list_sequences()
        assert listed == []
        assert await view.get("seq_does_not_exist") is None
        assert persisted == []
        with pytest.raises(SequenceError, match="unsupported Sequence marker"):
            view._sequence_projection("generation_scenario", "scn_legacy_projection", _legacy_scenario())

    asyncio.run(scenario())


def test_postgres_sequence_projection_selects_newest_canonical_revision():
    async def scenario() -> None:
        projected_id = "seq_canonical_projection"
        canonical_old = {
            "id": projected_id,
            "title": "Canonical old",
            "image_model_selection_id": "ims_fake_sequence",
            "items": [{
                "item_id": "sqi_canonical_old",
                "title": "Old",
                "description": "old",
                "visual_prompt": "old",
            }],
        }
        canonical_new = {
            **canonical_old,
            "title": "Canonical newest",
            "items": [{
                "item_id": "sqi_canonical_new",
                "title": "New",
                "description": "new",
                "visual_prompt": "new",
            }],
        }
        rows = [
            _canvas_row("cvs_canonical_new", "generation_sequence", canonical_new, updated_at="2026-08-30T10:00:00", revision=1),
            _canvas_row("cvs_canonical_old", "generation_sequence", canonical_old, updated_at="2026-08-29T10:00:00", revision=20),
        ]
        view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(_scope())

        async def shuffled_rows(_scope):
            return rows

        async def no_persist(*_args, **_kwargs):
            return None

        view._rows = shuffled_rows  # type: ignore[method-assign]
        view._persist = no_persist  # type: ignore[method-assign]
        selected = await view.get(projected_id)
        assert selected is not None
        assert selected.title == "Canonical newest"
        assert selected.items[0].item_id == "sqi_canonical_new"

        legacy_only = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(_scope())
        legacy_only._rows = lambda _scope: asyncio.sleep(0, result=[rows[0]])  # type: ignore[method-assign]
        assert await legacy_only.get("seq_missing_legacy") is None

    asyncio.run(scenario())


def test_postgres_legacy_storyboard_update_does_not_copy_on_write():
    async def scenario() -> None:
        legacy_payload = _legacy_scenario()
        legacy_row = _canvas_row("cvs_legacy_source", "generation_scenario", legacy_payload, updated_at="2026-08-29T10:00:00")
        legacy_graph_before = copy.deepcopy(legacy_row[1].graph_json)
        rows = [legacy_row]
        scope = _scope()
        view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(scope)
        writes: list[tuple[str, str, object]] = []

        async def scoped_rows(request_scope):
            assert request_scope == scope
            return rows

        view._rows = scoped_rows  # type: ignore[method-assign]
        assert await view.list_sequences() == []
        assert await view.get("seq_legacy_source") is None
        assert writes == []
        assert len(rows) == 1
        assert legacy_row[1].graph_json == legacy_graph_before

    asyncio.run(scenario())


def test_postgres_legacy_stale_cas_has_no_sequence_to_mutate():
    async def scenario() -> None:
        legacy_row = _canvas_row(
            "cvs_legacy_stale",
            "generation_scenario",
            _legacy_scenario(marker_id="scn_legacy_stale"),
            updated_at="2026-08-30T10:00:00",
        )
        rows = [legacy_row]
        scope = _scope()
        view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(scope)
        writes: list[tuple] = []

        async def scoped_rows(request_scope):
            assert request_scope == scope
            return rows

        async def persist(*args, **kwargs):
            writes.append((args, kwargs))

        view._rows = scoped_rows  # type: ignore[method-assign]
        view._persist = persist  # type: ignore[method-assign]
        assert await view.list_sequences() == []
        legacy_graph_before = copy.deepcopy(legacy_row[1].graph_json)

        assert writes == []
        assert len(rows) == 1
        assert rows[0][1].graph_json == legacy_graph_before
        assert view._marker(rows[0][1].graph_json) is None

    asyncio.run(scenario())


def test_postgres_sequence_create_receipt_replays_after_restart_and_conflicts_on_changed_body():
    async def scenario() -> None:
        scope = _scope()
        rows: list[tuple[object, object]] = []

        async def rows_for_scope(_scope):
            assert _scope == scope
            return rows

        async def persist(_scope, kind, marker_id, title, payload, existing=None, *, creation_receipt=None):
            assert _scope == scope
            assert kind == "generation_sequence"
            assert existing is None
            stored = dict(payload)
            if creation_receipt is not None:
                stored["_sequence_creation_receipt"] = dict(creation_receipt)
            rows.append(_canvas_row("cvs_create_receipt", kind, stored, updated_at="2026-08-30T10:00:00"))

        def make_view() -> PostgresSequenceService:
            view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(scope)
            view._rows = rows_for_scope  # type: ignore[method-assign]
            view._persist = persist  # type: ignore[method-assign]
            return view

        body = {
            "title": "Conversion",
            "image_model_selection_id": "ims_fake_sequence",
            "items": [{"item_id": "sqi_conversion_scene", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
            "operation_idempotency_key": "canvas-convert-01",
        }
        first = await make_view().create(
            {key: value for key, value in body.items() if key != "operation_idempotency_key"},
            operation_idempotency_key=body["operation_idempotency_key"],
        )
        restarted = await make_view().create(body)
        assert restarted.id == first.id
        assert restarted.items[0].item_id == first.items[0].item_id
        assert len(rows) == 1

        with pytest.raises(SequenceConflict, match="different content"):
            await make_view().create({**body, "title": "Changed"})

    asyncio.run(scenario())


def test_postgres_sequence_cross_process_fake_transaction_allows_one_same_revision_writer():
    async def scenario() -> None:
        scope = _scope()
        payload = {
            "id": "seq_cross_process_cas",
            "title": "CAS",
            "image_model_selection_id": "ims_fake_sequence",
            "items": [{"item_id": "sqi_cross_process", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
        }

        class FakeDurableTransaction:
            def __init__(self) -> None:
                self.lock = asyncio.Lock()
                self.current = None

            async def persist(self, _scope, _kind, _marker_id, _title, value, _existing=None):
                async with self.lock:
                    candidate = normalize_sequence(value)
                    if self.current is not None and candidate.revision - 1 != self.current.revision:
                        conflict = SequenceConflict("sequence changed; reload before saving")
                        setattr(conflict, "code", "sequence_revision_conflict")
                        raise conflict
                    self.current = candidate

        durable = FakeDurableTransaction()
        views: list[PostgresSequenceService] = []
        for _ in range(2):
            view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(scope)
            view._load_scope = lambda _scope: asyncio.sleep(0)  # type: ignore[method-assign]
            view._find = lambda *_args, **_kwargs: asyncio.sleep(0, result=None)  # type: ignore[method-assign]
            view._persist = durable.persist  # type: ignore[method-assign]
            view._service.create(payload)
            views.append(view)

        results = await asyncio.gather(
            *(view.update(payload["id"], {"title": "edited", "revision": 1}) for view in views),
            return_exceptions=True,
        )
        assert sum(isinstance(value, SequenceConflict) for value in results) == 1
        assert sum(not isinstance(value, BaseException) for value in results) == 1
        assert durable.current is not None and durable.current.revision == 2

    asyncio.run(scenario())


def test_postgres_generate_all_uses_initial_domain_revision_for_single_canvas_cas():
    async def scenario() -> None:
        scope = _scope()
        payload = {
            "id": "seq_generate_all_cas",
            "title": "Generate all",
            "image_model_selection_id": "ims_fake_sequence",
            "items": [
                {"item_id": f"sqi_generate_all_{index}", "title": f"Scene {index}", "description": "scene", "visual_prompt": "scene"}
                for index in range(1, 5)
            ],
        }
        view = PostgresSequenceService(
            lambda: None,
            selection_resolver=SelectionRegistry(),
            run_queue_hook=lambda request: {"run_id": f"run_{request.scene_id}", "status": "queued"},
        ).for_scope(scope)
        view._load_scope = lambda _scope: asyncio.sleep(0)  # type: ignore[method-assign]
        view._find = lambda *_args, **_kwargs: asyncio.sleep(0, result=None)  # type: ignore[method-assign]
        calls: list[dict] = []

        async def persist(*args, **kwargs):
            calls.append({"payload": args[4], **kwargs})

        view._persist = persist  # type: ignore[method-assign]
        initial = view._service.create(payload)
        result = await view.generate_all(initial.id, revision=initial.revision)
        assert result.revision == initial.revision + 4
        assert len(calls) == 1
        assert calls[0]["payload"]["revision"] == result.revision
        assert calls[0]["expected_sequence_revision"] == initial.revision

    asyncio.run(scenario())


def test_postgres_empty_scope_concurrent_idempotent_creates_replay_one_winner():
    async def scenario() -> None:
        scope = _scope()
        rows: list[tuple[object, object]] = []
        lock = asyncio.Lock()
        body = {
            "title": "Empty scope conversion",
            "image_model_selection_id": "ims_fake_sequence",
            "items": [{"item_id": "sqi_empty_scope_scene", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
            "operation_idempotency_key": "empty-scope-create-01",
        }

        async def rows_for_scope(_scope):
            assert _scope == scope
            return list(rows)

        async def persist(_scope, kind, marker_id, title, payload, existing=None, *, creation_receipt=None):
            assert existing is None
            async with lock:
                if rows:
                    marker = PostgresSequenceService._marker(rows[0][1].graph_json)
                    assert marker is not None
                    raise _SequenceCreateReplay(PostgresSequenceService._sequence_projection(marker[0], marker[1], marker[2]))
                stored = dict(payload)
                stored["_sequence_creation_receipt"] = dict(creation_receipt or {})
                rows.append(_canvas_row("cvs_empty_scope", kind, stored, updated_at="2026-08-30T10:00:00"))

        def make_view() -> PostgresSequenceService:
            view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(scope)
            view._rows = rows_for_scope  # type: ignore[method-assign]
            view._persist = persist  # type: ignore[method-assign]
            return view

        first, second = await asyncio.gather(make_view().create(body), make_view().create(body))
        assert first.id == second.id
        assert first.items[0].item_id == second.items[0].item_id
        assert len(rows) == 1

    asyncio.run(scenario())


def test_create_receipt_replay_does_not_resolve_live_inventory():
    async def scenario():
        scope = _scope()
        rows = []
        body = {'title': 'Replay', 'image_model_selection_id': 'ims_fake_sequence',
                'items': [{'item_id': 'sqi_replay_inventory', 'title': 'Scene', 'description': 'scene', 'visual_prompt': 'scene'}],
                'operation_idempotency_key': 'replay-inventory-01'}
        async def rows_for_scope(_scope):
            return list(rows)
        async def persist(_scope, kind, marker_id, title, payload, existing=None, *, creation_receipt=None):
            stored = dict(payload)
            stored['_sequence_creation_receipt'] = dict(creation_receipt)
            rows.append(_canvas_row('cvs_replay_inventory', kind, stored, updated_at='2026-08-30T10:00:00'))
        view = PostgresSequenceService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(scope)
        view._rows = rows_for_scope
        view._persist = persist
        first = await view.create(body)
        async def unavailable(_selection_id):
            raise RuntimeError('inventory offline')
        view.selection_resolver_async = unavailable
        replay = await view.create(body)
        assert replay.id == first.id
        assert len(rows) == 1
    asyncio.run(scenario())


def test_sparse_item_patch_does_not_clear_other_scene_overrides():
    async def scenario():
        from generation_studio.sequence import InMemorySequenceStore, SequenceService
        view = PostgresSequenceService(lambda: None).for_scope(_scope())
        domain = SequenceService(store=InMemorySequenceStore())
        seq = domain.create({'id': 'seq_sparse_adoption', 'title': 'Story', 'image_model_selection_id': 'ims_fake_sequence',
            'items': [{'item_id': 'sqi_sparse_one', 'title': 'One', 'visual_prompt': 'one',
                       'overrides': {'adopted_output_version_id': 'outv_adopted_123'}},
                      {'item_id': 'sqi_sparse_two', 'title': 'Two', 'visual_prompt': 'two'}]})
        payload = {'revision': seq.revision, 'items': [{'item_id': 'sqi_sparse_one'},
                   {'item_id': 'sqi_sparse_two', 'visual_prompt': 'revised'}]}
        validated = await view._validate_reference_payload(_scope(), payload)
        assert 'overrides' not in validated['items'][0]
        updated = domain.update(seq.id, validated)
        assert updated.items[0].overrides['adopted_output_version_id'] == 'outv_adopted_123'
        assert updated.items[1].visual_prompt == 'revised'
    asyncio.run(scenario())


@pytest.mark.asyncio
async def test_canvas_projected_saved_run_reuses_authored_request_without_queue():
    from generation_studio.sequence import InMemorySequenceStore, SequenceService
    from generation_studio.sequence_postgres import _canvas_payload

    class Store:
        def __init__(self):
            self.rows = {}
            self.created = 0

        async def create_run(self, scope, payload, *, idempotency_key, enqueue=True):
            self.created += 1
            row = SimpleNamespace(run_id="run_canvas_projection", status="queued", request_json=copy.deepcopy(payload))
            self.rows[row.run_id] = row
            return SimpleNamespace(run=row)

        async def get_run(self, scope, run_id):
            assert scope == _scope()
            return self.rows[run_id]

        async def get_run_by_idempotency(self, scope, key):
            return None

    class Registry(SelectionRegistry):
        def resolve(self, selection_id):
            return {**super().resolve(selection_id), "provider_id": None, "external_model_id": None, "workflow_binding": {"slot": "value"}}

    store = Store()
    adapter = PostgresSequenceService(lambda: None, run_store=store).for_scope(_scope())
    def service():
        return SequenceService(store=InMemorySequenceStore(), selection_resolver=Registry(),
            async_run_queue_hook=adapter._queue_existing_run, async_run_reconcile_hook=adapter._reconcile_existing_run)

    first = service()
    seq = first.create({"id": "seq_canvas_projection", "title": "Projection", "image_model_selection_id": "ims_fake_sequence",
        "items": [{"item_id": "sqi_canvas_projection", "title": "Scene", "visual_prompt": "authored"}]})
    queued = await first.generate_all_async(seq.id, operation_idempotency_key="projection-operation")
    projected = _canvas_payload(queued.model_dump(mode="json"))
    saved = projected["items"][0]["runs"][0]["request"]
    assert "provider_model_id" not in saved and "provider_model_id" not in saved["selection"]
    assert "workflow_binding" not in saved["selection"]
    # Provider preparation may legitimately change canonical defaults.
    store.rows["run_canvas_projection"].request_json.update(seed=0, negative_prompt="prepared")
    restarted = service()
    restarted.create(projected)
    replay = await restarted.generate_all_async(seq.id, operation_idempotency_key="projection-operation")
    assert replay.items[0].latest_run.run_id == "run_canvas_projection"
    assert replay.items[0].latest_run.request.seed is None
    assert replay.items[0].latest_run.request.negative_prompt == ""
    assert store.created == 1

    with pytest.raises(SequenceConflict):
        await restarted.generate_all_async(seq.id, operation_idempotency_key="projection-operation", seed=99)
    assert store.created == 1
    store.rows["run_canvas_projection"].request_json["scene_id"] = "sqi_other"
    with pytest.raises(SequenceConflict):
        await restarted.generate_all_async(seq.id, operation_idempotency_key="projection-operation")
    store.rows["run_canvas_projection"].request_json["scene_id"] = "sqi_canvas_projection"
    altered = copy.deepcopy(projected)
    altered["items"][0]["runs"][0]["request"]["provider_model_id"] = "explicit-other-model"
    explicit = service()
    explicit.create(altered)
    with pytest.raises(SequenceConflict):
        await explicit.generate_all_async(seq.id, operation_idempotency_key="projection-operation")
    assert store.created == 1
