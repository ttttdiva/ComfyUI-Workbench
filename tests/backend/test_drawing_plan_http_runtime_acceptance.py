"""Dedicated PostgreSQL acceptance for drawing-plan HTTP runtime wiring.
No worker, GPU, or external provider is started.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from generation_studio.domain import ScopeContext
from generation_studio.drawing_plan import DrawingPlanService
from generation_studio.repository import PostgresRunStore
from generation_studio.sequence_postgres import PostgresSequenceService
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from apps.api.drawing_plan_execution_routes import create_drawing_plan_execution_router
from tests.backend.test_drawing_plan_execution_review import setup
from tests.backend.test_drawing_plan_runstore_acceptance import PgRegistry

URL = os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="dedicated PostgreSQL fixture runner required")


@pytest.mark.asyncio
@pytest.mark.parametrize("catalog_mode", ["sync", "async"])
@pytest.mark.parametrize("route_mode", ["prepare", "execute"])
async def test_http_router_uses_scoped_postgres_run_hooks_and_live_catalog(
    catalog_mode, route_mode, tmp_path
):
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    scope = ScopeContext(
        principal_id="prn_core_contract_owner",
        session_id="ses_dp_http_acceptance",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role="owner",
    )
    try:
        memory_id, _, memory_exec = await setup(
            lambda request: {"run_id": request.run_id, "status": "queued"}
        )
        plan = (await memory_exec.plan_service.get_drawing_plan(memory_id))["plan"]
        runs = PostgresRunStore(factory)
        root = PostgresSequenceService(factory, run_store=runs, selection_resolver=PgRegistry())
        sequence = root.for_scope(scope)
        created = await sequence.create(
            {
                "id": f"seq_dp_http_{catalog_mode}_{route_mode}",
                "title": "Synthetic HTTP acceptance",
                "image_model_selection_id": "ims_syntheticreview",
                "items": [
                    {
                        # B追補 1794021875: 対象ページ pg1 の対応 item を用意する。
                        # 旧 sqi_dp_http_* は対応検証で 422 になった。
                        "item_id": "sqi_pg1",
                        "title": "River",
                        "description": "synthetic only",
                        "visual_prompt": "river",
                    }
                ],
            }
        )
        saved = await DrawingPlanService(sequence).save_drawing_plan(
            created.id, plan, sequence_revision=created.revision
        )
        calls = []
        if catalog_mode == "async":

            async def live_selection(selection_id):
                calls.append(selection_id)
                return PgRegistry().resolve(selection_id)

            root.selection_resolver = None
            root.selection_resolver_async = live_selection

        app = FastAPI()
        app.include_router(
            create_drawing_plan_execution_router(root, auth_dependency=lambda request: scope)
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            response = await client.post(
                f"/api/v1/sequences/{created.id}/drawing-plan/{route_mode}",
                json={
                    "sequence_revision": saved["sequence_revision"],
                    "page_ids": ["pg1"],
                    "confirm": True,
                },
            )
        result = {
            "status_code": response.status_code,
            "body": response.json(),
            "async_catalog_calls": calls,
        }
        (tmp_path / f"http-wiring-{catalog_mode}-{route_mode}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        assert response.status_code == 200, result
        body = response.json()
        if route_mode == "execute":
            assert body["pages"][0]["status"] == "queued", result
            stored = await runs.get_run(scope, body["pages"][0]["run_id"])
            assert stored.run_id == body["pages"][0]["run_id"]
        if catalog_mode == "async":
            assert calls == ["ims_syntheticreview"]
    finally:
        await engine.dispose()


def _scope_b() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_core_contract_other",
        session_id="ses_dp_http_scope_other",
        workspace_id="wsp_core_contract_other",
        project_id="prj_core_contract_other",
        role="owner",
    )


def _scope_b_same_principal() -> ScopeContext:
    # fixture の seed 済み principal は owner 1件だけのため、別 principal
    # での Sequence 作成は FK 違反になる。scope 通過の検証は session の
    # 異なる同一 principal scope で行い、principal を跨ぐ隔離は
    # test_http_router_does_not_leak_run_across_scopes で確認する。
    return ScopeContext(
        principal_id="prn_core_contract_owner",
        session_id="ses_dp_http_scope_other",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role="owner",
    )


async def _make_saved_sequence(sequence, sequence_id: str, plan):
    created = await sequence.create(
        {
            "id": sequence_id,
            "title": "Synthetic HTTP scope acceptance",
            "image_model_selection_id": "ims_syntheticreview",
            "items": [
                {
                    "item_id": "sqi_pg1",
                    "title": "River",
                    "description": "synthetic only",
                    "visual_prompt": "river",
                }
            ],
        }
    )
    saved = await DrawingPlanService(sequence).save_drawing_plan(
        created.id, plan, sequence_revision=created.revision
    )
    return created, saved


@pytest.mark.asyncio
async def test_http_router_passes_current_auth_scope_to_scoped_prepare():
    """router標準経路で scoped prepare を使い、現在の認証scopeを渡す。

    明示注入が無い場合、for_scope 後の run_request_enricher が事前検査
    として使われ、認証 scope がそのまま渡される。別 scope の要求では
    その scope が渡され、固定の生成時 scope へ漏れない。
    """
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    scope_a = ScopeContext(
        principal_id="prn_core_contract_owner",
        session_id="ses_dp_http_scope_a",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role="owner",
    )
    scope_b = _scope_b_same_principal()
    try:
        memory_id, _, memory_exec = await setup(
            lambda request: {"run_id": request.run_id, "status": "queued"}
        )
        plan = (await memory_exec.plan_service.get_drawing_plan(memory_id))["plan"]
        runs = PostgresRunStore(factory)
        root = PostgresSequenceService(factory, run_store=runs, selection_resolver=PgRegistry())
        seen_scopes: list[str] = []

        def spy_enricher(request, scope):
            seen_scopes.append(scope.session_id)
            return {"spy_enriched": True, "spy_session": scope.session_id}

        root.run_request_enricher = spy_enricher
        sequence_a = root.for_scope(scope_a)
        created_a, saved_a = await _make_saved_sequence(
            sequence_a, "seq_dp_http_scope_prepare_a", plan
        )
        sequence_b = root.for_scope(scope_b)
        created_b, saved_b = await _make_saved_sequence(
            sequence_b, "seq_dp_http_scope_prepare_b", plan
        )

        async def post_prepare(auth_scope, sequence_id, revision):
            app = FastAPI()
            app.include_router(
                create_drawing_plan_execution_router(
                    root, auth_dependency=lambda request: auth_scope
                )
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                return await client.post(
                    f"/api/v1/sequences/{sequence_id}/drawing-plan/prepare",
                    json={
                        "sequence_revision": revision,
                        "page_ids": ["pg1"],
                        "confirm": True,
                    },
                )

        response_a = await post_prepare(scope_a, created_a.id, saved_a["sequence_revision"])
        assert response_a.status_code == 200, response_a.text
        body_a = response_a.json()
        assert body_a["pages"][0]["status"] == "prepared", body_a
        assert body_a["pages"][0]["prepared"]["spy_enriched"] is True, body_a
        assert body_a["pages"][0]["prepared"]["spy_session"] == scope_a.session_id, body_a

        response_b = await post_prepare(scope_b, created_b.id, saved_b["sequence_revision"])
        assert response_b.status_code == 200, response_b.text
        body_b = response_b.json()
        assert body_b["pages"][0]["status"] == "prepared", body_b
        assert body_b["pages"][0]["prepared"]["spy_session"] == scope_b.session_id, body_b

        assert seen_scopes == [scope_a.session_id, scope_b.session_id], seen_scopes
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_http_router_scoped_prepare_failure_queues_nothing():
    """prepare（事前検査）が失敗したら queue 0。Run は1件も作らない。"""
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    scope = ScopeContext(
        principal_id="prn_core_contract_owner",
        session_id="ses_dp_http_scope_fail",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role="owner",
    )
    try:
        memory_id, _, memory_exec = await setup(
            lambda request: {"run_id": request.run_id, "status": "queued"}
        )
        plan = (await memory_exec.plan_service.get_drawing_plan(memory_id))["plan"]
        runs = PostgresRunStore(factory)
        root = PostgresSequenceService(factory, run_store=runs, selection_resolver=PgRegistry())

        def failing_enricher(request, scope):
            raise ValueError("synthetic prepare failure")

        root.run_request_enricher = failing_enricher
        sequence = root.for_scope(scope)
        created, saved = await _make_saved_sequence(
            sequence, "seq_dp_http_scope_prepare_fail", plan
        )
        app = FastAPI()
        app.include_router(
            create_drawing_plan_execution_router(root, auth_dependency=lambda request: scope)
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            response = await client.post(
                f"/api/v1/sequences/{created.id}/drawing-plan/execute",
                json={
                    "sequence_revision": saved["sequence_revision"],
                    "page_ids": ["pg1"],
                    "confirm": True,
                },
            )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["pages"][0]["status"] == "failed", body
        assert body["pages"][0]["error"]["code"] == "prepare_failed", body
        assert body["pages"][0].get("queue_calls", 0) == 0, body
        scenario_id = getattr(created, "scenario_id", None) or created.id
        assert await runs.list_runs_for_sequence(scope, scenario_id, ["sqi_pg1"]) == []
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_http_router_does_not_leak_run_across_scopes():
    """別 scope からは他 scope の Run が見えず、Sequence 自体も見えない。"""
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    scope_a = ScopeContext(
        principal_id="prn_core_contract_owner",
        session_id="ses_dp_http_scope_leak_a",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role="owner",
    )
    scope_b = _scope_b()
    try:
        memory_id, _, memory_exec = await setup(
            lambda request: {"run_id": request.run_id, "status": "queued"}
        )
        plan = (await memory_exec.plan_service.get_drawing_plan(memory_id))["plan"]
        runs = PostgresRunStore(factory)
        root = PostgresSequenceService(factory, run_store=runs, selection_resolver=PgRegistry())
        sequence_a = root.for_scope(scope_a)
        created, saved = await _make_saved_sequence(
            sequence_a, "seq_dp_http_scope_leak", plan
        )

        async def post_execute(auth_scope, revision):
            app = FastAPI()
            app.include_router(
                create_drawing_plan_execution_router(
                    root, auth_dependency=lambda request: auth_scope
                )
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                return await client.post(
                    f"/api/v1/sequences/{created.id}/drawing-plan/execute",
                    json={
                        "sequence_revision": revision,
                        "page_ids": ["pg1"],
                        "confirm": True,
                    },
                )

        response_a = await post_execute(scope_a, saved["sequence_revision"])
        assert response_a.status_code == 200, response_a.text
        body_a = response_a.json()
        assert body_a["pages"][0]["status"] == "queued", body_a
        run_id = body_a["pages"][0]["run_id"]
        stored = await runs.get_run(scope_a, run_id)
        assert stored.run_id == run_id

        response_b = await post_execute(scope_b, saved["sequence_revision"])
        assert response_b.status_code == 404, response_b.text
        scenario_id = getattr(created, "scenario_id", None) or created.id
        assert await runs.list_runs_for_sequence(scope_b, scenario_id, ["sqi_pg1"]) == []
    finally:
        await engine.dispose()
