"""86 real helper -> 73 formal HTTP routers -> disposable PostgreSQL.
Synthetic manuscript only; no LLM, GPU, external service, or live database.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from generation_studio.domain import ScopeContext
from generation_studio.drawing_plan import DrawingPlanService
from generation_studio.sequence_postgres import PostgresSequenceService
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from apps.api.drawing_plan_routes import create_drawing_plan_router
from apps.api.sequence_routes import create_sequence_router
from tests.backend.test_drawing_plan_runstore_acceptance import PgRegistry

URL = os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="dedicated PostgreSQL fixture runner required")
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "drawing_plan"
REPO86 = os.environ.get("NOVEL_GRAPH_STUDIO_REPO", "")
HELPER = Path(REPO86) / "server" / "drawing-plan-handoff.mjs"
pytestmark = [
    pytest.mark.skipif(not URL, reason="dedicated PostgreSQL fixture runner required"),
    pytest.mark.skipif(not REPO86, reason="NOVEL_GRAPH_STUDIO_REPO must select the reviewed 86 checkout"),
]


@pytest.mark.asyncio
async def test_real_86_helper_saves_and_replays_through_73_http(tmp_path):
    ROOT = tmp_path
    parsed = make_url(URL)
    assert parsed.host == "127.0.0.1" and parsed.database == "core_contract_fixture"
    engine = create_async_engine(URL)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    scope = ScopeContext(
        principal_id="prn_core_contract_owner",
        session_id="ses_dp_86_http_acceptance",
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        role="owner",
    )
    source_before = hashlib.sha256(HELPER.read_bytes()).hexdigest()
    service = PostgresSequenceService(sessions, selection_resolver=PgRegistry())
    app = FastAPI()
    app.include_router(create_sequence_router(service, auth_dependency=lambda request: scope))
    app.include_router(create_drawing_plan_router(service, auth_dependency=lambda request: scope))
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    server_task = asyncio.create_task(server.serve(sockets=[sock]))
    child = None
    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(0.05)
        assert server.started, "dedicated HTTP fixture failed to start"
        child = await asyncio.create_subprocess_exec(
            "node",
            str((FIXTURES / "handoff-real-http.mjs").resolve()),
            f"http://127.0.0.1:{port}",
            str((FIXTURES / "drawing-plan-contract-golden.json").resolve()),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(child.communicate(), timeout=45)
        (ROOT / "handoff-real-http.stdout.log").write_bytes(stdout)
        (ROOT / "handoff-real-http.stderr.log").write_bytes(stderr)
        assert child.returncode == 0, stderr.decode("utf-8", errors="replace")
        result = json.loads(stdout)
        first, replay = result["first"], result["replay"]
        assert first["sequence_id"] == replay["sequence_id"]
        assert first["plan_sha256"] == replay["plan_sha256"]
        assert replay["unchanged"] is True
        scoped = service.for_scope(scope)
        saved = await DrawingPlanService(scoped).get_drawing_plan(first["sequence_id"])
        golden = json.loads(
            (FIXTURES / "drawing-plan-contract-golden.json").read_text(encoding="utf-8")
        )
        assert saved["plan"]["source_document"] == golden["document"]
        assert (
            saved["plan_sha256"]
            == golden["validation"]["plan_sha256"]
            == result["sent_plan_sha256"]
        )
        assert first["plan_revision"] == replay["plan_revision"] == 1
        source_after = hashlib.sha256(HELPER.read_bytes()).hexdigest()
        assert source_before == source_after
        result.update(
            {
                "scope": "86 real JavaScript helper -> 73 formal routers -> disposable PostgreSQL",
                "helper_sha256": source_after,
                "full_source_preserved": True,
                "plan_sha_matches": True,
                "same_sequence_replayed": True,
                "external_calls": 0,
                "image_runs": 0,
            }
        )
        (ROOT / "handoff-real-http-receipt.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    finally:
        if child is not None and child.returncode is None:
            child.terminate()
            await child.wait()
        server.should_exit = True
        await asyncio.wait_for(server_task, timeout=10)
        sock.close()
        await engine.dispose()
