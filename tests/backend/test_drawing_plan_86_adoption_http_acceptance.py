"""Real 86 helper -> formal 73 HTTP/PG adoption identity. Synthetic output only."""
from __future__ import annotations
import asyncio, hashlib, json, os, socket
from pathlib import Path
import pytest, uvicorn
from fastapi import FastAPI
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from generation_studio.domain import ScopeContext
from generation_studio.sequence_postgres import PostgresSequenceService
from apps.api.sequence_routes import create_sequence_router
from apps.api.drawing_plan_routes import create_drawing_plan_router
from tests.backend.test_drawing_plan_runstore_acceptance import PgRegistry

URL=os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL","")
pytestmark=pytest.mark.skipif(not URL,reason="dedicated PG fixture required")
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "drawing_plan"
REPO86 = os.environ.get("NOVEL_GRAPH_STUDIO_REPO", "")
HELPER = Path(REPO86) / "server" / "drawing-plan-handoff.mjs"
pytestmark = [
    pytest.mark.skipif(not URL, reason="dedicated PostgreSQL fixture runner required"),
    pytest.mark.skipif(not REPO86, reason="NOVEL_GRAPH_STUDIO_REPO must select the reviewed 86 checkout"),
]

@pytest.mark.asyncio
async def test_actual_73_output_history_matches_86_adoption_identity(tmp_path):
    ROOT = tmp_path
    parsed=make_url(URL)
    assert parsed.host=="127.0.0.1" and parsed.database=="core_contract_fixture"
    engine=create_async_engine(URL)
    factory=async_sessionmaker(engine,expire_on_commit=False)
    scope=ScopeContext(principal_id="prn_core_contract_owner",session_id="ses_adoption_identity",workspace_id="wsp_core_contract_fixture",project_id="prj_core_contract_fixture",role="owner")
    def queue(request):
        return {"run_id":request.run_id,"status":"succeeded","outputs":[{"output_version_id":"outv_syntheticadoption","asset_id":"ast_syntheticadoption","run_id":request.run_id}]}
    source_sha=hashlib.sha256(HELPER.read_bytes()).hexdigest()
    service=PostgresSequenceService(factory,selection_resolver=PgRegistry(),run_queue_hook=queue)
    app=FastAPI()
    app.include_router(create_sequence_router(service,auth_dependency=lambda request:scope))
    app.include_router(create_drawing_plan_router(service,auth_dependency=lambda request:scope))
    sock=socket.socket();sock.bind(("127.0.0.1",0));sock.listen()
    base=f"http://127.0.0.1:{sock.getsockname()[1]}"
    server=uvicorn.Server(uvicorn.Config(app,log_level="warning",lifespan="off"))
    task=asyncio.create_task(server.serve(sockets=[sock]))
    child=None
    try:
        for _ in range(100):
            if server.started:break
            await asyncio.sleep(.05)
        assert server.started
        child=await asyncio.create_subprocess_exec("node",str((FIXTURES / "handoff-real-http.mjs").resolve()),base,str((FIXTURES / "drawing-plan-contract-golden.json").resolve()),stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
        out,err=await asyncio.wait_for(child.communicate(),45)
        assert child.returncode==0,err.decode(errors="replace")
        first=json.loads(out)["first"]
        scoped=service.for_scope(scope)
        current=await scoped.get(first["sequence_id"])
        assert current.items[0].item_id=="sqi_pg1"
        generated=await scoped.generate_item(current.id,current.items[0].item_id,revision=current.revision)
        item=generated.items[0]
        assert item.outputs and item.outputs[0].asset_id=="ast_syntheticadoption"
        adopted=await scoped.adopt_output(current.id,item.item_id,item.outputs[0].output_version_id,revision=generated.revision)
        reloaded=await PostgresSequenceService(factory,selection_resolver=PgRegistry()).for_scope(scope).get(current.id)
        assert reloaded.items[0].overrides["adopted_output_version_id"]=="outv_syntheticadoption"
        child=await asyncio.create_subprocess_exec("node",str((FIXTURES / "adoption-real-http.mjs").resolve()),base,current.id,item.outputs[0].run_id,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
        out,err=await asyncio.wait_for(child.communicate(),45)
        (ROOT/"adoption-real-http.stdout.log").write_bytes(out)
        (ROOT/"adoption-real-http.stderr.log").write_bytes(err)
        assert child.returncode==0,err.decode(errors="replace")
        result=json.loads(out)
        assert result["rows"][0]["source_work_id"]
        assert result["rows"][0]["source_plan_id"]
        assert source_sha==hashlib.sha256(HELPER.read_bytes()).hexdigest()
        result.update(scope="real 86 helper and formal 73 HTTP/PG; synthetic output",helper_sha256=source_sha,image_runs=0,paid_calls=0,persisted_reload=True)
        (ROOT/"adoption-real-http-receipt.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    finally:
        if child is not None and child.returncode is None:
            child.terminate();await child.wait()
        server.should_exit=True
        await asyncio.wait_for(task,10)
        sock.close()
        await engine.dispose()
