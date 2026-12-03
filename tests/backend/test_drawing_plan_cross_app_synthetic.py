"""86 SQLite -> 73 in-memory HTTP -> 86 adoption, using synthetic data only."""

import asyncio
import os
import socket
import subprocess
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from generation_studio.sequence import InMemorySequenceStore, SequenceService

from apps.api.drawing_plan_routes import create_drawing_plan_router
from apps.api.sequence_routes import create_sequence_router
from tests.backend.test_drawing_plan_routes import SelectionRegistry


@pytest.mark.asyncio
async def test_synthetic_manuscript_roundtrip_and_adoption(tmp_path, monkeypatch):
    repo86 = os.environ.get("NOVEL_GRAPH_STUDIO_REPO")
    if not repo86:
        pytest.skip("NOVEL_GRAPH_STUDIO_REPO must select the reviewed 86 checkout")
    monkeypatch.setenv("GENERATION_STUDIO_CAS_ROOT", str(tmp_path / "cas"))
    monkeypatch.delenv("GENERATION_STUDIO_DATABASE_URL", raising=False)
    store = InMemorySequenceStore()
    def fake_queue(request):
        return {"run_id": request.run_id, "status": "succeeded", "outputs": [
            {"output_version_id": "outv_synthetic86", "asset_id": "ast_synthetic86", "run_id": request.run_id}
        ]}
    service = SequenceService(store=store, selection_resolver=SelectionRegistry(), run_queue_hook=fake_queue)
    app = FastAPI()
    app.include_router(create_sequence_router(service))
    app.include_router(create_drawing_plan_router(service))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    base73 = f"http://127.0.0.1:{sock.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    child = None
    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(.05)
        assert server.started
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        base86 = f"http://127.0.0.1:{port}"
        env = {k: os.environ[k] for k in ("SystemRoot", "PATH", "PATHEXT", "ComSpec") if k in os.environ}
        env.update(NOVEL_LOAD_ENV="0", NOVEL_HOST="127.0.0.1", NOVEL_PORT=str(port),
                   NOVEL_DATA_DIR=str(tmp_path / "novel"), NOVEL_DB_PATH=str(tmp_path / "novel" / "test.sqlite3"),
                   NOVEL_73_BASE_URL=base73, NOVEL_AOITALK_AUTH_ENABLED="false",
                   TEMP=str(tmp_path), TMP=str(tmp_path), TMPDIR=str(tmp_path))
        child = await asyncio.create_subprocess_exec(
            "node", str(Path(repo86) / "server" / "index.mjs"), cwd=repo86, env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        async with httpx.AsyncClient(timeout=10) as client:
            for _ in range(150):
                if child.returncode is not None:
                    pytest.fail(f"86 isolated fixture exited: {child.returncode}")
                try:
                    if (await client.get(base86 + "/healthz")).status_code == 200:
                        break
                except httpx.ConnectError:
                    pass
                await asyncio.sleep(.1)
            else:
                pytest.fail("86 isolated fixture did not start")

            async def request(method, url, *, body=None, status=200):
                response = await client.request(method, url, json=body)
                assert response.status_code == status, response.text
                return response.json()

            work = await request("POST", base86 + "/api/works", body={"title": "合成作品"}, status=201)
            wid, eid = work["id"], work["start_episode_id"]
            episode = await request("GET", f"{base86}/api/episodes/{eid}")
            text = "合成原稿。赤い紙飛行機が飛ぶ。🌸"
            await request("PUT", f"{base86}/api/episodes/{eid}/body", body={
                "body": text, "expected_etag": episode["body_etag"], "status": "editing", "message": "合成初稿"})
            doc = await request("GET", f"{base86}/api/works/{wid}/manuscript-source")
            passage = doc["passages"][0]
            assert doc["work_id"] == wid and passage["episode_id"] == eid and passage["text"] == text
            source_range = {"episode_id": eid, "start": 0, "end": len(text), "text_sha256": passage["text_sha256"]}
            plan = {"schema": "drawing_plan.v1", "plan_id": "synthetic-plan", "title": "合成計画",
                    "mode": "manga", "render_method": "page_direct", "dialogue_policy": "faithful",
                    "source_document": doc, "source_ranges": [source_range], "characters": [], "utterances": [],
                    "pages": [{"id": "pg1", "ordinal": 1, "reading_direction": "rtl", "layout": "single",
                               "panels": [{"id": "pn1", "reading_order": 1, "purpose": "合成", "instant": "飛ぶ",
                                           "composition": "空", "source_ranges": [source_range], "appearances": [], "dialogues": []}]}],
                    "adaptation_decisions": [], "utterance_inventory_status": "partial", "unconfirmed_utterances": []}
            path = f"{base86}/api/works/{wid}/drawing-plans"
            initial = await request("POST", path, body={"plan": plan}, status=201)
            edited = {**initial["plan"], "title": "合成計画・改"}
            updated = await request("PUT", path + "/synthetic-plan", body={"plan": edited, "expected_revision": 1})
            assert [version["revision"] for version in updated["versions"]] == [1, 2]
            assert updated["revision"] == 2
            sent = await request("POST", path + "/synthetic-plan/handoff", body={"image_model_selection_id": "ims_synthetic"})
            sid = sent["sequence_id"]
            saved = await request("GET", f"{base73}/api/v1/sequences/{sid}/drawing-plan")
            assert saved["plan"]["source_document"] == doc
            assert saved["plan"]["plan_id"] == "synthetic-plan" and saved["plan_revision"] == 1
            assert saved["plan_sha256"] == updated["sha256"] == sent["plan_sha256"]
            sequence = service.get(sid)
            assert sequence.image_model_selection_id == "ims_synthetic"
            generated = service.generate_item(sid, "sqi_pg1", revision=sequence.revision)
            output = generated.items[0].outputs[0]
            adopted = service.adopt_output(sid, "sqi_pg1", output.output_version_id, revision=generated.revision)
            reloaded = SequenceService(store=store, selection_resolver=SelectionRegistry()).get(sid)
            assert reloaded.revision == adopted.revision
            assert reloaded.items[0].overrides["adopted_output_version_id"] == "outv_synthetic86"
            rows = await request("POST", f"{base86}/api/works/{wid}/drawing-plan-adoptions", body={"plan_id": "synthetic-plan"})
            assert len(rows) == 1
            row = rows[0]
            assert (row["output_version_id"], row["image_id"], row["run_id"], row["ordinal"]) == (
                "outv_synthetic86", "ast_synthetic86", output.run_id, 1)
            assert (row["version"], row["sequence_id"], row["sequence_item_id"], row["verification_status"]) == (
                "outv_synthetic86", sid, "sqi_pg1", "verified")
            assert row["placement"]["page_id"] == "pg1" and row["placement"]["plan_revision"] == 2
            assert row["placement"]["plan_sha256"] == updated["sha256"]
            assert row["placement"]["source_snapshot_sha256"] == doc["snapshot_sha256"]
            assert await request("GET", f"{base86}/api/works/{wid}/drawing-plan-adoptions") == rows
    finally:
        if child is not None and child.returncode is None:
            child.terminate()
            await child.wait()
        server.should_exit = True
        await asyncio.wait_for(task, 10)
        sock.close()
