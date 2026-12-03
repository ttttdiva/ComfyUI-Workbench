"""RefModのRun完了・fencing・永続化契約。GPU品質の検証とは分離する。"""
from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from importlib import import_module
from io import StringIO
from types import SimpleNamespace

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from generation_studio.domain import (
    ExecutionManifest, FencingError, IdempotencyConflict, InvalidTransition,
    MembershipRole, ScopeContext, body_digest, opaque_id,
)
from generation_studio.h3_production_store import InMemoryProductionStore
from generation_studio.queue import InMemoryRunQueue
from tests.h3_production.test_production import h as h  # noqa: F401
from tests.h3_production.test_refmod_service import mods as mods, request as refmod_request  # noqa: F401


@pytest.fixture
def refmod_inputs():
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"),
                         workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"),
                         role=MembershipRole.OWNER)
    profile = {"workspace_id": scope.workspace_id, "project_id": scope.project_id}
    source = {"reference_id": "h3ref_" + "a" * 32, "revision": 1,
              "asset_id": opaque_id("ast"), "checksum": "b" * 64, "mime_type": "image/png"}
    snapshot = {"refmod_id": "h3mod_" + "c" * 32, "revision": 1, "profile": profile,
                "profile_checksum": body_digest(profile), "reference": source,
                "variant": "full", "settings": {"mode": "Full Reference", "ref_resolution": 256},
                "runtime_file_name": "studio/refmod-test.safetensors",
                "runtime_logical_name": "studio/refmod-test"}
    request = {"purpose": "h3_refmod", "executor_kind": "comfy", "output_kind": None,
               "prompt": "RefMod Full Reference", "seed": 0,
               "input_asset_ids": [source["asset_id"]], "h3_refmod": snapshot,
               "workflow_definition_id": opaque_id("wfd"), "workflow_version_id": opaque_id("wfv"),
               "workflow_definition_hash": "d" * 64, "compiled_graph_hash": "e" * 64,
               "compiler_version": "refmod-lifecycle-test/1"}
    document = {"id": snapshot["refmod_id"], "kind": "refmod", "revision": 1,
                "asset_id": source["asset_id"], "source_asset_id": source["asset_id"],
                "source_reference_id": source["reference_id"], "source_reference_revision": 1,
                "source_checksum": source["checksum"], "variant": "full", "status": "pending",
                "created_at": datetime.now(UTC).isoformat(), "updated_at": datetime.now(UTC).isoformat(),
                "_create_digest": body_digest(snapshot)}
    receipt = {"runtime_file_name": snapshot["runtime_file_name"],
               "runtime_logical_name": snapshot["runtime_logical_name"],
               "sha256": "f" * 64, "byte_size": 1024,
               "metadata": {"mode": "encode", "tokens": 100}}
    return SimpleNamespace(scope=scope, request=request, document=document, receipt=receipt)


async def _pending_run(inputs):
    queue, documents = InMemoryRunQueue(), InMemoryProductionStore()
    queue._h3_production_store = documents
    await documents.create(inputs.scope, inputs.document)
    created = await queue.create_run(inputs.scope, inputs.request, idempotency_key="refmod-create-0001")
    run = created.run
    async with documents.locked(inputs.scope, inputs.document["id"]) as tx:
        tx.reserve("create-refmod-operation", inputs.request, kind="command", run_id=run.run_id,
                   run_key=run.idempotency_key, request=deepcopy(inputs.request),
                   transport={"prompt_id": "refmod-prompt-0001", "graph_hash": "e" * 64})
    worker = inputs.scope.model_copy(update={"principal_id": opaque_id("prn"), "role": MembershipRole.WORKER})
    lease = await queue.claim_next(worker, "wrk_refmod_lifecycle")
    await queue.start(worker, lease)
    await queue.set_prompt_id(worker, lease, "refmod-prompt-0001")
    await queue.mark_output_pending(worker, lease)
    manifest = ExecutionManifest(
        run_id=run.run_id, scope=worker, purpose="h3_refmod",
        workflow_definition_id=inputs.request["workflow_definition_id"],
        workflow_version_id=inputs.request["workflow_version_id"],
        workflow_hash=inputs.request["workflow_definition_hash"],
        compiled_graph_hash=inputs.request["compiled_graph_hash"],
        compiler_version=inputs.request["compiler_version"],
        input_asset_ids=tuple(inputs.request["input_asset_ids"]),
        provenance={"h3_refmod": deepcopy(inputs.request["h3_refmod"])},
    )
    return SimpleNamespace(queue=queue, documents=documents, lease=lease, worker=worker, manifest=manifest,
                           run_id=run.run_id, inputs=inputs)


async def _complete(state, receipt=None, manifest=None):
    return await state.queue.complete_runtime_artifact(
        state.worker, state.lease, manifest=manifest or state.manifest,
        artifact_receipt=receipt if receipt is not None else state.inputs.receipt,
    )


async def test_refmod_completion_is_atomic_without_gallery_output(refmod_inputs):
    state = await _pending_run(refmod_inputs)
    result = await _complete(state)
    document = await state.documents.get(refmod_inputs.scope, refmod_inputs.document["id"])
    assert result.status.value == "succeeded"
    assert result.output_version_id is None and result.output_asset_ids == ()
    assert result.manifest_id == state.manifest.manifest_id
    assert state.queue._output_versions == {} and state.queue._assets == {}
    assert document["revision"] == 2 and document["artifact"] == refmod_inputs.receipt
    assert document["run_id"] == state.run_id and document["manifest_id"] == result.manifest_id
    assert (await state.documents.get(refmod_inputs.scope, document["id"], 1)) == refmod_inputs.document
    event_count = len(state.queue._events)
    repeated = await _complete(state)
    assert repeated == result and len(state.queue._events) == event_count
    assert (await state.documents.get(refmod_inputs.scope, document["id"])) == document
    with pytest.raises(IdempotencyConflict):
        await _complete(state, {**refmod_inputs.receipt, "sha256": "0" * 64})


@pytest.mark.parametrize("mutation", [
    "audio", "media_output", "path", "source_revision", "profile_scope", "profile_hash", "variant",
])
async def test_refmod_run_contract_rejects_invalid_snapshot(refmod_inputs, mutation):
    request = deepcopy(refmod_inputs.request)
    snapshot = request["h3_refmod"]
    if mutation == "audio":
        snapshot["reference"]["mime_type"] = "audio/wav"
    elif mutation == "media_output":
        request["output_kind"] = "video"
    elif mutation == "path":
        snapshot["runtime_file_name"] = "C:/private/model.safetensors"
    elif mutation == "source_revision":
        snapshot["reference"]["revision"] = True
    elif mutation == "profile_scope":
        snapshot["profile"]["project_id"] = opaque_id("prj")
    elif mutation == "profile_hash":
        snapshot["profile_checksum"] = "0" * 64
    elif mutation == "variant":
        snapshot["variant"] = "training"
    with pytest.raises(ValueError):
        await InMemoryRunQueue().create_run(refmod_inputs.scope, request, idempotency_key="invalid-refmod-key")


async def test_production_video_contract_is_not_relaxed(refmod_inputs):
    request = deepcopy(refmod_inputs.request)
    request.update(purpose="h3_production", h3_production={"production_id": "h3prod_" + "a" * 32,
                                                        "revision": 1, "profile": request["h3_refmod"]["profile"]})
    request.pop("h3_refmod")
    with pytest.raises(ValueError, match="video executor"):
        await InMemoryRunQueue().create_run(refmod_inputs.scope, request, idempotency_key="invalid-production-key")


@pytest.mark.parametrize("mutation", ["source", "receipt_path", "receipt_hash", "manifest", "operation", "prompt"])
async def test_artifact_completion_rejects_changed_authority(refmod_inputs, mutation):
    state = await _pending_run(refmod_inputs)
    receipt, manifest = deepcopy(refmod_inputs.receipt), state.manifest
    if mutation in {"source", "operation", "prompt"}:
        async with state.documents.locked(refmod_inputs.scope, refmod_inputs.document["id"]) as tx:
            if mutation == "source":
                tx.document["source_reference_revision"] = 2
            elif mutation == "operation":
                tx.operations[0]["request"]["prompt"] = "別の作成要求"
            else:
                tx.operations[0]["transport"]["prompt_id"] = "other-prompt"
    elif mutation == "receipt_path":
        receipt["metadata"]["runtime_path"] = "D:/private/file.safetensors"
    elif mutation == "receipt_hash":
        receipt["sha256"] = "invalid"
    elif mutation == "manifest":
        manifest = manifest.model_copy(update={"provenance": {"h3_refmod": {"refmod_id": "h3mod_" + "9" * 32}}})
    with pytest.raises((ValueError, IdempotencyConflict)):
        await _complete(state, receipt, manifest)
    assert (await state.queue.get_run(refmod_inputs.scope, state.run_id)).status.value == "output_pending"
    assert state.queue._manifests == {} and state.queue._output_versions == {}
    assert "artifact" not in await state.documents.get(refmod_inputs.scope, refmod_inputs.document["id"])


async def test_artifact_completion_stale_fence_cannot_publish(refmod_inputs):
    state = await _pending_run(refmod_inputs)
    state.queue._runs[state.run_id].lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
    assert await state.queue.recover_expired() == [state.run_id]
    recovered = await state.queue.get_run(refmod_inputs.scope, state.run_id)
    assert recovered.prompt_id == "refmod-prompt-0001" and recovered.status.value == "queued"
    replacement = await state.queue.claim_next(state.worker, "wrk_replacement")
    await state.queue.start(state.worker, replacement)
    await state.queue.mark_output_pending(state.worker, replacement)
    with pytest.raises(FencingError):
        await _complete(state)
    assert state.queue._manifests == {}
    assert (await state.documents.get(refmod_inputs.scope, refmod_inputs.document["id"]))["revision"] == 1
    state.lease = replacement
    assert (await _complete(state)).status.value == "succeeded"


async def test_artifact_completion_rolls_back_event_failure(refmod_inputs, monkeypatch):
    state = await _pending_run(refmod_inputs)
    original = state.queue._record
    event_count, outbox_count = len(state.queue._events), len(state.queue._outbox)
    def interrupted(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("確定transactionの途中で停止")
    monkeypatch.setattr(state.queue, "_record", interrupted)
    with pytest.raises(RuntimeError):
        await _complete(state)
    assert state.queue._manifests == {} and state.queue._assets == {} and state.queue._output_versions == {}
    assert len(state.queue._events) == event_count and len(state.queue._outbox) == outbox_count
    assert (await state.queue.get_run(refmod_inputs.scope, state.run_id)).status.value == "output_pending"
    assert (await state.documents.get(refmod_inputs.scope, refmod_inputs.document["id"])) == refmod_inputs.document
    monkeypatch.setattr(state.queue, "_record", original)
    assert (await _complete(state)).status.value == "succeeded"


async def test_refmod_cannot_use_generic_media_completion(refmod_inputs):
    state = await _pending_run(refmod_inputs)
    with pytest.raises(InvalidTransition):
        await state.queue.complete(state.worker, state.lease, opaque_id("outv"))
    other = await state.queue.create_run(refmod_inputs.scope, {"prompt": "通常Run"}, idempotency_key="ordinary-run-key")
    lease = await state.queue.claim_next(state.worker, "wrk_ordinary")
    await state.queue.start(state.worker, lease)
    await state.queue.mark_output_pending(state.worker, lease)
    with pytest.raises(InvalidTransition):
        await state.queue.complete_runtime_artifact(state.worker, lease, manifest=state.manifest,
                                                   artifact_receipt=refmod_inputs.receipt)
    assert (await state.queue.get_run(refmod_inputs.scope, other.run.run_id)).status.value == "output_pending"


def test_refmod_migration_extends_only_existing_document_checks():
    module = import_module("db.migrations.versions.0051_h3_refmod")
    stream = StringIO()
    context = MigrationContext.configure(dialect_name="postgresql", opts={"as_sql": True, "output_buffer": stream})
    with Operations.context(context):
        module.upgrade()
    sql = stream.getvalue()
    assert "'production','reference','refmod'" in sql
    assert "kind IN ('reference','refmod') AND asset_id IS NOT NULL" in sql
    assert "CREATE TABLE" not in sql and "DELETE" not in sql and "DROP TABLE" not in sql


@pytest.mark.parametrize("interruption", [None, "submit_response", "prompt_write"])
async def test_worker_extracts_once_and_completes_without_media_output(mods, tmp_path, monkeypatch, interruption):
    import json
    import struct
    import httpx
    from apps.worker.runner import StudioWorker, WorkerConfig
    from generation_studio.comfy import ComfyAdapterError, FakeComfyAdapter

    root = tmp_path / "refmods"
    (root / "studio").mkdir(parents=True)
    mods.profiles._provided["refmod_root"] = str(root)
    class ExtractAdapter(FakeComfyAdapter):
        async def submit(self, graph, manifest):
            self.last_graph = deepcopy(graph)
            submitted = await super().submit(graph, manifest)
            extract = graph["extract"]["inputs"]
            metadata = {"name": extract["name"], "kind": "image", "mode": "encode", "tokens": 1}
            header = json.dumps({"__metadata__": {"refmod_meta": json.dumps(metadata)},
                                 "latent": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
            (root / "studio" / (extract["name"] + ".safetensors")).write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 4)
            if interruption == "submit_response":
                raise ComfyAdapterError("受付後の応答消失")
            return submitted

        async def history(self, prompt_id):
            result = dict(await super().history(prompt_id))
            # 実ComfyUIと同じ成功history表記。画像/動画outputsは不要。
            result.update(status={"completed": True, "status_str": "success"}, outputs={})
            return result

        async def _request(self, method, path, **kwargs):
            assert (method, path) == ("GET", "/history")
            return httpx.Response(200, json={pid: {"prompt": [0, pid, prompt.graph]} for pid, prompt in self.prompts.items()})

        async def fetch_output(self, reference):
            raise AssertionError("RefModはmedia出力を取得しない")

    adapter = ExtractAdapter(auto_complete=True)
    mods.service.adapter = adapter
    ref = await mods.reference()
    artifact = await mods.service.create_refmod(mods.scope, refmod_request(mods, ref))
    worker = StudioWorker(mods.queue, adapter, mods.storage, mods.scope,
                          WorkerConfig("wrk_refmod_integration", output_kind="video"),
                          workflow_registry=mods.service.registry)
    worker.h3_production_profiles = mods.profiles
    if interruption == "prompt_write":
        original = worker._set_prompt
        async def lost(*args):
            raise ComfyAdapterError("prompt ID保存前の停止")
        monkeypatch.setattr(worker, "_set_prompt", lost)
    assert await worker.run_once() == artifact["run_id"]
    if interruption:
        assert (await mods.queue.get_run(mods.scope, artifact["run_id"])).status.value == "failed"
        await mods.service.dispatch_refmod(mods.scope, artifact["refmod_id"])
        if interruption == "prompt_write":
            monkeypatch.setattr(worker, "_set_prompt", original)
        assert await worker.run_once() == artifact["run_id"]
    result = await mods.queue.get_run(mods.scope, artifact["run_id"])
    assert result.status.value == "succeeded", result.model_dump()
    assert adapter.submit_count == 1
    assert result.output_version_id is None and result.output_asset_ids == ()
    assert mods.queue._output_versions == {} and len(mods.queue._assets) == 1
    assert result.manifest_id in {manifest.manifest_id for manifest in mods.queue._manifests.values()}
    completed = await mods.service.get_refmod(mods.scope, artifact["refmod_id"])
    assert completed["status"] == "succeeded" and completed["revision"] == 2 and completed["sha256"]
    assert adapter.last_graph["extract"]["inputs"]["refs_image.ref_image_0"] == ["source", 0]


async def test_postgres_refmod_atomic_completion_and_restart(refmod_inputs, monkeypatch):
    import os
    from uuid import uuid4
    from alembic.config import Config
    from alembic.script import ScriptDirectory
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from generation_studio.models import Asset, Principal, Project, Workspace, WorkflowDefinition, WorkflowVersion
    from generation_studio.h3_production_store import PostgresProductionStore
    from generation_studio.repository import PostgresRunRepository, PostgresRunStore
    from generation_studio.queue import Lease
    from generation_studio.domain import RunStatus

    url = os.environ.get("H3_PRODUCTION_TEST_DATABASE_URL")
    if not url:
        pytest.skip("専用CI Postgres URL未設定。実DB確定検証は未実施。")
    pytest.importorskip("asyncpg")
    schema = "refmod_ci_" + uuid4().hex
    admin = create_async_engine(url)
    async with admin.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    try:
        async with engine.begin() as connection:
            def migrate(sync_connection):
                with Operations.context(MigrationContext.configure(sync_connection)):
                    for revision in reversed(list(ScriptDirectory.from_config(Config("db/migrations/alembic.ini")).walk_revisions())):
                        revision.module.upgrade()
            await connection.run_sync(migrate)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        scope, request = refmod_inputs.scope, refmod_inputs.request
        source = request["h3_refmod"]["reference"]
        async with factory() as session, session.begin():
            session.add(Principal(id=scope.principal_id, display_name="RefMod CI"))
            session.add(Workspace(id=scope.workspace_id, name="RefMod CI"))
            await session.flush()
            session.add(Project(id=scope.project_id, workspace_id=scope.workspace_id, name="RefMod CI"))
            await session.flush()
            session.add(Asset(id=source["asset_id"], workspace_id=scope.workspace_id, project_id=scope.project_id,
                              checksum=source["checksum"], mime_type="image/png", byte_size=10, storage_key="ci/source"))
            session.add(WorkflowDefinition(id=request["workflow_definition_id"], workspace_id=scope.workspace_id,
                                            project_id=scope.project_id, name="RefMod CI"))
            await session.flush()
            session.add(WorkflowVersion(id=request["workflow_version_id"], definition_id=request["workflow_definition_id"],
                                         workspace_id=scope.workspace_id, project_id=scope.project_id, version=1,
                                         definition_hash=request["workflow_definition_hash"], studio_definition_json={},
                                         compiled_graph_hash=request["compiled_graph_hash"], compiler_version=request["compiler_version"]))
        documents, runs = PostgresProductionStore(factory), PostgresRunStore(factory)
        await documents.create(scope, refmod_inputs.document)
        run = await runs.create_run(scope, request, idempotency_key="refmod-postgres-0001")
        async with documents.locked(scope, refmod_inputs.document["id"]) as tx:
            tx.reserve("refmod-operation", request, kind="command", run_id=run.run_id,
                       run_key=run.idempotency_key, request=deepcopy(request),
                       transport={"prompt_id": "refmod-postgres-prompt", "graph_hash": "e" * 64})
        claim = await runs.claim_next(scope, "wrk_refmod_postgres")
        lease = Lease(*claim)
        await runs.transition(scope, run.run_id, RunStatus.RUNNING, worker_id=lease.worker_id, fencing_token=lease.fencing_token)
        await runs.set_prompt_id(scope, run.run_id, lease.worker_id, lease.fencing_token, "refmod-postgres-prompt")
        await runs.mark_output_pending(scope, run.run_id, lease.worker_id, lease.fencing_token)
        manifest = ExecutionManifest(run_id=run.run_id, scope=scope, purpose="h3_refmod",
            workflow_definition_id=request["workflow_definition_id"], workflow_version_id=request["workflow_version_id"],
            workflow_hash=request["workflow_definition_hash"], compiled_graph_hash=request["compiled_graph_hash"],
            compiler_version=request["compiler_version"], input_asset_ids=tuple(request["input_asset_ids"]),
            provenance={"h3_refmod": request["h3_refmod"]})
        original = PostgresRunRepository.transition
        async def interrupted(*args, **kwargs):
            raise RuntimeError("文書とmanifest保存後の確定失敗")
        monkeypatch.setattr(PostgresRunRepository, "transition", interrupted)
        with pytest.raises(RuntimeError):
            await runs.complete_runtime_artifact(scope, lease, manifest=manifest, artifact_receipt=refmod_inputs.receipt)
        assert (await documents.get(scope, refmod_inputs.document["id"]))["revision"] == 1
        assert (await runs.get_run(scope, run.run_id)).manifest_id is None
        async with engine.connect() as connection:
            assert (await connection.execute(text("SELECT count(*) FROM execution_manifests"))).scalar_one() == 0
        monkeypatch.setattr(PostgresRunRepository, "transition", original)
        result = await runs.complete_runtime_artifact(scope, lease, manifest=manifest, artifact_receipt=refmod_inputs.receipt)
        assert result.status.value == "succeeded" and result.output_version_id is None
        assert result.output_asset_ids == () and result.manifest_id == manifest.manifest_id
        await engine.dispose()
        restarted = PostgresRunStore(factory)
        assert (await restarted.get_run(scope, run.run_id)).manifest_id == manifest.manifest_id
        assert (await PostgresProductionStore(factory).get(scope, refmod_inputs.document["id"]))["artifact"] == refmod_inputs.receipt
        repeated = await restarted.complete_runtime_artifact(scope, lease, manifest=manifest, artifact_receipt=refmod_inputs.receipt)
        assert repeated.status.value == "succeeded"
        async with engine.connect() as connection:
            for table in ("outputs", "output_versions", "gallery_items"):
                assert (await connection.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one() == 0
            assert (await connection.execute(text("SELECT count(*) FROM execution_manifests"))).scalar_one() == 1
            assert (await connection.execute(text("SELECT count(*) FROM h3_production_revisions"))).scalar_one() == 2
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()
