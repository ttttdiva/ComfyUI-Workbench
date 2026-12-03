"""明示URL限定の実PostgreSQL検証。生成した専用schema以外は読み書きしない。

実行にはPREVIS_TEST_DATABASE_URL=postgresql+asyncpg://...の明示設定が必要。
通常のDATABASE_URL、root.env、launcher設定は自動参照しない。URLを出力しない。
各testは新規previs_test_<uuid> schemaを作成し、finallyでそのschemaだけ除去する。
既存schemaのreset/drop、外部HTTP、CAS実ファイル、GPU処理は行わない。
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib.util
import os
import re
import unittest
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from generation_studio.domain import ExecutionManifest as ManifestDocument
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.models import (
    Asset,
    Base,
    ExecutionManifest,
    IdempotencyKey,
    OutboxEvent,
    Output,
    OutputVersion,
    PrevisVideoSessionRecord,
    PrevisVideoStageRecord,
    Principal,
    Project,
    ProjectMembership,
    RefreshTokenFamily,
    Run,
    RunEvent,
    Session,
    Workspace,
    WorkspaceMembership,
)
from generation_studio.previs_video import (
    PrevisVideoError,
    PrevisVideoService,
    canonical_depth_settings,
    digest,
    stage_provider,
)
from generation_studio.previs_video_postgres import PostgresPrevisVideoStore
from generation_studio.repository import PostgresRunStore
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateSchema, DropSchema

ENV_NAME = "PREVIS_TEST_DATABASE_URL"


def _schema_tables():
    # 今回の実行契約が参照する表とそのFK依存だけ。無関係な表は作成しない。
    names = {
        "previs_video_sessions",
        "previs_video_stages",
        "sessions",
        "refresh_token_families",
        "workspace_memberships",
        "project_memberships",
        "outbox_events",
        "run_events",
        "run_leases",
        "run_attempts",
    }
    while True:
        added = {
            fk.column.table.name
            for name in names
            for fk in Base.metadata.tables[name].foreign_keys
        } - names
        if not added:
            break
        names |= added
    return [
        Base.metadata.tables[name]
        for name in sorted(names)
        if name not in {"previs_video_sessions", "previs_video_stages"}
    ]


def _upgrade_feature_migration(connection):
    # ORM定義だけでなく実0063 migrationを同じ隔離schemaで検査する。
    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    migration = (
        Path(__file__).resolve().parents[2]
        / "db/migrations/versions/0063_previs_video.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_previs_isolated_migration", migration
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with Operations.context(MigrationContext.configure(connection)):
        module.upgrade()


@unittest.skipUnless(
    os.environ.get(ENV_NAME),
    "PREVIS_TEST_DATABASE_URLの明示設定がないため実DB検証をskip",
)
class PrevisPostgresTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        url = os.environ[ENV_NAME]
        if not url.startswith("postgresql+asyncpg://"):
            self.fail("PREVIS_TEST_DATABASE_URLはPostgreSQL+asyncpg URLが必要です")
        self.schema = "previs_test_" + uuid.uuid4().hex
        assert re.fullmatch(r"previs_test_[a-f0-9]{32}", self.schema)
        settings = {
            "application_name": "73-previs-isolated-test",
            "statement_timeout": "30000",
            "lock_timeout": "5000",
        }
        self.admin_engine = create_async_engine(
            url,
            poolclass=NullPool,
            hide_parameters=True,
            connect_args={"server_settings": {**settings, "search_path": "pg_catalog"}},
        )
        self.engine, self.schema_created = None, False
        self.addAsyncCleanup(self._cleanup_schema)
        async with self.admin_engine.begin() as connection:
            # IF NOT EXISTSを使わず、偶然既存schemaと衝突したら必ず停止する。
            await connection.execute(CreateSchema(self.schema))
        self.schema_created = True
        self.engine = create_async_engine(
            url,
            poolclass=NullPool,
            hide_parameters=True,
            connect_args={"server_settings": {**settings, "search_path": self.schema}},
            execution_options={"schema_translate_map": {None: self.schema}},
        )
        async with self.engine.begin() as connection:
            self.assertEqual(
                await connection.scalar(text("SELECT current_schema()")), self.schema
            )
            self.assertEqual(
                await connection.scalar(text("SELECT current_schemas(false)")),
                [self.schema],
            )
            await connection.run_sync(
                lambda sync: Base.metadata.create_all(sync, tables=_schema_tables())
            )
            await connection.run_sync(_upgrade_feature_migration)
            # 全FKの参照先namespaceも専用schema内であることをcatalogで検証する。
            escaped = await connection.scalar(
                text(
                    "SELECT count(*) FROM pg_catalog.pg_constraint c "
                    "JOIN pg_catalog.pg_namespace own_ns ON own_ns.oid=c.connamespace "
                    "JOIN pg_catalog.pg_class target ON target.oid=c.confrelid "
                    "JOIN pg_catalog.pg_namespace target_ns ON target_ns.oid=target.relnamespace "
                    "WHERE c.contype='f' AND own_ns.nspname=:schema AND target_ns.nspname<>:schema"
                ),
                {"schema": self.schema},
            )
            self.assertEqual(escaped, 0)
        self.factory = async_sessionmaker(
            self.engine, expire_on_commit=False, autoflush=False
        )
        self.scope = ScopeContext(
            principal_id="prn_previs_postgres001",
            session_id="ses_previs_postgres001",
            workspace_id="wsp_previs_postgres001",
            project_id="prj_previs_postgres001",
            role=MembershipRole.OWNER,
        )
        await self._seed_identity()
        self.runs = PostgresRunStore(self.factory)
        self.store = PostgresPrevisVideoStore(self.factory)
        settings = canonical_depth_settings()
        self.identity = {
            "upstream_commit": settings["source_revision"],
            "source_sha256": "b" * 64,
            "runner_sha256": "c" * 64,
            "python_sha256": "d" * 64,
            "runtime": {
                name: "1.0.0"
                for name in (
                    "python",
                    "torch",
                    "torchvision",
                    "numpy",
                    "opencv-python",
                    "einops",
                    "easydict",
                    "xformers",
                    "tqdm",
                )
            },
            "device": "cpu",
            "weights_sha256": settings["weights_sha256"],
            "weights_revision": settings["weights_revision"],
        }
        self.service = PrevisVideoService(
            self.store,
            self.runs,
            capability_resolver=self._capabilities,
            quote_resolver=self._quote,
        )
        self.source = await self._seed_asset("source", "video/mp4")
        self.character = await self._seed_asset("character", "image/png")
        self.session = await self.service.create_session(
            self.scope, {"idempotency_key": "pg-create-session01"}
        )
        self.session = await self.service.update_session(
            self.scope,
            self.session["session_id"],
            {
                "expected_revision": self.session["revision"],
                "source": self.source,
                "character": self.character,
                "direction_prompt": "歩いて振り返る",
                "finish_prompt": "同じ動きをアニメ化する",
            },
        )
        self.session_id = self.session["session_id"]

    async def _cleanup_schema(self):
        if self.engine is not None:
            await self.engine.dispose()
        try:
            if self.schema_created:
                assert re.fullmatch(r"previs_test_[a-f0-9]{32}", self.schema)
                async with self.admin_engine.begin() as connection:
                    await connection.execute(DropSchema(self.schema, cascade=True))
        finally:
            await self.admin_engine.dispose()

    async def _seed_identity(self):
        now = datetime.now(UTC)
        async with self.factory() as db:
            db.add(
                Principal(id=self.scope.principal_id, display_name="隔離PostgreSQL検証")
            )
            db.add(Workspace(id=self.scope.workspace_id, name="隔離検証"))
            await db.flush()
            db.add(
                Project(
                    id=self.scope.project_id,
                    workspace_id=self.scope.workspace_id,
                    name="隔離検証",
                )
            )
            db.add(
                RefreshTokenFamily(
                    id="fam_previs_postgres001", principal_id=self.scope.principal_id
                )
            )
            db.add(
                WorkspaceMembership(
                    principal_id=self.scope.principal_id,
                    workspace_id=self.scope.workspace_id,
                    role="owner",
                )
            )
            await db.flush()
            db.add(
                ProjectMembership(
                    principal_id=self.scope.principal_id,
                    workspace_id=self.scope.workspace_id,
                    project_id=self.scope.project_id,
                    role="owner",
                )
            )
            db.add(
                Session(
                    id=self.scope.session_id,
                    principal_id=self.scope.principal_id,
                    refresh_family_id="fam_previs_postgres001",
                    access_token_hash="a" * 64,
                    refresh_token_hash="b" * 64,
                    workspace_id=self.scope.workspace_id,
                    project_id=self.scope.project_id,
                    access_expires_at=now + timedelta(hours=1),
                    refresh_expires_at=now + timedelta(days=1),
                    expires_at=now + timedelta(hours=1),
                )
            )
            await db.commit()

    async def _seed_asset(self, label, mime):
        checksum = hashlib.sha256(("isolated-fixture-" + label).encode()).hexdigest()
        asset_id = "ast_previs_pg_" + label
        async with self.factory() as db:
            db.add(
                Asset(
                    id=asset_id,
                    workspace_id=self.scope.workspace_id,
                    project_id=self.scope.project_id,
                    checksum=checksum,
                    mime_type=mime,
                    byte_size=16,
                    storage_key="isolated-fixture/" + checksum,
                    width=1280 if mime.startswith("video/") else 512,
                    height=720 if mime.startswith("video/") else 512,
                    duration_ms=5000 if mime.startswith("video/") else None,
                    state="ready",
                )
            )
            await db.commit()
        return {"source_type": "asset", "source_id": asset_id, "checksum": checksum}

    def _capabilities(self, scope):
        return {
            kind: {
                "available": True,
                "execution_identity": self.identity if kind == "depth" else None,
            }
            for kind in ("previs", "depth", "final")
        }

    async def _quote(self, scope, stage, snapshot, *, egress_approval=None):
        if stage == "final":
            async with self.factory() as db:
                stored = await db.get(
                    PrevisVideoStageRecord, egress_approval["stage_id"]
                )
                self.assertEqual(
                    stored.snapshot_json["egress_approval"], egress_approval
                )
        provider, model = stage_provider(stage)
        return {
            "provider_id": provider,
            "model_id": model,
            "currency": "USD",
            "estimated_cost_micros": 100,
            "maximum_cost_micros": 120,
            "source": "isolated-fixture",
            "expires_at": (datetime.now(UTC) + timedelta(minutes=10)).isoformat(),
        }

    async def _prepare(self, kind, key):
        return await self.service.prepare_stage(
            self.scope,
            self.session_id,
            kind,
            {"expected_revision": self.session["revision"], "idempotency_key": key},
        )

    async def _approve(self, stage, key="pg-approve-000001"):
        return await self.service.approve_stage(
            self.scope,
            self.session_id,
            stage["stage_id"],
            {
                "idempotency_key": key,
                "expected_request_digest": stage["request_digest"],
                "external_egress_approved": True,
                "billing_approved": True,
                "max_cost_micros": 120,
                "currency": stage["quote"]["currency"],
                "quote_id": stage["quote"]["quote_id"],
            },
        )

    async def _counts(self):
        async with self.factory() as db:
            return {
                model.__tablename__: await db.scalar(
                    select(func.count()).select_from(model)
                )
                for model in (
                    PrevisVideoSessionRecord,
                    PrevisVideoStageRecord,
                    Run,
                    IdempotencyKey,
                    OutboxEvent,
                )
            }

    async def test_concurrent_session_idempotency_and_json_reload(self):
        payload = {"title": "JSON 日本語 😀", "idempotency_key": "pg-concurrent-create"}
        a, b = await asyncio.gather(
            self.service.create_session(self.scope, payload),
            self.service.create_session(self.scope, payload),
        )
        self.assertEqual(a["session_id"], b["session_id"])
        self.assertEqual(a["title"], payload["title"])
        with self.assertRaisesRegex(PrevisVideoError, "idempotency_conflict"):
            await self.service.create_session(
                self.scope, {**payload, "title": "別内容"}
            )
        self.assertEqual((await self._counts())["previs_video_sessions"], 2)

    async def test_agent_candidate_jsonb_reload_and_idempotent_revision(self):
        order = await self.service.export_agent_work_order(
            self.scope,
            self.session_id,
            {"expected_revision": self.session["revision"], "agent": "claude_code"},
        )
        asset = await self._seed_asset("agent_candidate", "video/mp4")
        payload = {
            "expected_revision": self.session["revision"],
            "idempotency_key": "pg-agent-import-001",
            "agent": "claude_code",
            "source_revision": order["source_revision"],
            "work_order_digest": order["work_order_digest"],
            "output": asset,
            "duration_ms": 5000,
            "duration_basis": "browser_media_metadata",
            "fps": 24.0,
            "camera_timing": [
                {"start_ms": 0, "end_ms": 5000, "description": "side tracking"}
            ],
            "action_timing": [
                {"start_ms": 0, "end_ms": 5000, "description": "walk and turn"}
            ],
        }
        imported = await self.service.import_agent_candidate(
            self.scope, self.session_id, payload
        )
        restored_service = PrevisVideoService(
            PostgresPrevisVideoStore(self.factory),
            PostgresRunStore(self.factory),
            capability_resolver=self._capabilities,
            quote_resolver=self._quote,
        )
        restored = await restored_service.get_session(self.scope, self.session_id)
        stage = restored["stages"][-1]
        self.assertEqual(restored["revision"], imported["revision"])
        self.assertEqual(stage["request_digest"], digest(stage["request_snapshot"]))
        self.assertEqual(
            stage["request_snapshot"]["agent_result"]["output"], stage["output"]
        )
        self.assertEqual(
            stage["result_metadata"]["agent_provenance"]["candidate_revision"], 1
        )
        replay = await restored_service.import_agent_candidate(
            self.scope, self.session_id, payload
        )
        self.assertEqual(replay["revision"], imported["revision"])
        self.assertEqual(len(replay["stages"]), 1)
        self.assertEqual((await self._counts())["previs_video_stages"], 1)
        async with self.factory() as db:
            stored = await db.get(PrevisVideoStageRecord, stage["stage_id"])
            self.assertEqual(stored.snapshot_json, stage)

    async def test_parallel_revision_has_exactly_one_winner(self):
        results = await asyncio.gather(
            *[
                self.service.update_session(
                    self.scope,
                    self.session_id,
                    {
                        "expected_revision": self.session["revision"],
                        "finish_prompt": prompt,
                    },
                )
                for prompt in ("候補A", "候補B")
            ],
            return_exceptions=True,
        )
        self.assertEqual(sum(isinstance(item, dict) for item in results), 1)
        errors = [item for item in results if isinstance(item, Exception)]
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], PrevisVideoError)
        self.assertEqual(errors[0].code, "previs_revision_conflict")
        restored = await self.service.get_session(self.scope, self.session_id)
        self.assertEqual(restored["revision"], self.session["revision"] + 1)

    async def test_parallel_stage_enqueue_commits_one_run_and_outbox(self):
        a, b = await asyncio.gather(
            self._prepare("depth", "pg-same-depth-key"),
            self._prepare("depth", "pg-same-depth-key"),
        )
        self.assertEqual(a["stage_id"], b["stage_id"])
        self.assertEqual(a["run_id"], b["run_id"])
        counts = await self._counts()
        self.assertEqual(counts["runs"], 1)
        self.assertEqual(counts["idempotency_keys"], 1)
        self.assertEqual(counts["outbox_events"], 1)
        self.assertEqual(counts["previs_video_stages"], 1)
        run = await self.runs.get_run(self.scope, a["run_id"])
        await self.service.validate_execution(self.scope, run)
        async with self.factory() as db:
            stored = await db.get(PrevisVideoStageRecord, a["stage_id"])
            self.assertEqual(
                stored.snapshot_json["request_snapshot"],
                run.request_json["previs_video"]["request_snapshot"],
            )
            self.assertEqual(
                stored.snapshot_json["request_digest"],
                digest(stored.snapshot_json["request_snapshot"]),
            )

    async def test_raise_after_run_flush_rolls_back_all_stage_and_queue_rows(self):
        depth = await self._prepare("depth", "pg-rollback-base")
        before = await self._counts()
        with self.assertRaisesRegex(RuntimeError, "intentional isolated rollback"):
            async with self.store.transaction(self.scope, self.session_id) as tx:
                tx.session["title"] = "rollback required"
                stage = self.service._new_stage(
                    tx,
                    "depth",
                    copy.deepcopy(depth["request_snapshot"]),
                    state="queued",
                )
                await self.service._enqueue(tx, stage, "pg-rollback-new-run")
                raise RuntimeError("intentional isolated rollback")
        self.assertEqual(await self._counts(), before)
        self.assertEqual(
            (await self.service.get_session(self.scope, self.session_id))["title"],
            self.session["title"],
        )

    async def test_invalid_dependency_fk_rolls_back_new_run_and_stage(self):
        depth = await self._prepare("depth", "pg-invalid-fk-base")
        before = await self._counts()
        with self.assertRaises(IntegrityError):
            async with self.store.transaction(self.scope, self.session_id) as tx:
                stage = self.service._new_stage(
                    tx,
                    "depth",
                    copy.deepcopy(depth["request_snapshot"]),
                    state="queued",
                )
                await self.service._enqueue(tx, stage, "pg-invalid-fk-new-run")
                stage["depth_stage_id"] = "pvs_missing_dependency0001"
        self.assertEqual(await self._counts(), before)

    async def test_final_dependency_fk_then_exact_output_pin_and_approval(self):
        final = await self._prepare("final", "pg-final-candidate1")
        self.assertEqual(final["status"], "waiting_depth")
        session = await self.service.get_session(self.scope, self.session_id)
        depth = next(
            item
            for item in session["stages"]
            if item["stage_id"] == final["depth_stage_id"]
        )
        output_id = await self._seed_completed_depth(depth)
        session = await self.service.get_session(self.scope, self.session_id)
        ready = next(
            item for item in session["stages"] if item["stage_id"] == final["stage_id"]
        )
        self.assertEqual(ready["request_snapshot"]["depth"]["source_id"], output_id)
        quoted = await self.service.approve_egress(
            self.scope,
            self.session_id,
            ready["stage_id"],
            {
                "idempotency_key": "pg-egress-final01",
                "expected_request_digest": ready["request_digest"],
                "external_egress_approved": True,
            },
        )
        self.assertEqual((await self._counts())["runs"], 1)
        approved = await self._approve(quoted)
        replay = await self._approve(quoted)
        self.assertEqual(approved["run_id"], replay["run_id"])
        self.assertEqual((await self._counts())["runs"], 2)
        await self.service.validate_execution(
            self.scope, await self.runs.get_run(self.scope, approved["run_id"])
        )

    async def _seed_completed_depth(self, depth):
        # 実推論ではない。検査済み出力相当のcanonical FK/JSON結合だけを作る。
        pin = await self._seed_asset("depthout", "video/mp4")
        run = await self.runs.get_run(self.scope, depth["run_id"])
        manifest = ManifestDocument(
            run_id=run.run_id,
            scope=self.scope,
            purpose="video_previs",
            executor_kind="local_media",
            input_asset_ids=run.input_asset_ids,
            prompt="",
            provenance={"previs_video": run.request_json["previs_video"]},
        )
        fields = {
            "workspace_id": self.scope.workspace_id,
            "project_id": self.scope.project_id,
        }
        async with self.factory() as db:
            db.add(
                ExecutionManifest(
                    id=manifest.manifest_id,
                    run_id=run.run_id,
                    executor_kind="local_media",
                    manifest_json=manifest.model_dump(mode="json"),
                    immutable=True,
                    **fields,
                )
            )
            await db.flush()
            db.add(
                Output(
                    id="out_previs_pg_depth",
                    asset_id=pin["source_id"],
                    run_id=run.run_id,
                    manifest_id=manifest.manifest_id,
                    checksum=pin["checksum"],
                    **fields,
                )
            )
            await db.flush()
            version_id = "outv_previs_pg_depth"
            db.add(
                OutputVersion(
                    id=version_id,
                    output_id="out_previs_pg_depth",
                    version=1,
                    asset_id=pin["source_id"],
                    run_id=run.run_id,
                    manifest_id=manifest.manifest_id,
                    checksum=pin["checksum"],
                    **fields,
                )
            )
            await db.flush()
            row = await db.get(Run, run.run_id)
            row.status, row.progress = "succeeded", 1.0
            row.manifest_id, row.output_version_id = manifest.manifest_id, version_id
            await db.commit()
        return version_id

    async def test_known_task_result_resume_preserves_one_generation(self):
        stage = await self._approve(await self._prepare("previs", "pg-resume-preview"))
        task = "request_pg_0001"
        url = "https://queue.fal.run/minimax/h3-max-turbo/requests/" + task
        async with self.factory() as db:
            run = await db.get(Run, stage["run_id"])
            run.status, run.provider_generation_id, run.provider_generation_state = (
                "quarantined",
                task,
                "succeeded",
            )
            run.quarantine_reason = "previs_result_download_failed"
            run.provider_execution_receipt = {
                "provider_id": run.request_json["provider_id"],
                "model_id": run.request_json["model_id"],
                "request_id": task,
                "status_url": url + "/status",
                "response_url": url,
                "cancel_url": url + "/cancel",
            }
            await db.commit()
        result = await self.service.resume_result(
            self.scope,
            self.session_id,
            stage["stage_id"],
            {"idempotency_key": "pg-known-task-resume"},
        )
        self.assertEqual(result["status"], "output_pending")
        run = await self.runs.get_run(self.scope, stage["run_id"])
        self.assertEqual(run.provider_generation_id, task)
        self.assertEqual(run.attempt, 1)
        self.assertEqual((await self._counts())["runs"], 1)
        async with self.factory() as db:
            self.assertEqual(
                await db.scalar(
                    select(func.count())
                    .select_from(RunEvent)
                    .where(RunEvent.event_type == "run.provider_result_resumed")
                ),
                1,
            )

    async def test_cross_project_dependency_fk_is_rejected(self):
        original = await self._prepare("depth", "pg-scope-base-depth")
        other = self.scope.model_copy(update={"project_id": "prj_previs_otherproject"})
        async with self.factory() as db:
            db.add(
                Project(
                    id=other.project_id,
                    workspace_id=other.workspace_id,
                    name="別scope検証",
                )
            )
            await db.commit()
        other_session = await self.service.create_session(
            other, {"idempotency_key": "pg-other-session"}
        )
        async with self.store.transaction(other, other_session["session_id"]) as tx:
            foreign = self.service._new_stage(
                tx, "depth", copy.deepcopy(original["request_snapshot"])
            )
            foreign_id = foreign["stage_id"]
        before = await self._counts()
        with self.assertRaises(IntegrityError):
            async with self.store.transaction(self.scope, self.session_id) as tx:
                tx.stages[0]["depth_stage_id"] = foreign_id
        self.assertEqual(await self._counts(), before)
        restored = await self.service.get_session(self.scope, self.session_id)
        self.assertIsNone(restored["stages"][0]["depth_stage_id"])
