"""Dedicated PostgreSQL acceptance gate for PC01-A Pipeline source refs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from generation_studio import models
from generation_studio.domain import (
    CharacterIdentityVersion,
    ExecutionManifest,
    IdentityReference,
    MembershipRole,
    PatternVersion,
    ScopeContext,
    opaque_id,
    pattern_version_reference_checksum,
    pattern_version_reference_payload,
)
from generation_studio.pipeline import (
    PipelineExecutionReceipt,
    PipelineRef,
    PostgresPipelineStore,
    StaleInputError,
)
from generation_studio.pipeline_executor import PipelineExecutionConfig, PipelineExecutor
from generation_studio.storage import CasStorage
from generation_studio.workflow import WorkflowDefinitionInput, WorkflowRegistry
from tests.fake_comfy import FakeComfyServer


def test_pattern_reference_checksum_matches_public_api_projection() -> None:
    from apps.api.main import _core_pattern_version_payload

    version = PatternVersion(
        version_id="ptv_pc01_unit_0001",
        pattern_id="pat_pc01_unit_0001",
        workspace_id="wsp_pc01_unit_0001",
        project_id="prj_pc01_unit_0001",
        version=1,
        pose="front",
        variation={"camera_hint": "eye-level"},
    )
    payload = _core_pattern_version_payload(version)
    assert payload["definition"] == pattern_version_reference_payload(version)
    assert payload["checksum"] == pattern_version_reference_checksum(version)


def test_postgres_checksum_lookup_fails_closed_without_registry() -> None:
    store = object.__new__(PostgresPipelineStore)
    from generation_studio.pipeline import InMemoryPipelineStore

    InMemoryPipelineStore.__init__(store)
    scope = ScopeContext(
        principal_id="prn_pc01_unit_0001",
        session_id="ses_pc01_unit_0001",
        workspace_id="wsp_pc01_unit_0001",
        project_id="prj_pc01_unit_0001",
        role=MembershipRole.WORKER,
    )
    with pytest.raises(StaleInputError, match="registry entry is missing"):
        store._current_checksum(scope, "pattern", "ptv_pc01_unit_0001")


async def _writable_scope(factory: async_sessionmaker[Any]) -> ScopeContext | None:
    async with factory() as session:
        row = await session.scalar(
            select(models.ProjectMembership)
            .join(
                models.Project,
                (models.Project.workspace_id == models.ProjectMembership.workspace_id)
                & (models.Project.id == models.ProjectMembership.project_id),
            )
            .where(
                models.Project.archived.is_(False),
                models.ProjectMembership.role.in_(("owner", "admin", "editor")),
            )
            .order_by(models.ProjectMembership.created_at)
        )
    if row is None:
        return None
    return ScopeContext(
        principal_id=str(row.principal_id),
        session_id=opaque_id("ses"),
        workspace_id=str(row.workspace_id),
        project_id=str(row.project_id),
        role=MembershipRole(str(row.role)),
    )


class _ReceiptExecutor:
    def __init__(self) -> None:
        self.store: PostgresPipelineStore | None = None

    async def execute_stage(
        self,
        *,
        scope: ScopeContext,
        run: Any,
        stage: Any,
        parameters: dict[str, Any] | None = None,
        crop: Any | None = None,
    ) -> PipelineExecutionReceipt:
        assert self.store is not None
        asset_ids = tuple(
            ref.ref_id
            for ref in stage.input_refs
            if isinstance(ref, PipelineRef) and ref.ref_type == "asset"
        )
        execution = ExecutionManifest(
            manifest_id=opaque_id("man"),
            run_id=run.run_id,
            scope=scope,
            workflow_definition_id="wfd_pc01_pg_00000001",
            workflow_version_id=stage.contract.workflow_definition_version,
            workflow_hash="1" * 64,
            compiled_graph_hash="2" * 64,
            compiler_version="pc01.pg.acceptance",
            seed=run.seed,
            input_asset_ids=asset_ids,
            purpose="pipeline",
            provenance={"acceptance": "pc01-a"},
        )
        output, _ = self.store._make_output(
            scope,
            run,
            stage,
            execution_manifest=execution,
            parameters=parameters,
            crop=crop,
        )
        return PipelineExecutionReceipt(output=output, execution_manifest=execution)


class _CountingReceiptExecutor(_ReceiptExecutor):
    """Typed executor seam used only to prove stale claims do not execute."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def execute_stage(self, **kwargs: Any) -> PipelineExecutionReceipt:
        self.calls += 1
        return await super().execute_stage(**kwargs)


async def _seed_postgres_style_fixture(
    factory: async_sessionmaker[Any], scope: ScopeContext
) -> dict[str, Any]:
    """Create disposable Core rows for the PostgreSQL REUSE-02 gate.

    The style source is an immutable ``PatternVersion`` backed by a ready
    image ``Asset``.  The ordinary pipeline pattern is a separate immutable
    version; the identity remains a legacy-compatible Core row because this
    gate is about style persistence/restart and does not relax the REUSE-03
    identity resolver contract.
    """

    pattern_id = opaque_id("pat")
    pattern_version_id = opaque_id("ptv")
    style_pattern_id = opaque_id("pat")
    style_pattern_version_id = opaque_id("ptv")
    style_asset_id = opaque_id("ast")
    identity_pack_id = opaque_id("idp")
    identity_version_id = opaque_id("idv")
    pattern = PatternVersion(
        version_id=pattern_version_id,
        pattern_id=pattern_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        version=1,
        pose="front",
        composition="center",
    )
    style_pattern = PatternVersion(
        version_id=style_pattern_version_id,
        pattern_id=style_pattern_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        version=1,
        pose="front",
        composition="style reference",
        source_type="asset",
        source_asset_id=style_asset_id,
    )
    identity = CharacterIdentityVersion(
        version_id=identity_version_id,
        pack_id=identity_pack_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        version=1,
    )
    style_asset_checksum = "a" * 64
    from apps.api.main import _core_pattern_version_payload

    pattern_checksum = _core_pattern_version_payload(pattern)["checksum"]
    style_pattern_checksum = _core_pattern_version_payload(style_pattern)["checksum"]
    async with factory() as session:
        session.add(
            models.PatternRecord(
                id=pattern_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="REUSE-02 pipeline pattern",
                status="draft",
            )
        )
        session.add(
            models.PatternVersionRecord(
                id=pattern_version_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                pattern_id=pattern_id,
                version=1,
                definition_json=pattern.model_dump(mode="json"),
                source_type=None,
                source_asset_id=None,
                source_output_version_id=None,
                checksum=pattern_checksum,
                status="draft",
                immutable=True,
            )
        )
        session.add(
            models.PatternRecord(
                id=style_pattern_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="REUSE-02 style pattern",
                status="draft",
            )
        )
        session.add(
            models.PatternVersionRecord(
                id=style_pattern_version_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                pattern_id=style_pattern_id,
                version=1,
                definition_json=style_pattern.model_dump(mode="json"),
                source_type="asset",
                source_asset_id=style_asset_id,
                source_output_version_id=None,
                checksum=style_pattern_checksum,
                status="draft",
                immutable=True,
            )
        )
        session.add(
            models.Asset(
                id=style_asset_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                checksum=style_asset_checksum,
                mime_type="image/png",
                byte_size=1,
                width=1,
                height=1,
                storage_key=f"reuse-02/{style_asset_id}",
                state="ready",
                source="upload",
                metadata_json={},
                provenance_json={},
            )
        )
        session.add(
            models.CharacterIdentityPackRecord(
                id=identity_pack_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="REUSE-02 identity",
                status="draft",
                references_json=[],
            )
        )
        session.add(
            models.CharacterIdentityVersionRecord(
                id=identity_version_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                pack_id=identity_pack_id,
                version=1,
                references_json=[],
                traits_json=[],
                must_preserve_json=[],
                may_vary_json=[],
                avoid_json=[],
                prompt="",
                negative_prompt="",
                checksum=identity.checksum,
                status="draft",
                immutable=True,
            )
        )
        await session.flush()
        await session.execute(
            update(models.PatternRecord)
            .where(
                models.PatternRecord.id == pattern_id,
                models.PatternRecord.workspace_id == scope.workspace_id,
                models.PatternRecord.project_id == scope.project_id,
            )
            .values(latest_version_id=pattern_version_id)
        )
        await session.execute(
            update(models.PatternRecord)
            .where(
                models.PatternRecord.id == style_pattern_id,
                models.PatternRecord.workspace_id == scope.workspace_id,
                models.PatternRecord.project_id == scope.project_id,
            )
            .values(latest_version_id=style_pattern_version_id)
        )
        await session.execute(
            update(models.CharacterIdentityPackRecord)
            .where(
                models.CharacterIdentityPackRecord.id == identity_pack_id,
                models.CharacterIdentityPackRecord.workspace_id == scope.workspace_id,
                models.CharacterIdentityPackRecord.project_id == scope.project_id,
            )
            .values(latest_version_id=identity_version_id)
        )
        await session.commit()
    return {
        "pattern_id": pattern_id,
        "pattern_version_id": pattern_version_id,
        "pattern_checksum": pattern_checksum,
        "style_pattern_id": style_pattern_id,
        "style_pattern_version_id": style_pattern_version_id,
        "style_pattern_checksum": style_pattern_checksum,
        "style_pattern_definition": style_pattern.model_dump(mode="json"),
        "style_asset_id": style_asset_id,
        "style_asset_checksum": style_asset_checksum,
        "identity_pack_id": identity_pack_id,
        "identity_version_id": identity_version_id,
        "identity_checksum": identity.checksum,
    }


async def _delete_postgres_style_fixture(
    factory: async_sessionmaker[Any], scope: ScopeContext, fixture: dict[str, Any], pipeline_ids: list[str]
) -> None:
    """Delete only rows created by the REUSE-02 PostgreSQL gate."""

    async with factory() as session:
        if pipeline_ids:
            await session.execute(
                delete(models.PipelineOutputRecord).where(
                    models.PipelineOutputRecord.workspace_id == scope.workspace_id,
                    models.PipelineOutputRecord.project_id == scope.project_id,
                    models.PipelineOutputRecord.pipeline_run_id.in_(pipeline_ids),
                )
            )
            await session.execute(
                delete(models.PipelineManifestRecord).where(
                    models.PipelineManifestRecord.workspace_id == scope.workspace_id,
                    models.PipelineManifestRecord.project_id == scope.project_id,
                    models.PipelineManifestRecord.pipeline_run_id.in_(pipeline_ids),
                )
            )
            await session.execute(
                delete(models.PipelineStageRunRecord).where(
                    models.PipelineStageRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineStageRunRecord.project_id == scope.project_id,
                    models.PipelineStageRunRecord.pipeline_run_id.in_(pipeline_ids),
                )
            )
            await session.execute(
                delete(models.PipelineRunRecord).where(
                    models.PipelineRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineRunRecord.project_id == scope.project_id,
                    models.PipelineRunRecord.id.in_(pipeline_ids),
                )
            )
            await session.execute(
                delete(models.PipelinePlanRecord).where(
                    models.PipelinePlanRecord.workspace_id == scope.workspace_id,
                    models.PipelinePlanRecord.project_id == scope.project_id,
                    models.PipelinePlanRecord.id.in_(pipeline_ids),
                )
            )
        refs = (
            ("pattern", fixture["pattern_version_id"]),
            ("pattern", fixture["style_pattern_version_id"]),
            ("identity", fixture["identity_version_id"]),
            ("asset", fixture["style_asset_id"]),
        )
        for ref_type, ref_id in refs:
            await session.execute(
                delete(models.PipelineSourceRecord).where(
                    models.PipelineSourceRecord.workspace_id == scope.workspace_id,
                    models.PipelineSourceRecord.project_id == scope.project_id,
                    models.PipelineSourceRecord.ref_type == ref_type,
                    models.PipelineSourceRecord.ref_id == ref_id,
                )
            )
        await session.execute(
            update(models.PatternRecord)
            .where(
                models.PatternRecord.id.in_((fixture["pattern_id"], fixture["style_pattern_id"])),
                models.PatternRecord.workspace_id == scope.workspace_id,
                models.PatternRecord.project_id == scope.project_id,
            )
            .values(latest_version_id=None)
        )
        await session.execute(
            update(models.CharacterIdentityPackRecord)
            .where(
                models.CharacterIdentityPackRecord.id == fixture["identity_pack_id"],
                models.CharacterIdentityPackRecord.workspace_id == scope.workspace_id,
                models.CharacterIdentityPackRecord.project_id == scope.project_id,
            )
            .values(latest_version_id=None)
        )
        for table, row_id in (
            (models.CharacterIdentityVersionRecord, fixture["identity_version_id"]),
            (models.CharacterIdentityPackRecord, fixture["identity_pack_id"]),
            (models.PatternVersionRecord, fixture["style_pattern_version_id"]),
            (models.PatternVersionRecord, fixture["pattern_version_id"]),
            (models.PatternRecord, fixture["style_pattern_id"]),
            (models.PatternRecord, fixture["pattern_id"]),
            (models.Asset, fixture["style_asset_id"]),
        ):
            await session.execute(
                delete(table).where(
                    table.id == row_id,
                    table.workspace_id == scope.workspace_id,
                    table.project_id == scope.project_id,
                )
            )
        await session.commit()


async def _seed_postgres_identity_fixture(
    factory: async_sessionmaker[Any], scope: ScopeContext
) -> dict[str, Any]:
    """Create disposable published identity rows for the REUSE-03 PG gate."""

    pattern_id = opaque_id("pat")
    pattern_version_id = opaque_id("ptv")
    pack_id = opaque_id("idp")
    identity_version_id = opaque_id("idv")
    reference_id = opaque_id("ref")
    reference_asset_id = opaque_id("ast")
    mask_asset_id = opaque_id("ast")
    pattern = PatternVersion(
        version_id=pattern_version_id,
        pattern_id=pattern_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        version=1,
        pose="front",
        composition="center",
    )
    identity_ref = IdentityReference(
        reference_id=reference_id,
        asset_id=reference_asset_id,
        mask_asset_id=mask_asset_id,
        approved=True,
        rejected=False,
    )
    identity = CharacterIdentityVersion(
        version_id=identity_version_id,
        pack_id=pack_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        version=1,
        references=(identity_ref,),
        status="published",
        immutable=True,
    )
    from apps.api.main import _core_pattern_version_payload

    pattern_checksum = _core_pattern_version_payload(pattern)["checksum"]
    async with factory() as session:
        session.add(
            models.PatternRecord(
                id=pattern_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="REUSE-03 pipeline pattern",
                status="draft",
            )
        )
        session.add(
            models.PatternVersionRecord(
                id=pattern_version_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                pattern_id=pattern_id,
                version=1,
                definition_json=pattern.model_dump(mode="json"),
                source_type=None,
                source_asset_id=None,
                source_output_version_id=None,
                checksum=pattern_checksum,
                status="draft",
                immutable=True,
            )
        )
        session.add(
            models.CharacterIdentityPackRecord(
                id=pack_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="REUSE-03 published identity",
                status="published",
                references_json=[identity_ref.model_dump(mode="json")],
            )
        )
        session.add(
            models.CharacterIdentityVersionRecord(
                id=identity_version_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                pack_id=pack_id,
                version=1,
                references_json=[identity_ref.model_dump(mode="json")],
                traits_json=[],
                must_preserve_json=[],
                may_vary_json=[],
                avoid_json=[],
                prompt="",
                negative_prompt="",
                checksum=identity.checksum,
                status="published",
                immutable=True,
            )
        )
        for asset_id, checksum, label in (
            (reference_asset_id, "c" * 64, "reference"),
            (mask_asset_id, "d" * 64, "mask"),
        ):
            session.add(
                models.Asset(
                    id=asset_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    checksum=checksum,
                    mime_type="image/png",
                    byte_size=1,
                    width=1,
                    height=1,
                    storage_key=f"reuse-03/{label}/{asset_id}",
                    state="ready",
                    source="upload",
                    metadata_json={},
                    provenance_json={},
                )
            )
        await session.flush()
        await session.execute(
            update(models.PatternRecord)
            .where(
                models.PatternRecord.id == pattern_id,
                models.PatternRecord.workspace_id == scope.workspace_id,
                models.PatternRecord.project_id == scope.project_id,
            )
            .values(latest_version_id=pattern_version_id)
        )
        await session.execute(
            update(models.CharacterIdentityPackRecord)
            .where(
                models.CharacterIdentityPackRecord.id == pack_id,
                models.CharacterIdentityPackRecord.workspace_id == scope.workspace_id,
                models.CharacterIdentityPackRecord.project_id == scope.project_id,
            )
            .values(latest_version_id=identity_version_id)
        )
        await session.commit()
    return {
        "pattern_id": pattern_id,
        "pattern_version_id": pattern_version_id,
        "pattern_checksum": pattern_checksum,
        "pack_id": pack_id,
        "identity_version_id": identity_version_id,
        "identity_checksum": identity.checksum,
        "reference_asset_id": reference_asset_id,
        "reference_asset_checksum": "c" * 64,
        "mask_asset_id": mask_asset_id,
        "mask_asset_checksum": "d" * 64,
    }


async def _delete_postgres_identity_fixture(
    factory: async_sessionmaker[Any], scope: ScopeContext, fixture: dict[str, Any], pipeline_ids: list[str]
) -> None:
    """Delete only rows created by the REUSE-03 PostgreSQL gate."""

    async with factory() as session:
        if pipeline_ids:
            await session.execute(
                delete(models.PipelineOutputRecord).where(
                    models.PipelineOutputRecord.workspace_id == scope.workspace_id,
                    models.PipelineOutputRecord.project_id == scope.project_id,
                    models.PipelineOutputRecord.pipeline_run_id.in_(pipeline_ids),
                )
            )
            await session.execute(
                delete(models.PipelineManifestRecord).where(
                    models.PipelineManifestRecord.workspace_id == scope.workspace_id,
                    models.PipelineManifestRecord.project_id == scope.project_id,
                    models.PipelineManifestRecord.pipeline_run_id.in_(pipeline_ids),
                )
            )
            await session.execute(
                delete(models.PipelineStageRunRecord).where(
                    models.PipelineStageRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineStageRunRecord.project_id == scope.project_id,
                    models.PipelineStageRunRecord.pipeline_run_id.in_(pipeline_ids),
                )
            )
            await session.execute(
                delete(models.PipelineRunRecord).where(
                    models.PipelineRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineRunRecord.project_id == scope.project_id,
                    models.PipelineRunRecord.id.in_(pipeline_ids),
                )
            )
            await session.execute(
                delete(models.PipelinePlanRecord).where(
                    models.PipelinePlanRecord.workspace_id == scope.workspace_id,
                    models.PipelinePlanRecord.project_id == scope.project_id,
                    models.PipelinePlanRecord.id.in_(pipeline_ids),
                )
            )
        await session.execute(
            delete(models.PipelineSourceRecord).where(
                models.PipelineSourceRecord.workspace_id == scope.workspace_id,
                models.PipelineSourceRecord.project_id == scope.project_id,
                models.PipelineSourceRecord.ref_id.in_(
                    (
                        fixture["pattern_version_id"],
                        fixture["identity_version_id"],
                        fixture["reference_asset_id"],
                        fixture["mask_asset_id"],
                    )
                ),
            )
        )
        await session.execute(
            update(models.PatternRecord)
            .where(
                models.PatternRecord.id == fixture["pattern_id"],
                models.PatternRecord.workspace_id == scope.workspace_id,
                models.PatternRecord.project_id == scope.project_id,
            )
            .values(latest_version_id=None)
        )
        await session.execute(
            update(models.CharacterIdentityPackRecord)
            .where(
                models.CharacterIdentityPackRecord.id == fixture["pack_id"],
                models.CharacterIdentityPackRecord.workspace_id == scope.workspace_id,
                models.CharacterIdentityPackRecord.project_id == scope.project_id,
            )
            .values(latest_version_id=None)
        )
        for table, row_id in (
            (models.CharacterIdentityVersionRecord, fixture["identity_version_id"]),
            (models.CharacterIdentityPackRecord, fixture["pack_id"]),
            (models.PatternVersionRecord, fixture["pattern_version_id"]),
            (models.PatternRecord, fixture["pattern_id"]),
            (models.Asset, fixture["reference_asset_id"]),
            (models.Asset, fixture["mask_asset_id"]),
        ):
            await session.execute(
                delete(table).where(
                    table.id == row_id,
                    table.workspace_id == scope.workspace_id,
                    table.project_id == scope.project_id,
                )
            )
        await session.commit()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_reuse_03_real_postgres_identity_binding_restart_and_executor_fence() -> None:
    """REUSE-03 gate: published identity pin survives restart and fences side effects."""

    engine = create_async_engine(os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"])
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope = await _writable_scope(factory)
    if scope is None:
        await engine.dispose()
        pytest.skip("dedicated PostgreSQL database has no writable project membership")

    fixture: dict[str, Any] | None = None
    pipeline_ids: list[str] = []
    try:
        fixture = await _seed_postgres_identity_fixture(factory, scope)
        owner_store = PostgresPipelineStore(factory)
        plan = await owner_store.create_pipeline(
            scope,
            {
                "pattern_ref": {
                    "ref_type": "pattern",
                    "ref_id": fixture["pattern_version_id"],
                    "checksum": fixture["pattern_checksum"],
                }
            },
            idempotency_key=f"reuse03-identity-plan-{fixture['identity_version_id'][-8:]}",
        )
        pipeline_ids.append(plan.pipeline_id)
        owner_run = await owner_store.create_run(
            scope,
            plan.pipeline_id,
            identity_source={
                "source_type": "identity_version",
                "source_id": fixture["identity_version_id"],
                "mode": "change",
            },
            idempotency_key=f"reuse03-identity-run-{fixture['identity_version_id'][-8:]}",
            execute=False,
        )
        pipeline_ids.append(owner_run.pipeline_run_id)
        assert owner_run.identity_binding is not None
        assert owner_run.identity_binding.identity_version_id == fixture["identity_version_id"]
        assert {asset.asset_id for asset in owner_run.identity_binding.backing_assets} == {
            fixture["reference_asset_id"],
            fixture["mask_asset_id"],
        }

        # A fresh worker must hydrate the server-owned binding from the DB;
        # browser-provided checksums or backing Asset lists are never needed.
        fresh_store = PostgresPipelineStore(factory)
        hydrated = await fresh_store.get_run(scope, owner_run.pipeline_run_id)
        assert hydrated.identity_binding == owner_run.identity_binding

        worker_scope = scope.model_copy(
            update={
                "principal_id": opaque_id("prn"),
                "session_id": opaque_id("ses"),
                "role": MembershipRole.WORKER,
            }
        )
        executor = _CountingReceiptExecutor()
        worker_store = PostgresPipelineStore(factory, executor=executor)
        executor.store = worker_store
        stage_one = next(stage for stage in hydrated.stage_runs if stage.stage_index == 1)
        lease_one = await worker_store.claim_stage(worker_scope, stage_one.stage_run_id, opaque_id("wrk"))
        await worker_store.complete_stage(
            worker_scope,
            stage_one.stage_run_id,
            lease_one.lease_owner or "",
            lease_one.fencing_token,
        )
        calls_after_stage_one = executor.calls
        assert calls_after_stage_one == 1

        current = await worker_store.get_run(scope, owner_run.pipeline_run_id)
        stage_two = next(stage for stage in current.stage_runs if stage.stage_index == 2)
        lease_two = await worker_store.claim_stage(worker_scope, stage_two.stage_run_id, opaque_id("wrk"))

        # Mutate a backing Asset after the worker has claimed Stage 2.  The
        # executor fence must re-resolve the identity binding immediately
        # before provider invocation and quarantine the durable rows without a
        # side effect.
        async with factory() as session:
            await session.execute(
                update(models.Asset)
                .where(
                    models.Asset.id == fixture["reference_asset_id"],
                    models.Asset.workspace_id == scope.workspace_id,
                    models.Asset.project_id == scope.project_id,
                )
                .values(checksum="e" * 64)
            )
            await session.commit()

        with pytest.raises(StaleInputError):
            await worker_store.complete_stage(
                worker_scope,
                stage_two.stage_run_id,
                lease_two.lease_owner or "",
                lease_two.fencing_token,
            )
        assert executor.calls == calls_after_stage_one
        async with factory() as session:
            stale_stage = await session.scalar(
                select(models.PipelineStageRunRecord).where(
                    models.PipelineStageRunRecord.id == stage_two.stage_run_id,
                    models.PipelineStageRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineStageRunRecord.project_id == scope.project_id,
                )
            )
            stale_run = await session.scalar(
                select(models.PipelineRunRecord).where(
                    models.PipelineRunRecord.id == owner_run.pipeline_run_id,
                    models.PipelineRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineRunRecord.project_id == scope.project_id,
                )
            )
        assert stale_stage is not None
        assert stale_stage.status == "quarantined"
        assert stale_stage.stage_json.get("error_code") == "stale_input"
        assert stale_stage.lease_owner is None
        assert stale_stage.lease_expires_at is None
        assert stale_run is not None and stale_run.status == "quarantined"
    finally:
        if fixture is not None:
            await _delete_postgres_identity_fixture(factory, scope, fixture, pipeline_ids)
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_reuse03_pg_pipeline_executor_stage2_completes_with_identity_provenance(tmp_path: Path) -> None:
    """The production PipelineExecutor receipt closes the PG identity path."""

    engine = create_async_engine(os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"])
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope = await _writable_scope(factory)
    if scope is None:
        await engine.dispose()
        pytest.skip("dedicated PostgreSQL database has no writable project membership")

    fixture: dict[str, Any] | None = None
    pipeline_ids: list[str] = []
    try:
        fixture = await _seed_postgres_identity_fixture(factory, scope)
        registry = WorkflowRegistry()
        versions = tuple(
            registry.register(
                WorkflowDefinitionInput(
                    name=f"REUSE-03 PG executor stage {stage_index}",
                    input_slots=("source",),
                    output_slots=("output",),
                    graph_template={"stage_label": f"reuse03-pg-stage-{stage_index}"},
                )
            ).version_id
            for stage_index in range(1, 4)
        )
        stage_types = ("composition", "identity_replace", "repair")
        stage_outputs = ("composition_draft", "character_replaced", "final_output")
        stage_contracts = [
            {
                "stage_id": opaque_id("stg"),
                "stage_index": stage_index,
                "stage_type": stage_type,
                "adapter": f"comfy.reuse03.{stage_type}.v1",
                "workflow_definition_version": version_id,
                "inputs": ("pattern",) if stage_index == 1 else (("composition_draft", "identity") if stage_index == 2 else ("character_replaced",)),
                "outputs": (stage_outputs[stage_index - 1],),
                "optional": False,
                "required": True,
            }
            for stage_index, (stage_type, version_id) in enumerate(zip(stage_types, versions), start=1)
        ]
        owner_store = PostgresPipelineStore(factory)
        plan = await owner_store.create_pipeline(
            scope,
            {
                "pattern_ref": {
                    "ref_type": "pattern",
                    "ref_id": fixture["pattern_version_id"],
                    "checksum": fixture["pattern_checksum"],
                },
                "stage_contracts": stage_contracts,
            },
            idempotency_key=f"reuse03-pg-executor-plan-{fixture['identity_version_id'][-8:]}",
        )
        pipeline_ids.append(plan.pipeline_id)
        run = await owner_store.create_run(
            scope,
            plan.pipeline_id,
            identity_source={
                "source_type": "identity_version",
                "source_id": fixture["identity_version_id"],
                "mode": "change",
            },
            idempotency_key=f"reuse03-pg-executor-run-{fixture['identity_version_id'][-8:]}",
            execute=False,
        )
        pipeline_ids.append(run.pipeline_run_id)

        from generation_studio.comfy import HttpComfyAdapter

        worker_scope = scope.model_copy(
            update={
                "principal_id": opaque_id("prn"),
                "session_id": opaque_id("ses"),
                "role": MembershipRole.WORKER,
            }
        )
        worker_store = PostgresPipelineStore(factory)
        async with FakeComfyServer(delay_seconds=0.0) as fake:
            executor = PipelineExecutor(
                HttpComfyAdapter(fake.url),
                CasStorage(tmp_path),
                registry,
                pipeline_store=worker_store,
                config=PipelineExecutionConfig(poll_seconds=0.0),
            )
            worker_store.executor = executor
            stage_one = next(stage for stage in run.stage_runs if stage.stage_index == 1)
            lease_one = await worker_store.claim_stage(worker_scope, stage_one.stage_run_id, opaque_id("wrk"))
            await worker_store.start_stage(worker_scope, stage_one.stage_run_id, lease_one.lease_owner or "", lease_one.fencing_token)
            stage_one_receipt = await executor.execute_stage(
                scope=worker_scope,
                run=worker_store._get_run(worker_scope, run.pipeline_run_id),
                stage=worker_store._get_stage(worker_scope, stage_one.stage_run_id),
            )
            assert isinstance(stage_one_receipt, PipelineExecutionReceipt)
            assert "identity_binding" not in stage_one_receipt.execution_manifest.provenance
            await worker_store.complete_stage(
                worker_scope,
                stage_one.stage_run_id,
                lease_one.lease_owner or "",
                lease_one.fencing_token,
                output=stage_one_receipt.output,
                execution_manifest=stage_one_receipt.execution_manifest,
            )

            current = worker_store._get_run(worker_scope, run.pipeline_run_id)
            stage_two = next(stage for stage in current.stage_runs if stage.stage_index == 2)
            lease_two = await worker_store.claim_stage(worker_scope, stage_two.stage_run_id, opaque_id("wrk"))
            await worker_store.start_stage(worker_scope, stage_two.stage_run_id, lease_two.lease_owner or "", lease_two.fencing_token)
            stage_two_receipt = await executor.execute_stage(
                scope=worker_scope,
                run=worker_store._get_run(worker_scope, run.pipeline_run_id),
                stage=worker_store._get_stage(worker_scope, stage_two.stage_run_id),
            )
            assert isinstance(stage_two_receipt, PipelineExecutionReceipt)
            assert current.identity_binding is not None
            assert stage_two_receipt.execution_manifest.provenance["identity_binding"] == current.identity_binding.model_dump(mode="json")
            completed = await worker_store.complete_stage(
                worker_scope,
                stage_two.stage_run_id,
                lease_two.lease_owner or "",
                lease_two.fencing_token,
                output=stage_two_receipt.output,
                execution_manifest=stage_two_receipt.execution_manifest,
            )
            assert completed.status == "succeeded"
            assert completed.manifest is not None
            assert completed.manifest.execution_manifest.provenance["identity_binding"] == current.identity_binding.model_dump(mode="json")
    finally:
        if fixture is not None:
            await _delete_postgres_identity_fixture(factory, scope, fixture, pipeline_ids)
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_reuse_02_real_postgres_style_binding_restart_and_stale() -> None:
    """PC-A2 gate: durable style pin survives restart and stale claim fences.

    The owner creates a Plan/Run against an immutable PatternVersion backed by
    a canonical Asset.  A fresh process hydrates the exact server binding and
    executes one stage with a typed receipt.  Mutating either the canonical
    style version or its backing Asset then causes a fresh worker's claim to
    quarantine the DB stage/run before the executor is invoked.
    """

    engine = create_async_engine(os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"])
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope = await _writable_scope(factory)
    if scope is None:
        await engine.dispose()
        pytest.skip("dedicated PostgreSQL database has no writable project membership")

    fixture: dict[str, Any] | None = None
    pipeline_ids: list[str] = []
    try:
        fixture = await _seed_postgres_style_fixture(factory, scope)
        owner_store = PostgresPipelineStore(factory)
        plan = await owner_store.create_pipeline(
            scope,
            {
                "pattern_ref": {
                    "ref_type": "pattern",
                    "ref_id": fixture["pattern_version_id"],
                    "checksum": fixture["pattern_checksum"],
                },
                "style_source": {
                    "source_type": "pattern_version",
                    "source_id": fixture["style_pattern_version_id"],
                    "weight": 0.65,
                    "mode": "change",
                },
            },
            idempotency_key=f"reuse02-style-plan-{fixture['pattern_version_id'][-8:]}",
        )
        pipeline_ids.append(plan.pipeline_id)
        binding = plan.style_binding
        assert binding is not None
        assert binding.style_source_type == "pattern_version"
        assert binding.style_source_id == fixture["style_pattern_version_id"]
        assert binding.style_asset_id == fixture["style_asset_id"]
        assert binding.style_asset_checksum == fixture["style_asset_checksum"]

        identity_ref = {
            "ref_type": "identity",
            "ref_id": fixture["identity_version_id"],
            "checksum": fixture["identity_checksum"],
        }
        owner_run = await owner_store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref=identity_ref,
            idempotency_key=f"reuse02-style-run-{fixture['identity_version_id'][-8:]}",
            skip_optional_stages=(3,),
            execute=False,
        )
        pipeline_ids.append(owner_run.pipeline_run_id)

        # A process restart must hydrate the immutable style binding from the
        # durable aggregate rather than reconstructing it from browser fields.
        fresh_store = PostgresPipelineStore(factory)
        hydrated_plan = await fresh_store.get_pipeline(scope, plan.pipeline_id)
        hydrated_run = await fresh_store.get_run(scope, owner_run.pipeline_run_id)
        assert hydrated_plan.style_binding == binding
        assert hydrated_run.style_binding == binding

        worker_scope = scope.model_copy(
            update={
                "principal_id": opaque_id("prn"),
                "session_id": opaque_id("ses"),
                "role": MembershipRole.WORKER,
            }
        )
        executor = _CountingReceiptExecutor()
        worker_store = PostgresPipelineStore(factory, executor=executor)
        executor.store = worker_store
        processed = await worker_store.process_next(worker_scope, worker_id=opaque_id("wrk"))
        assert processed is not None
        persisted = await PostgresPipelineStore(factory).get_run(scope, owner_run.pipeline_run_id)
        stage_one = next(stage for stage in persisted.stage_runs if stage.stage_index == 1)
        assert stage_one.status == "succeeded"
        assert stage_one.manifest is not None
        assert stage_one.manifest.style_binding == binding

        # First stale case: canonical immutable PatternVersion content changed.
        stale_source_run = await owner_store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref=identity_ref,
            idempotency_key=f"reuse02-style-source-stale-{fixture['identity_version_id'][-8:]}",
            skip_optional_stages=(3,),
            execute=False,
        )
        pipeline_ids.append(stale_source_run.pipeline_run_id)
        stale_source_stage_id = next(
            stage.stage_run_id for stage in stale_source_run.stage_runs if stage.stage_index == 1
        )
        mutated_definition = dict(fixture["style_pattern_definition"])
        mutated_definition["composition"] = "mutated-after-plan"
        async with factory() as session:
            await session.execute(
                update(models.PatternVersionRecord)
                .where(
                    models.PatternVersionRecord.id == fixture["style_pattern_version_id"],
                    models.PatternVersionRecord.workspace_id == scope.workspace_id,
                    models.PatternVersionRecord.project_id == scope.project_id,
                )
                .values(definition_json=mutated_definition)
            )
            await session.commit()
        stale_executor = _CountingReceiptExecutor()
        stale_worker = PostgresPipelineStore(factory, executor=stale_executor)
        stale_executor.store = stale_worker
        with pytest.raises(StaleInputError):
            await stale_worker.claim_stage(worker_scope, stale_source_stage_id, opaque_id("wrk"))
        assert stale_executor.calls == 0
        async with factory() as session:
            stale_stage = await session.scalar(
                select(models.PipelineStageRunRecord).where(
                    models.PipelineStageRunRecord.id == stale_source_stage_id,
                    models.PipelineStageRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineStageRunRecord.project_id == scope.project_id,
                )
            )
            stale_row = await session.scalar(
                select(models.PipelineRunRecord).where(
                    models.PipelineRunRecord.id == stale_source_run.pipeline_run_id,
                    models.PipelineRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineRunRecord.project_id == scope.project_id,
                )
            )
        assert stale_stage is not None and stale_stage.status == "quarantined"
        assert stale_row is not None and stale_row.status == "quarantined"

        # Restore the canonical source so a second run can isolate backing
        # Asset mutation as the stale input.
        async with factory() as session:
            await session.execute(
                update(models.PatternVersionRecord)
                .where(
                    models.PatternVersionRecord.id == fixture["style_pattern_version_id"],
                    models.PatternVersionRecord.workspace_id == scope.workspace_id,
                    models.PatternVersionRecord.project_id == scope.project_id,
                )
                .values(definition_json=fixture["style_pattern_definition"])
            )
            await session.commit()
        stale_asset_run = await owner_store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref=identity_ref,
            idempotency_key=f"reuse02-style-asset-stale-{fixture['identity_version_id'][-8:]}",
            skip_optional_stages=(3,),
            execute=False,
        )
        pipeline_ids.append(stale_asset_run.pipeline_run_id)
        stale_asset_stage_id = next(
            stage.stage_run_id for stage in stale_asset_run.stage_runs if stage.stage_index == 1
        )
        async with factory() as session:
            await session.execute(
                update(models.Asset)
                .where(
                    models.Asset.id == fixture["style_asset_id"],
                    models.Asset.workspace_id == scope.workspace_id,
                    models.Asset.project_id == scope.project_id,
                )
                .values(checksum="b" * 64)
            )
            await session.commit()
        stale_asset_executor = _CountingReceiptExecutor()
        stale_asset_worker = PostgresPipelineStore(factory, executor=stale_asset_executor)
        stale_asset_executor.store = stale_asset_worker
        with pytest.raises(StaleInputError):
            await stale_asset_worker.claim_stage(worker_scope, stale_asset_stage_id, opaque_id("wrk"))
        assert stale_asset_executor.calls == 0
        async with factory() as session:
            stale_asset_stage = await session.scalar(
                select(models.PipelineStageRunRecord).where(
                    models.PipelineStageRunRecord.id == stale_asset_stage_id,
                    models.PipelineStageRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineStageRunRecord.project_id == scope.project_id,
                )
            )
            stale_asset_row = await session.scalar(
                select(models.PipelineRunRecord).where(
                    models.PipelineRunRecord.id == stale_asset_run.pipeline_run_id,
                    models.PipelineRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineRunRecord.project_id == scope.project_id,
                )
            )
        assert stale_asset_stage is not None and stale_asset_stage.status == "quarantined"
        assert stale_asset_row is not None and stale_asset_row.status == "quarantined"
    finally:
        if fixture is not None:
            await _delete_postgres_style_fixture(factory, scope, fixture, pipeline_ids)
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_reuse_02_real_postgres_style_rerun_preserves_binding() -> None:
    """A durable partial rerun carries the exact server-owned style pin."""

    engine = create_async_engine(os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"])
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope = await _writable_scope(factory)
    if scope is None:
        await engine.dispose()
        pytest.skip("dedicated PostgreSQL database has no writable project membership")
    fixture: dict[str, Any] | None = None
    pipeline_ids: list[str] = []
    try:
        fixture = await _seed_postgres_style_fixture(factory, scope)
        store = PostgresPipelineStore(factory)
        plan = await store.create_pipeline(
            scope,
            {
                "pattern_ref": {
                    "ref_type": "pattern",
                    "ref_id": fixture["pattern_version_id"],
                    "checksum": fixture["pattern_checksum"],
                },
                "style_source": {
                    "source_type": "pattern_version",
                    "source_id": fixture["style_pattern_version_id"],
                    "weight": 0.4,
                    "mode": "keep",
                },
            },
            idempotency_key=f"reuse02-style-rerun-plan-{fixture['pattern_version_id'][-8:]}",
        )
        pipeline_ids.append(plan.pipeline_id)
        identity_ref = {
            "ref_type": "identity",
            "ref_id": fixture["identity_version_id"],
            "checksum": fixture["identity_checksum"],
        }
        parent = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref=identity_ref,
            idempotency_key=f"reuse02-style-rerun-parent-{fixture['identity_version_id'][-8:]}",
            execute=False,
        )
        pipeline_ids.append(parent.pipeline_run_id)
        fresh = PostgresPipelineStore(factory)
        child = await fresh.rerun_from_stage(
            scope,
            parent.pipeline_run_id,
            stage_index=2,
            identity_ref=identity_ref,
            idempotency_key=f"reuse02-style-rerun-child-{fixture['identity_version_id'][-8:]}",
            execute=False,
        )
        pipeline_ids.append(child.pipeline_run_id)
        assert plan.style_binding is not None
        assert child.style_binding == plan.style_binding
        # ``execute=False`` on the durable store leaves the inherited
        # identity-neutral Stage 1 queued; rerun must carry that exact
        # upstream stage/contract rather than manufacturing a new output.
        assert child.stage_runs[0].stage_run_id == parent.stage_runs[0].stage_run_id
        assert child.stage_runs[0].status == parent.stage_runs[0].status == "queued"
        assert child.stage_runs[0].contract.bindings.get("style_mode") == "keep"
        # Keep mode is deliberately Stage-1-only; downstream contracts do not
        # receive the style input again.
        assert child.stage_runs[1].contract.bindings.get("style_mode") is None
    finally:
        if fixture is not None:
            await _delete_postgres_style_fixture(factory, scope, fixture, pipeline_ids)
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_real_postgres_pipeline_refs_restart_keep_and_stale() -> None:
    """Owner→fresh-worker PC01-A gate with browser mismatch and stale quarantine."""

    engine = create_async_engine(os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"])
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope = await _writable_scope(factory)
    if scope is None:
        await engine.dispose()
        pytest.skip("dedicated PostgreSQL database has no writable project membership")

    pattern_id = opaque_id("pat")
    pattern_version_id = opaque_id("ptv")
    pack_id = opaque_id("idp")
    identity_version_id = opaque_id("idv")
    composition_asset_id = opaque_id("ast")
    created_pipeline_ids: list[str] = []
    try:
        pattern = PatternVersion(
            version_id=pattern_version_id,
            pattern_id=pattern_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            version=1,
            pose="front",
            composition="center",
        )
        identity = CharacterIdentityVersion(
            version_id=identity_version_id,
            pack_id=pack_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            version=1,
        )
        async with factory() as session:
            session.add(
                models.PatternRecord(
                    id=pattern_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    label="PC01 acceptance pattern",
                    status="draft",
                )
            )
            # Deliberately retain a legacy/full-row checksum that differs from
            # the public semantic reference checksum.
            session.add(
                models.PatternVersionRecord(
                    id=pattern_version_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    pattern_id=pattern_id,
                    version=1,
                    definition_json=pattern.model_dump(mode="json"),
                    source_type=None,
                    source_asset_id=None,
                    source_output_version_id=None,
                    checksum="0" * 64,
                    status="draft",
                    immutable=True,
                )
            )
            session.add(
                models.CharacterIdentityPackRecord(
                    id=pack_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    label="PC01 acceptance identity",
                    status="draft",
                    references_json=[],
                )
            )
            session.add(
                models.CharacterIdentityVersionRecord(
                    id=identity_version_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    pack_id=pack_id,
                    version=1,
                    references_json=[],
                    traits_json=[],
                    must_preserve_json=[],
                    may_vary_json=[],
                    avoid_json=[],
                    prompt="",
                    negative_prompt="",
                    checksum=identity.checksum,
                    status="draft",
                    immutable=True,
                )
            )
            session.add(
                models.Asset(
                    id=composition_asset_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    checksum="b" * 64,
                    mime_type="image/png",
                    byte_size=1,
                    width=1,
                    height=1,
                    storage_key=f"pc01-acceptance/{composition_asset_id}",
                    state="ready",
                    source="upload",
                    metadata_json={},
                    provenance_json={},
                )
            )
            await session.flush()
            await session.execute(
                update(models.PatternRecord)
                .where(models.PatternRecord.id == pattern_id)
                .values(latest_version_id=pattern_version_id)
            )
            await session.execute(
                update(models.CharacterIdentityPackRecord)
                .where(models.CharacterIdentityPackRecord.id == pack_id)
                .values(latest_version_id=identity_version_id)
            )
            await session.commit()

        canonical_pattern_checksum = pattern_version_reference_checksum(pattern)
        owner_store = PostgresPipelineStore(factory)
        with pytest.raises(StaleInputError):
            await owner_store.create_pipeline(
                scope,
                {
                    "pattern_ref": {
                        "ref_type": "pattern",
                        "ref_id": pattern_version_id,
                        "checksum": "f" * 64,
                    }
                },
                idempotency_key=f"pc01-a-pattern-mismatch-{pattern_version_id[-8:]}",
            )
        async with factory() as session:
            assert await session.scalar(
                select(models.PipelinePlanRecord.id).where(
                    models.PipelinePlanRecord.workspace_id == scope.workspace_id,
                    models.PipelinePlanRecord.project_id == scope.project_id,
                    models.PipelinePlanRecord.idempotency_key
                    == f"pc01-a-pattern-mismatch-{pattern_version_id[-8:]}",
                )
            ) is None

        plan = await owner_store.create_pipeline(
            scope,
            {
                "pattern_ref": {
                    "ref_type": "pattern",
                    "ref_id": pattern_version_id,
                    "checksum": canonical_pattern_checksum,
                },
                "composition_source": {
                    "source_type": "asset",
                    "source_id": composition_asset_id,
                    "weight": 1.0,
                    "mode": "keep",
                },
            },
            idempotency_key=f"pc01-a-plan-{pattern_version_id[-8:]}",
        )
        created_pipeline_ids.append(plan.pipeline_id)
        with pytest.raises(StaleInputError):
            await owner_store.create_run(
                scope,
                plan.pipeline_id,
                identity_ref={
                    "ref_type": "identity",
                    "ref_id": identity_version_id,
                    "checksum": "e" * 64,
                },
                idempotency_key=f"pc01-a-identity-mismatch-{identity_version_id[-8:]}",
                execute=False,
            )

        owner_run = await owner_store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref={
                "ref_type": "identity",
                "ref_id": identity_version_id,
                "checksum": identity.checksum,
            },
            idempotency_key=f"pc01-a-run-{identity_version_id[-8:]}",
            skip_optional_stages=(3,),
            execute=False,
        )
        created_pipeline_ids.append(owner_run.pipeline_run_id)
        async with factory() as session:
            source_rows = (
                await session.scalars(
                    select(models.PipelineSourceRecord).where(
                        models.PipelineSourceRecord.workspace_id == scope.workspace_id,
                        models.PipelineSourceRecord.project_id == scope.project_id,
                        models.PipelineSourceRecord.ref_id.in_((pattern_version_id, identity_version_id)),
                    )
                )
            ).all()
        assert {str(row.ref_id) for row in source_rows} == {pattern_version_id, identity_version_id}
        assert next(row for row in source_rows if row.ref_id == pattern_version_id).checksum == canonical_pattern_checksum

        executor = _ReceiptExecutor()
        worker_scope = scope.model_copy(
            update={
                "principal_id": opaque_id("prn"),
                "session_id": opaque_id("ses"),
                "role": MembershipRole.WORKER,
            }
        )
        worker_store = PostgresPipelineStore(factory, executor=executor)
        executor.store = worker_store
        worker_run = await worker_store.process_next(worker_scope, worker_id="wrk_pc01_a_00000001")
        assert worker_run is not None
        assert next(stage for stage in worker_run.stage_runs if stage.stage_index == 1).attempt == 0
        assert next(stage for stage in worker_run.stage_runs if stage.stage_index == 2).status == "succeeded"

        stale_run = await owner_store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref={
                "ref_type": "identity",
                "ref_id": identity_version_id,
                "checksum": identity.checksum,
            },
            idempotency_key=f"pc01-a-stale-run-{identity_version_id[-8:]}",
            skip_optional_stages=(3,),
            execute=False,
        )
        created_pipeline_ids.append(stale_run.pipeline_run_id)
        stale_stage_id = next(stage.stage_run_id for stage in stale_run.stage_runs if stage.stage_index == 2)
        async with factory() as session:
            await session.execute(
                delete(models.PipelineSourceRecord).where(
                    models.PipelineSourceRecord.workspace_id == scope.workspace_id,
                    models.PipelineSourceRecord.project_id == scope.project_id,
                    models.PipelineSourceRecord.ref_type == "identity",
                    models.PipelineSourceRecord.ref_id == identity_version_id,
                )
            )
            await session.commit()

        with pytest.raises(StaleInputError):
            await worker_store.process_next(worker_scope, worker_id="wrk_pc01_a_00000001")
        async with factory() as session:
            stale_stage = await session.scalar(
                select(models.PipelineStageRunRecord).where(
                    models.PipelineStageRunRecord.id == stale_stage_id,
                    models.PipelineStageRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineStageRunRecord.project_id == scope.project_id,
                )
            )
            stale_row = await session.scalar(
                select(models.PipelineRunRecord).where(
                    models.PipelineRunRecord.id == stale_run.pipeline_run_id,
                    models.PipelineRunRecord.workspace_id == scope.workspace_id,
                    models.PipelineRunRecord.project_id == scope.project_id,
                )
            )
        assert stale_stage is not None and stale_stage.status == "quarantined"
        assert stale_row is not None and stale_row.status == "quarantined"
    finally:
        async with factory() as session:
            if created_pipeline_ids:
                await session.execute(
                    delete(models.PipelineOutputRecord).where(
                        models.PipelineOutputRecord.workspace_id == scope.workspace_id,
                        models.PipelineOutputRecord.project_id == scope.project_id,
                        models.PipelineOutputRecord.pipeline_run_id.in_(created_pipeline_ids),
                    )
                )
                await session.execute(
                    delete(models.PipelineManifestRecord).where(
                        models.PipelineManifestRecord.workspace_id == scope.workspace_id,
                        models.PipelineManifestRecord.project_id == scope.project_id,
                        models.PipelineManifestRecord.pipeline_run_id.in_(created_pipeline_ids),
                    )
                )
                await session.execute(
                    delete(models.PipelineStageRunRecord).where(
                        models.PipelineStageRunRecord.workspace_id == scope.workspace_id,
                        models.PipelineStageRunRecord.project_id == scope.project_id,
                        models.PipelineStageRunRecord.pipeline_run_id.in_(created_pipeline_ids),
                    )
                )
                await session.execute(
                    delete(models.PipelineRunRecord).where(
                        models.PipelineRunRecord.workspace_id == scope.workspace_id,
                        models.PipelineRunRecord.project_id == scope.project_id,
                        models.PipelineRunRecord.id.in_(created_pipeline_ids),
                    )
                )
                await session.execute(
                    delete(models.PipelinePlanRecord).where(
                        models.PipelinePlanRecord.workspace_id == scope.workspace_id,
                        models.PipelinePlanRecord.project_id == scope.project_id,
                        models.PipelinePlanRecord.id.in_(created_pipeline_ids),
                    )
                )
            await session.execute(
                delete(models.PipelineSourceRecord).where(
                    models.PipelineSourceRecord.workspace_id == scope.workspace_id,
                    models.PipelineSourceRecord.project_id == scope.project_id,
                    models.PipelineSourceRecord.ref_id.in_((pattern_version_id, identity_version_id)),
                )
            )
            await session.execute(
                update(models.CharacterIdentityPackRecord)
                .where(
                    models.CharacterIdentityPackRecord.id == pack_id,
                    models.CharacterIdentityPackRecord.workspace_id == scope.workspace_id,
                    models.CharacterIdentityPackRecord.project_id == scope.project_id,
                )
                .values(latest_version_id=None)
            )
            await session.execute(
                update(models.PatternRecord)
                .where(
                    models.PatternRecord.id == pattern_id,
                    models.PatternRecord.workspace_id == scope.workspace_id,
                    models.PatternRecord.project_id == scope.project_id,
                )
                .values(latest_version_id=None)
            )
            for table, row_id in (
                (models.CharacterIdentityVersionRecord, identity_version_id),
                (models.CharacterIdentityPackRecord, pack_id),
                (models.PatternVersionRecord, pattern_version_id),
                (models.PatternRecord, pattern_id),
                (models.Asset, composition_asset_id),
            ):
                await session.execute(
                    delete(table).where(
                        table.id == row_id,
                        table.workspace_id == scope.workspace_id,
                        table.project_id == scope.project_id,
                    )
                )
            await session.commit()
        await engine.dispose()
