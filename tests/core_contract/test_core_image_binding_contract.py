"""Core Image execution-binding contract tests.

These tests exercise the production-shaped Core aggregate boundary with the
explicit in-memory queue.  They intentionally inspect the immutable request
and manifest snapshots rather than only the returned batch header: a restart
must be able to route all six jobs from those pins without consulting browser
state or mutable profile defaults.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
from fastapi import HTTPException
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from apps.api.main import OutputSourceMetadata, _core_batch_item_payload, build_core_image_execution_binding
from generation_studio import models
from generation_studio.comfy import ComfyCapabilities
from generation_studio.core import InMemoryCoreStore, PostgresCoreStore
from generation_studio.domain import (
    BatchItem,
    CharacterIdentityVersion,
    DomainError,
    ImageExecutionBinding,
    ImageExecutionSelection,
    MembershipRole,
    PatternVersion,
    ScopeContext,
    body_digest,
    opaque_id,
    pattern_version_reference_checksum,
)
from generation_studio.queue import InMemoryRunQueue


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _binding() -> ImageExecutionBinding:
    selection = ImageExecutionSelection(
        image_model_selection_id=opaque_id("ims"),
        engine_id="comfy",
        family_id="sdxl",
        model_id=opaque_id("imd"),
        settings={"width": 1024, "height": 1024, "steps": 28},
    )
    return ImageExecutionBinding(
        image_selection=selection,
        image_model_descriptor_id=selection.model_id,
        provider_model_id="checkpoint/sdxl.safetensors",
        workflow_definition_id=opaque_id("wfd"),
        workflow_version_id=opaque_id("wfv"),
        workflow_definition_hash="a" * 64,
        compiled_graph_hash="b" * 64,
        compiler_version="core-image-compiler-v1",
        required_capability_ids=("CheckpointLoaderSimple",),
        required_model_ids=("sdxl-base",),
        required_custom_nodes=("ComfyUI",),
    )


def _seed_core_sources(store: InMemoryCoreStore, scope: ScopeContext) -> tuple[str, tuple[str, ...]]:
    identity_id = opaque_id("idv")
    identity = CharacterIdentityVersion(
        version_id=identity_id,
        pack_id=opaque_id("idp"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        version=1,
        status="published",
    )
    store.identity_versions[identity_id] = identity

    pattern_ids: list[str] = []
    for index in range(3):
        pattern = PatternVersion(
            version_id=opaque_id("ptv"),
            pattern_id=opaque_id("pat"),
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            version=1,
            pose=f"pose-{index}",
            composition=f"composition-{index}",
            status="published",
        )
        store.pattern_versions[pattern.version_id] = pattern
        pattern_ids.append(pattern.version_id)
    return identity_id, tuple(pattern_ids)


def test_builtin_image_binding_rejects_forged_definition_id() -> None:
    selection = {
        "image_model_selection_id": "ims_aaaaaaaaaaaa",
        "engine_id": "ien_aaaaaaaaaaaa",
        "family_id": "ifm_aaaaaaaaaaaa",
        "model_id": "imd_aaaaaaaaaaaa",
        "provider_model_id": "checkpoint.safetensors",
        "executor_kind": "comfy",
        "workflow_binding": {"workflow": "builtin_sdxl"},
        "settings": {},
    }
    workflow = {
        "workflow_definition_id": "wfd_forged_definition",
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "definition_hash": "a" * 64,
        "compiled_graph_hash": "b" * 64,
        "compiler_version": "core-image-compiler-v1",
        "compiled_graph": {"1": {"class_type": "CheckpointLoaderSimple"}},
    }
    with pytest.raises(HTTPException, match="workflow family"):
        build_core_image_execution_binding(selection, workflow)


@pytest.mark.parametrize(
    ("run_status", "public_status"),
    [("claimed", "running"), ("output_pending", "running"), ("quarantined", "failed")],
)
def test_batch_payload_hides_internal_run_states(run_status: str, public_status: str) -> None:
    item = BatchItem(
        batch_id="bat_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        identity_version_id="idv_aaaaaaaaaaaa",
        pattern_version_id="ptv_aaaaaaaaaaaa",
        render_profile_id="rpf_aaaaaaaaaaaa",
        seed=1,
        run_id="run_aaaaaaaaaaaa",
        manifest_id="man_aaaaaaaaaaaa",
        status=run_status,
    )
    assert _core_batch_item_payload(item, None)["status"] == public_status


def test_batch_item_payload_includes_server_owned_batch_source() -> None:
    item = BatchItem(
        batch_id="bat_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        identity_version_id="idv_aaaaaaaaaaaa",
        pattern_version_id="ptv_aaaaaaaaaaaa",
        render_profile_id="rpf_aaaaaaaaaaaa",
        seed=1,
        run_id="run_aaaaaaaaaaaa",
        manifest_id="man_aaaaaaaaaaaa",
    )
    payload = _core_batch_item_payload(item, None)
    # Validate the nested server-owned source against the API schema itself;
    # this catches accidental omission of required lineage fields from the
    # public BatchItem projection.
    source = OutputSourceMetadata.model_validate(payload["source"])
    assert source.source_type == "batch"
    assert payload["source"] == {
        "source_type": "batch",
        "source_id": item.item_id,
        "manifest_id": item.manifest_id,
        "parent_run_id": None,
    }


@pytest.mark.asyncio
async def test_bound_core_image_batch_pins_selection_workflow_and_source_checksums() -> None:
    """A bound 1×3×2 plan emits six identical execution pins with seed-only variation."""

    scope = _scope()
    queue = InMemoryRunQueue()
    store = InMemoryCoreStore(queue)
    identity_id, pattern_ids = _seed_core_sources(store, scope)
    binding = _binding()

    profile = await store.create_render_profile(
        scope,
        {
            "label": "bound-sdxl",
            "workflow_version_id": binding.workflow_version_id,
            "capability_ids": [],
            "image_execution_binding": binding.model_dump(mode="json"),
        },
        ComfyCapabilities("contract", "object-info", available=True),
    )
    plan = await store.preview_compose(
        scope,
        {
            "identity_version_id": identity_id,
            "pattern_version_ids": list(pattern_ids),
            "render_profile_id": profile.profile_id,
            "seeds": [101, 202],
            "prompt": "a stable prompt",
            "negative_prompt": "bad crop",
            "idempotency_key": "core-image-compose-001",
        },
    )

    assert plan.image_execution_binding is not None
    assert plan.execution_binding_checksum == binding.binding_checksum
    assert plan.identity_version_checksum == store.identity_versions[identity_id].checksum
    assert plan.pattern_version_checksums == {
        pattern_id: pattern_version_reference_checksum(store.pattern_versions[pattern_id])
        for pattern_id in pattern_ids
    }

    batch = await store.create_batch(
        scope,
        {"compose_plan_id": plan.compose_id, "idempotency_key": "core-image-batch-001"},
    )
    assert len(batch.items) == 6
    assert {(item.pattern_version_id, item.seed) for item in batch.items} == {
        (pattern_id, seed) for pattern_id in pattern_ids for seed in (101, 202)
    }

    runs = [queue._runs[item.run_id] for item in batch.items]
    assert len(runs) == 6
    assert {run.request_json["purpose"] for run in runs} == {"image_generation"}
    assert {run.request_json["output_kind"] for run in runs} == {"image"}
    assert {run.request_json["executor_kind"] for run in runs} == {"comfy"}
    assert {run.request_json["image_model_selection_id"] for run in runs} == {
        binding.image_selection.image_model_selection_id
    }
    assert {run.request_json["image_model_descriptor_id"] for run in runs} == {
        binding.image_model_descriptor_id
    }
    assert {run.request_json["provider_model_id"] for run in runs} == {binding.provider_model_id}
    assert {run.request_json["workflow_definition_id"] for run in runs} == {binding.workflow_definition_id}
    assert {run.request_json["workflow_version_id"] for run in runs} == {binding.workflow_version_id}
    assert {run.request_json["workflow_definition_hash"] for run in runs} == {binding.workflow_definition_hash}
    # ``workflow_hash`` is the worker compatibility alias for compiled graph.
    assert {run.request_json["workflow_hash"] for run in runs} == {binding.compiled_graph_hash}
    assert {run.request_json["compiled_graph_hash"] for run in runs} == {binding.compiled_graph_hash}
    assert {run.request_json["compiler_version"] for run in runs} == {binding.compiler_version}
    assert {run.request_json["execution_binding_checksum"] for run in runs} == {binding.binding_checksum}
    assert {run.request_json["identity_version_checksum"] for run in runs} == {plan.identity_version_checksum}
    assert {run.request_json["compose_plan_checksum"] for run in runs} == {plan.plan_checksum}

    # Every nested selection is a frozen copy with only the matrix seed
    # changed; browser-provided or process-default settings cannot drift.
    for run in runs:
        request = run.request_json
        assert request["pattern_version_checksum"] == plan.pattern_version_checksums[request["pattern_version_id"]]
        assert request["image_selection"]["image_model_selection_id"] == binding.image_selection.image_model_selection_id
        assert request["image_selection"]["model_id"] == binding.image_model_descriptor_id
        assert request["image_selection"]["settings"]["seed"] == request["seed"]
        assert request["prompt"] == plan.prompt
        assert request["negative_prompt"] == plan.negative_prompt

    manifests = [store._manifests[item.manifest_id] for item in batch.items]
    assert len(manifests) == 6
    for manifest in manifests:
        assert manifest["purpose"] == "image_generation"
        assert manifest["output_kind"] == "image"
        assert manifest["executor_kind"] == "comfy"
        assert manifest["workflow_definition_hash"] == binding.workflow_definition_hash
        assert manifest["workflow_hash"] == binding.compiled_graph_hash
        assert manifest["compiled_graph_hash"] == binding.compiled_graph_hash
        assert manifest["image_selection"]["image_model_selection_id"] == binding.image_selection.image_model_selection_id
        assert manifest["image_selection"]["settings"]["seed"] == manifest["seed"]
        assert manifest["request"]["compose_plan_checksum"] == plan.plan_checksum


@pytest.mark.asyncio
async def test_postgres_core_image_compose_fails_closed_without_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Production Core must not preview an image plan from an unbound profile."""

    scope = _scope()
    queue = InMemoryRunQueue()
    store = PostgresCoreStore(None, queue)
    identity_id, pattern_ids = _seed_core_sources(store, scope)
    profile = await InMemoryCoreStore.create_render_profile(
        store,
        scope,
        {
            "label": "unbound-production-profile",
            "workflow_version_id": opaque_id("wfv"),
            "capability_ids": [],
        },
        ComfyCapabilities("contract", "object-info", available=True),
        _registry_verified=True,
    )
    store.render_profiles[profile.profile_id] = profile

    async def _no_hydrate(_scope: ScopeContext) -> None:
        return None

    async def _registry_ok(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(store, "_hydrate", _no_hydrate)
    monkeypatch.setattr(store, "_require_registry_workflow", _registry_ok)
    with pytest.raises(DomainError, match="image execution binding"):
        await store.preview_compose(
            scope,
            {
                "identity_version_id": identity_id,
                "pattern_version_ids": list(pattern_ids),
                "render_profile_id": profile.profile_id,
                "seeds": [101, 202],
            },
        )


async def _pg_scope(factory: async_sessionmaker[Any]) -> ScopeContext | None:
    """Resolve one existing writable project without creating tenant data."""

    async with factory() as session:
        membership = await session.scalar(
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
            .order_by(models.ProjectMembership.created_at, models.ProjectMembership.principal_id)
        )
    if membership is None:
        return None
    return ScopeContext(
        principal_id=str(membership.principal_id),
        session_id=opaque_id("ses"),
        workspace_id=str(membership.workspace_id),
        project_id=str(membership.project_id),
        role=MembershipRole(str(membership.role)),
    )


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_pg_image_binding_crosswalk_persists_and_hydrates_after_restart() -> None:
    """A fresh PG Core store hydrates the durable RenderProfile crosswalk."""

    engine = create_async_engine(os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"])
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    binding_id: str | None = None
    scope = await _pg_scope(factory)
    if scope is None:
        await engine.dispose()
        pytest.skip("dedicated PostgreSQL database has no writable project membership")
    try:
        # Run only when 0037 is present; this keeps older acceptance databases
        # explicitly skipped rather than silently treating ORM failures as
        # evidence.
        async with engine.connect() as connection:
            table = await connection.scalar(text("select to_regclass('public.render_profile_image_bindings')"))
        if table is None:
            pytest.skip("Core Image binding migration 0037 is not applied")

        async with factory() as session:
            profile = await session.scalar(
                select(models.RenderProfileRecord)
                .where(
                    models.RenderProfileRecord.workspace_id == scope.workspace_id,
                    models.RenderProfileRecord.project_id == scope.project_id,
                    models.RenderProfileRecord.enabled.is_(True),
                    models.RenderProfileRecord.verification == "verified",
                )
                .order_by(models.RenderProfileRecord.created_at, models.RenderProfileRecord.id)
            )
            if profile is None:
                pytest.skip("dedicated PostgreSQL database has no verified render profile")
            workflow = await session.scalar(
                select(models.WorkflowVersion).where(
                    models.WorkflowVersion.id == profile.workflow_version_id,
                    models.WorkflowVersion.workspace_id == scope.workspace_id,
                    models.WorkflowVersion.project_id == scope.project_id,
                )
            )
            if workflow is None or workflow.definition_id is None:
                pytest.skip("verified profile workflow is not registered")

        suffix = opaque_id("key").split("_", 1)[1]
        selection = ImageExecutionSelection(
            image_model_selection_id=f"ims_pg_{suffix}",
            engine_id="comfy",
            family_id="sdxl",
            model_id=f"imd_pg_{suffix}",
            settings={"fixture": "core-image-binding"},
        )
        binding = ImageExecutionBinding(
            image_selection=selection,
            image_model_descriptor_id=selection.model_id,
            provider_model_id="fixture-sdxl-model",
            workflow_definition_id=str(workflow.definition_id),
            workflow_version_id=str(workflow.id),
            workflow_definition_hash=str(workflow.definition_hash),
            compiled_graph_hash=str(workflow.compiled_graph_hash),
            compiler_version=str(workflow.compiler_version),
        )
        binding_id = f"rpb_pg_{suffix}"
        request_digest = body_digest({"binding_id": binding_id, "scope": scope.project_id})
        async with factory() as session:
            session.add(
                models.RenderProfileImageBindingRecord(
                    id=binding_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    render_profile_id=profile.id,
                    image_model_selection_id=selection.image_model_selection_id,
                    image_model_descriptor_id=selection.model_id,
                    image_selection_json=binding.image_selection.model_dump(mode="json"),
                    provider_model_id=binding.provider_model_id,
                    executor_kind=binding.executor_kind,
                    workflow_definition_id=binding.workflow_definition_id,
                    workflow_version_id=binding.workflow_version_id,
                    workflow_hash=binding.workflow_definition_hash,
                    compiled_graph_hash=binding.compiled_graph_hash,
                    compiler_version=binding.compiler_version,
                    selection_capability_ids_json=[],
                    required_capability_ids_json=[],
                    required_model_ids_json=[],
                    required_custom_nodes_json=[],
                    binding_checksum=binding.binding_checksum,
                    immutable=True,
                    principal_id=scope.principal_id,
                    idempotency_key=f"core-image-binding-{suffix}",
                    request_digest=request_digest,
                )
            )
            await session.commit()

        # The store is intentionally fresh: only the durable crosswalk may
        # supply the profile binding after a process restart.
        restarted = PostgresCoreStore(factory, InMemoryRunQueue())
        await restarted._hydrate(scope)
        hydrated = restarted.render_profiles.get(profile.id)
        assert hydrated is not None
        assert hydrated.image_execution_binding is not None
        assert hydrated.image_execution_binding.binding_checksum == binding.binding_checksum
        assert hydrated.image_execution_binding.image_selection.image_model_selection_id == selection.image_model_selection_id
        assert hydrated.image_execution_binding.workflow_definition_hash == workflow.definition_hash
    finally:
        if binding_id is not None:
            async with factory() as session:
                await session.execute(
                    delete(models.RenderProfileImageBindingRecord).where(
                        models.RenderProfileImageBindingRecord.id == binding_id,
                        models.RenderProfileImageBindingRecord.workspace_id == scope.workspace_id,
                        models.RenderProfileImageBindingRecord.project_id == scope.project_id,
                    )
                )
                await session.commit()
        await engine.dispose()
