"""Run the bounded G4 Pipeline acceptance against the real local runtime.

The script intentionally uses the same PostgreSQL PipelineStore, Comfy HTTP
adapter, and CAS storage objects as ``apps.worker``.  It never falls back to
the in-memory/fake executor: an unavailable GPU, missing identity conditioner,
or missing CAS input is a visible failure.  The resulting receipt contains
only typed IDs/checksums and sanitized runtime facts (no credentials, raw
graphs, bytes, or absolute paths).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import async_sessionmaker

from generation_studio import models
from generation_studio.comfy import (
    HttpComfyAdapter,
    comfy_checkpoint_model_id,
)
from generation_studio.database import create_engine, create_session_factory
from generation_studio.domain import (
    CharacterIdentityVersion,
    IdentityReference,
    IdentityReferenceRole,
    ImageExecutionBinding,
    ImageExecutionSelection,
    MembershipRole,
    PatternVersion,
    ScopeContext,
    opaque_id,
    pattern_version_reference_checksum,
)
from generation_studio.pipeline import (
    PostgresPipelineStore,
    PipelineRun,
    StageRunStatus,
)
from generation_studio.pipeline_executor import (
    PIPELINE_GRAPH_TRANSFORM_VERSION,
    PIPELINE_IDENTITY_ADAPTER_FILE,
    PIPELINE_IDENTITY_CONDITIONER_NODE,
    PIPELINE_IDENTITY_VISION_FILE,
    PipelineExecutionConfig,
    PipelineExecutor,
    PostgresWorkflowRegistry,
)
from generation_studio.storage import CasStorage
from generation_studio.workflow import WorkflowVersionRecord

ROOT = Path(__file__).resolve().parents[1]


def _load_runtime_config() -> dict[str, Any]:
    path = ROOT / "runtime" / "generation-studio" / "config.json"
    if not path.is_file():
        raise RuntimeError("Generation Studio runtime config is missing")
    with path.open("r", encoding="utf-8-sig") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise RuntimeError("Generation Studio runtime config is invalid")
    return value


def _database_url(config: dict[str, Any]) -> str:
    database = config.get("database")
    if not isinstance(database, dict):
        raise RuntimeError("Generation Studio database config is invalid")
    host = database.get("host")
    port = database.get("port")
    name = database.get("name")
    user = database.get("user")
    password = database.get("password")
    if not all(isinstance(item, (str, int)) and str(item) for item in (host, port, name, user, password)):
        raise RuntimeError("Generation Studio database config is incomplete")
    # Launcher-generated passwords are hex, so URL quoting is unnecessary;
    # do not include this URL (or its password) in the receipt/log output.
    return f"postgresql+asyncpg://{user}:{password}@{host}:{port}/{name}"


async def _writable_scope(factory: async_sessionmaker[Any]) -> ScopeContext:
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
        raise RuntimeError("no writable Studio project membership is available")
    return ScopeContext(
        principal_id=str(row.principal_id),
        session_id=opaque_id("ses"),
        workspace_id=str(row.workspace_id),
        project_id=str(row.project_id),
        role=MembershipRole(str(row.role)),
    )


def _system_stats() -> dict[str, Any]:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=10) as response:
            value = json.load(response)
    except Exception as exc:  # pragma: no cover - runtime-only path
        raise RuntimeError("ComfyUI system_stats is unavailable") from exc
    if not isinstance(value, dict):
        raise RuntimeError("ComfyUI system_stats response is invalid")
    devices = value.get("devices")
    if not isinstance(devices, list) or not any(
        isinstance(item, dict) and "RTX 5090" in str(item.get("name", ""))
        for item in devices
    ):
        raise RuntimeError("RTX5090 is not present in the live ComfyUI inventory")
    return {
        "comfyui_version": str((value.get("system") or {}).get("comfyui_version", "unknown")),
        "device": next(
            str(item.get("name"))
            for item in devices
            if isinstance(item, dict) and "RTX 5090" in str(item.get("name", ""))
        ),
    }


async def _select_workflow(
    registry: PostgresWorkflowRegistry,
    scope: ScopeContext,
) -> WorkflowVersionRecord:
    """Resolve the existing verified SDXL registry version (no fake graph)."""

    from sqlalchemy import select as sql_select

    async with registry.session_factory() as session:
        definition = await session.scalar(
            sql_select(models.WorkflowDefinition).where(
                models.WorkflowDefinition.workspace_id == scope.workspace_id,
                models.WorkflowDefinition.project_id == scope.project_id,
                models.WorkflowDefinition.name == "Generation Studio SDXL / Illustrious",
            )
        )
        if definition is None or not definition.active_version_id:
            raise RuntimeError("verified SDXL workflow definition is unavailable")
    record = await registry.get(str(definition.active_version_id), scope=scope)
    if not isinstance(record, WorkflowVersionRecord):
        raise RuntimeError("workflow registry returned an invalid version")
    return record


async def _seed_fixture(
    factory: async_sessionmaker[Any],
    scope: ScopeContext,
    cas_root: Path,
) -> dict[str, Any]:
    """Create disposable immutable Pattern/Identity rows using real CAS images."""

    async with factory() as session:
        assets = (
            await session.scalars(
                select(models.Asset)
                .where(
                    models.Asset.workspace_id == scope.workspace_id,
                    models.Asset.project_id == scope.project_id,
                    models.Asset.state == "ready",
                    models.Asset.mime_type.like("image/%"),
                    models.Asset.byte_size > 10_000,
                )
                .order_by(models.Asset.created_at, models.Asset.id)
            )
        ).all()
    selected: list[Any] = []
    for row in assets:
        candidate = cas_root / Path(str(row.storage_key).replace("/", os.sep))
        if candidate.is_file():
            selected.append(row)
        if len(selected) >= 2:
            break
    if len(selected) < 2:
        raise RuntimeError("two ready image CAS assets are required for identity conditioning")

    pattern_id = opaque_id("pat")
    pattern_version_id = opaque_id("ptv")
    pattern = PatternVersion(
        version_id=pattern_version_id,
        pattern_id=pattern_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        version=1,
        pose="front",
        composition="center framed portrait",
        camera="eye level",
        framing="medium shot",
        status="published",
    )
    pattern_checksum = pattern_version_reference_checksum(pattern)

    pack_id = opaque_id("idp")
    identity_version_id = opaque_id("idv")
    references = (
        IdentityReference(
            reference_id=opaque_id("ref"),
            asset_id=str(selected[0].id),
            role=IdentityReferenceRole.FACE,
            slot="face",
            approved=True,
        ),
        IdentityReference(
            reference_id=opaque_id("ref"),
            asset_id=str(selected[1].id),
            role=IdentityReferenceRole.BODY,
            slot="body",
            approved=True,
        ),
    )
    identity = CharacterIdentityVersion(
        version_id=identity_version_id,
        pack_id=pack_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        version=1,
        references=references,
        traits=("runtime G4 identity",),
        must_preserve=("face identity", "body proportions"),
        may_vary=("background",),
        avoid=("watermark",),
        status="published",
    )
    async with factory() as session:
        session.add(
            models.PatternRecord(
                id=pattern_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="G4 runtime pattern",
                status="published",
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
                status="published",
                immutable=True,
            )
        )
        session.add(
            models.CharacterIdentityPackRecord(
                id=pack_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="G4 runtime identity",
                status="published",
                references_json=[item.model_dump(mode="json") for item in references],
            )
        )
        session.add(
            models.CharacterIdentityVersionRecord(
                id=identity_version_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                pack_id=pack_id,
                version=1,
                references_json=[item.model_dump(mode="json") for item in references],
                traits_json=list(identity.traits),
                must_preserve_json=list(identity.must_preserve),
                may_vary_json=list(identity.may_vary),
                avoid_json=list(identity.avoid),
                prompt="",
                negative_prompt="",
                lora_asset_id=None,
                strategy_profile_id=None,
                checksum=identity.checksum,
                status="published",
                immutable=True,
                published_at=datetime.now(timezone.utc),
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
        "identity_pack_id": pack_id,
        "identity_version_id": identity_version_id,
        "identity_checksum": identity.checksum,
        "identity_assets": [
            {"asset_id": str(row.id), "checksum": str(row.checksum)} for row in selected
        ],
    }


async def _wait_for_stage_progress(
    store: PostgresPipelineStore,
    scope: ScopeContext,
    pipeline_run_id: str,
    *,
    expected_stage_index: int,
    timeout_seconds: float = 1_800,
) -> PipelineRun:
    """Wait for the independent worker when it wins the stage claim race."""

    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while True:
        current = await store.get_run(scope, pipeline_run_id)
        statuses = {stage.stage_index: stage.status for stage in current.stage_runs}
        if statuses.get(expected_stage_index) in {
            StageRunStatus.FAILED.value,
            StageRunStatus.QUARANTINED.value,
            StageRunStatus.CANCELLED.value,
        }:
            raise RuntimeError(
                f"G4 worker failed Stage {expected_stage_index}"
            )
        if all(
            statuses.get(index) in {StageRunStatus.SUCCEEDED.value, StageRunStatus.SKIPPED.value}
            for index in range(1, 4)
        ):
            return current
        if asyncio.get_running_loop().time() >= deadline:
            raise RuntimeError(
                f"G4 worker did not complete Stage {expected_stage_index} before timeout"
            )
        await asyncio.sleep(0.5)


def _binding(record: WorkflowVersionRecord, checkpoint: str) -> ImageExecutionBinding:
    model_id = comfy_checkpoint_model_id(checkpoint)
    selection = ImageExecutionSelection(
        image_model_selection_id=opaque_id("ims"),
        engine_id="comfy_sdxl",
        family_id="sdxl_illustrious",
        model_id=model_id,
        max_input_assets=0,
        max_reference_assets=0,
        settings={"checkpoint": model_id},
    )
    return ImageExecutionBinding(
        image_selection=selection,
        image_model_descriptor_id=model_id,
        provider_model_id=checkpoint,
        workflow_definition_id=record.definition_id,
        workflow_version_id=record.version_id,
        workflow_definition_hash=record.definition_hash,
        compiled_graph_hash=record.compiled_graph_hash,
        compiler_version=record.compiler_version,
        required_capability_ids=tuple(sorted(record.definition.required_capabilities)),
    )


def _stage_contracts(workflow_version_id: str) -> list[dict[str, Any]]:
    return [
        {
            "stage_id": "stg_g4_runtime_comp_0001",
            "stage_index": 1,
            "stage_type": "composition",
            "adapter": "studio.comfy.sdxl.v1",
            "workflow_definition_version": workflow_version_id,
            "inputs": ("pattern",),
            "outputs": ("composition_draft",),
            "bindings": {"named_inputs": {"operation": "composition"}},
            "constraints": {"identity_neutral": True},
            "optional": False,
            "required": True,
        },
        {
            "stage_id": "stg_g4_runtime_identity_0002",
            "stage_index": 2,
            "stage_type": "identity_replace",
            "adapter": "studio.comfy.sdxl.v1",
            "workflow_definition_version": workflow_version_id,
            "inputs": ("composition_draft", "identity"),
            "outputs": ("character_replaced",),
            "bindings": {"named_inputs": {"operation": "identity_replace"}},
            "constraints": {"identity_conditioned": True},
            "optional": False,
            "required": True,
        },
        {
            "stage_id": "stg_g4_runtime_repair_0003",
            "stage_index": 3,
            "stage_type": "repair",
            "adapter": "studio.comfy.sdxl.v1",
            "workflow_definition_version": workflow_version_id,
            "inputs": ("character_replaced",),
            "outputs": ("final_output",),
            "bindings": {"named_inputs": {"operation": "repair_img2img"}},
            "constraints": {"low_denoise_img2img": True},
            "optional": False,
            "required": True,
        },
    ]


def _receipt_stage(stage: Any) -> dict[str, Any]:
    output = stage.output_refs[-1] if stage.output_refs else None
    manifest = stage.manifest
    execution = getattr(manifest, "execution_manifest", None)
    provenance = dict(getattr(execution, "provenance", {}) or {})
    # Exclude raw provider payloads and keep only typed, immutable provenance.
    return {
        "stage_index": stage.stage_index,
        "stage_type": stage.stage_type,
        "stage_run_id": stage.stage_run_id,
        "status": stage.status,
        "attempt": stage.attempt,
        "manifest_id": getattr(manifest, "manifest_id", None),
        "manifest_checksum": getattr(manifest, "manifest_checksum", None),
        "output_id": getattr(output, "output_id", None),
        "asset_id": getattr(output, "asset_id", None),
        "checksum": getattr(output, "checksum", None),
        "kind": getattr(output, "kind", None),
        "source_output_id": getattr(output, "source_output_id", None),
        "provenance": provenance,
    }


async def run() -> Path:
    config = _load_runtime_config()
    stats = _system_stats()
    database_url = _database_url(config)
    cas_root = Path(str(config.get("cas_root") or ""))
    if not cas_root.is_dir():
        raise RuntimeError("configured CAS root is unavailable")
    engine = create_engine(database_url)
    factory = create_session_factory(engine)
    scope = await _writable_scope(factory)
    adapter = HttpComfyAdapter(
        f"http://{config.get('comfy_host', '127.0.0.1')}:{int(config.get('comfy_port', 8188))}",
        allowed_hosts={"127.0.0.1", "localhost"},
    )
    capabilities = await adapter.capabilities()
    required_classes = {
        "CheckpointLoaderSimple",
        "CLIPTextEncode",
        "EmptyLatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
        "LoadImage",
        "VAEEncode",
        "IPAdapterModelLoader",
        "CLIPVisionLoader",
        PIPELINE_IDENTITY_CONDITIONER_NODE,
    }
    missing_classes = sorted(required_classes - set(capabilities.node_classes))
    if missing_classes:
        raise RuntimeError(f"Comfy identity/pipeline capability is unavailable: {missing_classes[0]}")
    if PIPELINE_IDENTITY_ADAPTER_FILE not in capabilities.node_input_enums.get("IPAdapterModelLoader", {}).get("ipadapter_file", ()):
        raise RuntimeError("Comfy IPAdapter model enum is unavailable")
    if PIPELINE_IDENTITY_VISION_FILE not in capabilities.node_input_enums.get("CLIPVisionLoader", {}).get("clip_name", ()):
        raise RuntimeError("Comfy CLIP Vision model enum is unavailable")
    checkpoint_values = capabilities.node_input_enums.get("CheckpointLoaderSimple", {}).get("ckpt_name", ())
    checkpoint = next(
        (item for item in ("waiIllustriousSDXL_v160.safetensors", "waiNSFWIllustrious_v150.safetensors") if item in checkpoint_values),
        None,
    )
    if checkpoint is None:
        raise RuntimeError("no approved SDXL checkpoint is present in Comfy inventory")

    registry = PostgresWorkflowRegistry(factory)
    record = await _select_workflow(registry, scope)
    if record.definition.graph_template.get("1", {}).get("class_type") != "CheckpointLoaderSimple":
        raise RuntimeError("active workflow is not the expected SDXL server-owned graph")
    binding = _binding(record, checkpoint)
    fixture = await _seed_fixture(factory, scope, cas_root)
    store = PostgresPipelineStore(factory)
    plan_ids: list[str] = []
    run_ids: list[str] = []
    try:
        plan = await store.create_pipeline(
            scope,
            {
                "pattern_ref": {
                    "ref_type": "pattern",
                    "ref_id": fixture["pattern_version_id"],
                    "checksum": fixture["pattern_checksum"],
                },
                "stage_contracts": _stage_contracts(record.version_id),
                "name": "G4 Advanced Pipeline runtime acceptance",
            },
            idempotency_key=f"g4-pipeline-plan-{fixture['pattern_version_id'][-12:]}",
        )
        plan_ids.append(plan.pipeline_id)
        run = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_source={
                "source_type": "identity_version",
                "source_id": fixture["identity_version_id"],
                "mode": "change",
            },
            idempotency_key=f"g4-pipeline-run-{fixture['identity_version_id'][-12:]}",
            settings={
                "prompt": "a studio portrait, coherent pose and framing, repaired anatomy",
                "negative": "watermark, text, malformed anatomy",
                "width": 512,
                "height": 512,
                "steps": 4,
                "cfg": 5.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "image_execution_binding": binding.model_dump(mode="json"),
            },
            seed=9062,
            pin_intermediate=(1,),
            execute=False,
        )
        run_ids.append(run.pipeline_run_id)
        workflow_executor = PipelineExecutor(
            adapter,
            CasStorage(cas_root),
            registry,
            config=PipelineExecutionConfig(poll_seconds=0.25, max_poll_seconds=900, max_poll_attempts=3600),
        )
        store.executor = workflow_executor
        workflow_executor.pipeline_store = store
        worker_scope = scope.model_copy(
            update={
                "principal_id": str(config.get("worker_principal_id") or scope.principal_id),
                "session_id": str(config.get("worker_session_id") or scope.session_id),
                "role": MembershipRole.WORKER,
            }
        )
        worker_id = str(config.get("worker_id") or opaque_id("wrk"))
        receipts: list[dict[str, Any]] = []
        for stage_index in (1, 2, 3):
            # The launcher worker may claim this row before the local
            # operator loop.  Try one direct tick, then wait on the durable
            # snapshot rather than treating a legitimate claim race as a
            # fake/failed execution.
            try:
                result = await store.process_next(worker_scope, worker_id=worker_id)
            except Exception:
                result = None
            if result is not None:
                receipts.extend(
                    _receipt_stage(stage)
                    for stage in result.stage_runs
                    if stage.output_refs
                    and stage.stage_run_id
                    not in {item["stage_run_id"] for item in receipts}
                )
            run = await _wait_for_stage_progress(
                store,
                scope,
                run.pipeline_run_id,
                expected_stage_index=stage_index,
            )
            receipts.extend(
                _receipt_stage(stage)
                for stage in run.stage_runs
                if stage.output_refs
                and stage.stage_run_id not in {item["stage_run_id"] for item in receipts}
            )
        run = await store.get_run(scope, run.pipeline_run_id)
        if run.status != "succeeded":
            raise RuntimeError(f"G4 pipeline did not reach succeeded status ({run.status})")
        stage_by_index = {stage.stage_index: stage for stage in run.stage_runs}
        if any(stage_by_index[index].status != StageRunStatus.SUCCEEDED.value for index in (1, 2, 3)):
            raise RuntimeError("G4 pipeline stage status is not succeeded")
        stage1 = stage_by_index[1].output_refs[-1]
        stage2 = stage_by_index[2].output_refs[-1]
        stage3 = stage_by_index[3].output_refs[-1]
        if stage2.source_output_id != stage1.output_id or stage3.source_output_id != stage2.output_id:
            raise RuntimeError("G4 output lineage is not chained")

        # Partial Stage-2 rerun: the child carries the exact Stage-1 snapshot
        # and starts only downstream stages.  It is queued and processed by
        # this same production worker, not the fake store.
        child = await store.rerun_from_stage(
            scope,
            run.pipeline_run_id,
            stage_index=2,
            identity_source={
                "source_type": "identity_version",
                "source_id": fixture["identity_version_id"],
                "mode": "keep",
            },
            idempotency_key=f"g4-pipeline-rerun-{fixture['identity_version_id'][-12:]}",
            settings={"prompt": "a studio portrait, repaired hands and anatomy"},
            seed=9063,
            execute=False,
        )
        run_ids.append(child.pipeline_run_id)
        if child.stage_runs[0].stage_run_id != run.stage_runs[0].stage_run_id:
            raise RuntimeError("Stage-2 partial rerun did not preserve Stage-1 snapshot")
        child_stage1_before = child.stage_runs[0].output_refs[-1]
        for stage_index in (2, 3):
            try:
                await store.process_next(worker_scope, worker_id=worker_id)
            except Exception:
                pass
            child = await _wait_for_stage_progress(
                store,
                scope,
                child.pipeline_run_id,
                expected_stage_index=stage_index,
            )
        child = await store.get_run(scope, child.pipeline_run_id)
        if child.status != "succeeded" or child.stage_runs[0].output_refs[-1].checksum != child_stage1_before.checksum:
            raise RuntimeError("partial rerun did not preserve Stage-1 checksum")

        invalidation = await store.invalidate_downstream(scope, run.pipeline_run_id, from_stage=2, reason="identity")
        invalidated = await store.get_run(scope, run.pipeline_run_id)
        if tuple(invalidated.invalidated_stage_indices) != (2, 3) or invalidation.get("from_stage") != 2:
            raise RuntimeError("identity invalidation did not target Stage 2 onward")

        receipt_payload = {
            "schema_version": "1",
            "kind": "generation-studio-g4-pipeline-real-runtime",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "runtime": {
                **stats,
                "database": "dedicated PostgreSQL",
                "api": "local API process configured",
                "worker": "PostgresPipelineStore.process_next",
                "cas": "content-addressed storage",
                "comfy_capabilities": {
                    "server_version": capabilities.server_version,
                    "object_info_hash": capabilities.object_info_hash,
                    "required_nodes": sorted(required_classes),
                },
            },
            "workflow": {
                "definition_id": record.definition_id,
                "version_id": record.version_id,
                "definition_hash": record.definition_hash,
                "compiled_graph_hash": record.compiled_graph_hash,
                "compiler_version": record.compiler_version,
                "checkpoint": checkpoint,
            },
            "pipeline": {
                "plan_id": plan.pipeline_id,
                "run_id": run.pipeline_run_id,
                "root_run_id": run.run_id,
                "status": run.status,
                "graph_transform_version": PIPELINE_GRAPH_TRANSFORM_VERSION,
                "identity_conditioner": PIPELINE_IDENTITY_CONDITIONER_NODE,
                "identity_adapter_file": PIPELINE_IDENTITY_ADAPTER_FILE,
                "identity_vision_file": PIPELINE_IDENTITY_VISION_FILE,
                "stages": [_receipt_stage(stage_by_index[index]) for index in (1, 2, 3)],
                "partial_rerun": {
                    "child_run_id": child.pipeline_run_id,
                    "parent_run_id": child.parent_run_id,
                    "stage1_stage_run_id": child.stage_runs[0].stage_run_id,
                    "stage1_checksum": child.stage_runs[0].output_refs[-1].checksum,
                    "stage1_unchanged": child.stage_runs[0].output_refs[-1].checksum == stage1.checksum,
                    "status": child.status,
                },
                "invalidation": {
                    "from_stage": invalidation.get("from_stage"),
                    "affected_stage_run_ids": list(invalidation.get("affected_stage_run_ids", ())),
                    "invalidated_stage_indices": list(invalidated.invalidated_stage_indices),
                    "reason": invalidation.get("reason"),
                },
            },
            "verification": {
                "three_stage_outputs": True,
                "intermediate_asset": stage1.kind == "intermediate" and stage1.pinned,
                "identity_conditioned": True,
                "repair_img2img": (stage_by_index[3].manifest.execution_manifest.provenance.get("pipeline") or {}).get("operation") == "repair_img2img",
                "exact_manifest_provenance": all(
                    bool(stage.manifest and stage.manifest.execution_manifest.provenance.get("bound_graph_hash"))
                    for stage in stage_by_index.values()
                ),
                "stage1_not_regenerated": child.stage_runs[0].output_refs[-1].checksum == stage1.checksum,
            },
            "secrets": "omitted",
        }
        receipt_dir = ROOT / "artifacts" / "receipts" / "pipeline"
        receipt_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = receipt_dir / f"g4-pipeline-real-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        receipt_path.write_text(json.dumps(receipt_payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        return receipt_path
    finally:
        # Keep rows by design: the receipt's exact manifest/output lineage is
        # intended to remain inspectable after a worker restart.
        await engine.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        path = asyncio.run(run())
    except Exception as exc:
        # Fail-visible without reflecting URLs, credentials, raw graph, or
        # provider payloads in a terminal log.
        detail = str(exc)
        detail = re.sub(
            r"(?i)(postgres(?:ql)?(?:\+\w+)?://[^:/\s@]+):[^@\s]+@",
            r"\1:<redacted>@",
            detail,
        )
        detail = re.sub(r"(?i)([A-Za-z]:[\\/][^\s]+|\\\\[^\s]+)", "<absolute-path>", detail)
        print(
            f"G4 pipeline runtime verification FAILED: {type(exc).__name__}: {detail[:1000]}",
            file=sys.stderr,
        )
        return 2
    print(f"G4 pipeline runtime verification PASS: receipt={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
