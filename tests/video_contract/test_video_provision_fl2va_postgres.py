"""Real PostgreSQL transaction coverage for the FL2VA promotion helper."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.models import (
    Principal,
    Project,
    RenderProfileRecord,
    VideoCapabilityRecord,
    VideoProfileRecord,
    WorkflowCapability,
    WorkflowDefinition,
    WorkflowVersion,
    Workspace,
)
from generation_studio.video import PostgresVideoWorkflowRegistry
from generation_studio.video_mode_evidence import verified_video_modes_from_registry
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = ROOT / "scripts" / "video-provision-fl2va.py"
HELPER_SPEC = importlib.util.spec_from_file_location("video_provision_fl2va_pg_test", HELPER_PATH)
assert HELPER_SPEC is not None and HELPER_SPEC.loader is not None
HELPER = importlib.util.module_from_spec(HELPER_SPEC)
HELPER_SPEC.loader.exec_module(HELPER)

WORKSPACE_ID = "wsp_fl2va_pg_20261015"
PROJECT_ID = "prj_fl2va_pg_20261015"
PRINCIPAL_ID = "prn_fl2va_pg_20261015"
DEFINITION_ID = "wfd_fl2va_pg_20261015"
ACTIVE_VERSION_ID = "wfv_fl2va_active_a_20261015"
REGISTERED_VERSION_ID = "wfv_fl2va_registered_b_20261015"
ACTIVE_RENDER_ID = "rpf_fl2va_active_a_20261015"
ACTIVE_VIDEO_ID = "vpf_fl2va_active_a_20261015"
ADAPTER_ID = "wad_h3_native_20260906"
MODEL_ID = "gmd_fl2va_pg_model_20261015"
MODEL_FILENAME = HELPER.DEFAULT_MODEL_FILENAME


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=PRINCIPAL_ID,
        session_id=opaque_id("ses"),
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.OWNER,
    )


async def _migrate(engine: object) -> None:
    async with engine.begin() as connection:  # type: ignore[union-attr]
        def migrate(sync_connection: object) -> None:
            with Operations.context(MigrationContext.configure(sync_connection)):
                revisions = list(
                    ScriptDirectory.from_config(Config("db/migrations/alembic.ini")).walk_revisions()
                )
                for revision in reversed(revisions):
                    revision.module.upgrade()

        await connection.run_sync(migrate)


async def _seed_base(factory: async_sessionmaker[object], scope: ScopeContext) -> None:
    async with factory() as session, session.begin():
        session.add(Principal(id=scope.principal_id, display_name="FL2VA PostgreSQL QA"))
        session.add(Workspace(id=scope.workspace_id, name="FL2VA PostgreSQL QA"))
        await session.flush()
        session.add(Project(id=scope.project_id, workspace_id=scope.workspace_id, name="FL2VA PostgreSQL QA"))


def _synthetic_graph() -> dict[str, dict[str, object]]:
    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": MODEL_FILENAME, "weight_dtype": "default"},
        },
        "6": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {"width": 1344, "height": 768, "length": 39, "prompt": "neutral"},
        },
        "14": {
            "class_type": "DaSiWa_EnhancedVideoCombine",
            "inputs": {"codec": "H.264", "images": ["6", 0], "frame_rate": 24.0},
        },
    }


def _make_plan(case_root: Path) -> tuple[dict[str, object], Path, Path, Path, Path]:
    model_path = case_root / MODEL_FILENAME
    model_bytes = b"synthetic FL2VA model pin\n"
    model_path.write_bytes(model_bytes)
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    first_path = case_root / "first_frame.png"
    last_path = case_root / "last_frame.png"
    first_path.write_bytes(b"synthetic first frame")
    last_path.write_bytes(b"synthetic last frame")
    graph = _synthetic_graph()
    graph_hash = HELPER._sha256(graph)
    candidate = {
        "schema_version": "fl2va-recovery-candidate.v1",
        "source": {
            "workflow_version_id": "wfv_fl2va_source_20261015",
            "compiled_graph_hash": graph_hash,
        },
        "candidate": {
            "definition_id": DEFINITION_ID,
            "model_id": MODEL_ID,
            "model_filename": MODEL_FILENAME,
            "model_sha256": model_sha,
            "compiled_graph_hash": graph_hash,
        },
        "created": {
            "workflow_version_id": "wfv_fl2va_candidate_20261015",
            "workflow_definition_id": DEFINITION_ID,
            "compiled_graph_hash": graph_hash,
        },
        "planned_runtime_proof": {"neutral_prompt": "neutral"},
    }
    plan_path = case_root / "candidate-plan.json"
    graph_path = case_root / "candidate-graph.json"
    plan_path.write_text(json.dumps(candidate, ensure_ascii=False), encoding="utf-8")
    graph_path.write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")
    plan = HELPER.build_canonical_plan(
        candidate_plan_path=plan_path,
        source_graph_path=graph_path,
        first_image_name=first_path.name,
        last_image_name=last_path.name,
        render_profile_id="rpf_fl2va_pg_candidate_20261015",
        video_profile_id="vpf_fl2va_pg_candidate_20261015",
        adapter_id=ADAPTER_ID,
        registered_workflow_version_id=REGISTERED_VERSION_ID,
        seed=7310401,
    )
    return plan, model_path, first_path, last_path, graph_path


async def _seed_registry_and_active_rows(
    factory: async_sessionmaker[object],
    scope: ScopeContext,
    plan: dict[str, object],
) -> None:
    from generation_studio.workflow import (
        WorkflowDefinitionInput,
        canonical_json,
        definition_semantic_payload,
    )

    canonical = plan["canonical"]
    assert isinstance(canonical, dict)
    graph_hash = str(canonical["compiled_graph_hash"])
    active_graph = {"active": {"class_type": "ExistingVideo", "inputs": {}}}
    active_graph_hash = hashlib.sha256(json.dumps(active_graph, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    active_semantic = WorkflowDefinitionInput.model_validate(
        {
            "name": "Existing FL2VA",
            "description": "",
            "input_slots": [],
            "output_slots": [],
            "required_capabilities": [],
            "required_models": [],
            "required_custom_nodes": [],
            "graph_template": active_graph,
        }
    )
    active_definition_hash = hashlib.sha256(
        canonical_json(definition_semantic_payload(active_semantic)).encode()
    ).hexdigest()
    registered_semantic = WorkflowDefinitionInput.model_validate(
        {
            "name": "FL2VA PostgreSQL QA",
            "description": "",
            "input_slots": [],
            "output_slots": [],
            "required_capabilities": [],
            "required_models": [],
            "required_custom_nodes": [],
            "graph_template": canonical["graph"],
        }
    )
    registered_definition_hash = hashlib.sha256(
        canonical_json(definition_semantic_payload(registered_semantic)).encode()
    ).hexdigest()
    async with factory() as session, session.begin():
        definition = WorkflowDefinition(
            id=DEFINITION_ID,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            name="FL2VA PostgreSQL QA",
            description="synthetic workflow registry definition",
            capability_json={},
            active_version_id=None,
        )
        session.add(definition)
        session.add(
            WorkflowVersion(
                id=ACTIVE_VERSION_ID,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                definition_id=DEFINITION_ID,
                version=1,
                definition_hash=active_definition_hash,
                studio_definition_json={
                    "name": "Existing FL2VA",
                    "description": "",
                    "input_slots": [],
                    "output_slots": [],
                    "required_capabilities": [],
                    "required_models": [],
                    "required_custom_nodes": [],
                    "graph_template": {"active": {}},
                },
                compiled_graph_json=active_graph,
                compiled_graph_hash=active_graph_hash,
                compiler_version="studio-compiler/1",
                immutable=True,
            )
        )
        session.add(
            WorkflowVersion(
                id=REGISTERED_VERSION_ID,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                definition_id=DEFINITION_ID,
                version=2,
                definition_hash=registered_definition_hash,
                studio_definition_json={
                    "name": "FL2VA PostgreSQL QA",
                    "description": "",
                    "input_slots": [],
                    "output_slots": [],
                    "required_capabilities": [],
                    "required_models": [],
                    "required_custom_nodes": [],
                    "graph_template": canonical["graph"],
                },
                compiled_graph_json=canonical["graph"],
                compiled_graph_hash=graph_hash,
                compiler_version="studio-compiler/1",
                immutable=True,
            )
        )
        await session.flush()
        definition.active_version_id = ACTIVE_VERSION_ID
        session.add(
            RenderProfileRecord(
                id=ACTIVE_RENDER_ID,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="Existing active FL2VA profile",
                workflow_version_id=ACTIVE_VERSION_ID,
                required_models_json=["existing.safetensors"],
                required_custom_nodes_json=["ExistingVideoNode"],
                capability_ids_json=[],
                enabled=True,
                verification="verified",
                evidence_json={"source": "existing-active-a"},
            )
        )
        session.add(
            VideoProfileRecord(
                id=ACTIVE_VIDEO_ID,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label="Existing active FL2VA profile",
                purpose="video_prompt",
                workflow_selector_id="wsl_fl2va_active_a_20261015",
                workflow_version_id=ACTIVE_VERSION_ID,
                render_profile_id=ACTIVE_RENDER_ID,
                generation_model_ids_json=["gmd_fl2va_active_a"],
                adapter_ids_json=["wad_fl2va_active_a"],
                pipeline_preset_ids_json=[],
                supported_binding_roles_json=["first_frame"],
                supported_codecs_json=["h264"],
                supports_audio=True,
                supports_poster=True,
                verification="verified",
                enabled=True,
            )
        )
        for name in ("image_to_video", "poster_generation", "cancel", "retry"):
            session.add(
                VideoCapabilityRecord(
                    id=f"vcap_fl2va_{name}_20261015",
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    name=name,
                    label=f"Existing {name}",
                    kind="video",
                    enabled=True,
                    verification="verified",
                    workflow_selector_ids_json=["wsl_fl2va_active_a_20261015"],
                    workflow_version_ids_json=[ACTIVE_VERSION_ID],
                    render_profile_ids_json=[ACTIVE_RENDER_ID],
                    generation_model_ids_json=["gmd_fl2va_active_a"],
                    adapter_ids_json=["wad_fl2va_active_a"],
                    pipeline_preset_ids_json=[],
                    supported_binding_roles_json=["first_frame"],
                )
            )


def _make_cpu_output(case_root: Path) -> tuple[bytes, dict[str, object]]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg/ffprobe is required for the CPU media gate")
    output = case_root / "fl2va-synthetic.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=1344x768:r=24",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=32000",
            "-frames:v",
            "39",
            "-t",
            "1.625",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            "-y",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    verifier = HELPER._load_operator_module()
    metadata = verifier._probe_video(output)
    return output.read_bytes(), metadata


class _FakeComfyAdapter:
    def __init__(self, history: dict[str, object], output_bytes: bytes) -> None:
        self._history = history
        self._output_bytes = output_bytes

    async def capabilities(self) -> SimpleNamespace:
        return SimpleNamespace(
            available=True,
            server_version="synthetic-cpu-qa",
            object_info_hash="c" * 64,
            node_classes=(),
            node_inputs={},
            node_input_enums={},
            models=(),
        )

    async def history(self, prompt_id: str) -> dict[str, object]:
        return self._history[prompt_id]

    async def fetch_output(self, _reference: object) -> bytes:
        return self._output_bytes


@pytest.fixture
async def fl2va_pg_fixture():
    url = os.environ.get("FL2VA_POSTGRES_TEST_DATABASE_URL")
    if not url:
        pytest.skip("FL2VA専用Postgres URL未設定。実DB検証は未実施。")
    pytest.importorskip("asyncpg")
    case_root = ROOT / ".runtime" / "73_03_fl2va_pg" / f"case-{uuid4().hex}"
    case_root.mkdir(parents=True, exist_ok=False)
    schema = "fl2va_pg_" + uuid4().hex
    admin = create_async_engine(url)
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    try:
        async with admin.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        await _migrate(engine)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        scope = _scope()
        await _seed_base(factory, scope)
        scoped_url = url + ("&" if "?" in url else "?") + f"options=-csearch_path%3D{schema}"
        yield SimpleNamespace(case_root=case_root, engine=engine, factory=factory, scope=scope, database_url=scoped_url)
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()
        shutil.rmtree(case_root, ignore_errors=True)


@pytest.mark.asyncio
async def test_fl2va_postgres_stage_promote_rollback_and_registry_modes(
    fl2va_pg_fixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = fl2va_pg_fixture
    plan, model_path, first_path, last_path, _graph_path = _make_plan(state.case_root)
    await _seed_registry_and_active_rows(state.factory, state.scope, plan)
    staged = await _stage(state.factory, state.scope, plan)
    assert staged["status"] == "STAGED_DISABLED_UNVERIFIED"
    assert await _stage(state.factory, state.scope, plan) == staged

    for field, value in (
        ("adapter_ids_json", ["wad_fl2va_tampered"]),
        ("supported_binding_roles_json", ["last_frame"]),
        ("supported_codecs_json", ["h265"]),
    ):
        with pytest.raises(ValueError):
            async with state.factory() as session, session.begin():
                row = await session.scalar(
                    select(VideoProfileRecord).where(VideoProfileRecord.id == plan["selector"]["video_profile_id"]).with_for_update()
                )
                setattr(row, field, value)
                await HELPER.stage_candidate_rows(session, plan=plan, scope=state.scope)

    input_sha = {
        "first_frame": hashlib.sha256(first_path.read_bytes()).hexdigest(),
        "last_frame": hashlib.sha256(last_path.read_bytes()).hexdigest(),
    }
    output_bytes, output_metadata = _make_cpu_output(state.case_root)
    output_sha = hashlib.sha256(output_bytes).hexdigest()
    receipt_id = "fl2va_pg_receipt_20261015"
    selector = plan["selector"]
    canonical = plan["canonical"]
    source = plan["source"]
    runtime_receipt = {
        "status": "verified",
        "result": "PASS",
        "receipt_id": receipt_id,
        "selector_id": selector["selector_id"],
        "workflow_version_id": selector["workflow_version_id"],
        "compiled_graph_hash": canonical["compiled_graph_hash"],
        "source_graph_hash": canonical["compiled_graph_hash"],
        "applied_graph_hash": canonical["compiled_graph_hash"],
        "model_id": source["model_id"],
        "model_filename": source["model_filename"],
        "model_checksum": source["model_checksum"],
        "input_sha256": input_sha,
        "output_sha256": output_sha,
        "output_metadata": output_metadata,
        "gpu_device": "cuda:0",
        "gpu_profile": "rtx5090-h3-fl2va-short",
        "mode": "FL2VA",
        "node_pins": canonical["node_pins"],
    }
    history = {
        receipt_id: {
            "status": {"status_str": "success", "completed": True},
            "provider_graph_hash": canonical["compiled_graph_hash"],
            "outputs": {"14": {"videos": [{"filename": "fl2va-synthetic.mp4", "subfolder": "", "type": "output"}]}},
        }
    }
    verify_request = HELPER.validate_promotion_inputs(
        plan=plan,
        runtime_receipt=runtime_receipt,
        history=history,
        output_bytes=output_bytes,
        ffprobe_metadata=output_metadata,
        model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        expected_input_sha256=input_sha,
    )
    strict_evidence = HELPER.build_strict_runtime_evidence(
        plan=plan,
        runtime_receipt=runtime_receipt,
        verify_request=verify_request,
        input_sha256=input_sha,
        output_metadata=output_metadata,
    )

    with pytest.raises(ValueError):
        async with state.factory() as session, session.begin():
            await session.execute(
                delete(VideoCapabilityRecord).where(
                    VideoCapabilityRecord.workspace_id == state.scope.workspace_id,
                    VideoCapabilityRecord.project_id == state.scope.project_id,
                    VideoCapabilityRecord.name == "retry",
                )
            )
            await HELPER.promote_candidate_rows(
                session,
                plan=plan,
                scope=state.scope,
                runtime_receipt=runtime_receipt,
                verify_request=verify_request,
                strict_evidence=strict_evidence,
            )

    async with state.factory() as session:
        definition = await session.get(WorkflowDefinition, DEFINITION_ID)
        render = await session.get(RenderProfileRecord, plan["selector"]["render_profile_id"])
        video = await session.get(VideoProfileRecord, plan["selector"]["video_profile_id"])
        runtime = await session.scalar(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == REGISTERED_VERSION_ID, WorkflowCapability.capability == "runtime_smoke"))
        retry = await session.scalar(select(VideoCapabilityRecord).where(VideoCapabilityRecord.name == "retry", VideoCapabilityRecord.workspace_id == state.scope.workspace_id, VideoCapabilityRecord.project_id == state.scope.project_id))
        old_render = await session.get(RenderProfileRecord, ACTIVE_RENDER_ID)
    assert definition.active_version_id == ACTIVE_VERSION_ID
    assert render.enabled is False and render.verification == "unverified"
    assert video.enabled is False and video.verification == "unverified"
    assert runtime.available is False
    assert retry is not None
    assert old_render.enabled is True and old_render.verification == "verified"

    import generation_studio.comfy as comfy_module
    import generation_studio.video as video_module

    db_url = state.database_url
    fake_adapter = _FakeComfyAdapter(history, output_bytes)

    class _NoopEngine:
        async def dispose(self) -> None:
            return None

    import generation_studio.database as database_module

    async def fail_readback(_self: object, *_args: object, **_kwargs: object) -> object:
        raise RuntimeError("synthetic same-session registry readback failure")

    with monkeypatch.context() as patch:
        patch.setattr(HELPER, "_server_issued_scope", lambda *_args, **_kwargs: ({}, state.scope))
        patch.setattr(HELPER, "_database_url", lambda _config: db_url)
        patch.setattr(database_module, "create_engine", lambda _url: _NoopEngine())
        patch.setattr(database_module, "create_session_factory", lambda _engine: state.factory)
        patch.setattr(comfy_module, "HttpComfyAdapter", lambda _url: fake_adapter)
        patch.setattr(video_module.PostgresVideoWorkflowRegistry, "resolve_video_selector", fail_readback)
        with pytest.raises(RuntimeError, match="same-session registry readback failure"):
            await HELPER._promote_database(
                config_path=state.case_root / "synthetic-config.json",
                plan=plan,
                runtime_receipt=runtime_receipt,
                verify_request=verify_request,
                strict_evidence=strict_evidence,
                comfy_url="http://synthetic.invalid",
                idempotency_key="fl2va-pg-readback-fail-01",
            )

    async with state.factory() as session:
        definition = await session.get(WorkflowDefinition, DEFINITION_ID)
        render = await session.get(RenderProfileRecord, plan["selector"]["render_profile_id"])
        video = await session.get(VideoProfileRecord, plan["selector"]["video_profile_id"])
        runtime = await session.scalar(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == REGISTERED_VERSION_ID, WorkflowCapability.capability == "runtime_smoke"))
        old_render = await session.get(RenderProfileRecord, ACTIVE_RENDER_ID)
    assert definition.active_version_id == ACTIVE_VERSION_ID
    assert render.enabled is False and render.verification == "unverified"
    assert video.enabled is False and video.verification == "unverified"
    assert runtime.available is False
    assert old_render.enabled is True and old_render.verification == "verified"

    with monkeypatch.context() as patch:
        patch.setattr(HELPER, "_server_issued_scope", lambda *_args, **_kwargs: ({}, state.scope))
        patch.setattr(HELPER, "_database_url", lambda _config: db_url)
        patch.setattr(database_module, "create_engine", lambda _url: _NoopEngine())
        patch.setattr(database_module, "create_session_factory", lambda _engine: state.factory)
        patch.setattr(comfy_module, "HttpComfyAdapter", lambda _url: fake_adapter)
        result = await HELPER._promote_database(
            config_path=state.case_root / "synthetic-config.json",
            plan=plan,
            runtime_receipt=runtime_receipt,
            verify_request=verify_request,
            strict_evidence=strict_evidence,
            comfy_url="http://synthetic.invalid",
            idempotency_key="fl2va-pg-readback-success-01",
        )
    assert result["status"] == "PROMOTED"
    assert result["registry_readback"]["verified_video_modes"] == ["FL2VA"]

    async with state.factory() as session:
        definition = await session.get(WorkflowDefinition, DEFINITION_ID)
        render = await session.get(RenderProfileRecord, plan["selector"]["render_profile_id"])
        video = await session.get(VideoProfileRecord, plan["selector"]["video_profile_id"])
        runtime = await session.scalar(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == REGISTERED_VERSION_ID, WorkflowCapability.capability == "runtime_smoke"))
        old_render = await session.get(RenderProfileRecord, ACTIVE_RENDER_ID)
        old_video = await session.get(VideoProfileRecord, ACTIVE_VIDEO_ID)
        capabilities = list((await session.scalars(select(VideoCapabilityRecord).where(VideoCapabilityRecord.workspace_id == state.scope.workspace_id, VideoCapabilityRecord.project_id == state.scope.project_id))).all())
    assert definition.active_version_id == REGISTERED_VERSION_ID
    assert render.enabled is True and render.verification == "verified"
    assert video.enabled is True and video.verification == "verified"
    assert runtime.available is True and runtime.evidence_json["verified_video_modes"] == ["FL2VA"]
    assert old_render.enabled is True and old_render.verification == "verified"
    assert old_video.enabled is True and old_video.verification == "verified"
    for capability in capabilities:
        assert plan["selector"]["selector_id"] in capability.workflow_selector_ids_json
        assert REGISTERED_VERSION_ID in capability.workflow_version_ids_json
        assert plan["selector"]["render_profile_id"] in capability.render_profile_ids_json

    registry = PostgresVideoWorkflowRegistry(state.factory)
    resolved = await registry.resolve_video_selector(
        state.scope,
        plan["selector"]["selector_id"],
        workflow_version_id=REGISTERED_VERSION_ID,
        model_id=MODEL_ID,
        adapter_id=ADAPTER_ID,
    )
    modes = verified_video_modes_from_registry(
        selector=resolved,
        workflow_version={"id": REGISTERED_VERSION_ID, "immutable": True, "compiled_graph_hash": canonical["compiled_graph_hash"]},
    )
    assert resolved.selector_id == plan["selector"]["selector_id"]
    assert modes == ("FL2VA",)


async def _stage(factory: async_sessionmaker[object], scope: ScopeContext, plan: dict[str, object]) -> dict[str, object]:
    async with factory() as session, session.begin():
        result = await HELPER.stage_candidate_rows(session, plan=plan, scope=scope)
        await session.flush()
        return result
