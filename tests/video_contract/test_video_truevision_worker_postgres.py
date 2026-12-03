"""Real PostgreSQL worker/output regression for the Truevision poster boundary."""

from __future__ import annotations

import asyncio
import copy
import io
import shutil
import socket
import subprocess
import sys
import traceback
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, RunStatus, ScopeContext
from generation_studio.models import (
    Principal,
    Project,
    WorkflowCapability,
    WorkflowDefinition,
    WorkflowVersion,
    Workspace,
)
from generation_studio.repository import PostgresRunStore
from generation_studio.storage import CasStorage
from generation_studio.video import (
    InMemoryVideoWorkflowRegistry,
    PostgresVideoStore,
    VideoWorkflowSelector,
)
from PIL import Image, ImageDraw
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from apps.worker.runner import StudioWorker
from tests.video.test_video_worker_integrations import _build_real_cpu_mp4
from tests.video_contract import test_video_truevision_provision_postgres as provision

ROOT = Path(__file__).resolve().parents[2]
PG_ROOT = ROOT / ".runtime" / "73_03_truevision_worker_pg"
PORT = 57316
DB_NAME = "generation_studio"
WORKSPACE_ID = "wsp_truevision_worker_pg_20261015"
PROJECT_ID = "prj_truevision_worker_pg_20261015"
PRINCIPAL_ID = "prn_truevision_worker_pg_20261015"
WORKER_PRINCIPAL_ID = "prn_truevision_worker_20261015"
SESSION_ID = "ses_truevision_worker_pg_20261015"
WORKER_SESSION_ID = "ses_truevision_worker_20261015"
DEFINITION_ID = "wfd_truevision_worker_20261015"
VERSION_ID = "wfv_truevision_worker_20261015"
SELECTOR_ID = "wsl_local_truevision_i2v"
MODEL_ID = "gmd_local_truevision_i2v"
ADAPTER_ID = "wad_local_truevision_i2v"
RENDER_PROFILE_ID = "rpf_local_truevision_i2v"
ASSET_ID = "ast_truevision_worker_input01"


def _pg_bin(name: str) -> Path:
    found = shutil.which(name)
    if found:
        return Path(found)
    path = Path("C:/Program Files/PostgreSQL/16/bin") / f"{name}.exe"
    if path.is_file():
        return path
    raise RuntimeError(f"PostgreSQL binary unavailable: {name}")


def _port_open() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.25)
        try:
            probe.connect(("127.0.0.1", PORT))
        except OSError:
            return False
        return True


def _assert_owned_root() -> None:
    resolved = PG_ROOT.resolve()
    assert resolved.parent == (ROOT / ".runtime").resolve()
    assert resolved.name == "73_03_truevision_worker_pg"


def _wait_port_closed() -> None:
    import time

    deadline = time.monotonic() + 5.0
    while _port_open() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _port_open()


def _start_pg() -> SimpleNamespace:
    _assert_owned_root()
    assert not _port_open(), f"dedicated PostgreSQL port {PORT} is already in use"
    version = subprocess.run(
        [_pg_bin("pg_config"), "--version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    assert version == "PostgreSQL 16.9", version
    if PG_ROOT.exists():
        assert not (PG_ROOT / "postmaster.pid").exists()
        shutil.rmtree(PG_ROOT)
    PG_ROOT.mkdir(parents=True)
    started = False
    try:
        subprocess.run(
            [
                _pg_bin("initdb"), "-D", str(PG_ROOT), "-U", "postgres",
                "--auth-host=trust", "--auth-local=trust", "--no-locale", "--encoding=UTF8",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                _pg_bin("pg_ctl"), "-D", str(PG_ROOT), "-o", f"-p {PORT} -h 127.0.0.1",
                "-l", str(PG_ROOT / "server.log"), "-w", "start",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        started = True
        subprocess.run(
            [
                _pg_bin("psql"), "-h", "127.0.0.1", "-p", str(PORT), "-U", "postgres",
                "-d", "postgres", "-v", "ON_ERROR_STOP=1", "-c",
                f"CREATE DATABASE {DB_NAME}",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        if started and (PG_ROOT / "postmaster.pid").exists():
            subprocess.run(
                [_pg_bin("pg_ctl"), "-D", str(PG_ROOT), "stop", "-m", "fast", "-w"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        if PG_ROOT.exists():
            shutil.rmtree(PG_ROOT)
        raise
    return SimpleNamespace(
        cluster=PG_ROOT,
        database_url=f"postgresql+asyncpg://postgres:@127.0.0.1:{PORT}/{DB_NAME}",
    )


def _scope(role: MembershipRole, principal_id: str, session_id: str) -> ScopeContext:
    return ScopeContext(
        principal_id=principal_id,
        session_id=session_id,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=role,
    )


async def _seed_base(factory: async_sessionmaker[Any]) -> None:
    async with factory() as session, session.begin():
        session.add(Principal(id=PRINCIPAL_ID, display_name="Truevision worker owner"))
        session.add(Principal(id=WORKER_PRINCIPAL_ID, display_name="Truevision worker"))
        session.add(Workspace(id=WORKSPACE_ID, name="Truevision worker PostgreSQL QA"))
        await session.flush()
        session.add(Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="Truevision worker PostgreSQL QA"))


async def _seed_workflow(
    factory: async_sessionmaker[Any],
    graph: Mapping[str, Any],
    runtime_bindings: Mapping[str, Any],
) -> None:
    definition = provision._definition_for_bindings(graph, runtime_bindings)
    graph_hash = provision.HELPER._sha256(graph)
    definition_hash = provision._hash_definition(definition)
    async with factory() as session, session.begin():
        row = WorkflowDefinition(
            id=DEFINITION_ID,
            workspace_id=WORKSPACE_ID,
            project_id=PROJECT_ID,
            name=definition.name,
            description=definition.description,
            capability_json={},
            active_version_id=None,
        )
        session.add(row)
        session.add(
            WorkflowVersion(
                id=VERSION_ID,
                workspace_id=WORKSPACE_ID,
                project_id=PROJECT_ID,
                definition_id=DEFINITION_ID,
                version=1,
                definition_hash=definition_hash,
                studio_definition_json=definition.model_dump(mode="json"),
                compiled_graph_json=dict(graph),
                compiled_graph_hash=graph_hash,
                compiler_version="truevision-worker-test/1",
                immutable=True,
            )
        )
        await session.flush()
        row.active_version_id = VERSION_ID
        session.add(
            WorkflowCapability(
                id="wfc_truevision_worker_runtime_20261015",
                workflow_version_id=VERSION_ID,
                capability="runtime_smoke",
                available=True,
                evidence_json={"status": "verified", "compiled_graph_hash": graph_hash},
            )
        )


def _smiley_png(background: tuple[int, int, int] = (255, 224, 120)) -> bytes:
    image = Image.new("RGB", (64, 64), background)
    draw = ImageDraw.Draw(image)
    draw.ellipse((15, 18, 22, 25), fill=(40, 40, 40))
    draw.ellipse((42, 18, 49, 25), fill=(40, 40, 40))
    draw.arc((18, 22, 47, 49), start=15, end=165, fill=(40, 40, 40), width=3)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


class _NoPosterCpuVideoAdapter(FakeComfyAdapter):
    def __init__(self, graph: Mapping[str, Any], video_bytes: bytes, lora_names: tuple[str, ...]) -> None:
        classes = tuple(
            sorted(
                str(node.get("class_type"))
                for node in graph.values()
                if isinstance(node, Mapping)
            )
        )
        super().__init__(
            auto_complete=True,
            output=video_bytes,
            lora_names=lora_names,
            unet_names=("truevision_high.safetensors", "truevision_low.safetensors"),
            extra_node_classes=classes,
            extra_node_input_enums={
                "CLIPLoader": {"clip_name": ("wan_clip.safetensors",)},
                "VAELoader": {"vae_name": ("wan_vae.safetensors",)},
            },
        )
        self.video_bytes = bytes(video_bytes)
        self.submitted_graph: dict[str, Any] | None = None

    async def submit(self, compiled_graph: dict[str, Any], manifest: Any):
        graph = copy.deepcopy(dict(compiled_graph))
        graph["media"] = "video"
        self.submitted_graph = graph
        submitted = await super().submit(graph, manifest)
        self.prompts[submitted.prompt_id].outputs["0"] = self.video_bytes
        return submitted

    async def history(self, prompt_id: str) -> Mapping[str, Any]:
        history = await super().history(prompt_id)
        metadata = {
            "mime_type": "video/mp4",
            "width": 640,
            "height": 384,
            "duration_ms": 3375,
            "frame_rate": 24.0,
            "video_codec": "h264",
            "has_audio": True,
            "audio": {"codec": "aac", "channels": 2, "sample_rate_hz": 32000, "duration_ms": 3375},
        }
        for node_output in history.get("outputs", {}).values():
            for entries in node_output.values():
                for entry in entries:
                    if isinstance(entry, dict) and str(entry.get("filename", "")).endswith(".mp4"):
                        entry["video_metadata"] = dict(metadata)
        return history


@pytest.fixture
async def truevision_worker_pg():
    pytest.importorskip("asyncpg")
    state = _start_pg()
    engine = create_async_engine(state.database_url, pool_pre_ping=True)
    try:
        await provision._migrate(engine)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        await _seed_base(factory)
        yield SimpleNamespace(cluster=state.cluster, database_url=state.database_url, engine=engine, factory=factory)
    finally:
        await engine.dispose()
        if state.cluster.joinpath("postmaster.pid").exists():
            await asyncio.to_thread(
                subprocess.run,
                [_pg_bin("pg_ctl"), "-D", str(state.cluster), "stop", "-m", "fast", "-w"],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        _wait_port_closed()
        assert not state.cluster.joinpath("postmaster.pid").exists()
        _assert_owned_root()
        if state.cluster.exists():
            shutil.rmtree(state.cluster)
        assert not state.cluster.exists()


class _TraceWorker(StudioWorker):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.exception_trace: list[dict[str, Any]] = []

    async def _fail(self, lease: Any, error_code: str, *, quarantine: bool = False) -> Any:
        exc_type, _exc, tb = sys.exc_info()
        if exc_type is not None:
            self.exception_trace = [
                {
                    "file": Path(frame.filename).name,
                    "function": frame.name,
                    "line": frame.lineno,
                    "exception": exc_type.__name__,
                }
                for frame in traceback.extract_tb(tb)
            ]
        return await super()._fail(lease, error_code, quarantine=quarantine)


@pytest.mark.asyncio
async def test_truevision_worker_postgres_poster_missing_compensation_no_missing_greenlet(
    truevision_worker_pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = truevision_worker_pg
    owner_scope = _scope(MembershipRole.OWNER, PRINCIPAL_ID, SESSION_ID)
    worker_scope = _scope(MembershipRole.WORKER, WORKER_PRINCIPAL_ID, WORKER_SESSION_ID)
    contract, graph = provision._source_contract_and_graph()
    lora_candidates = provision._lora_candidates()
    runtime_bindings = provision.HELPER._runtime_binding_shape(
        ADAPTER_ID, graph, contract, lora_candidates=lora_candidates
    )
    await _seed_workflow(state.factory, graph, runtime_bindings)

    video_registry = InMemoryVideoWorkflowRegistry()
    selector = VideoWorkflowSelector(
        selector_id=SELECTOR_ID,
        workflow_version_id=VERSION_ID,
        model_id=MODEL_ID,
        adapter_id=ADAPTER_ID,
        render_profile_id=RENDER_PROFILE_ID,
        verified=True,
        evidence={
            "local_video_adapter_id": ADAPTER_ID,
            "local_video_adapter": {
                "video_adapter_id": ADAPTER_ID,
                "required_binding_roles": ["first_frame"],
                "supported_binding_roles": ["first_frame"],
                "runtime_bindings": runtime_bindings,
            },
            "supported_binding_roles": ["first_frame"],
            "local_sampling_controls": runtime_bindings["sampling_controls"],
        },
    )
    video_registry.register(selector, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID)
    run_store = PostgresRunStore(state.factory)
    cas = CasStorage(ROOT / ".runtime" / "73_03_truevision_worker_pg" / "cas")

    image_bytes = _smiley_png()
    image_object = cas.ingest(
        image_bytes,
        mime_type="image/png",
        width=64,
        height=64,
        asset_id=ASSET_ID,
        metadata={"label": "worker smiley input"},
        provenance={"source": "test_fixture"},
    )
    await run_store.create_asset(
        owner_scope,
        {
            "asset_id": image_object.asset_id,
            "workspace_id": WORKSPACE_ID,
            "project_id": PROJECT_ID,
            "checksum": image_object.checksum,
            "mime_type": image_object.mime_type,
            "byte_size": image_object.byte_size,
            "width": image_object.width,
            "height": image_object.height,
            "storage_key": image_object.storage_key,
            "state": image_object.state.value,
            "source": "test_fixture",
            "metadata": {"label": "worker smiley input"},
            "provenance": {"source": "test_fixture"},
        },
    )

    lora_options = runtime_bindings["wan_lora_candidates"]
    selection = selector.as_selection().model_dump(mode="json")
    selection["named_parameters"] = [
        {"name": "cfg", "value": 1.0},
        {"name": "seed", "value": 20261015},
    ]
    selection["local_loras"] = [
        {
            "adapter_id": item["adapter_id"],
            "stage": item["stage"],
            "strength": 1.0,
        }
        for item in lora_options
    ]
    async def resolve_bindings(scope: ScopeContext, bindings: list[dict[str, Any]]) -> dict[str, Any]:
        resolved: dict[str, Any] = {}
        for binding in bindings:
            metadata = await run_store.resolve_asset_metadata(scope, binding["source_id"])
            resolved[binding["source_id"]] = metadata.model_dump(mode="json")
        return resolved

    video_store = PostgresVideoStore(
        state.factory,
        run_store,
        workflow_registry=video_registry,
        asset_metadata_resolver=resolve_bindings,
    )
    plan = await video_store.create_plan(
        owner_scope,
        {
            "mode": "manual",
            "purpose": "video_prompt",
            "prompt": "a calm landscape with slow clouds over a lake",
            "workflow_selection": selection,
            "asset_bindings": [
                {
                    "source_type": "asset",
                    "source_id": ASSET_ID,
                    "source_checksum": image_object.checksum,
                    "media_type": "image",
                    "role": "first_frame",
                    "label": "<Picture 1>",
                }
            ],
            "media_settings": {
                "duration_ms": 3375,
                "fps": 24,
                "width": 640,
                "height": 384,
                "codec": "h264",
                "audio": {"enabled": False, "codec": "none"},
                "poster": {"enabled": True, "mode": "first_frame"},
            },
        },
        idempotency_key="truevision-worker-plan-20261015",
    )
    preview = await video_store.preview_plan(
        owner_scope,
        plan.video_plan_id,
        idempotency_key="truevision-worker-preview-20261015",
    )
    application = await video_store.apply_preview(
        owner_scope,
        preview.video_preview_id,
        idempotency_key="truevision-worker-apply-20261015",
        expected_preview_checksum=preview.preview_checksum,
    )
    job = await video_store.run_application(
        owner_scope,
        application.video_application_id,
        proposal_checksum=application.proposal_checksum,
        idempotency_key="truevision-worker-run-20261015",
    )

    video_bytes, _poster_bytes = _build_real_cpu_mp4(ROOT / ".runtime" / "73_03_truevision_worker_pg")
    output_object = cas.ingest(
        video_bytes,
        mime_type="video/mp4",
        width=640,
        height=384,
        duration_ms=3375,
        asset_id="ast_truevision_worker_output01",
        metadata={
            "media_kind": "video",
            "video_probe": {
                "width": 640,
                "height": 384,
                "duration_ms": 3375,
                "frame_rate": 24.0,
                "video_codec": "h264",
                "has_audio": True,
                "audio": {"codec": "aac", "channels": 2, "sample_rate_hz": 32000, "duration_ms": 3375},
            },
        },
        provenance={"source": "test_fixture"},
    )
    lease = await run_store.claim_next(worker_scope, "wrk_truevision_worker_pg_20261015")
    assert lease is not None
    run_id, worker_id, fencing_token, _expires_at = lease
    await run_store.transition(
        worker_scope,
        run_id,
        RunStatus.RUNNING,
        worker_id=worker_id,
        fencing_token=fencing_token,
    )
    await run_store.mark_output_pending(worker_scope, run_id, worker_id, fencing_token)
    from generation_studio.domain import ExecutionManifest
    from generation_studio.models import ExecutionManifest as ExecutionManifestRow

    pending_run = await run_store.get_run(worker_scope, run_id)
    from generation_studio.models import OutputVersion, VideoOutputRecord

    async with state.factory() as session:
        manifest_row = await session.get(ExecutionManifestRow, pending_run.manifest_id)
    assert manifest_row is not None
    manifest = ExecutionManifest.model_validate(manifest_row.manifest_json)
    completed = await run_store.ingest_output(
        worker_scope,
        run_id,
        worker_id,
        fencing_token,
        manifest,
        {
            "asset_id": output_object.asset_id,
            "workspace_id": WORKSPACE_ID,
            "project_id": PROJECT_ID,
            "checksum": output_object.checksum,
            "mime_type": output_object.mime_type,
            "byte_size": output_object.byte_size,
            "width": output_object.width,
            "height": output_object.height,
            "duration_ms": output_object.duration_ms,
            "storage_key": output_object.storage_key,
            "state": output_object.state.value,
            "source": "comfy",
            "metadata": output_object.metadata,
            "provenance": output_object.provenance,
        },
    )
    assert completed.status == RunStatus.SUCCEEDED
    assert completed.output_version_id is not None
    assert cas.verify(output_object.storage_key, output_object.checksum)
    async with state.factory() as session:
        output_version = await session.get(OutputVersion, completed.output_version_id)
    assert output_version is not None and output_version.immutable is True
    assert output_version.provenance_json["source"] == "test_fixture"

    output = await video_store.record_output(worker_scope, completed)
    assert output is None
    completed = await run_store.get_run(worker_scope, run_id)
    hydrated = await video_store.get_job(owner_scope, job.video_job_id)
    assert completed.status == RunStatus.QUARANTINED
    assert completed.quarantine_reason == "poster_missing"
    assert hydrated.status == "quarantined"
    assert hydrated.error is not None and hydrated.error["code"] == "poster_missing"
    assert hydrated.outputs == ()

    async with state.factory() as session:
        outputs = list(
            (
                await session.scalars(
                    select(VideoOutputRecord).where(
                        VideoOutputRecord.workspace_id == WORKSPACE_ID,
                        VideoOutputRecord.project_id == PROJECT_ID,
                        VideoOutputRecord.job_id == job.video_job_id,
                    )
                )
            ).all()
        )
    assert outputs == []

    happy_plan = await video_store.create_plan(
        owner_scope,
        {
            "mode": "manual",
            "purpose": "video_prompt",
            "prompt": "a calm landscape with a warm sunrise",
            "workflow_selection": copy.deepcopy(selection),
            "asset_bindings": [
                {
                    "source_type": "asset",
                    "source_id": ASSET_ID,
                    "source_checksum": image_object.checksum,
                    "media_type": "image",
                    "role": "first_frame",
                    "label": "<Picture 1>",
                }
            ],
            "media_settings": {
                "duration_ms": 3375,
                "fps": 24,
                "width": 640,
                "height": 384,
                "codec": "h264",
                "audio": {"enabled": False, "codec": "none"},
                "poster": {"enabled": True, "mode": "first_frame"},
            },
        },
        idempotency_key="truevision-worker-happy-plan-20261015",
    )
    happy_preview = await video_store.preview_plan(
        owner_scope,
        happy_plan.video_plan_id,
        idempotency_key="truevision-worker-happy-preview-20261015",
    )
    happy_application = await video_store.apply_preview(
        owner_scope,
        happy_preview.video_preview_id,
        idempotency_key="truevision-worker-happy-apply-20261015",
        expected_preview_checksum=happy_preview.preview_checksum,
    )
    happy_job = await video_store.run_application(
        owner_scope,
        happy_application.video_application_id,
        proposal_checksum=happy_application.proposal_checksum,
        idempotency_key="truevision-worker-happy-run-20261015",
    )
    poster_bytes = _smiley_png((180, 220, 255))
    poster_object = cas.ingest(
        poster_bytes,
        mime_type="image/png",
        width=64,
        height=64,
        asset_id="ast_truevision_worker_poster01",
        metadata={"label": "worker poster"},
        provenance={"source": "test_fixture"},
    )
    await run_store.create_asset(
        owner_scope,
        {
            "asset_id": poster_object.asset_id,
            "workspace_id": WORKSPACE_ID,
            "project_id": PROJECT_ID,
            "checksum": poster_object.checksum,
            "mime_type": poster_object.mime_type,
            "byte_size": poster_object.byte_size,
            "width": poster_object.width,
            "height": poster_object.height,
            "storage_key": poster_object.storage_key,
            "state": poster_object.state.value,
            "source": "test_fixture",
            "metadata": {"label": "worker poster"},
            "provenance": {"source": "test_fixture"},
        },
    )
    happy_lease = await run_store.claim_next(worker_scope, "wrk_truevision_worker_happy_20261015")
    assert happy_lease is not None
    happy_run_id, happy_worker_id, happy_fence, _happy_expiry = happy_lease
    await run_store.transition(
        worker_scope,
        happy_run_id,
        RunStatus.RUNNING,
        worker_id=happy_worker_id,
        fencing_token=happy_fence,
    )
    await run_store.mark_output_pending(worker_scope, happy_run_id, happy_worker_id, happy_fence)
    happy_pending = await run_store.get_run(worker_scope, happy_run_id)
    async with state.factory() as session:
        happy_manifest_row = await session.get(ExecutionManifestRow, happy_pending.manifest_id)
    assert happy_manifest_row is not None
    happy_manifest = ExecutionManifest.model_validate(happy_manifest_row.manifest_json)
    happy_metadata = {
        **dict(output_object.metadata or {}),
        "video_probe": {
            **dict((output_object.metadata or {}).get("video_probe") or {}),
            "poster": {
                "checksum": poster_object.checksum,
                "byte_size": poster_object.byte_size,
                "mime_type": poster_object.mime_type,
            },
            "poster_asset_id": poster_object.asset_id,
            "poster_storage_key": poster_object.storage_key,
        },
        "poster_asset_id": poster_object.asset_id,
        "poster_storage_key": poster_object.storage_key,
    }
    happy_completed = await run_store.ingest_output(
        worker_scope,
        happy_run_id,
        happy_worker_id,
        happy_fence,
        happy_manifest,
        {
            "asset_id": output_object.asset_id,
            "workspace_id": WORKSPACE_ID,
            "project_id": PROJECT_ID,
            "checksum": output_object.checksum,
            "mime_type": output_object.mime_type,
            "byte_size": output_object.byte_size,
            "width": output_object.width,
            "height": output_object.height,
            "duration_ms": output_object.duration_ms,
            "storage_key": output_object.storage_key,
            "state": output_object.state.value,
            "source": "comfy",
            "metadata": happy_metadata,
            "provenance": {"source": "test_fixture"},
            "poster_asset": {
                "asset_id": poster_object.asset_id,
                "workspace_id": WORKSPACE_ID,
                "project_id": PROJECT_ID,
                "checksum": poster_object.checksum,
                "mime_type": poster_object.mime_type,
                "byte_size": poster_object.byte_size,
                "width": poster_object.width,
                "height": poster_object.height,
                "storage_key": poster_object.storage_key,
                "state": poster_object.state.value,
                "source": "comfy",
                "metadata": {"label": "worker poster"},
                "provenance": {"source": "test_fixture"},
            },
        },
    )
    happy_output = await video_store.record_output(worker_scope, happy_completed)
    assert happy_output is not None
    assert happy_output.poster.enabled is True
    assert happy_output.poster.mode == "first_frame"
    assert happy_output.poster.asset_id == poster_object.asset_id
    assert happy_output.lineage.video_plan_id == happy_plan.video_plan_id
    hydrated_happy = await video_store.get_job(owner_scope, happy_job.video_job_id)
    assert hydrated_happy.status == "succeeded"
    assert len(hydrated_happy.outputs) == 1
    assert hydrated_happy.outputs[0].poster.asset_id == poster_object.asset_id
    reloaded_store = PostgresVideoStore(
        state.factory,
        run_store,
        workflow_registry=video_registry,
        asset_metadata_resolver=resolve_bindings,
    )
    fresh_happy = await reloaded_store.get_job(owner_scope, happy_job.video_job_id)
    assert fresh_happy.status == "succeeded"
    assert fresh_happy.outputs[0].poster.enabled is True
    assert fresh_happy.outputs[0].poster.mode == "first_frame"
    history = await reloaded_store.list_history(owner_scope)
    fresh_history_job = next(item for item in history.items if item.video_job_id == happy_job.video_job_id)
    assert fresh_history_job.outputs[0].poster.asset_id == poster_object.asset_id
