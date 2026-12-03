"""Truevision local provision acceptance against a fresh PostgreSQL cluster."""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import socket
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from generation_studio.comfy import ComfyCapabilities
from generation_studio.domain import MembershipRole, ScopeContext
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
from generation_studio.workflow import (
    PostgresWorkflowRegistry,
    WorkflowDefinitionInput,
    canonical_json,
    definition_semantic_payload,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

ROOT = Path(__file__).resolve().parents[2]
HELPER_PATH = ROOT / "scripts" / "video-provision-local.py"
HELPER_SPEC = importlib.util.spec_from_file_location("video_provision_local_truevision_pg", HELPER_PATH)
assert HELPER_SPEC is not None and HELPER_SPEC.loader is not None
HELPER = importlib.util.module_from_spec(HELPER_SPEC)
HELPER_SPEC.loader.exec_module(HELPER)

ADAPTER_ID = "wad_local_truevision_i2v"
DEFINITION_ID = "wfd_local_truevision_i2v"
BASELINE_VERSION_ID = "wfv_truevision_baseline_20261015"
RENDER_PROFILE_ID = "rpf_local_truevision_i2v"
VIDEO_PROFILE_ID = "vpf_local_truevision_i2v"
WORKSPACE_ID = "wsp_truevision_cfg_pg_20261015"
PROJECT_ID = "prj_truevision_cfg_pg_20261015"
PRINCIPAL_ID = "prn_truevision_cfg_pg_20261015"
PORT = 57315
DB_NAME = "generation_studio"
PG_ROOT = ROOT / ".runtime" / "73_03_cfg_pg"


def _pg_bin(name: str) -> Path:
    candidate = shutil.which(name)
    if candidate:
        return Path(candidate)
    path = Path("C:/Program Files/PostgreSQL/16/bin") / f"{name}.exe"
    if path.is_file():
        return path
    raise RuntimeError(f"PostgreSQL 16.9 binary is unavailable: {name}")


def _port_open() -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.25)
        try:
            probe.connect(("127.0.0.1", PORT))
        except OSError:
            return False
        return True


def _wait_port_closed() -> None:
    deadline = time.monotonic() + 5.0
    while _port_open() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _port_open(), f"dedicated PostgreSQL listener {PORT} is still open"


def _assert_owned_pg_root() -> None:
    expected_parent = (ROOT / ".runtime").resolve()
    resolved = PG_ROOT.resolve()
    assert resolved.parent == expected_parent
    assert resolved.name == "73_03_cfg_pg"


def _stop_cluster(cluster: Path) -> None:
    if not (cluster / "postmaster.pid").exists():
        return
    subprocess.run(
        [_pg_bin("pg_ctl"), "-D", str(cluster), "stop", "-m", "fast", "-w"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    _wait_port_closed()
    assert not (cluster / "postmaster.pid").exists()


def _start_cluster() -> SimpleNamespace:
    _assert_owned_pg_root()
    assert not _port_open(), f"dedicated PostgreSQL port {PORT} is already in use"
    version = subprocess.run(
        [_pg_bin("pg_config"), "--version"],
        check=True,
        capture_output=True,
        text=True,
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
                _pg_bin("initdb"),
                "-D",
                str(PG_ROOT),
                "-U",
                "postgres",
                "--auth-host=trust",
                "--auth-local=trust",
                "--no-locale",
                "--encoding=UTF8",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            [
                _pg_bin("pg_ctl"),
                "-D",
                str(PG_ROOT),
                "-o",
                f"-p {PORT} -h 127.0.0.1",
                "-l",
                str(PG_ROOT / "server.log"),
                "-w",
                "start",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        started = True
        subprocess.run(
            [
                _pg_bin("psql"),
                "-h",
                "127.0.0.1",
                "-p",
                str(PORT),
                "-U",
                "postgres",
                "-d",
                "postgres",
                "-v",
                "ON_ERROR_STOP=1",
                "-c",
                f"CREATE DATABASE {DB_NAME}",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        if started:
            _stop_cluster(PG_ROOT)
        if PG_ROOT.exists():
            shutil.rmtree(PG_ROOT)
        raise
    return SimpleNamespace(
        cluster=PG_ROOT,
        database_url=f"postgresql+asyncpg://postgres:@127.0.0.1:{PORT}/{DB_NAME}",
    )


async def _migrate(engine: object) -> None:
    async with engine.begin() as connection:  # type: ignore[union-attr]
        def migrate(sync_connection: object) -> None:
            with Operations.context(MigrationContext.configure(sync_connection)):
                revisions = list(
                    ScriptDirectory.from_config(
                        Config(str(ROOT / "db" / "migrations" / "alembic.ini"))
                    ).walk_revisions()
                )
                for revision in reversed(revisions):
                    revision.module.upgrade()

        await connection.run_sync(migrate)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=PRINCIPAL_ID,
        session_id="ses_truevision_cfg_pg_20261015",
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.OWNER,
    )


async def _seed_base(factory: async_sessionmaker[object], scope: ScopeContext) -> None:
    async with factory() as session, session.begin():
        session.add(Principal(id=scope.principal_id, display_name="Truevision CFG PostgreSQL QA"))
        session.add(Workspace(id=scope.workspace_id, name="Truevision CFG PostgreSQL QA"))
        await session.flush()
        session.add(Project(id=scope.project_id, workspace_id=scope.workspace_id, name="Truevision CFG PostgreSQL QA"))


def _model_mapping() -> dict[str, str]:
    return {
        "wan_clip": "wan_clip.safetensors",
        "wan_vae": "wan_vae.safetensors",
        "truevision_high_model": "truevision_high.safetensors",
        "truevision_low_model": "truevision_low.safetensors",
    }


def _source_contract_and_graph() -> tuple[dict[str, object], dict[str, object]]:
    contracts = HELPER._graph_contracts((ADAPTER_ID,), model_mapping=_model_mapping())
    contract = contracts[ADAPTER_ID]
    source_graph = HELPER._load_json(HELPER.WORKFLOW_FILES[ADAPTER_ID])
    graph = HELPER._resolve_graph_model_selectors(source_graph, _model_mapping())
    return contract, graph


def _definition_for_bindings(
    graph: Mapping[str, object],
    runtime_bindings: Mapping[str, object],
) -> WorkflowDefinitionInput:
    from generation_studio.local_video_adapters import get_local_video_adapter_spec

    spec = get_local_video_adapter_spec(ADAPTER_ID)
    return WorkflowDefinitionInput(
        name=f"Local Video / {spec.label}",
        description="Source-checked server-owned local Video graph.",
        input_slots=tuple(str(role) for role in runtime_bindings.get("media_slots", {})),
        output_slots=("video",),
        required_capabilities=tuple(spec.required_nodes),
        required_custom_nodes=(),
        runtime_bindings={**dict(runtime_bindings), "model_slots": list(spec.model_slots)},
        graph_template=dict(graph),
    )


def _hash_definition(definition: WorkflowDefinitionInput) -> str:
    return hashlib.sha256(
        canonical_json(definition_semantic_payload(definition)).encode("utf-8")
    ).hexdigest()


_SYNTHETIC_MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00synthetic"


def _lora_candidates(low_filename: str = "truevision_low_lora.safetensors") -> tuple[dict[str, str], ...]:
    return (
        {"filename": "truevision_high_lora.safetensors", "family": "wan", "stage": "high"},
        {"filename": low_filename, "family": "wan", "stage": "low"},
    )


def _promotion_receipt(runtime_bindings: Mapping[str, object], graph_hash: str) -> dict[str, object]:
    prompt_id = "prompt_truevision_pg_20261015"
    output_checksum = hashlib.sha256(_SYNTHETIC_MP4).hexdigest()
    output_reference = {
        "node_id": "tv_save",
        "filename": "truevision-pg-proof.mp4",
        "subfolder": "",
        "type": "output",
    }
    return {
        "status": "PASS",
        "prompt_id": prompt_id,
        "source_graph_hash": graph_hash,
        "applied_graph_hash": "c" * 64,
        "runtime_binding_hashes": {ADAPTER_ID: HELPER._sha256(runtime_bindings)},
        "request": {"named_inputs": {"cfg": 1.0}},
        "output_checksum": output_checksum,
        "output": {"checksum": output_checksum},
        "gpu_device": "fake-cuda:receipt-only",
        "gpu_profile": "synthetic-cpu-output-no-gpu",
        "adapters": {
            ADAPTER_ID: {
                "prompt_id": prompt_id,
                "output_checksum": output_checksum,
                "gpu_device": "fake-cuda:receipt-only",
            }
        },
        "history": {
            "status": {"completed": True, "status_str": "success"},
            "output_reference": output_reference,
        },
        "graph_hashes": {ADAPTER_ID: graph_hash},
        "media_dimensions": {ADAPTER_ID: {"first_frame": {"width": 640, "height": 384}}},
        "output_checksums": {ADAPTER_ID: output_checksum},
        "gpu_devices": {ADAPTER_ID: "fake-cuda:receipt-only"},
        "prompt_ids": {ADAPTER_ID: prompt_id},
    }


class _FakeTruevisionComfy:
    def __init__(
        self,
        graph: Mapping[str, object],
        *,
        fail_output: bool = False,
        provider_graph_hash: str | None = None,
    ) -> None:
        self._fail_output = fail_output
        provider_hash = provider_graph_hash or HELPER._sha256(graph)
        self._history = {
            "prompt_truevision_pg_20261015": {
                "status": {"completed": True, "status_str": "success"},
                "provider_graph_hash": provider_hash,
                "outputs": {
                    "tv_save": {
                        "videos": [
                            {
                                "filename": "truevision-pg-proof.mp4",
                                "subfolder": "",
                                "type": "output",
                            }
                        ]
                    }
                },
            }
        }
        self._node_classes = tuple(
            sorted(
                str(node.get("class_type"))
                for node in graph.values()
                if isinstance(node, Mapping)
            )
        )
        self._models = tuple(
            sorted(
                {
                    str(value)
                    for node in graph.values()
                    if isinstance(node, Mapping) and isinstance(node.get("inputs"), Mapping)
                    for value in node["inputs"].values()
                    if isinstance(value, str) and value.endswith(".safetensors")
                }
            )
        )

    async def capabilities(self) -> ComfyCapabilities:
        return ComfyCapabilities(
            server_version="synthetic-truevision-gpu-fake",
            object_info_hash="d" * 64,
            node_classes=self._node_classes,
            models=self._models,
            available=True,
            node_inputs={},
            node_input_enums={},
        )

    async def history(self, prompt_id: str) -> dict[str, object]:
        return self._history[prompt_id]

    async def fetch_output(self, _reference: object) -> bytes:
        if self._fail_output:
            raise RuntimeError("synthetic output readback failure")
        return _SYNTHETIC_MP4


def _old_runtime_bindings(current: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in current.items()
        if key not in {
            "sampling_controls",
            "wan_lora_enum",
            "wan_lora_candidates",
            "runtime_lora_anchor",
            "lora_family",
            "wan_lora_root_verified",
        }
    }


async def _seed_verified_baseline(
    factory: async_sessionmaker[object],
    scope: ScopeContext,
    graph: Mapping[str, object],
    contract: Mapping[str, object],
) -> dict[str, object]:
    baseline_shape = HELPER._runtime_binding_shape(ADAPTER_ID, graph, contract)
    old_bindings = _old_runtime_bindings(baseline_shape)
    definition = _definition_for_bindings(graph, old_bindings)
    graph_hash = HELPER._sha256(graph)
    definition_hash = _hash_definition(definition)
    from generation_studio.local_video_adapters import get_local_video_adapter_spec

    spec = get_local_video_adapter_spec(ADAPTER_ID)
    roles = tuple(str(role) for role in old_bindings["media_slots"])
    capability_names = (
        "image_to_video",
        "first_last_frame",
        "reference_video",
        "reference_audio",
    )
    async with factory() as session, session.begin():
        definition_row = WorkflowDefinition(
            id=DEFINITION_ID,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            name=definition.name,
            description=definition.description,
            capability_json={"required_capabilities": list(definition.required_capabilities)},
            active_version_id=None,
        )
        session.add(definition_row)
        session.add(
            WorkflowVersion(
                id=BASELINE_VERSION_ID,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                definition_id=DEFINITION_ID,
                version=1,
                definition_hash=definition_hash,
                studio_definition_json=definition.model_dump(mode="json"),
                compiled_graph_json=dict(graph),
                compiled_graph_hash=graph_hash,
                compiler_version="studio-compiler/1",
                immutable=True,
            )
        )
        await session.flush()
        definition_row.active_version_id = BASELINE_VERSION_ID
        session.add(
            WorkflowCapability(
                id="wfc_truevision_baseline_runtime_20261015",
                workflow_version_id=BASELINE_VERSION_ID,
                capability="runtime_smoke",
                available=True,
                evidence_json={
                    "status": "verified",
                    "source": "synthetic_cpu_acceptance",
                    "compiled_graph_hash": graph_hash,
                },
            )
        )
        session.add(
            RenderProfileRecord(
                id=RENDER_PROFILE_ID,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label=spec.label,
                workflow_version_id=BASELINE_VERSION_ID,
                required_models_json=[],
                required_custom_nodes_json=list(spec.required_nodes),
                capability_ids_json=[],
                enabled=True,
                verification="verified",
                evidence_json={"source": "synthetic_cpu_acceptance", "compiled_graph_hash": graph_hash},
            )
        )
        session.add(
            VideoProfileRecord(
                id=VIDEO_PROFILE_ID,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                label=spec.label,
                purpose="video_prompt",
                workflow_selector_id="wsl_local_truevision_i2v",
                workflow_version_id=BASELINE_VERSION_ID,
                render_profile_id=RENDER_PROFILE_ID,
                generation_model_ids_json=["gmd_local_truevision_i2v"],
                adapter_ids_json=[ADAPTER_ID],
                pipeline_preset_ids_json=[],
                supported_binding_roles_json=list(roles),
                supported_codecs_json=["h264"],
                supports_audio=False,
                supports_poster=True,
                verification="verified",
                enabled=True,
            )
        )
        for name in capability_names:
            session.add(
                VideoCapabilityRecord(
                    id=f"vcap_local_truevision_i2v_{name}",
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    name=name,
                    label=name.replace("_", " ").title(),
                    kind="feature",
                    enabled=True,
                    verification="verified",
                    workflow_selector_ids_json=["wsl_local_truevision_i2v"],
                    workflow_version_ids_json=[BASELINE_VERSION_ID],
                    render_profile_ids_json=[RENDER_PROFILE_ID],
                    generation_model_ids_json=["gmd_local_truevision_i2v"],
                    adapter_ids_json=[ADAPTER_ID],
                    pipeline_preset_ids_json=[],
                    supported_binding_roles_json=list(roles),
                )
            )
    return {"shape": baseline_shape, "definition_hash": definition_hash, "graph_hash": graph_hash}


@pytest.fixture
async def truevision_cfg_pg():
    pytest.importorskip("asyncpg")
    state = _start_cluster()
    engine = create_async_engine(state.database_url, pool_pre_ping=True)
    try:
        await _migrate(engine)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        scope = _scope()
        await _seed_base(factory, scope)
        yield SimpleNamespace(
            cluster=state.cluster,
            database_url=state.database_url,
            engine=engine,
            factory=factory,
            scope=scope,
        )
    finally:
        await engine.dispose()
        _stop_cluster(state.cluster)
        assert not state.cluster.joinpath("postmaster.pid").exists()
        _assert_owned_pg_root()
        if state.cluster.exists():
            shutil.rmtree(state.cluster)
        assert not state.cluster.exists()


@pytest.mark.asyncio
async def test_truevision_cfg_lora_postgres_full_lifecycle(
    truevision_cfg_pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = truevision_cfg_pg
    contract, graph = _source_contract_and_graph()
    baseline = await _seed_verified_baseline(state.factory, state.scope, graph, contract)
    lora_candidates = _lora_candidates()
    candidate_shape = HELPER._runtime_binding_shape(
        ADAPTER_ID,
        graph,
        contract,
        lora_candidates=lora_candidates,
    )
    candidate_definition = _definition_for_bindings(graph, candidate_shape)
    assert candidate_shape["sampling_controls"] == {"cfg": {"default": 8, "values": [1, 8]}}
    assert {item["filename"] for item in candidate_shape["wan_lora_candidates"]} == {
        "truevision_high_lora.safetensors",
        "truevision_low_lora.safetensors",
    }
    assert _hash_definition(candidate_definition) != baseline["definition_hash"]
    assert candidate_shape["compiled_graph_hash"] == baseline["graph_hash"]

    report = {"status": "PASS", "adapters": {ADAPTER_ID: {"workflow": contract}}}
    config = {
        "database": {
            "user": "postgres",
            "password": "",
            "host": "127.0.0.1",
            "port": PORT,
            "name": DB_NAME,
        }
    }
    resolved_graphs = {ADAPTER_ID: graph}
    monkeypatch.delenv("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", raising=False)

    async def snapshot() -> dict[str, object]:
        async with state.factory() as session:
            definition_row = await session.get(WorkflowDefinition, DEFINITION_ID)
            render_row = await session.get(RenderProfileRecord, RENDER_PROFILE_ID)
            video_row = await session.get(VideoProfileRecord, VIDEO_PROFILE_ID)
            versions = list(
                (
                    await session.scalars(
                        select(WorkflowVersion)
                        .where(WorkflowVersion.definition_id == DEFINITION_ID)
                        .order_by(WorkflowVersion.version)
                    )
                ).all()
            )
            runtime_rows = list(
                (
                    await session.scalars(
                        select(WorkflowCapability).where(
                            WorkflowCapability.workflow_version_id.in_(
                                [item.id for item in versions]
                            ),
                            WorkflowCapability.capability == "runtime_smoke",
                        )
                    )
                ).all()
            )
            capabilities = list(
                (
                    await session.scalars(
                        select(VideoCapabilityRecord).where(
                            VideoCapabilityRecord.workspace_id == state.scope.workspace_id,
                            VideoCapabilityRecord.project_id == state.scope.project_id,
                        )
                    )
                ).all()
            )
        return {
            "definition": definition_row,
            "render": render_row,
            "video": video_row,
            "versions": versions,
            "runtime_rows": runtime_rows,
            "capabilities": capabilities,
        }

    registry = PostgresWorkflowRegistry(state.factory)
    before = await registry.list_versions(state.scope, DEFINITION_ID)
    assert [item["workflow_version_id"] for item in before] == [BASELINE_VERSION_ID]
    assert before[0]["verification"] == "verified"

    first = await HELPER._apply_registry(
        config,
        report,
        resolved_graphs,
        scope=state.scope,
        lora_candidates=lora_candidates,
    )
    assert first["status"] == "PENDING_RUNTIME_PROOF"
    assert len(first["created"]) == 1
    candidate_version_id = first["created"][0]["workflow_version_id"]
    assert candidate_version_id != BASELINE_VERSION_ID

    pending_state = await snapshot()
    assert pending_state["definition"].active_version_id == BASELINE_VERSION_ID
    assert pending_state["render"].workflow_version_id == BASELINE_VERSION_ID
    assert pending_state["render"].enabled is True
    assert pending_state["render"].verification == "verified"
    assert pending_state["video"].workflow_version_id == BASELINE_VERSION_ID
    assert pending_state["video"].enabled is True
    assert pending_state["video"].verification == "verified"
    assert len(pending_state["versions"]) == 2
    assert pending_state["versions"][0].id == BASELINE_VERSION_ID
    assert pending_state["versions"][1].id == candidate_version_id
    assert pending_state["versions"][1].immutable is True
    assert pending_state["versions"][1].definition_hash != pending_state["versions"][0].definition_hash
    assert pending_state["versions"][1].compiled_graph_hash == pending_state["versions"][0].compiled_graph_hash
    candidate_bindings = pending_state["versions"][1].studio_definition_json["runtime_bindings"]
    assert candidate_bindings["sampling_controls"] == {
        "cfg": {"default": 8, "values": [1, 8]}
    }
    assert {
        item["filename"] for item in candidate_bindings["wan_lora_candidates"]
    } == {
        "truevision_high_lora.safetensors",
        "truevision_low_lora.safetensors",
    }
    assert all(row.workflow_version_id != candidate_version_id for row in pending_state["runtime_rows"])

    import generation_studio.comfy as comfy_module

    receipt = _promotion_receipt(candidate_shape, baseline["graph_hash"])
    successful_fake = _FakeTruevisionComfy(
        graph,
        provider_graph_hash=str(receipt["applied_graph_hash"]),
    )
    monkeypatch.setattr(comfy_module, "HttpComfyAdapter", lambda _url: successful_fake)
    promoted = await HELPER._apply_registry(
        config,
        report,
        resolved_graphs,
        scope=state.scope,
        lora_candidates=lora_candidates,
        acceptance_receipt=receipt,
        comfy_url="http://synthetic.invalid",
        promote=True,
    )
    assert promoted["status"] == "PASS"
    assert promoted["created"][0]["workflow_version_id"] == candidate_version_id

    promoted_versions = await registry.list_versions(state.scope, DEFINITION_ID)
    assert len(promoted_versions) == 2
    assert promoted_versions[0]["workflow_version_id"] == BASELINE_VERSION_ID
    assert promoted_versions[1]["workflow_version_id"] == candidate_version_id
    assert promoted_versions[0]["verification"] == "verified"
    assert promoted_versions[1]["verification"] == "verified"
    assert promoted_versions[1]["active"] is True
    promoted_state = await snapshot()
    assert promoted_state["definition"].active_version_id == candidate_version_id
    assert promoted_state["render"].workflow_version_id == candidate_version_id
    assert promoted_state["render"].enabled is True
    assert promoted_state["render"].verification == "verified"
    assert promoted_state["video"].workflow_version_id == candidate_version_id
    assert promoted_state["video"].enabled is True
    assert promoted_state["video"].verification == "verified"
    promoted_runtime = next(
        row for row in promoted_state["runtime_rows"] if row.workflow_version_id == candidate_version_id
    )
    assert promoted_runtime.available is True
    assert promoted_runtime.evidence_json["status"] == "verified"
    assert promoted_runtime.evidence_json["provider_graph_hash"] == receipt["applied_graph_hash"]
    declared_capabilities = set(
        HELPER._capability_names_for_roles(candidate_shape["supported_binding_roles"])
    )
    for capability in promoted_state["capabilities"]:
        if capability.name in declared_capabilities:
            assert candidate_version_id in capability.workflow_version_ids_json
            assert RENDER_PROFILE_ID in capability.render_profile_ids_json
        else:
            assert capability.workflow_version_ids_json == [BASELINE_VERSION_ID]

    replay = await HELPER._apply_registry(
        config,
        report,
        resolved_graphs,
        scope=state.scope,
        lora_candidates=lora_candidates,
    )
    assert replay["status"] == "PASS"
    assert replay["created"][0]["workflow_version_id"] == candidate_version_id
    replay_versions = await registry.list_versions(state.scope, DEFINITION_ID)
    assert len(replay_versions) == 2
    assert replay_versions[1]["workflow_version_id"] == candidate_version_id
    assert replay_versions[1]["verification"] == "verified"
    replay_state = await snapshot()
    assert replay_state["definition"].active_version_id == candidate_version_id
    assert replay_state["render"].workflow_version_id == candidate_version_id
    assert replay_state["video"].workflow_version_id == candidate_version_id

    alternate_loras = _lora_candidates("truevision_low_lora_alt.safetensors")
    alternate_shape = HELPER._runtime_binding_shape(
        ADAPTER_ID,
        graph,
        contract,
        lora_candidates=alternate_loras,
    )
    alternate_pending = await HELPER._apply_registry(
        config,
        report,
        resolved_graphs,
        scope=state.scope,
        lora_candidates=alternate_loras,
    )
    assert alternate_pending["status"] == "PENDING_RUNTIME_PROOF"
    alternate_version_id = alternate_pending["created"][0]["workflow_version_id"]
    assert alternate_version_id not in {BASELINE_VERSION_ID, candidate_version_id}

    bad_binding_receipt = _promotion_receipt(alternate_shape, baseline["graph_hash"])
    bad_binding_receipt["runtime_binding_hashes"] = {ADAPTER_ID: "0" * 64}
    with pytest.raises(RuntimeError, match="runtime binding hash"):
        await HELPER._apply_registry(
            config,
            report,
            resolved_graphs,
            scope=state.scope,
            lora_candidates=alternate_loras,
            acceptance_receipt=bad_binding_receipt,
            comfy_url="http://synthetic.invalid",
            promote=True,
        )

    bad_graph_receipt = _promotion_receipt(alternate_shape, baseline["graph_hash"])
    bad_graph_receipt["source_graph_hash"] = "1" * 64
    with pytest.raises(RuntimeError, match="graph proof"):
        await HELPER._apply_registry(
            config,
            report,
            resolved_graphs,
            scope=state.scope,
            lora_candidates=alternate_loras,
            acceptance_receipt=bad_graph_receipt,
            comfy_url="http://synthetic.invalid",
            promote=True,
        )

    provider_mismatch_fake = _FakeTruevisionComfy(
        graph,
        provider_graph_hash=baseline["graph_hash"],
    )
    monkeypatch.setattr(
        comfy_module,
        "HttpComfyAdapter",
        lambda _url: provider_mismatch_fake,
    )
    valid_alternate_receipt = _promotion_receipt(alternate_shape, baseline["graph_hash"])
    with pytest.raises(RuntimeError, match="provider graph hash"):
        await HELPER._apply_registry(
            config,
            report,
            resolved_graphs,
            scope=state.scope,
            lora_candidates=alternate_loras,
            acceptance_receipt=valid_alternate_receipt,
            comfy_url="http://synthetic.invalid",
            promote=True,
        )

    readback_failure_fake = _FakeTruevisionComfy(
        graph,
        fail_output=True,
        provider_graph_hash=str(valid_alternate_receipt["applied_graph_hash"]),
    )
    monkeypatch.setattr(
        comfy_module,
        "HttpComfyAdapter",
        lambda _url: readback_failure_fake,
    )
    with pytest.raises(RuntimeError, match="synthetic output readback failure"):
        await HELPER._apply_registry(
            config,
            report,
            resolved_graphs,
            scope=state.scope,
            lora_candidates=alternate_loras,
            acceptance_receipt=valid_alternate_receipt,
            comfy_url="http://synthetic.invalid",
            promote=True,
        )

    after_prepare_failures = await snapshot()
    assert after_prepare_failures["definition"].active_version_id == candidate_version_id
    assert after_prepare_failures["render"].workflow_version_id == candidate_version_id
    assert after_prepare_failures["video"].workflow_version_id == candidate_version_id
    assert all(
        row.workflow_version_id != alternate_version_id
        for row in after_prepare_failures["runtime_rows"]
    )

    rollback_loras = _lora_candidates("truevision_low_lora_rollback.safetensors")
    rollback_shape = HELPER._runtime_binding_shape(
        ADAPTER_ID,
        graph,
        contract,
        lora_candidates=rollback_loras,
    )
    rollback_pending = await HELPER._apply_registry(
        config,
        report,
        resolved_graphs,
        scope=state.scope,
        lora_candidates=rollback_loras,
    )
    assert rollback_pending["status"] == "PENDING_RUNTIME_PROOF"
    rollback_version_id = rollback_pending["created"][0]["workflow_version_id"]
    rollback_receipt = _promotion_receipt(rollback_shape, baseline["graph_hash"])
    rollback_fake = _FakeTruevisionComfy(
        graph,
        provider_graph_hash=str(rollback_receipt["applied_graph_hash"]),
    )
    monkeypatch.setattr(comfy_module, "HttpComfyAdapter", lambda _url: rollback_fake)

    original_union = HELPER._ordered_union

    def fail_profile_transaction(*values: object) -> list[object]:
        if any(
            isinstance(value, (list, tuple, set)) and rollback_version_id in value
            for value in values
        ):
            raise RuntimeError("synthetic profile transaction failure")
        return original_union(*values)

    monkeypatch.setattr(HELPER, "_ordered_union", fail_profile_transaction)
    with pytest.raises(RuntimeError, match="synthetic profile transaction failure"):
        await HELPER._apply_registry(
            config,
            report,
            resolved_graphs,
            scope=state.scope,
            lora_candidates=rollback_loras,
            acceptance_receipt=rollback_receipt,
            comfy_url="http://synthetic.invalid",
            promote=True,
        )

    rolled_back = await snapshot()
    assert rolled_back["definition"].active_version_id == candidate_version_id
    assert rolled_back["render"].workflow_version_id == candidate_version_id
    assert rolled_back["render"].enabled is True
    assert rolled_back["render"].verification == "verified"
    assert rolled_back["video"].workflow_version_id == candidate_version_id
    assert rolled_back["video"].enabled is True
    assert rolled_back["video"].verification == "verified"
    assert all(
        row.workflow_version_id != rollback_version_id
        for row in rolled_back["runtime_rows"]
    )
    rolled_back_versions = await registry.list_versions(state.scope, DEFINITION_ID)
    rollback_version = next(
        item for item in rolled_back_versions
        if item["workflow_version_id"] == rollback_version_id
    )
    assert rollback_version["verification"] == "unverified"
    assert rollback_version["active"] is False
