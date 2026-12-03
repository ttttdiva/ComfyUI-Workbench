"""実 worker と専用 SQLite/CAS を通る公式 alias codec bridge の回帰試験。

Fake provider の metadata は信頼済み fixture であり、媒体検証ではない。
"""

import copy
import hashlib
import socket
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
from generation_studio.comfy import (
    FakeComfyAdapter,
    _history_provider_graph_hash,
    comfy_unet_model_id,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.h3_official_alias_profiles import bridge_official_alias_profiles
from generation_studio.h3_official_alias_proof import (
    OfficialAliasPin,
    create_official_alias_technical_run,
)
from generation_studio.h3_turbo import BASE_MODEL_FILENAME
from generation_studio.models import (
    Asset,
    Base,
    ExecutionManifest,
    OutboxEvent,
    OutputVersion,
    Principal,
    Project,
    RenderProfileRecord,
    Run,
    RunEvent,
    VideoCapabilityRecord,
    VideoProfileRecord,
    Workspace,
)
from generation_studio.pipeline_executor import PostgresWorkflowRegistry as WorkerRegistry
from generation_studio.repository import PostgresRunStore
from generation_studio.storage import CasStorage
from generation_studio.video import PostgresVideoWorkflowRegistry, _canvas_video_media_settings
from generation_studio.video_media import FAKE_VIDEO_BYTES
from generation_studio.workflow import PostgresWorkflowRegistry
from sqlalchemy import CheckConstraint, MetaData, event, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles

from apps.worker.runner import StudioWorker, WorkerConfig
from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph


@compiles(JSONB, "sqlite")
def _jsonb_sqlite(_type, compiler, **kw):
    return "JSON"


class CodecTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        def blocked(*args, **kwargs):
            raise AssertionError("network access forbidden")

        self.network_patches = [
            patch.object(socket.socket, "connect", blocked),
            patch.object(socket.socket, "connect_ex", blocked),
            patch.object(socket, "create_connection", blocked),
        ]
        for guard in self.network_patches:
            guard.start()
        self.addAsyncCleanup(self.stop_network)
        # pytest supplies a unique retained directory; never use operator DB settings.
        self.database = Path(self.test_dir) / "owned.sqlite"
        self.engine = create_async_engine("sqlite+aiosqlite:///" + self.database.as_posix())
        self.addAsyncCleanup(self.engine.dispose)
        names = {
            "principals",
            "workspaces",
            "projects",
            "workflow_definitions",
            "workflow_versions",
            "workflow_capabilities",
            "idempotency_keys",
            "runs",
            "execution_manifests",
            "outbox_events",
            "outputs",
            "output_versions",
            "assets",
            "run_leases",
            "run_events",
            "run_attempts",
            "render_profiles",
            "video_profiles",
            "video_capabilities",
        }
        metadata = MetaData()
        for name in names:
            Base.metadata.tables[name].to_metadata(metadata)
        metadata.tables["outbox_events"].c.sequence.server_default = text("1")
        for table in metadata.tables.values():
            for constraint in list(table.constraints):
                if isinstance(constraint, CheckConstraint):
                    table.constraints.remove(constraint)
        self.sequence = 0

        def set_sequence(_mapper, _connection, target):
            self.sequence += 1
            target.sequence = self.sequence

        self.set_sequence = set_sequence
        event.listen(RunEvent, "before_insert", set_sequence)
        self.addCleanup(event.remove, RunEvent, "before_insert", set_sequence)
        event.listen(OutboxEvent, "before_insert", set_sequence)
        self.addCleanup(event.remove, OutboxEvent, "before_insert", set_sequence)
        async with self.engine.begin() as connection:
            await connection.run_sync(metadata.create_all)
        self.factory = async_sessionmaker(self.engine, expire_on_commit=False, autoflush=False)
        self.scope = ScopeContext(
            principal_id="prn_testproof01",
            session_id="ses_testproof01",
            workspace_id="wsp_testproof01",
            project_id="prj_testproof01",
            role=MembershipRole.OWNER,
        )
        async with self.factory() as session:
            session.add(Principal(id=self.scope.principal_id, display_name="test"))
            session.add(Workspace(id=self.scope.workspace_id, name="test"))
            await session.flush()
            session.add(
                Project(id=self.scope.project_id, workspace_id=self.scope.workspace_id, name="test")
            )
            await session.commit()
        graph = h3_native_t2va_graph()
        graph["1"]["inputs"]["unet_name"] = BASE_MODEL_FILENAME
        definition = {
            "name": "alias codec fixture",
            "graph_template": graph,
            "input_slots": ["prompt", "first_frame", "seed", "width", "height", "duration_seconds"],
            "output_slots": ["video"],
            "required_models": [
                BASE_MODEL_FILENAME,
                "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "minimax_h3_video_vae_fp16.safetensors",
                "minimax_h3_audio_vae_fp32.safetensors",
            ],
            "required_custom_nodes": [
                "MiniMaxH3ImageToVideo",
                "MiniMaxH3SigmaShift",
                "VAEDecode",
                "VAEDecodeAudio",
                "DaSiWa_EnhancedVideoCombine",
            ],
        }
        reg = PostgresWorkflowRegistry(self.factory)
        result = await reg.create_definition(
            self.scope, {"studio_definition": definition}, idempotency_key="fixture-register"
        )
        self.pin = OfficialAliasPin(
            result["workflow_definition_id"],
            result["workflow_version_id"],
            result["definition_hash"],
            result["compiled_graph_hash"],
            "studio-compiler/1",
        )
        self.kw = {
            "pin": self.pin,
            "model_id": comfy_unet_model_id(BASE_MODEL_FILENAME),
            "prompt": "test proof",
            "seed": 42,
            "media_settings": {"duration_ms": 2333, "fps": 24},
            "idempotency_key": "proof-test-run01",
        }

    async def stop_network(self):
        for guard in reversed(self.network_patches):
            guard.stop()

    async def create(self, **changes):
        async with self.factory() as session:
            result = await create_official_alias_technical_run(
                session, self.scope, **(self.kw | changes)
            )
            await session.commit()
            return result

    @pytest.fixture(autouse=True)
    def owned_path(self, tmp_path):
        self.test_dir = tmp_path

    async def setup_worker(self):
        self.kw["media_settings"] = {
            "duration_ms": 2333,
            "fps": 24,
            "poster": {"enabled": False, "mode": "first_frame"},
        }
        result = await self.create()
        outer = self

        class Adapter(FakeComfyAdapter):
            def __init__(self):
                super().__init__(
                    unet_names=(BASE_MODEL_FILENAME,),
                    h3_folder_names=(BASE_MODEL_FILENAME,),
                    output=FAKE_VIDEO_BYTES,
                )

            async def capabilities(self):
                caps = await super().capabilities()
                from generation_studio.models import WorkflowVersion

                async with outer.factory() as s:
                    version = await s.get(WorkflowVersion, outer.pin.version_id)
                graph = version.compiled_graph_json
                classes = {v["class_type"] for v in graph.values()}
                enums = {}
                for v in graph.values():
                    for k, val in v["inputs"].items():
                        if isinstance(val, str) and val.endswith(".safetensors"):
                            enums.setdefault(v["class_type"], {})[k] = enums.get(
                                v["class_type"], {}
                            ).get(k, ()) + (val,)
                from dataclasses import replace

                return replace(
                    caps,
                    node_classes=tuple(set(caps.node_classes) | classes),
                    node_input_enums=dict(caps.node_input_enums) | enums,
                )

            async def fresh_capabilities(self):
                return await self.capabilities()

            async def history(self, prompt_id):
                p = self.prompts.get(prompt_id)
                if p is None:
                    return {}
                return {
                    "status": {
                        "completed": p.status == "succeeded",
                        "status_str": "success" if p.status == "succeeded" else p.status,
                    },
                    "prompt": [0, prompt_id, copy.deepcopy(p.graph)],
                    "provider_graph_hash": _history_provider_graph_hash(
                        {"prompt": [0, prompt_id, p.graph]}
                    ),
                    "outputs": {
                        "21": {
                            "videos": [
                                {
                                    "filename": "proof.mp4",
                                    "subfolder": "",
                                    "type": "output",
                                    "width": 1344,
                                    "height": 768,
                                    "duration_ms": 2333,
                                    "frame_rate": 24,
                                    "video_codec": "h264",
                                    "has_audio": False,
                                    "mime_type": "video/mp4",
                                }
                            ]
                        }
                    },
                }

            async def fetch_output(self, ref):
                return FAKE_VIDEO_BYTES

            async def fetch_video_output(self, ref, **kwargs):
                return FAKE_VIDEO_BYTES

            async def stream_video_output(self, ref, **kwargs):
                yield FAKE_VIDEO_BYTES

        class Core:
            async def get_manifest(_, scope, manifest_id):
                from generation_studio.domain import ExecutionManifest as Manifest

                async with outer.factory() as s:
                    row = await s.get(ExecutionManifest, manifest_id)
                    return Manifest.model_validate(row.manifest_json) if row else None

        self.adapter = Adapter()
        self.store = PostgresRunStore(self.factory)
        self.storage = CasStorage(self.database.parent / ("cas-" + self.database.stem))
        self.worker_scope = self.scope.model_copy(
            update={
                "role": MembershipRole.WORKER,
                "principal_id": "prn_workerproof01",
                "session_id": "ses_workerproof01",
            }
        )
        self.worker = StudioWorker(
            self.store,
            self.adapter,
            self.storage,
            self.worker_scope,
            WorkerConfig(
                "worker-alias01",
                output_kind="video",
                video_probe_policy=__import__(
                    "generation_studio.video_media", fromlist=["VideoProbePolicy"]
                ).VideoProbePolicy(require_poster=False),
            ),
            workflow_registry=WorkerRegistry(self.factory),
            core_store=Core(),
        )
        self.registry = PostgresWorkflowRegistry(self.factory)
        return result

    def runtime_patches(self):
        from contextlib import ExitStack

        stack = ExitStack()
        receipt = {
            "issuer": "local-official-alias-observer-v1",
            "ready": True,
            "process": {
                "pid": 123,
                "started_at": 1700000000,
                "executable_sha256": "1" * 64,
                "endpoint_sha256": "2" * 64,
                "instance_sha256": "3" * 64,
            },
            "dependencies": {
                "base_name": BASE_MODEL_FILENAME,
                "base_sha256": "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
                "loader_roots_sha256": "4" * 64,
                "winner_sha256": "5" * 64,
            },
        }

        async def verify(*a, **k):
            return receipt

        async def confirm(*a, **k):
            return receipt

        stack.enter_context(
            patch(
                "generation_studio.h3_official_alias_runtime.verify_official_alias_runtime", verify
            )
        )
        stack.enter_context(
            patch(
                "generation_studio.h3_official_alias_runtime.confirm_official_alias_runtime",
                confirm,
            )
        )
        return stack

    def evidence(self, run):
        return {
            "prompt_id": run.prompt_id,
            "source_hash": self.pin.graph_hash,
            "compiled_graph_hash": self.pin.graph_hash,
            "output_reference": {
                "node_id": "21",
                "filename": "proof.mp4",
                "subfolder": "",
                "type": "output",
            },
            "output_sha256": hashlib.sha256(FAKE_VIDEO_BYTES).hexdigest(),
        }

    async def prepare(self):
        result = await self.setup_worker()
        await self.worker.run_once()
        run = await self.store.get_run(self.scope, result.run_id)
        self.assertEqual(run.status.value, "succeeded", str(run))
        await self.registry.verify(
            self.scope,
            self.pin.version_id,
            self.evidence(run),
            adapter=self.adapter,
            _storage=self.storage,
            idempotency_key="verify-bridge-test",
        )
        return run

    async def bridge(self):
        async with self.factory() as session, session.begin():
            return await bridge_official_alias_profiles(
                session,
                self.scope,
                workflow_id=self.pin.version_id,
                render_id="rpf_bridge0001",
                video_id="vpf_bridge0001",
                adapter=self.adapter,
                storage=self.storage,
            )

    async def asset(self, session, run):
        row = await session.get(Run, run.run_id)
        version = await session.get(OutputVersion, row.output_version_id)
        return await session.get(Asset, version.asset_id)

    async def test_saved_reloaded_canvas_defaults(self):
        with self.runtime_patches():
            await self.prepare()
            result = await self.bridge()
            self.assertEqual(result, await self.bridge())
            selector = await PostgresVideoWorkflowRegistry(self.factory).resolve_video_selector(
                self.scope,
                result["selector_id"],
                workflow_version_id=self.pin.version_id,
                model_id=result["model_id"],
            )
            settings = _canvas_video_media_settings(selector, {}, {})
            self.assertEqual(settings.codec, "h264")
            self.assertEqual(selector.evidence["supported_codecs"], ["h264"])
            self.assertFalse(settings.audio.enabled)
            self.assertFalse(settings.poster.enabled)

    async def test_untrusted_metadata_rejected_and_restored(self):
        with self.runtime_patches():
            run = await self.prepare()
            async with self.factory() as session:
                original = copy.deepcopy((await self.asset(session, run)).metadata_json)
            for mutation in ("missing", "checksum", "source", "codec"):
                with self.subTest(mutation=mutation):
                    changed = copy.deepcopy(original)
                    if mutation == "missing":
                        changed.pop("video_probe")
                    elif mutation == "checksum":
                        changed["video_probe"]["checksum"] = "0" * 64
                    elif mutation == "source":
                        changed["video_probe"]["probe_source"] = "user-declared"
                    else:
                        changed["video_probe"]["video_codec"] = "unknown"
                    async with self.factory() as session:
                        (await self.asset(session, run)).metadata_json = changed
                        await session.commit()
                    with self.assertRaises(ValueError):
                        await self.bridge()
                    async with self.factory() as session:
                        for cls in (RenderProfileRecord, VideoProfileRecord, VideoCapabilityRecord):
                            self.assertEqual(list((await session.scalars(select(cls))).all()), [])
            async with self.factory() as session:
                (await self.asset(session, run)).metadata_json = original
                await session.commit()
            await self.bridge()

    async def test_changed_codec_replay_preserves_saved_profile(self):
        with self.runtime_patches():
            run = await self.prepare()
            result = await self.bridge()
            async with self.factory() as session:
                profile = await session.get(VideoProfileRecord, result["video_profile_id"])
                self.assertEqual(profile.supported_codecs_json, ["h264"])
                asset = await self.asset(session, run)
                changed = copy.deepcopy(asset.metadata_json)
                changed["video_probe"]["video_codec"] = "h265"
                asset.metadata_json = changed
                await session.commit()
            with self.assertRaises(ValueError):
                await self.bridge()
            async with self.factory() as session:
                profile = await session.get(VideoProfileRecord, result["video_profile_id"])
                self.assertEqual(profile.supported_codecs_json, ["h264"])
