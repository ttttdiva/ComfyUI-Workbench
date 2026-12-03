from __future__ import annotations

import copy
import hashlib
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
from generation_studio import h3_pika_relay_runtime as runtime
from generation_studio.comfy import ComfyCapabilities, _history_provider_graph_hash
from generation_studio.models import RenderProfileRecord, VideoCapabilityRecord, VideoProfileRecord
from generation_studio.workflow import (
    PostgresWorkflowRegistry,
    _graph_class_types,
    _graph_model_selectors,
)

from tests.h3_contract.test_h3_native_vae_postgres import pg_native  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
operator = runpy.run_path(str(ROOT / "scripts/video-provision-h3-pika-relay.py"))


def fake_media(data):
    return {
        "width": 960 if data == b"preview" else 1920,
        "height": 544 if data == b"preview" else 1088,
        "fps": 24.0,
        "frames": 124,
        "codec": "h264",
        "audio_codec": "aac",
        "audio_rate": 32000,
        "audio_channels": 2,
        "samples": 248400,
        "nonzero": True,
        "pcm_sha256": "a" * 64,
    }


class Adapter:
    def __init__(self):
        self.calls = 0
        self.graph = None

    async def submit_utility(self, graph, client_id):
        self.calls += 1
        self.graph = copy.deepcopy(graph)
        return SimpleNamespace(prompt_id="proof01")

    async def history(self, prompt_id):
        history = {
            "prompt": [1, prompt_id, self.graph],
            "status": {"completed": True, "status_str": "success"},
            "outputs": {
                node: {
                    "gifs": [
                        {
                            "filename": "proofkey_" + node + "_00001.mp4",
                            "subfolder": runtime.SCOPE,
                            "type": "output",
                        }
                    ]
                }
                for node in ("14", "21")
            },
        }
        history["provider_graph_hash"] = _history_provider_graph_hash(history)
        return history

    async def fetch_output(self, reference):
        return b"preview" if reference.node_id == "14" else b"\x00\x00\x00\x18ftypisom" + b"x" * 20

    async def capabilities(self):
        graph = runtime.build_pika_relay_candidate()
        inputs = {}
        enums = {}
        for node in graph.values():
            cls, fields = node["class_type"], node["inputs"]
            inputs[cls] = tuple(set(inputs.get(cls, ())) | set(fields))
            for key in ("unet_name", "clip_name", "vae_name", "lora_name", "upscaler"):
                if key in fields and isinstance(fields[key], str):
                    enums.setdefault(cls, {}).setdefault(key, set()).add(fields[key])
        return ComfyCapabilities(
            "test",
            "a" * 64,
            tuple(_graph_class_types(graph)),
            tuple(_graph_model_selectors(graph)),
            True,
            inputs,
            enums,
        )


@pytest.mark.asyncio
async def test_intent_written_before_submit_and_uncertain_never_retried(tmp_path):
    path = tmp_path / "intent.json"

    class Uncertain:
        calls = 0

        async def submit_utility(self, graph, client_id):
            self.calls += 1
            assert path.exists()
            raise TimeoutError("unknown")

    adapter = Uncertain()
    kwargs = {
        "adapter": adapter,
        "path": path,
        "version_id": "wfv_test123",
        "source_hash": "a" * 64,
        "proof_key": "proofkey",
    }
    with pytest.raises(TimeoutError):
        await runtime.submit_technical_proof(**kwargs)
    with pytest.raises(ValueError, match="uncertain"):
        await runtime.submit_technical_proof(**kwargs)
    assert adapter.calls == 1


@pytest.mark.asyncio
async def test_postgres_registered_proof_and_atomic_promotion(pg_native, monkeypatch, tmp_path):  # noqa: F811
    factory, scope = pg_native
    registry = PostgresWorkflowRegistry(factory)
    plan = operator["build_registration"]()
    registered = await operator["register_candidate"](
        registry, scope, method="pika_h3_flex", hires=True
    )
    version_id = registered["version"]["workflow_version_id"]
    async with factory() as session, session.begin():
        staged = await operator["stage_candidate"](
            session, scope, method="pika_h3_flex", hires=True, version_id=version_id
        )
        for i, name in enumerate(("text_to_video", "poster_generation", "cancel", "retry")):
            session.add(
                VideoCapabilityRecord(
                    id=f"vcp_pikac{i}",
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    name=name,
                    label=name,
                    kind="generation",
                    enabled=True,
                    verification="verified",
                )
            )
    adapter = Adapter()
    monkeypatch.setattr(runtime, "decode_video", fake_media)

    async def dependencies(config):
        return {"pika_lora": runtime.PIKA_LORA_SHA256, "pika_unet": runtime.MODEL_FAMILY_SHA256}

    monkeypatch.setattr(runtime, "check_dependencies", dependencies)
    intent = await runtime.submit_technical_proof(
        adapter=adapter,
        path=tmp_path / "intent.json",
        version_id=version_id,
        source_hash=plan["compiled_graph_hash"],
        proof_key="proofkey",
    )
    resumed = await runtime.submit_technical_proof(
        adapter=adapter,
        path=tmp_path / "intent.json",
        version_id=version_id,
        source_hash=plan["compiled_graph_hash"],
        proof_key="proofkey",
    )
    assert resumed == intent and adapter.calls == 1
    evidence = await runtime.collect_technical_proof(
        adapter=adapter,
        intent=intent,
        version_id=version_id,
        source_hash=plan["compiled_graph_hash"],
        proof_key="proofkey",
    )
    await registry.verify(
        scope, version_id, evidence, adapter=adapter, idempotency_key="pika-c-verify"
    )

    async def bad_dependencies(config):
        raise ValueError("winner checksum mismatch")

    monkeypatch.setattr(runtime, "check_dependencies", bad_dependencies)
    with pytest.raises(ValueError, match="winner checksum"):
        async with factory() as session, session.begin():
            await operator["promote_candidate"](
                session,
                scope,
                method="pika_h3_flex",
                hires=True,
                version_id=version_id,
                adapter=adapter,
                intent=intent,
                proof_key="proofkey",
                config={},
                idempotency_key="pika-c-promote",
            )
    async with factory() as session:
        assert (
            await session.get(RenderProfileRecord, staged["render_profile_id"])
        ).enabled is False
        assert (await session.get(VideoProfileRecord, staged["video_profile_id"])).enabled is False
    monkeypatch.setattr(runtime, "check_dependencies", dependencies)
    async with factory() as session, session.begin():
        result = await operator["promote_candidate"](
            session,
            scope,
            method="pika_h3_flex",
            hires=True,
            version_id=version_id,
            adapter=adapter,
            intent=intent,
            proof_key="proofkey",
            config={},
            idempotency_key="pika-c-promote",
        )
        assert result["status"] == "PROMOTED"
    async with factory() as session:
        assert (await session.get(RenderProfileRecord, staged["render_profile_id"])).enabled is True
        assert (await session.get(VideoProfileRecord, staged["video_profile_id"])).enabled is True

    from generation_studio.video import PostgresVideoWorkflowRegistry

    selected = await PostgresVideoWorkflowRegistry(factory).resolve_video_selector(
        scope,
        staged["selector_id"],
        workflow_version_id=version_id,
        model_id=plan["profile"]["generation_model_ids"][0],
        adapter_id="wad_h3_native_20260906",
    )
    assert selected.evidence["h3_mode"] == "T2VA"
    assert selected.evidence["h3_candidate"]["generation_method"] == "pika_h3_flex"
    assert selected.evidence["h3_candidate"]["relay_hires"] is True


@pytest.mark.asyncio
async def test_dependencies_reject_wrong_loader_winner(monkeypatch, tmp_path):
    import generation_studio.h3_relay_runtime as relay_runtime

    correct = tmp_path / "correct.safetensors"
    wrong = tmp_path / "wrong.safetensors"
    correct.write_bytes(b"pika")
    wrong.write_bytes(b"wrong")

    async def relay_dependencies(config, *, hires, method):
        return {"relay": "ok"}

    monkeypatch.setattr(relay_runtime, "check_technical_dependencies", relay_dependencies)
    monkeypatch.setattr(runtime, "MODEL_FAMILY_SHA256", hashlib.sha256(b"pika").hexdigest())
    monkeypatch.setattr(runtime, "PIKA_LORA_SHA256", hashlib.sha256(b"pika").hexdigest())
    monkeypatch.setattr(
        runtime,
        "resolve_actual_c_winners",
        lambda config: {"pika_unet": correct, "pika_lora": wrong},
    )
    with pytest.raises(ValueError, match="pika_lora"):
        await runtime.check_dependencies({})
    monkeypatch.setattr(
        runtime,
        "resolve_actual_c_winners",
        lambda config: {"pika_unet": correct, "pika_lora": correct},
    )
    result = await runtime.check_dependencies({})
    assert result["pika_lora"] == hashlib.sha256(b"pika").hexdigest()


@pytest.mark.asyncio
async def test_cli_actions_mocked_on_isolated_postgres(pg_native, monkeypatch, tmp_path):  # noqa: F811
    from generation_studio import comfy, database

    factory, scope = pg_native
    adapter = Adapter()

    async def queue():
        return {"queue_running": [], "queue_pending": []}

    adapter.queue = queue
    monkeypatch.setattr(comfy, "HttpComfyAdapter", lambda url: adapter)
    monkeypatch.setattr(runtime, "decode_video", fake_media)

    async def dependencies(config):
        return {"pika_lora": runtime.PIKA_LORA_SHA256, "pika_unet": runtime.MODEL_FAMILY_SHA256}

    monkeypatch.setattr(runtime, "check_dependencies", dependencies)

    class Engine:
        async def dispose(self):
            pass

    monkeypatch.setattr(database, "create_engine", lambda url: Engine())
    monkeypatch.setattr(database, "create_session_factory", lambda engine: factory)
    helper = SimpleNamespace(
        _server_issued_scope=lambda config, require_write: ({"comfy_root": "C:/fake"}, scope),
        _database_url=lambda config: "ignored",
    )
    context = operator["run_action"].__globals__
    monkeypatch.setitem(context, "_scope_helper", lambda: helper)
    monkeypatch.setitem(context, "receipt_path", lambda key: tmp_path / "proof.json")

    def args(action, version=None):
        return SimpleNamespace(
            action=action,
            workflow_version_id=version,
            proof_key="proofkey",
            idempotency_key="pika-c-cli-key",
            config=tmp_path / "config",
        )

    registered = await operator["run_action"](args("register"))
    version_id = registered["version"]["workflow_version_id"]
    staged = await operator["run_action"](args("stage", version_id))
    async with factory() as session, session.begin():
        for i, name in enumerate(("text_to_video", "poster_generation", "cancel", "retry")):
            session.add(
                VideoCapabilityRecord(
                    id=f"vcp_cli{i}",
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    name=name,
                    label=name,
                    kind="generation",
                    enabled=True,
                    verification="verified",
                )
            )
    assert (await operator["run_action"](args("run-proof", version_id)))[
        "status"
    ] == "PROOF_RECHECKED"
    assert (await operator["run_action"](args("promote", version_id)))["status"] == "PROMOTED"

    async def unavailable():
        raise RuntimeError("offline")

    adapter.capabilities = unavailable
    assert (await operator["run_action"](args("promote", version_id)))["status"] == "PROMOTED"
    assert adapter.calls == 1
    async with factory() as session:
        assert (await session.get(VideoProfileRecord, staged["video_profile_id"])).enabled is True
