"""公式 alias の隔離回収: 同 UUID、challenge、出力と昇格を通す。"""

import copy
import hashlib
import time
from contextlib import ExitStack
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from generation_studio import h3_official_alias_runtime as runtime
from generation_studio.comfy import _history_provider_graph_hash
from generation_studio.domain import InvalidTransition, MembershipRole, ScopeViolation
from generation_studio.models import (
    Asset,
    OutputVersion,
    Run,
    RunEvent,
    RunLease,
    WorkflowCapability,
)
from generation_studio.repository import PostgresRunRepository
from generation_studio.video_media import FAKE_VIDEO_BYTES
from sqlalchemy import select

from tests.h3_contract import test_h3_official_alias_profile_codec as codec_fixture


class TestAliasRecoveryIntegration(codec_fixture.CodecTests):
    async def test_quarantine_recovery_and_promotion_without_prompt_post(self):
        result = await self.setup_worker()
        self.adapter.base_url = "http://127.0.0.1:8188"
        original_history = self.adapter.history
        original_submit = self.adapter.submit_reserved
        original_unreserved = self.adapter.submit
        original_stream = self.adapter.stream_video_output
        counts = {"reserved": 0, "submit": 0, "http_prompt": 0, "challenge": 0}
        state = {"bad_fps": False, "challenge_timeout": False, "bad_bytes": False}

        async def submit(*args, **kwargs):
            counts["reserved"] += 1
            return await original_submit(*args, **kwargs)

        async def unreserved(*args, **kwargs):
            counts["submit"] += 1
            return await original_unreserved(*args, **kwargs)

        async def history(prompt_id):
            data = await original_history(prompt_id)
            if data:
                for node in data["prompt"][2].values():
                    if node["class_type"] == "DaSiWa_EnhancedVideoCombine":
                        node["inputs"]["frame_rate"] = float(node["inputs"]["frame_rate"]) + int(state["bad_fps"])
                data["outputs"]["14"] = data["outputs"].pop("21")
                data["provider_graph_hash"] = _history_provider_graph_hash(data)
            return data

        async def stream(*args, **kwargs):
            if state["bad_bytes"]:
                yield b"invalid output bytes"
            else:
                async for chunk in original_stream(*args, **kwargs):
                    yield chunk

        self.adapter.stream_video_output = stream
        self.adapter.submit_reserved = submit
        self.adapter.submit = unreserved
        self.adapter.history = history
        now = int(time.time())
        proc = {"pid": 123, "started_at": now - 5, "executable_sha256": "1" * 64,
                "endpoint_sha256": "2" * 64, "instance_sha256": "3" * 64}
        deps = {"base_name": runtime.BASE_MODEL_FILENAME, "base_sha256": runtime.BASE_SHA,
                "loader_roots_sha256": "4" * 64, "winner_sha256": "5" * 64}

        class Response:
            content = b"{}"

            def __init__(self, nonce):
                self.nonce = nonce

            def raise_for_status(self):
                pass

            def json(self):
                return {"version": 1, "nonce": self.nonce, "pid": 123,
                        "issued_at": int(time.time()), "dependencies": copy.deepcopy(deps)}

        class HTTP:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def post(self, route, json, headers):
                if route == "/prompt":
                    counts["http_prompt"] += 1
                    raise AssertionError("GPU submit forbidden")
                assert route == runtime.ROUTE
                counts["challenge"] += 1
                if state["challenge_timeout"]:
                    raise TimeoutError("fixture challenge timeout")
                return Response(json["nonce"])

        def observe(adapter):
            return {"process": copy.deepcopy(proc), "observed_at": int(time.time())}

        with ExitStack() as stack:
            stack.enter_context(patch.object(runtime, "_endpoint"))
            stack.enter_context(patch.object(runtime, "observe_windows_comfy", side_effect=observe))
            stack.enter_context(patch.object(runtime.httpx, "AsyncClient", HTTP))
            # 旧実行の整数 FPS を再現し、fake history で Comfy の float 化を再現。
            with patch("generation_studio.h3_native_fl2va_proof.canonicalize_native_provider_fps"):
                await self.worker.run_once()
            failed = await self.store.get_run(self.scope, result.run_id)
            self.assertEqual(failed.status.value, "quarantined")
            self.assertEqual(counts["reserved"], 1)
            self.assertEqual(counts["submit"], 1)
            original_prompt = failed.prompt_id
            async with self.factory() as session:
                original_events = [(e.event_type, copy.deepcopy(e.payload_json)) for e in (
                    await session.scalars(select(RunEvent).where(
                        RunEvent.run_id == result.run_id,
                        RunEvent.event_type == "h3_official_alias_pre_submit"
                    ))).all()]
                self.assertEqual(len(original_events), 1)
            counts["reserved"] = counts["submit"] = 0
            challenge_before = counts["challenge"]
            checksum = hashlib.sha256(FAKE_VIDEO_BYTES).hexdigest()
            key = "recovery-integration-01"
            with self.assertRaises(InvalidTransition):
                await self.store.resume_h3_official_alias_output(
                    self.scope, result.run_id, original_prompt, key, checksum
                )
            async with self.factory() as session:
                lease = await session.get(RunLease, result.run_id)
                lease.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
                await session.commit()
            # 同じトランザクション内で重複 reservation を注入し、拒否後 rollback。
            async with self.factory() as session:
                original = await session.scalar(select(WorkflowCapability).where(
                    WorkflowCapability.workflow_version_id == self.pin.version_id,
                    WorkflowCapability.capability == "runtime_initial_proof",
                ))
                session.add(WorkflowCapability(
                    id="wcp_duplicatefixture01", workflow_version_id=self.pin.version_id,
                    capability=original.capability, available=original.available,
                    evidence_json=copy.deepcopy(original.evidence_json),
                ))
                await session.flush()
                with self.assertRaises(InvalidTransition):
                    await PostgresRunRepository(session).resume_h3_official_alias_output(
                        self.scope, result.run_id, original_prompt, key, checksum
                    )
                await session.rollback()
            # 無関係な Run 型は復旧対象にできない。
            async with self.factory() as session:
                row = await session.get(Run, result.run_id)
                row.request_json = {**row.request_json, "purpose": "unrelated"}
                await session.flush()
                with self.assertRaises(InvalidTransition):
                    await PostgresRunRepository(session).resume_h3_official_alias_output(
                        self.scope, result.run_id, original_prompt, key, checksum
                    )
                await session.rollback()
            # queue 更新後のイベント書込み失敗は transaction 全体を戻す。
            with (patch.object(PostgresRunRepository, "_emit", side_effect=RuntimeError("fixture failure")),
                  self.assertRaises(RuntimeError)):
                await self.store.resume_h3_official_alias_output(
                    self.scope, result.run_id, original_prompt, key, checksum
                )
            rolled_back = await self.store.get_run(self.scope, result.run_id)
            self.assertEqual(rolled_back.status.value, "quarantined")
            async with self.factory() as session:
                requests = list((await session.scalars(select(RunEvent).where(
                    RunEvent.run_id == result.run_id,
                    RunEvent.event_type == "run.h3_official_alias_output_recovery_requested",
                ))).all())
                self.assertEqual(requests, [])
            resumed = await self.store.resume_h3_official_alias_output(
                self.scope, result.run_id, original_prompt, key, checksum
            )
            replay = await self.store.resume_h3_official_alias_output(
                self.scope, result.run_id, original_prompt, key, checksum
            )
            self.assertEqual(resumed.run_id, replay.run_id)
            with self.assertRaises(ScopeViolation):
                await self.store.resume_h3_official_alias_output(
                    self.scope.model_copy(update={"role": MembershipRole.VIEWER}),
                    result.run_id, original_prompt, key, checksum
                )
            with self.assertRaises(InvalidTransition):
                await self.store.resume_h3_official_alias_output(
                    self.scope, result.run_id, original_prompt, "different-key", checksum
                )
            state["challenge_timeout"] = True
            await self.worker.run_once()
            timed_out = await self.store.get_run(self.scope, result.run_id)
            self.assertEqual(timed_out.status.value, "quarantined")
            async with self.factory() as session:
                self.assertEqual(list((await session.scalars(select(OutputVersion))).all()), [])
                lease = await session.get(RunLease, result.run_id)
                lease.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
                await session.commit()
            state["challenge_timeout"] = False
            await self.store.resume_h3_official_alias_output(
                self.scope, result.run_id, original_prompt, key, checksum
            )
            state["bad_fps"] = True
            await self.worker.run_once()
            rejected = await self.store.get_run(self.scope, result.run_id)
            self.assertEqual(rejected.status.value, "quarantined")
            async with self.factory() as session:
                self.assertEqual(list((await session.scalars(select(OutputVersion))).all()), [])
                lease = await session.get(RunLease, result.run_id)
                lease.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
                await session.commit()
            state["bad_fps"] = False
            await self.store.resume_h3_official_alias_output(
                self.scope, result.run_id, original_prompt, key, checksum
            )
            state["bad_bytes"] = True
            await self.worker.run_once()
            bad_output = await self.store.get_run(self.scope, result.run_id)
            self.assertEqual(bad_output.status.value, "quarantined")
            async with self.factory() as session:
                self.assertEqual(list((await session.scalars(select(OutputVersion))).all()), [])
                lease = await session.get(RunLease, result.run_id)
                lease.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
                await session.commit()
            state["bad_bytes"] = False
            await self.store.resume_h3_official_alias_output(
                self.scope, result.run_id, original_prompt, key, checksum
            )
            await self.worker.run_once()
            recovered = await self.store.get_run(self.scope, result.run_id)
            self.assertEqual(recovered.status.value, "succeeded", str(recovered))
            self.assertEqual(recovered.prompt_id, original_prompt)
            evidence = self.evidence(recovered)
            evidence["output_reference"]["node_id"] = "14"
            await self.registry.verify(
                self.scope, self.pin.version_id, evidence,
                adapter=self.adapter, _storage=self.storage, idempotency_key="verify-recovery-01"
            )
            await self.bridge()
            await self.worker.run_once()
            self.assertEqual(counts["reserved"], 0)
            self.assertEqual(counts["submit"], 0)
            self.assertEqual(counts["http_prompt"], 0)
            self.assertGreater(counts["challenge"], challenge_before)
            async with self.factory() as session:
                self.assertEqual(len(list((await session.scalars(select(OutputVersion))).all())), 1)
                self.assertEqual(len(list((await session.scalars(select(Asset))).all())), 1)
                current_events = [(e.event_type, e.payload_json) for e in (
                    await session.scalars(select(RunEvent).where(
                        RunEvent.run_id == result.run_id,
                        RunEvent.event_type == "h3_official_alias_pre_submit"
                    ))).all()]
                self.assertEqual(current_events, original_events)
                events = list((await session.scalars(select(RunEvent).where(
                    RunEvent.run_id == result.run_id,
                    RunEvent.event_type == "h3_official_alias_history_recovery"
                ))).all())
                self.assertEqual(len(events), 1)
