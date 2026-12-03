"""合成fixtureのみ。実Depth/有料providerの成功証拠ではない。"""

from __future__ import annotations

import copy
import hashlib
import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

from generation_studio.previs_video import (
    COMFY_MODEL_ID,
    COMFY_PROVIDER_ID,
    FAL_MODEL_ID,
    FAL_PROVIDER_ID,
    DepthSettings,
    InMemoryPrevisVideoStore,
    PrevisVideoError,
    PrevisVideoService,
    digest,
)
from pydantic import ValidationError


class FakeRunStore:
    def __init__(self, scope):
        self.scope = scope
        self.runs, self.assets, self.outputs, self.keys = {}, {}, {}, {}
        self.cancel_calls, self.resume_calls = [], []

    def add_asset(self, key, media="video", checksum=None):
        checksum = checksum or hashlib.sha256(key.encode()).hexdigest()
        self.assets[key] = SimpleNamespace(
            asset_id=key,
            workspace_id=self.scope.workspace_id,
            project_id=self.scope.project_id,
            state="ready",
            checksum=checksum,
            mime_type=f"{media}/mp4" if media == "video" else "image/png",
            width=1280,
            height=720,
            duration_ms=5000 if media == "video" else None,
        )
        return {"source_type": "asset", "source_id": key, "checksum": checksum}

    async def create_run(self, scope, request, *, idempotency_key):
        if idempotency_key in self.keys:
            return self.runs[self.keys[idempotency_key]]
        run_id = f"run_fixture_{len(self.runs):08d}"
        row = SimpleNamespace(
            run_id=run_id,
            status="queued",
            request_json=copy.deepcopy(request),
            provider_generation_id=None,
            provider_generation_state=None,
            provider_execution_receipt=None,
            output_version_id=None,
            cancel_requested=False,
            quarantine_reason=None,
        )
        self.runs[run_id], self.keys[idempotency_key] = row, run_id
        return row

    async def get_run(self, scope, run_id):
        return self.runs[run_id]

    async def resolve_asset_metadata(self, scope, asset_id):
        return self.assets[asset_id]

    async def resolve_output_version_reference(
        self, scope, output_id, *, expected_checksum=None, expected_media=None
    ):
        row = self.outputs[output_id]
        if expected_checksum:
            assert expected_checksum == row["checksum"]
        return row

    async def cancel(self, scope, run_id):
        self.cancel_calls.append(run_id)
        self.runs[run_id].cancel_requested = True
        self.runs[run_id].status = "cancelled"

    async def resume_provider_result(self, scope, run_id):
        self.resume_calls.append(run_id)
        self.runs[run_id].status = "output_pending"

    def complete(self, run_id):
        row = self.runs[run_id]
        asset_id, output_id = "ast_" + run_id[4:], "outv_" + run_id[4:]
        pin = self.add_asset(asset_id)
        self.outputs[output_id] = {
            "asset_id": asset_id,
            "checksum": pin["checksum"],
            "mime_type": "video/mp4",
        }
        row.status, row.output_version_id = "succeeded", output_id
        return output_id


class PrevisServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.scope = SimpleNamespace(
            workspace_id="wsp_fixture0001",
            project_id="prj_fixture0001",
            principal_id="prn_fixture0001",
            role="owner",
        )
        self.runs = FakeRunStore(self.scope)
        self.source = self.runs.add_asset("ast_source00000001")
        self.character = self.runs.add_asset("ast_character0001", "image")
        self.character2 = self.runs.add_asset("ast_character0002", "image")
        self.store = InMemoryPrevisVideoStore(self.runs)
        self.available = {"previs": True, "depth": True, "final": True}
        self.identity = {
            "upstream_commit": "4f5ae23172ba60fd7bc11ef671cca678842c7072",
            "source_sha256": "c" * 64,
            "runner_sha256": "a" * 64,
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
            "weights_sha256": "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609",
            "weights_revision": "256875362cff76724b920335dfb4b29dd611f66e",
        }
        self.quote_calls = []
        self.quote_known = True

        async def capabilities(scope):
            return {
                kind: {
                    "available": value,
                    "reason": "missing_credential",
                    "execution_identity": copy.deepcopy(self.identity)
                    if kind == "depth"
                    else None,
                }
                for kind, value in self.available.items()
            }

        async def quote(scope, stage, snapshot, *, egress_approval=None):
            if stage == "final":
                assert egress_approval and egress_approval["billing_approved"] is False
                # 素材送信開始時には承認がDBへ確定している。
                stored = next(
                    item
                    for stages in self.store._stages.values()
                    for item in stages
                    if item["stage_id"] == egress_approval["stage_id"]
                )
                assert stored["egress_approval"] == egress_approval
            self.quote_calls.append((stage, copy.deepcopy(snapshot), egress_approval))
            provider, model = (
                (FAL_PROVIDER_ID, FAL_MODEL_ID)
                if stage == "previs"
                else (COMFY_PROVIDER_ID, COMFY_MODEL_ID)
            )
            return {
                "provider_id": provider,
                "model_id": model,
                "currency": "USD" if stage == "previs" else "COMFY_CREDITS",
                "estimated_cost_micros": 100 if self.quote_known else None,
                "maximum_cost_micros": 120 if self.quote_known else None,
                "source": "fixture",
                "expires_at": (datetime.now(UTC) + timedelta(minutes=30)).isoformat(),
            }

        self.service = PrevisVideoService(
            self.store,
            self.runs,
            capability_resolver=capabilities,
            quote_resolver=quote,
        )
        self.session = await self.service.create_session(
            self.scope, {"idempotency_key": "create-session-0001"}
        )
        self.session_id = self.session["session_id"]
        self.session = await self.service.update_session(
            self.scope,
            self.session_id,
            {
                "expected_revision": 1,
                "direction_prompt": "Walk and turn left",
                "finish_prompt": "Anime character walks",
                "source": self.source,
                "character": self.character,
            },
        )

    async def prepare(self, stage, key):
        return await self.service.prepare_stage(
            self.scope,
            self.session_id,
            stage,
            {"expected_revision": self.session["revision"], "idempotency_key": key},
        )

    async def approve(self, stage, *, budget=120, key="approve-00000001"):
        quote = stage["quote"]
        return await self.service.approve_stage(
            self.scope,
            self.session_id,
            stage["stage_id"],
            {
                "idempotency_key": key,
                "expected_request_digest": stage["request_digest"],
                "external_egress_approved": True,
                "billing_approved": True,
                "max_cost_micros": budget,
                "currency": quote["currency"],
                "quote_id": quote["quote_id"],
            },
        )

    async def egress(self, stage, key="egress-00000001"):
        return await self.service.approve_egress(
            self.scope,
            self.session_id,
            stage["stage_id"],
            {
                "idempotency_key": key,
                "expected_request_digest": stage["request_digest"],
                "external_egress_approved": True,
            },
        )

    async def finish_depth(self, final):
        session = await self.service.get_session(self.scope, self.session_id)
        depth = next(
            stage
            for stage in session["stages"]
            if stage["stage_id"] == final["depth_stage_id"]
        )
        self.runs.complete(depth["run_id"])
        session = await self.service.get_session(self.scope, self.session_id)
        return next(
            stage
            for stage in session["stages"]
            if stage["stage_id"] == final["stage_id"]
        )

    async def test_existing_source_depth_works_without_external_keys(self):
        self.available["previs"] = self.available["final"] = False
        depth = await self.prepare("depth", "depth-local-only")
        self.assertEqual(depth["status"], "queued")
        request = self.runs.runs[depth["run_id"]].request_json
        self.assertEqual(request["executor_kind"], "local_media")
        self.assertEqual(
            request["previs_video"]["output_policy"], "private_intermediate"
        )
        self.assertNotIn("approval", request["previs_video"])
        self.runs.complete(depth["run_id"])
        restored = await self.service.get_session(self.scope, self.session_id)
        self.assertTrue(restored["stages"][0]["output"]["checksum"])
        self.assertEqual(self.quote_calls, [])

    async def test_previs_requires_budget_and_keeps_candidates(self):
        preview = await self.prepare("previs", "preview-new-0001")
        self.assertFalse(self.runs.runs)
        with self.assertRaisesRegex(PrevisVideoError, "budget_insufficient"):
            await self.approve(preview, budget=119)
        approved = await self.approve(preview)
        replay = await self.approve(preview)
        self.assertEqual(approved["run_id"], replay["run_id"])
        self.assertEqual(len(self.runs.runs), 1)
        new_preview = await self.prepare("previs", "preview-new-0002")
        self.assertNotEqual(preview["stage_id"], new_preview["stage_id"])
        self.runs.complete(approved["run_id"])
        await self.service.get_session(self.scope, self.session_id)
        self.assertEqual(len(self.runs.runs), 1)  # success does not auto-final

    async def test_final_upload_then_billing_and_exact_depth_pins(self):
        final = await self.prepare("final", "final-new-000001")
        self.assertEqual(final["status"], "waiting_depth")
        self.assertEqual(len(self.runs.runs), 1)
        ready = await self.finish_depth(final)
        self.assertEqual(ready["status"], "awaiting_approval")
        self.assertIsNone(ready["quote"])
        self.assertTrue(ready["needs_egress_approval"])
        quoted = await self.egress(ready)
        self.assertIsNotNone(quoted["quote"])
        self.assertFalse(quoted["needs_egress_approval"])
        self.assertEqual(len(self.runs.runs), 1)
        submitted = await self.approve(quoted)
        run = self.runs.runs[submitted["run_id"]]
        self.assertEqual(run.request_json["provider_id"], "comfy")
        self.assertEqual(
            run.request_json["previs_video"]["approval"]["external_asset_ids"],
            [
                ready["request_snapshot"]["depth"]["asset_id"],
                self.character["source_id"],
            ],
        )
        self.assertNotIn(self.source["source_id"], run.request_json["input_asset_ids"])
        await self.service.validate_execution(self.scope, run)

    async def test_character_change_reuses_depth_and_preserves_old_candidate(self):
        first = await self.finish_depth(await self.prepare("final", "first-final-0001"))
        self.session = await self.service.update_session(
            self.scope,
            self.session_id,
            {
                "expected_revision": self.session["revision"],
                "character": self.character2,
                "finish_prompt": "Watercolor animation",
            },
        )
        second = await self.prepare("final", "second-final-001")
        self.assertEqual(first["depth_stage_id"], second["depth_stage_id"])
        self.assertEqual(len(self.runs.runs), 1)
        self.assertEqual(
            first["request_snapshot"]["character"]["asset_id"],
            self.character["source_id"],
        )
        self.assertEqual(
            second["request_snapshot"]["character"]["asset_id"],
            self.character2["source_id"],
        )

    async def test_runner_identity_change_invalidates_depth(self):
        first = await self.prepare("depth", "first-depth-0001")
        self.runs.complete(first["run_id"])
        await self.service.get_session(self.scope, self.session_id)
        self.identity["runner_sha256"] = "b" * 64
        second = await self.prepare("depth", "second-depth-001")
        self.assertNotEqual(first["stage_id"], second["stage_id"])
        self.assertNotEqual(first["dependency_digest"], second["dependency_digest"])
        self.assertEqual(len(self.runs.runs), 2)

    async def test_submit_uncertain_cannot_resume_result(self):
        stage = await self.approve(await self.prepare("previs", "preview-unknown1"))
        run = self.runs.runs[stage["run_id"]]
        run.status, run.provider_generation_state = "quarantined", "submit_uncertain"
        with self.assertRaisesRegex(PrevisVideoError, "result_resume_unavailable"):
            await self.service.resume_result(
                self.scope,
                self.session_id,
                stage["stage_id"],
                {"idempotency_key": "resume-unknown01"},
            )
        self.assertEqual(self.runs.resume_calls, [])

    async def test_known_id_download_failure_resume_does_not_generate(self):
        stage = await self.approve(await self.prepare("previs", "preview-known001"))
        run = self.runs.runs[stage["run_id"]]
        run.status, run.provider_generation_state, run.provider_generation_id = (
            "quarantined",
            "succeeded",
            "known-task-123",
        )
        run.quarantine_reason = "previs_result_download_failed"
        run.provider_execution_receipt = {"fixture": "known-handle"}
        resumed = await self.service.resume_result(
            self.scope,
            self.session_id,
            stage["stage_id"],
            {"idempotency_key": "resume-known-001"},
        )
        self.assertEqual(resumed["status"], "output_pending")
        self.assertEqual(len(self.runs.runs), 1)
        self.assertEqual(run.provider_generation_id, "known-task-123")

    async def test_unknown_cost_is_not_zero_or_billable(self):
        self.quote_known = False
        stage = await self.prepare("previs", "unknown-quote001")
        self.assertIsNone(stage["quote"]["estimated_cost_micros"])
        with self.assertRaisesRegex(PrevisVideoError, "cost_unknown"):
            await self.approve(stage)
        self.assertFalse(self.runs.runs)

    async def test_scope_and_revision_are_fenced(self):
        with self.assertRaisesRegex(PrevisVideoError, "revision_conflict"):
            await self.service.update_session(
                self.scope,
                self.session_id,
                {"expected_revision": 1, "finish_prompt": "stale"},
            )
        other = SimpleNamespace(**{**vars(self.scope), "project_id": "prj_other000001"})
        with self.assertRaisesRegex(PrevisVideoError, "not_found"):
            await self.service.get_session(other, self.session_id)

    async def test_preset_tracks_actual_and_original_prompts(self):
        self.session = await self.service.update_session(
            self.scope,
            self.session_id,
            {
                "expected_revision": self.session["revision"],
                "previs_settings": {"faceless_preset": True},
            },
        )
        stage = await self.prepare("previs", "faceless-previs01")
        self.assertEqual(
            stage["request_snapshot"]["direction_prompt"], "Walk and turn left"
        )
        self.assertIn("featureless sphere", stage["request_snapshot"]["actual_prompt"])
        self.assertEqual(stage["request_digest"], digest(stage["request_snapshot"]))

    async def test_cancel_retains_possible_remote_charge(self):
        stage = await self.approve(await self.prepare("previs", "previs-cancel001"))
        run = self.runs.runs[stage["run_id"]]
        run.provider_generation_id, run.provider_generation_state = (
            "external-123",
            "processing",
        )
        cancelled = await self.service.cancel_stage(
            self.scope,
            self.session_id,
            stage["stage_id"],
            {"idempotency_key": "cancel-previs001"},
        )
        self.assertTrue(cancelled["cancellation"]["studio_cancelled"])
        self.assertFalse(cancelled["cancellation"]["external_stop_confirmed"])
        self.assertTrue(cancelled["cancellation"]["charges_may_apply"])
        self.runs.complete(run.run_id)
        restored = await self.service.get_session(self.scope, self.session_id)
        self.assertEqual(restored["source"]["source_id"], self.source["source_id"])
        self.assertIsNone(restored["selected_previs_stage_id"])

    async def test_run_mutation_is_rejected_at_worker_boundary(self):
        stage = await self.approve(await self.prepare("previs", "worker-validate1"))
        run = self.runs.runs[stage["run_id"]]
        run.request_json["previs_video"]["approval"]["max_cost_micros"] = 1_000_000
        with self.assertRaisesRegex(PrevisVideoError, "snapshot_changed"):
            await self.service.validate_execution(self.scope, run)

    async def test_audio_source_is_local_input_only(self):
        self.session = await self.service.update_session(
            self.scope,
            self.session_id,
            {
                "expected_revision": self.session["revision"],
                "final_settings": {"audio_policy": "source"},
            },
        )
        stage = await self.approve(
            await self.egress(
                await self.finish_depth(await self.prepare("final", "audio-final-0001"))
            )
        )
        request = self.runs.runs[stage["run_id"]].request_json
        self.assertIn(self.source["source_id"], request["input_asset_ids"])
        self.assertNotIn(
            self.source["source_id"],
            request["previs_video"]["approval"]["external_asset_ids"],
        )

    async def test_same_action_key_rejects_different_operation(self):
        stage = await self.prepare("previs", "same-action-0001")
        replay = await self.prepare("previs", "same-action-0001")
        self.assertEqual(stage["stage_id"], replay["stage_id"])
        with self.assertRaisesRegex(PrevisVideoError, "idempotency_conflict"):
            await self.prepare("depth", "same-action-0001")

    async def test_expired_quote_blocks_submit_but_not_known_id_collection(self):
        stage = await self.approve(await self.prepare("previs", "expire-preview-01"))
        run = self.runs.runs[stage["run_id"]]
        future = datetime.now(UTC) + timedelta(days=1)
        with patch("generation_studio.previs_video.datetime", wraps=datetime) as clock:
            clock.now.return_value = future
            with self.assertRaisesRegex(PrevisVideoError, "quote_expired"):
                await self.service.validate_execution(self.scope, run)
            run.provider_generation_id = "known-id-123"
            self.available["previs"] = False
            await self.service.validate_execution(self.scope, run)
        self.assertEqual(len(self.runs.runs), 1)

    async def test_final_egress_failure_is_retryable_without_generation(self):
        stage = await self.finish_depth(
            await self.prepare("final", "egress-failure-01")
        )
        quote_callback = self.service.quote_resolver

        async def fail_estimate(*args, **kwargs):
            raise RuntimeError("do not expose provider credentials or URL")

        self.service.quote_resolver = fail_estimate
        failed = await self.egress(stage)
        self.assertIsNone(failed["quote"])
        self.assertEqual(failed["estimate_error_code"], "previs_estimate_unavailable")
        self.assertTrue(failed["egress_approval"])
        self.assertFalse(failed["egress_approval"]["billing_approved"])
        self.assertEqual(len(self.runs.runs), 1)
        self.service.quote_resolver = quote_callback
        retried = await self.egress(stage, key="egress-refresh-01")
        self.assertIsNotNone(retried["quote"])
        self.assertEqual(retried["egress_approval"], failed["egress_approval"])
        self.assertEqual(len(self.runs.runs), 1)

    async def test_quote_refresh_requires_new_intent_key(self):
        stage = await self.finish_depth(await self.prepare("final", "quote-refresh-01"))
        quoted = await self.egress(stage)
        replay = await self.egress(stage)
        self.assertEqual(quoted["quote"], replay["quote"])
        self.assertEqual(len(self.quote_calls), 1)
        refreshed = await self.egress(stage, key="refresh-quote-001")
        self.assertNotEqual(quoted["quote"]["quote_id"], refreshed["quote"]["quote_id"])
        self.assertEqual(len(self.quote_calls), 2)

    async def test_cancel_during_estimate_prevents_late_approval(self):
        stage = await self.finish_depth(
            await self.prepare("final", "cancel-estimate-1")
        )
        quote_callback = self.service.quote_resolver

        async def cancel_before_quote(*args, **kwargs):
            await self.service.cancel_stage(
                self.scope,
                self.session_id,
                stage["stage_id"],
                {"idempotency_key": "cancel-estimate-2"},
            )
            return await quote_callback(*args, **kwargs)

        self.service.quote_resolver = cancel_before_quote
        result = await self.egress(stage)
        self.assertEqual(result["status"], "cancelled")
        self.assertIsNone(result["quote"])
        self.assertEqual(len(self.runs.runs), 1)

    async def test_resume_projection_requires_durable_provider_receipt(self):
        stage = await self.approve(await self.prepare("previs", "missing-receipt1"))
        run = self.runs.runs[stage["run_id"]]
        run.status, run.provider_generation_state = "quarantined", "succeeded"
        run.provider_generation_id = "known-id-123"
        run.quarantine_reason = "previs_result_download_failed"
        result = await self.service.get_session(self.scope, self.session_id)
        self.assertFalse(result["stages"][0]["can_resume_result"])
        with self.assertRaisesRegex(PrevisVideoError, "resume_unavailable"):
            await self.service.resume_result(
                self.scope,
                self.session_id,
                stage["stage_id"],
                {"idempotency_key": "missing-receipt2"},
            )

    async def test_reload_preserves_candidate_and_canonical_settings(self):
        stage = await self.prepare("depth", "reload-depth-001")
        restored = PrevisVideoService(
            self.store,
            self.runs,
            capability_resolver=self.service.capability_resolver,
            quote_resolver=self.service.quote_resolver,
        )
        replay = await restored.prepare_stage(
            self.scope,
            self.session_id,
            "depth",
            {
                "expected_revision": self.session["revision"],
                "idempotency_key": "reload-depth-001",
            },
        )
        self.assertEqual(stage["stage_id"], replay["stage_id"])
        self.assertEqual(
            replay["request_snapshot"]["depth_settings"]["reference_fit"],
            "seedance_reference",
        )
        self.assertEqual(
            replay["request_snapshot"]["depth_settings"]["execution_identity"],
            self.identity,
        )
        self.assertEqual(len(self.runs.runs), 1)

    async def test_depth_input_size_matches_runner_patch_grid(self):
        for size in (196, 224, 518, 1036):
            self.assertEqual(DepthSettings(input_size=size).input_size, size)
        for size in (195, 225, 512, 1037, True, "518"):
            with self.assertRaises(ValidationError):
                DepthSettings(input_size=size)

    async def test_deduplicated_asset_cannot_report_another_candidate_cost(self):
        stage = await self.approve(await self.prepare("previs", "dedup-result-001"))
        output_id = self.runs.complete(stage["run_id"])
        asset = self.runs.assets[self.runs.outputs[output_id]["asset_id"]]
        asset.metadata = {
            "previs_video_result": {
                "run_id": "another-run",
                "expanded_prompt": "wrong candidate",
                "actual_cost_micros": 999,
                "currency": "USD",
            }
        }
        restored = await self.service.get_session(self.scope, self.session_id)
        self.assertEqual(restored["stages"][0]["result_metadata"], {})
        asset.metadata["previs_video_result"].update(
            run_id=stage["run_id"],
            expanded_prompt="actual expanded prompt",
            actual_cost_micros=110,
        )
        restored = await self.service.get_session(self.scope, self.session_id)
        result = restored["stages"][0]["result_metadata"]
        self.assertEqual(
            result,
            {
                "expanded_prompt": "actual expanded prompt",
                "actual_cost_micros": 110,
                "currency": "USD",
            },
        )
        self.assertNotIn("run_id", result)

    async def test_agent_work_order_is_data_only_and_keeps_manual_reference_pins(self):
        order = await self.service.export_agent_work_order(
            self.scope,
            self.session_id,
            {
                "expected_revision": self.session["revision"],
                "agent": "codex",
            },
        )
        self.assertEqual(order["agent_label"], "Codex")
        self.assertEqual(order["source_revision"], self.session["revision"])
        self.assertEqual(order["brief"]["source"]["checksum"], self.source["checksum"])
        self.assertEqual(
            order["brief"]["character"]["checksum"], self.character["checksum"]
        )
        self.assertFalse(order["delivery_contract"]["external_execution_started"])
        self.assertFalse(order["delivery_contract"]["workbench_connection_created"])
        self.assertFalse(order["delivery_contract"]["references_transferred"])
        self.assertEqual(
            order["delivery_contract"]["reference_attachment"],
            "user_must_attach_manually",
        )
        self.assertNotIn("cwd", order["instruction"].lower())
        self.assertNotIn("<html", order["instruction"].lower())

    async def test_agent_work_order_rejects_url_and_credential_text(self):
        current = self.session
        for index, unsafe in enumerate(
            (
                "https://example.invalid/private",
                "ftp://user:password@example.invalid/private",
                "custom+preview://asset/reference",
                "data:text/plain,do-not-export",
                "mailto:user@example.invalid",
                "hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ12345678",
                "ghp_abcdefghijklmnopqrstuvwxyz1234567890",
                "github_pat_12345678abcdef",
                "xoxb-12345678abcdef",
                "api_key=do-not-export",
                "Bearer do-not-export",
                "token=do-not-export",
                "credential=do-not-export",
                "sk-1234567890abcdef",
            ),
            start=1,
        ):
            current = await self.service.update_session(
                self.scope,
                self.session_id,
                {
                    "expected_revision": current["revision"],
                    "direction_prompt": unsafe,
                },
            )
            with self.subTest(index=index, unsafe=unsafe), self.assertRaisesRegex(
                PrevisVideoError, "agent_work_order_unsafe"
            ):
                await self.service.export_agent_work_order(
                    self.scope,
                    self.session_id,
                    {"expected_revision": current["revision"], "agent": "codex"},
                )

    async def test_agent_candidate_rejects_unsafe_timing_before_persistence(self):
        order = await self.service.export_agent_work_order(
            self.scope,
            self.session_id,
            {"expected_revision": self.session["revision"], "agent": "codex"},
        )
        candidate = self.runs.add_asset("ast_agentunsafetiming")
        for index, unsafe in enumerate(
            (
                "https://example.invalid/private",
                "api_key=do-not-import",
                "Bearer do-not-import",
                "token=do-not-import",
                "credential=do-not-import",
                "sk-1234567890abcdef",
            ),
            start=1,
        ):
            with self.subTest(index=index, unsafe=unsafe), self.assertRaises(
                ValidationError
            ):
                await self.service.import_agent_candidate(
                    self.scope,
                    self.session_id,
                    {
                        "expected_revision": self.session["revision"],
                        "idempotency_key": f"agent-unsafe-timing-{index}",
                        "agent": "codex",
                        "source_revision": order["source_revision"],
                        "work_order_digest": order["work_order_digest"],
                        "output": candidate,
                        "duration_ms": 5000,
                        "duration_basis": "browser_media_metadata",
                        "fps": 24.0,
                        "camera_timing": [
                            {"start_ms": 0, "end_ms": 5000, "description": unsafe}
                        ],
                        "action_timing": [
                            {"start_ms": 0, "end_ms": 5000, "description": "walk"}
                        ],
                    },
                )
        restored = await self.service.get_session(self.scope, self.session_id)
        self.assertEqual(restored["stages"], [])

    async def test_agent_work_order_rejects_unsafe_legacy_parent_timing(self):
        order = await self.service.export_agent_work_order(
            self.scope,
            self.session_id,
            {"expected_revision": self.session["revision"], "agent": "codex"},
        )
        candidate = self.runs.add_asset("ast_agentunsafeparent")
        imported = await self.service.import_agent_candidate(
            self.scope,
            self.session_id,
            {
                "expected_revision": self.session["revision"],
                "idempotency_key": "agent-unsafe-parent1",
                "agent": "codex",
                "source_revision": order["source_revision"],
                "work_order_digest": order["work_order_digest"],
                "output": candidate,
                "duration_ms": 5000,
                "duration_basis": "browser_media_metadata",
                "fps": 24.0,
                "camera_timing": [
                    {"start_ms": 0, "end_ms": 5000, "description": "locked"}
                ],
                "action_timing": [
                    {"start_ms": 0, "end_ms": 5000, "description": "walk"}
                ],
            },
        )
        parent = imported["stages"][-1]
        async with self.store.transaction(self.scope, self.session_id) as tx:
            stored = next(
                item for item in tx.stages if item["stage_id"] == parent["stage_id"]
            )
            stored["result_metadata"]["camera_timing"][0]["description"] = (
                "https://example.invalid/legacy"
            )
        with self.assertRaisesRegex(PrevisVideoError, "agent_work_order_unsafe"):
            await self.service.export_agent_work_order(
                self.scope,
                self.session_id,
                {
                    "expected_revision": imported["revision"],
                    "agent": "codex",
                    "parent_stage_id": parent["stage_id"],
                },
            )

    async def test_agent_candidate_import_is_pinned_idempotent_and_not_auto_adopted(self):
        order = await self.service.export_agent_work_order(
            self.scope,
            self.session_id,
            {
                "expected_revision": self.session["revision"],
                "agent": "claude_code",
            },
        )
        candidate = self.runs.add_asset("ast_agentvideo0001")
        body = {
            "expected_revision": self.session["revision"],
            "idempotency_key": "agent-import-0001",
            "agent": "claude_code",
            "source_revision": order["source_revision"],
            "work_order_digest": order["work_order_digest"],
            "output": candidate,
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
            self.scope, self.session_id, body
        )
        self.assertEqual(imported["revision"], self.session["revision"] + 1)
        self.assertIsNone(imported["selected_previs_stage_id"])
        self.assertEqual(imported["source"]["checksum"], self.source["checksum"])
        self.assertFalse(self.runs.runs)
        stage = imported["stages"][-1]
        self.assertEqual(stage["origin"], "agent_import")
        self.assertEqual(stage["status"], "succeeded")
        self.assertEqual(stage["output"]["checksum"], candidate["checksum"])
        result = stage["request_snapshot"]["agent_result"]
        self.assertEqual(stage["request_digest"], digest(stage["request_snapshot"]))
        self.assertEqual(stage["output"], result["output"])
        self.assertEqual(
            stage["result_metadata"],
            {key: value for key, value in result.items() if key != "output"},
        )
        self.assertEqual(result["duration_basis"], "asset_metadata")
        self.assertEqual(result["fps_basis"], "agent_declared")
        self.assertEqual(
            result["agent_provenance"]["connection_state"], "not_connected"
        )
        replay = await self.service.import_agent_candidate(
            self.scope, self.session_id, body
        )
        self.assertEqual(replay["revision"], imported["revision"])
        self.assertEqual(len(replay["stages"]), 1)
        with self.assertRaisesRegex(PrevisVideoError, "idempotency_conflict"):
            await self.service.import_agent_candidate(
                self.scope, self.session_id, {**body, "fps": 25.0}
            )

    async def test_agent_candidate_guards_stale_wrong_checksum_and_duration(self):
        order = await self.service.export_agent_work_order(
            self.scope,
            self.session_id,
            {"expected_revision": self.session["revision"], "agent": "grok_bot"},
        )
        candidate = self.runs.add_asset("ast_agentvideo0002")
        body = {
            "expected_revision": self.session["revision"],
            "idempotency_key": "agent-import-0002",
            "agent": "grok_bot",
            "source_revision": order["source_revision"],
            "work_order_digest": order["work_order_digest"],
            "output": candidate,
            "duration_ms": 5000,
            "duration_basis": "browser_media_metadata",
            "fps": 24.0,
            "camera_timing": [
                {"start_ms": 0, "end_ms": 5000, "description": "locked camera"}
            ],
            "action_timing": [
                {"start_ms": 0, "end_ms": 5000, "description": "walk"}
            ],
        }
        with self.assertRaisesRegex(PrevisVideoError, "duration_mismatch"):
            await self.service.import_agent_candidate(
                self.scope,
                self.session_id,
                {
                    **body,
                    "idempotency_key": "agent-duration-01",
                    "duration_ms": 4200,
                    "camera_timing": [
                        {
                            "start_ms": 0,
                            "end_ms": 4200,
                            "description": "locked camera",
                        }
                    ],
                    "action_timing": [
                        {"start_ms": 0, "end_ms": 4200, "description": "walk"}
                    ],
                },
            )
        with self.assertRaisesRegex(PrevisVideoError, "checksum_changed"):
            await self.service.import_agent_candidate(
                self.scope,
                self.session_id,
                {
                    **body,
                    "idempotency_key": "agent-checksum-01",
                    "output": {**candidate, "checksum": "f" * 64},
                },
            )
        with self.assertRaises(ValidationError):
            await self.service.import_agent_candidate(
                self.scope,
                self.session_id,
                {
                    **body,
                    "idempotency_key": "agent-unsafe-0001",
                    "camera_timing": [
                        {
                            "start_ms": 0,
                            "end_ms": 5000,
                            "description": r"C:\private\secret.txt",
                        }
                    ],
                },
            )
        imported = await self.service.import_agent_candidate(
            self.scope, self.session_id, body
        )
        with self.assertRaisesRegex(PrevisVideoError, "revision_conflict"):
            await self.service.import_agent_candidate(
                self.scope,
                self.session_id,
                {**body, "idempotency_key": "agent-stale-0001"},
            )
        no_duration = self.runs.add_asset("ast_agentvideo0003")
        self.runs.assets[no_duration["source_id"]].duration_ms = None
        fresh = await self.service.export_agent_work_order(
            self.scope,
            self.session_id,
            {"expected_revision": imported["revision"], "agent": "codex"},
        )
        declared = await self.service.import_agent_candidate(
            self.scope,
            self.session_id,
            {
                **body,
                "expected_revision": imported["revision"],
                "idempotency_key": "agent-declared-01",
                "agent": "codex",
                "source_revision": fresh["source_revision"],
                "work_order_digest": fresh["work_order_digest"],
                "output": no_duration,
            },
        )
        self.assertEqual(
            declared["stages"][-1]["result_metadata"]["duration_basis"],
            "browser_media_metadata",
        )

    async def test_agent_candidate_is_revalidated_before_explicit_adopt(self):
        order = await self.service.export_agent_work_order(
            self.scope,
            self.session_id,
            {"expected_revision": self.session["revision"], "agent": "codex"},
        )
        candidate = self.runs.add_asset("ast_agentadoptcheck")
        imported = await self.service.import_agent_candidate(
            self.scope,
            self.session_id,
            {
                "expected_revision": self.session["revision"],
                "idempotency_key": "agent-adopt-check1",
                "agent": "codex",
                "source_revision": order["source_revision"],
                "work_order_digest": order["work_order_digest"],
                "output": candidate,
                "duration_ms": 5000,
                "duration_basis": "browser_media_metadata",
                "fps": 24.0,
                "camera_timing": [
                    {"start_ms": 0, "end_ms": 5000, "description": "locked"}
                ],
                "action_timing": [
                    {"start_ms": 0, "end_ms": 5000, "description": "walk"}
                ],
            },
        )
        self.runs.assets[candidate["source_id"]].state = "quarantined"
        with self.assertRaisesRegex(PrevisVideoError, "source_not_ready"):
            await self.service.adopt(
                self.scope,
                self.session_id,
                {
                    "expected_revision": imported["revision"],
                    "idempotency_key": "agent-adopt-check2",
                    "stage_id": imported["stages"][-1]["stage_id"],
                },
            )
        restored = await self.service.get_session(self.scope, self.session_id)
        self.assertIsNone(restored["selected_previs_stage_id"])
        self.assertEqual(restored["source"]["checksum"], self.source["checksum"])

    async def test_agent_revision_history_and_explicit_adopt_clear_old_final(self):
        first_order = await self.service.export_agent_work_order(
            self.scope,
            self.session_id,
            {"expected_revision": self.session["revision"], "agent": "codex"},
        )
        first_asset = self.runs.add_asset("ast_agentrevision01")
        common = {
            "fps": 24.0,
            "duration_ms": 5000,
            "duration_basis": "browser_media_metadata",
            "camera_timing": [
                {"start_ms": 0, "end_ms": 5000, "description": "locked camera"}
            ],
            "action_timing": [
                {"start_ms": 0, "end_ms": 5000, "description": "walk"}
            ],
        }
        first = await self.service.import_agent_candidate(
            self.scope,
            self.session_id,
            {
                **common,
                "expected_revision": self.session["revision"],
                "idempotency_key": "agent-revision-01",
                "agent": "codex",
                "source_revision": first_order["source_revision"],
                "work_order_digest": first_order["work_order_digest"],
                "output": first_asset,
            },
        )
        first_stage = first["stages"][-1]
        second_order = await self.service.export_agent_work_order(
            self.scope,
            self.session_id,
            {
                "expected_revision": first["revision"],
                "agent": "codex",
                "parent_stage_id": first_stage["stage_id"],
            },
        )
        self.assertEqual(second_order["candidate_revision"], 2)
        second_asset = self.runs.add_asset("ast_agentrevision02")
        second = await self.service.import_agent_candidate(
            self.scope,
            self.session_id,
            {
                **common,
                "expected_revision": first["revision"],
                "idempotency_key": "agent-revision-02",
                "agent": "codex",
                "source_revision": second_order["source_revision"],
                "work_order_digest": second_order["work_order_digest"],
                "parent_stage_id": first_stage["stage_id"],
                "output": second_asset,
            },
        )
        second_stage = second["stages"][-1]
        self.assertEqual(second_stage["parent_stage_id"], first_stage["stage_id"])
        self.assertEqual(
            second_stage["result_metadata"]["agent_provenance"][
                "candidate_revision"
            ],
            2,
        )
        async with self.store.transaction(self.scope, self.session_id) as tx:
            tx.session["adopted_final_stage_id"] = "pvs_oldfinal0001"
        adopted = await self.service.adopt(
            self.scope,
            self.session_id,
            {
                "expected_revision": second["revision"],
                "idempotency_key": "agent-adopt-0001",
                "stage_id": second_stage["stage_id"],
            },
        )
        self.assertEqual(adopted["selected_previs_stage_id"], second_stage["stage_id"])
        self.assertEqual(adopted["source"]["checksum"], second_asset["checksum"])
        self.assertIsNone(adopted["adopted_final_stage_id"])
        self.assertEqual(len(adopted["stages"]), 2)

    async def test_video_pins_and_output_reconcile_use_generic_media_resolver(self):
        calls = []

        async def image_only(scope, asset_id):
            self.fail("動画に画像専用resolve_asset_metadataを呼んではいけない")

        async def generic_media(scope, *, source_type, source_id, expected_checksum):
            self.assertEqual(source_type, "asset")
            asset = self.runs.assets[source_id]
            self.assertEqual(asset.checksum, expected_checksum)
            calls.append(source_id)
            return asset

        self.runs.resolve_asset_metadata = image_only
        self.runs.resolve_h3_media_metadata = generic_media
        depth = await self.prepare("depth", "generic-depth-001")
        output_id = self.runs.complete(depth["run_id"])
        session = await self.service.get_session(self.scope, self.session_id)
        self.assertEqual(session["stages"][0]["output"]["source_id"], output_id)
        self.assertIn(self.source["source_id"], calls)
        self.assertIn(session["stages"][0]["output"]["asset_id"], calls)


if __name__ == "__main__":
    unittest.main()
