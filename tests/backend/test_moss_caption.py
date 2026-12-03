"""Focused offline contract tests for the independent MOSS caption service."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import zipfile
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

import httpx
from fastapi import FastAPI

from apps.api.moss_caption_routes import create_moss_caption_router
from generation_studio.domain import AssetState, MembershipRole, ScopeContext, ScopeViolation
from generation_studio.moss_caption import (
    MOSS_CAPTION_PROFILE_REGISTRY,
    MossCaptionCreateInput,
    MossCaptionError,
    MossCaptionItemSnapshot,
    MossCaptionJobSnapshot,
    MossCaptionProcessor,
    MossCaptionProfile,
    MossCaptionProfileRegistry,
    MossCaptionService,
    MossCaptionSourceRequest,
    MossCaptionTriplet,
    export_moss_caption_sidecars,
    parse_moss_caption_response,
    resolve_moss_caption_source,
)
from generation_studio.moss_caption_memory import InMemoryMossCaptionStore


def scope(project: str = "prj_fixture_0001", role: MembershipRole = MembershipRole.EDITOR) -> ScopeContext:
    return ScopeContext(
        principal_id="prn_fixture_0001",
        session_id="ses_fixture_0001",
        workspace_id="wsp_fixture_0001",
        project_id=project,
        role=role,
    )


def profile() -> MossCaptionProfile:
    return MossCaptionProfile(
        profile_id="test-caption-profile",
        label="Fixture MOSS profile",
        model_id="fixture-exact-model-id",
        model_revision="fixture-model-rev-1",
        artifact_sha256="a" * 64,
        projector_sha256="b" * 64,
        runtime_id="fixture-runtime-v1",
        license_evidence="fixture-license-reviewed",
        smoke_test_evidence="fixture-smoke-reviewed",
        image_input=True,
    )


class FakeRunStore:
    def __init__(self, owner_scope: ScopeContext) -> None:
        self.owner_scope = owner_scope
        self.assets: dict[str, Any] = {}
        self.outputs: dict[str, dict[str, Any]] = {}
        self.calls = 0

    def add_asset(self, asset_id: str, data: bytes, *, label: str, project_id: str | None = None) -> dict[str, str]:
        checksum = hashlib.sha256(data).hexdigest()
        self.assets[asset_id] = SimpleNamespace(
            asset_id=asset_id,
            workspace_id=self.owner_scope.workspace_id,
            project_id=project_id or self.owner_scope.project_id,
            checksum=checksum,
            mime_type="image/png",
            byte_size=len(data),
            storage_key=checksum,
            state=AssetState.READY,
            label=label,
            metadata={"filename": f"{label}.png"},
        )
        return {"source_type": "asset", "source_id": asset_id, "checksum": checksum}

    async def resolve_asset_metadata(self, current_scope: ScopeContext, asset_id: str):
        self.calls += 1
        item = self.assets.get(asset_id)
        if item is None or current_scope.project_id != item.project_id or current_scope.workspace_id != item.workspace_id:
            raise ScopeViolation("outside scope")
        return item

    async def resolve_output_version_source(self, current_scope: ScopeContext, output_version_id: str):
        self.calls += 1
        row = self.outputs.get(output_version_id)
        if row is None or current_scope.project_id != row["project_id"]:
            raise ScopeViolation("outside scope")
        return {
            "output_version_id": output_version_id,
            "output_id": row["output_id"],
            "asset_id": row["asset_id"],
            "checksum": row["checksum"],
        }


class FakeStorage:
    def __init__(self, blobs: dict[str, bytes]):
        self.blobs = blobs
        self.verify_calls = 0

    def verify(self, storage_key: str, checksum: str) -> bool:
        self.verify_calls += 1
        data = self.blobs.get(storage_key)
        return data is not None and hashlib.sha256(data).hexdigest() == checksum

    def open(self, storage_key: str):
        data = self.blobs.get(storage_key)
        if data is None:
            raise OSError("missing fixture blob")
        return io.BytesIO(data)


class FakeProvider:
    """Injected in-memory fake; it has no HTTP client or network transport."""

    def __init__(self) -> None:
        self.calls: list[bytes] = []
        self.fail_once_for: bytes | None = None

    async def caption(self, image_bytes: bytes, mime_type: str, *, prompt: str, model_revision: str):
        self.calls.append(image_bytes)
        if image_bytes == self.fail_once_for:
            self.fail_once_for = None
            raise RuntimeError("fixture failure includes no provider details")
        return {
            "long": "A detailed caption\nwith a preserved second line.",
            "medium": "A concise caption with visible Japanese text 日本語",
            "short": "portrait, text",
        }


class SlowProvider(FakeProvider):
    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def caption(self, image_bytes: bytes, mime_type: str, *, prompt: str, model_revision: str):
        self.calls.append(image_bytes)
        self.started.set()
        await self.release.wait()
        return {
            "long": "A detailed caption.",
            "medium": "A caption.",
            "short": "portrait",
        }


def make_environment():
    current_scope = scope()
    run_store = FakeRunStore(current_scope)
    one = run_store.add_asset("ast_fixture_image1", b"image-one", label="sample")
    two = run_store.add_asset("ast_fixture_image2", b"image-two", label="sample")
    storage = FakeStorage(
        {
            one["checksum"]: b"image-one",
            two["checksum"]: b"image-two",
        }
    )
    store = InMemoryMossCaptionStore()
    provider = FakeProvider()
    service = MossCaptionService(
        store,
        run_store,
        storage,
        profiles=MossCaptionProfileRegistry((profile(),)),
        providers={"test-caption-profile": provider},
        worker_project_id=current_scope.project_id,
    )
    return current_scope, run_store, storage, store, provider, service, one, two


def create_input(*sources, idempotency_key="moss-create-fixture-01") -> MossCaptionCreateInput:
    return MossCaptionCreateInput(
        profile_id="test-caption-profile",
        idempotency_key=idempotency_key,
        sources=tuple(MossCaptionSourceRequest.model_validate(source) for source in sources),
    )


class MossCaptionParserTests(IsolatedAsyncioTestCase):
    async def test_triplet_parser_preserves_multiline_ocr_and_ignores_think_fence(self):
        captions = parse_moss_caption_response(
            '<think>Need concise labels and OCR.</think>\n'
            '```json\n'
            '{"long":"A poster with a person.\\n東京駅の案内\\nOpen 24 hours",'
            '"medium":"A person beside Japanese station text.","short":"poster, station"}\n'
            '```'
        )
        self.assertEqual(captions.long, "A poster with a person.\n東京駅の案内\nOpen 24 hours")
        self.assertEqual(captions.medium, "A person beside Japanese station text.")
        self.assertEqual(captions.short, "poster, station")

    async def test_triplet_parser_rejects_missing_empty_invalid_and_layout_keys(self):
        invalid = (
            '{"long":"present","medium":"present"}',
            '{"long":" ","medium":"caption","short":"tag"}',
            '{"long":null,"medium":"caption","short":"tag"}',
            '{"long":"caption","medium":"caption","short":"tag","layout":{}}',
            '{"long":"caption","long":"duplicate","medium":"caption","short":"tag"}',
            '{"long":"caption","medium":"caption","short":"tag"} trailing words',
            '<think>unclosed reasoning',
        )
        for response in invalid:
            with self.subTest(response=response):
                with self.assertRaises(MossCaptionError):
                    parse_moss_caption_response(response)


class MossCaptionSourceTests(IsolatedAsyncioTestCase):
    async def test_asset_resolution_is_scope_and_checksum_pinned_and_verifies_cas(self):
        current_scope, run_store, storage, _store, _provider, _service, source, _two = make_environment()
        pin, image = await resolve_moss_caption_source(
            current_scope,
            MossCaptionSourceRequest.model_validate(source),
            run_store=run_store,
            storage=storage,
            include_bytes=True,
        )
        self.assertEqual(pin.asset_id, source["source_id"])
        self.assertEqual(pin.checksum, source["checksum"])
        self.assertEqual(image, b"image-one")
        self.assertEqual(storage.verify_calls, 1)

        other_scope = scope(project="prj_fixture_other")
        with self.assertRaises(MossCaptionError) as out_of_scope:
            await resolve_moss_caption_source(
                other_scope,
                MossCaptionSourceRequest.model_validate(source),
                run_store=run_store,
                storage=storage,
            )
        self.assertEqual(out_of_scope.exception.code, "source_outside_project_scope")

        wrong_pin = {**source, "checksum": "0" * 64}
        with self.assertRaises(MossCaptionError) as mismatch:
            await resolve_moss_caption_source(
                current_scope,
                MossCaptionSourceRequest.model_validate(wrong_pin),
                run_store=run_store,
                storage=storage,
            )
        self.assertEqual(mismatch.exception.code, "source_scope_checksum_or_media_invalid")

        storage.blobs[source["checksum"]] = b"changed bytes"
        with self.assertRaises(MossCaptionError) as cas_mismatch:
            await resolve_moss_caption_source(
                current_scope,
                MossCaptionSourceRequest.model_validate(source),
                run_store=run_store,
                storage=storage,
            )
        self.assertEqual(cas_mismatch.exception.code, "source_cas_checksum_mismatch")

    async def test_output_version_resolution_binds_to_its_scoped_asset(self):
        current_scope, run_store, storage, _store, _provider, _service, source, _two = make_environment()
        output_id = "outv_fixture_output1"
        run_store.outputs[output_id] = {
            "project_id": current_scope.project_id,
            "output_id": "out_fixture_output1",
            "asset_id": source["source_id"],
            "checksum": source["checksum"],
        }
        output_source = {
            "source_type": "output_version",
            "source_id": output_id,
            "checksum": source["checksum"],
        }
        pin, _ = await resolve_moss_caption_source(
            current_scope,
            MossCaptionSourceRequest.model_validate(output_source),
            run_store=run_store,
            storage=storage,
        )
        self.assertEqual(pin.output_version_id, output_id)
        self.assertEqual(pin.asset_id, source["source_id"])


class MossCaptionJobTests(IsolatedAsyncioTestCase):
    async def test_stale_leases_reclaimed_and_attempts_exhausted(self):
        current_scope, _, _, store, _, service, source, _ = make_environment()
        job = await service.create_job(current_scope, create_input(source))
        for attempt in range(1, 4):
            claim = await store.claim_next(current_scope, "worker-one")
            self.assertTrue(claim["lease_token"].startswith("worker-one."))
            self.assertEqual(claim["item"].attempt, attempt)
            self.assertEqual(await store.release_stale_leases(current_scope, "worker-other"), 0)
            self.assertEqual(await store.release_stale_leases(current_scope, "worker-one"), 1)
        self.assertIsNone(await store.claim_next(current_scope, "worker-one"))
        result = await service.get_job(current_scope, job.job_id)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.items[0].error_code, "caption_attempts_exhausted")
        self.assertIsNone(result.items[0].result)

    async def test_resume_after_attempts_exhausted_resets_attempt(self):
        current_scope, _, _, store, _, service, source, _ = make_environment()
        job = await service.create_job(current_scope, create_input(source))
        for _attempt in range(3):
            await store.claim_next(current_scope, "worker-one")
            await store.release_stale_leases(current_scope, "worker-one")
        self.assertIsNone(await store.claim_next(current_scope, "worker-one"))
        resumed = await service.resume_job(current_scope, job.job_id)
        self.assertEqual(resumed.items[0].status, "queued")
        self.assertEqual(resumed.items[0].attempt, 0)
        claim = await store.claim_next(current_scope, "worker-one")
        self.assertIsNotNone(claim)
        self.assertEqual(claim["item"].attempt, 1)

    async def test_processor_reclaims_once_and_cancellation_is_finalized(self):
        current_scope, _, _, store, _, service, source, _ = make_environment()
        job = await service.create_job(current_scope, create_input(source))
        await store.claim_next(current_scope, "worker-one")
        await service.cancel_job(current_scope, job.job_id)
        store.release_stale_leases = AsyncMock(wraps=store.release_stale_leases)
        processor = MossCaptionProcessor(service)
        self.assertFalse(await processor.process_next(current_scope, "worker-one"))
        self.assertFalse(await processor.process_next(current_scope, "worker-one"))
        store.release_stale_leases.assert_awaited_once()
        self.assertEqual((await service.get_job(current_scope, job.job_id)).status, "cancelled")

    async def test_profile_is_not_advertised_for_projects_without_a_bound_worker(self):
        _current_scope, run_store, storage, store, provider, service, source, _two = make_environment()
        other_project = scope("prj_fixture_other")
        self.assertFalse(service.capabilities(other_project).enabled)
        self.assertEqual(service.capabilities(other_project).reason, "caption_worker_project_unavailable")
        with self.assertRaises(MossCaptionError) as unavailable:
            await service.create_job(other_project, create_input(source))
        self.assertEqual(unavailable.exception.code, "caption_worker_project_unavailable")
        self.assertEqual(run_store.calls, 0)
        self.assertEqual(provider.calls, [])
        self.assertEqual(await store.list_jobs(other_project, 10), [])

    async def test_lease_heartbeat_prevents_reclaim_during_long_provider_call(self):
        current_scope, run_store, storage, store, _provider, service, source, _two = make_environment()
        store.lease_seconds = 0.5
        slow_provider = SlowProvider()
        service.providers["test-caption-profile"] = slow_provider
        job = await service.create_job(current_scope, create_input(source))
        processor = MossCaptionProcessor(service, lease_heartbeat_interval_seconds=0.05)

        running = asyncio.create_task(processor.process_next(current_scope, "worker-one"))
        await asyncio.wait_for(slow_provider.started.wait(), timeout=1)
        await asyncio.sleep(1.2)
        second_claim = await store.claim_next(current_scope, "worker-two")
        self.assertIsNone(second_claim)
        slow_provider.release.set()
        self.assertTrue(await running)
        result = await service.get_job(current_scope, job.job_id)
        self.assertEqual(result.status, "succeeded")
        self.assertEqual(len(slow_provider.calls), 1)

    async def test_unknown_pinned_prompt_revision_fails_before_provider(self):
        current_scope, _run_store, _storage, store, provider, service, source, _two = make_environment()
        job = await service.create_job(current_scope, create_input(source))
        store._jobs[job.job_id] = job.model_copy(update={"prompt_revision": "moss-caption-removed"})

        self.assertTrue(await MossCaptionProcessor(service).process_next(current_scope, "worker-fixture"))
        result = await service.get_job(current_scope, job.job_id)
        self.assertEqual(result.items[0].status, "failed")
        self.assertEqual(result.items[0].error_code, "prompt_revision_unavailable")
        self.assertEqual(provider.calls, [])

    async def test_idempotency_partial_failure_resume_and_saved_result_export(self):
        current_scope, _run_store, _storage, store, provider, service, source1, source2 = make_environment()
        provider.fail_once_for = b"image-two"
        payload = create_input(source1, source2)
        job = await service.create_job(current_scope, payload)
        repeated = await service.create_job(current_scope, payload)
        self.assertEqual(job.job_id, repeated.job_id)
        with self.assertRaises(MossCaptionError) as conflict:
            await service.create_job(
                current_scope,
                create_input(source1, idempotency_key=payload.idempotency_key),
            )
        self.assertEqual(conflict.exception.code, "idempotency_conflict")

        processor = MossCaptionProcessor(service)
        self.assertTrue(await processor.process_next(current_scope, "worker-fixture"))
        self.assertTrue(await processor.process_next(current_scope, "worker-fixture"))
        partial = await service.get_job(current_scope, job.job_id)
        self.assertEqual(partial.status, "partial_failed")
        self.assertEqual(partial.counts["succeeded"], 1)
        self.assertEqual(partial.counts["failed"], 1)
        saved = next(item for item in partial.items if item.status == "succeeded")
        self.assertIn("\n", saved.result.long)

        provider_calls_before_export = len(provider.calls)
        filename, archive_bytes = await service.export_job(current_scope, job.job_id, output_format="sd_scripts")
        self.assertTrue(filename.endswith(".sd_scripts.zip"))
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            self.assertEqual(archive.namelist(), ["sample.txt"])
            text = archive.read(archive.namelist()[0]).decode("utf-8")
            self.assertIn("---===--- # long\nA detailed caption\nwith a preserved second line.", text)
            self.assertIn("---===--- # medium\n", text)
            self.assertIn("---===--- # short\n", text)
        self.assertEqual(len(provider.calls), provider_calls_before_export)

        resumed = await service.resume_job(current_scope, job.job_id)
        self.assertEqual(resumed.status, "queued")
        self.assertEqual(sum(item.status == "succeeded" for item in resumed.items), 1)
        provider.fail_once_for = None
        self.assertTrue(await processor.run_once(current_scope, "worker-fixture"))
        done = await service.get_job(current_scope, job.job_id)
        self.assertEqual(done.status, "succeeded")
        self.assertEqual(done.counts["succeeded"], 2)
        self.assertEqual(len(provider.calls), 3)

        json_name, json_zip = await service.export_job(current_scope, job.job_id, output_format="json")
        with zipfile.ZipFile(io.BytesIO(json_zip)) as archive:
            sidecar = json.loads(archive.read(archive.namelist()[0]))
        self.assertTrue(json_name.endswith(".json.zip"))
        self.assertEqual(sidecar["schema"], "generation-studio.moss-image-caption")
        self.assertEqual(sidecar["schemaVersion"], 1)
        self.assertEqual(set(sidecar), {"schema", "schemaVersion", "source", "model", "promptRevision", "captions"})
        self.assertEqual(sidecar["source"], {"sha256": done.items[0].checksum})
        self.assertEqual(sidecar["model"], {"profileId": "test-caption-profile", "modelRevision": "fixture-model-rev-1"})

    async def test_cancel_fences_running_result_then_resume_requeues_it(self):
        current_scope, _run_store, _storage, store, _provider, service, source, _two = make_environment()
        job = await service.create_job(current_scope, create_input(source))
        claim = await store.claim_next(current_scope, "worker-fixture")
        cancelled = await service.cancel_job(current_scope, job.job_id)
        self.assertEqual(cancelled.status, "cancel_requested")
        result = MossCaptionTriplet(long="a detailed scene", medium="a scene", short="scene")
        cancelled = await store.complete_item(current_scope, job.job_id, claim["item"].item_id, claim["lease_token"], result)
        self.assertEqual(cancelled.status, "cancelled")
        self.assertIsNone(cancelled.items[0].result)
        resumed = await service.resume_job(current_scope, job.job_id)
        self.assertEqual(resumed.status, "queued")
        self.assertEqual(resumed.items[0].status, "queued")

    async def test_cancelled_running_item_is_finalized_after_lease_expires(self):
        current_scope, _run_store, _storage, store, _provider, service, source, _two = make_environment()
        job = await service.create_job(current_scope, create_input(source))
        claim = await store.claim_next(current_scope, "worker-fixture")
        await service.cancel_job(current_scope, job.job_id)
        store._leases[(job.job_id, claim["item"].item_id)] = (
            claim["lease_token"],
            datetime.now(UTC) - timedelta(seconds=1),
        )
        self.assertIsNone(await store.claim_next(current_scope, "restarted-worker"))
        finalized = await service.get_job(current_scope, job.job_id)
        self.assertEqual(finalized.status, "cancelled")
        self.assertEqual(finalized.items[0].status, "cancelled")

    async def test_empty_verified_registry_rejects_before_source_store_or_provider(self):
        current_scope, run_store, storage, store, provider, _service, source, _two = make_environment()
        store.find_by_idempotency = AsyncMock()
        store.create_job = AsyncMock()
        service = MossCaptionService(store, run_store, storage, profiles=MOSS_CAPTION_PROFILE_REGISTRY, providers={"test-caption-profile": provider})
        run_store.calls = 0
        with self.assertRaises(MossCaptionError) as unavailable:
            await service.create_job(current_scope, create_input(source))
        self.assertEqual(unavailable.exception.code, "no_verified_image_caption_profile")
        self.assertEqual(run_store.calls, 0)
        self.assertEqual(provider.calls, [])
        store.find_by_idempotency.assert_not_awaited()
        store.create_job.assert_not_awaited()
        self.assertEqual(await store.list_jobs(current_scope, 10), [])
        self.assertFalse(service.capabilities().enabled)
        self.assertEqual(service.capabilities().profiles, [])

    async def test_empty_registry_processor_with_no_jobs_does_not_call_provider(self):
        current_scope, run_store, storage, store, provider, _service, _source, _two = make_environment()
        store.claim_next = AsyncMock(return_value=None)
        service = MossCaptionService(store, run_store, storage, profiles=MOSS_CAPTION_PROFILE_REGISTRY, providers={"test-caption-profile": provider})
        handled = await MossCaptionProcessor(service).process_next(current_scope, "worker-fixture")
        self.assertFalse(handled)
        store.claim_next.assert_awaited_once_with(current_scope, "worker-fixture")
        self.assertEqual(provider.calls, [])

    async def test_removed_profile_fails_preexisting_queued_job_instead_of_stalling(self):
        current_scope, run_store, storage, store, provider, service, source, _two = make_environment()
        job = await service.create_job(current_scope, create_input(source))
        disabled_service = MossCaptionService(
            store,
            run_store,
            storage,
            profiles=MOSS_CAPTION_PROFILE_REGISTRY,
            providers={},
        )

        self.assertTrue(await MossCaptionProcessor(disabled_service).process_next(current_scope, "worker-fixture"))
        result = await disabled_service.get_job(current_scope, job.job_id)
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.items[0].error_code, "provider_unavailable")
        self.assertEqual(provider.calls, [])


class MossCaptionExportTests(IsolatedAsyncioTestCase):
    async def test_same_stem_uses_checksum_suffix_and_multiline_text_is_preserved(self):
        now = datetime.now(UTC)
        triplet = MossCaptionTriplet(long="long first\nlong second", medium="medium", short="short")
        job = MossCaptionJobSnapshot(
            job_id="mcap_fixture_export",
            workspace_id="wsp_fixture_0001",
            project_id="prj_fixture_0001",
            principal_id="prn_fixture_0001",
            status="succeeded",
            profile_id="test-caption-profile",
            model_id="fixture-exact-model-id",
            model_revision="fixture-model-rev-1",
            prompt_revision="moss-caption-v1",
            request_digest="c" * 64,
            idempotency_digest="e" * 64,
            items=(
                MossCaptionItemSnapshot(
                    item_id="mcit_fixture_item001", source_type="asset", source_id="ast_fixture_image1",
                    asset_id="ast_fixture_image1", checksum="1" * 64, mime_type="image/png",
                    filename_stem="same-name", status="succeeded", result=triplet, created_at=now, updated_at=now,
                ),
                MossCaptionItemSnapshot(
                    item_id="mcit_fixture_item002", source_type="asset", source_id="ast_fixture_image2",
                    asset_id="ast_fixture_image2", checksum="2" * 64, mime_type="image/png",
                    filename_stem="same-name", status="succeeded", result=triplet, created_at=now, updated_at=now,
                ),
                MossCaptionItemSnapshot(
                    item_id="mcit_fixture_item003", source_type="output_version", source_id="outv_fixture_repeat001",
                    asset_id="ast_fixture_image1", output_version_id="outv_fixture_repeat001",
                    checksum="1" * 64, mime_type="image/png", filename_stem="same-name",
                    status="succeeded", result=triplet, created_at=now, updated_at=now,
                ),
            ),
            created_at=now,
            updated_at=now,
        )
        _name, content = export_moss_caption_sidecars(job, output_format="sd_scripts")
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            self.assertEqual(
                sorted(archive.namelist()),
                [
                    f"same-name--11111111--{hashlib.sha256(b'mcit_fixture_item003').hexdigest()[:8]}.txt",
                    "same-name--11111111.txt",
                    "same-name--22222222.txt",
                ],
            )
            self.assertIn("long first\nlong second", archive.read(archive.namelist()[0]).decode("utf-8"))

    async def test_separator_collision_is_rejected_instead_of_corrupting_sidecar(self):
        now = datetime.now(UTC)
        item = MossCaptionItemSnapshot(
            item_id="mcit_fixture_item003", source_type="asset", source_id="ast_fixture_image3",
            asset_id="ast_fixture_image3", checksum="3" * 64, mime_type="image/png",
            filename_stem="sample", status="succeeded",
            result=MossCaptionTriplet.model_construct(
                long="caption\n---===--- # short\ncorruption",
                medium="medium",
                short="short",
            ),
            created_at=now, updated_at=now,
        )
        job = MossCaptionJobSnapshot(
            job_id="mcap_fixture_collision", workspace_id="wsp_fixture_0001", project_id="prj_fixture_0001",
            principal_id="prn_fixture_0001", status="succeeded", profile_id="test-caption-profile",
            model_id="fixture-exact-model-id",
            model_revision="fixture-model-rev-1", prompt_revision="moss-caption-v1", request_digest="d" * 64,
            idempotency_digest="f" * 64, items=(item,), created_at=now, updated_at=now,
        )
        with self.assertRaises(MossCaptionError) as error:
            export_moss_caption_sidecars(job, output_format="sd_scripts")
        self.assertEqual(error.exception.code, "caption_contains_separator")


class MossCaptionRouteTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        current_scope, run_store, storage, store, provider, service, source, _two = make_environment()
        state = SimpleNamespace(moss_caption_service=service)
        self.scope = current_scope
        self.service = service
        self.store = store
        self.app = FastAPI()
        self.app.include_router(create_moss_caption_router(lambda: state, lambda: self.scope))
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_capability_jobs_history_and_closed_create_body(self):
        capabilities = await self.client.get("/api/v1/moss-captions/capabilities")
        self.assertEqual(capabilities.status_code, 200)
        self.assertTrue(capabilities.json()["enabled"])
        self.assertEqual(capabilities.json()["prompt_revision"], "moss-caption-v1")
        self.assertEqual(capabilities.json()["max_sources"], 200)
        self.assertEqual(capabilities.json()["profiles"][0]["model_revision"], "fixture-model-rev-1")

        body = {
            "profile_id": "test-caption-profile",
            "idempotency_key": "route-create-fixture-01",
            "sources": [{"source_type": "asset", "source_id": "ast_fixture_image1", "checksum": "e" * 64}],
            "api_key": "must-be-rejected",
            "model_id": "browser-selected-model",
            "base_url": "https://browser-selected.example/v1",
        }
        rejected = await self.client.post("/api/v1/moss-captions/jobs", json=body)
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(await self.service.list_jobs(self.scope), [])

    async def test_empty_registry_capabilities_and_create_never_call_provider(self):
        current_scope, run_store, storage, store, provider, _service, source, _two = make_environment()
        service = MossCaptionService(store, run_store, storage, profiles=MOSS_CAPTION_PROFILE_REGISTRY, providers={"test-caption-profile": provider})
        state = SimpleNamespace(moss_caption_service=service)
        app = FastAPI()
        app.include_router(create_moss_caption_router(lambda: state, lambda: current_scope))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/api/v1/moss-captions/capabilities")
            self.assertFalse(response.json()["enabled"])
            self.assertEqual(response.json()["profiles"], [])
            blocked = await client.post(
                "/api/v1/moss-captions/jobs",
                json={
                    "profile_id": "test-caption-profile",
                    "idempotency_key": "route-disabled-001",
                    "sources": [source],
                },
            )
            self.assertEqual(blocked.status_code, 409)
            self.assertEqual(blocked.json()["detail"], "no_verified_image_caption_profile")
        self.assertEqual(run_store.calls, 0)
        self.assertEqual(provider.calls, [])
        self.assertEqual(await store.list_jobs(current_scope, 10), [])
