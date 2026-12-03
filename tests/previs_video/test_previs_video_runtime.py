"""runtime配線と見積の合成検証。HTTP通信・本番DB・GPUは使用しない。"""

from __future__ import annotations

import ast
import hashlib
import io
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from generation_studio.comfy_seedance_provider import UploadedReference
from generation_studio.fal_previs_provider import ProviderEstimate
from generation_studio.previs_video import (
    COMFY_MODEL_ID,
    COMFY_PROVIDER_ID,
    FinalSettings,
    PrevisSettings,
    PrevisVideoError,
    digest,
)
from generation_studio.previs_video_runtime import (
    PrevisVideoRuntime,
    build_previs_video_service,
)


class FakeStorage:
    def __init__(self):
        self.data = {}
        self.reads = []

    def open(self, key):
        self.reads.append(key)
        return io.BytesIO(self.data[key])


class FakeRuns:
    def __init__(self):
        self.assets = {}

    async def resolve_h3_media_metadata(
        self, scope, *, source_type, source_id, expected_checksum
    ):
        return self.assets[source_id]


class FakeComfy:
    configured = True
    provider_id = COMFY_PROVIDER_ID
    model_id = COMFY_MODEL_ID

    def __init__(self):
        self.uploads, self.requests = [], []
        self.known = True

    async def upload(self, data, **kwargs):
        self.uploads.append((data, kwargs))
        return UploadedReference(
            asset_id=kwargs["asset_id"],
            checksum=kwargs["checksum"],
            mime_type=kwargs["mime_type"],
            byte_size=len(data),
            download_url="https://example.com/reference",
            expires_at=(datetime.now(UTC) + timedelta(hours=1)).isoformat(),
            width=kwargs["width"],
            height=kwargs["height"],
            duration=kwargs["duration"],
        )

    async def estimate(self, request):
        self.requests.append(request)
        return ProviderEstimate(
            "estimated" if self.known else "unknown",
            currency="COMFY_CREDITS",
            min_cost_micros=100 if self.known else None,
            max_cost_micros=120 if self.known else None,
        )


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.scope = SimpleNamespace(workspace_id="wsp_test", project_id="prj_test")
        self.runs, self.storage = FakeRuns(), FakeStorage()
        self.root = Path(__file__).resolve().parents[2]
        with patch.dict("os.environ", {"FAL_KEY": "", "COMFY_API_KEY": ""}):
            self.runtime = PrevisVideoRuntime(self.runs, self.storage, self.root)
        self.runtime.comfy = FakeComfy()
        self.snapshot = {
            "actual_prompt": "Approved animation prompt",
            "finish_prompt": "Approved animation prompt",
            "final_settings": FinalSettings().model_dump(mode="json"),
        }
        for role, media, width, height in [
            ("depth", "video/mp4", 1280, 720),
            ("character", "image/png", 512, 512),
        ]:
            data = role.encode()
            checksum, asset = (
                hashlib.sha256(data).hexdigest(),
                "ast_" + role + "00000001",
            )
            self.storage.data[role] = data
            self.runs.assets[asset] = SimpleNamespace(
                asset_id=asset,
                workspace_id=self.scope.workspace_id,
                project_id=self.scope.project_id,
                state="ready",
                checksum=checksum,
                mime_type=media,
                width=width,
                height=height,
                duration_ms=5000 if role == "depth" else None,
                storage_key=role,
            )
            self.snapshot[role] = {
                "source_type": "asset",
                "source_id": asset,
                "asset_id": asset,
                "checksum": checksum,
            }
        self.snapshot["source"] = {"asset_id": "ast_not_approved_for_upload"}
        self.grant = {
            "provider_id": COMFY_PROVIDER_ID,
            "model_id": COMFY_MODEL_ID,
            "stage_id": "pvs_test0001",
            "request_digest": digest(self.snapshot),
            "external_asset_ids": [
                self.snapshot[role]["asset_id"] for role in ("depth", "character")
            ],
            "external_egress_approved": True,
            "billing_approved": False,
        }
        self.grant["approval_digest"] = digest(self.grant)

    async def test_missing_fal_key_is_unknown_not_free(self):
        with patch.dict("os.environ", {"FAL_KEY": ""}):
            quote = await self.runtime.quote(
                self.scope,
                "previs",
                {
                    "direction_prompt": "Walk",
                    "actual_prompt": "Walk",
                    "previs_settings": PrevisSettings().model_dump(mode="json"),
                },
            )
        self.assertIsNone(quote["estimated_cost_micros"])
        self.assertIsNone(quote["maximum_cost_micros"])
        self.assertIn("credential_unavailable", quote["source"])
        self.assertEqual(self.storage.reads, [])

    async def test_final_without_approval_never_reads_or_uploads(self):
        with self.assertRaisesRegex(PrevisVideoError, "egress_approval_required"):
            await self.runtime.quote(self.scope, "final", self.snapshot)
        self.assertEqual(self.storage.reads, [])
        self.assertEqual(self.runtime.comfy.uploads, [])

    async def test_tampered_grant_is_rejected_before_upload(self):
        grant = {**self.grant, "billing_approved": True}
        with self.assertRaisesRegex(PrevisVideoError, "egress_approval_required"):
            await self.runtime.quote(
                self.scope, "final", self.snapshot, egress_approval=grant
            )
        grant = {**self.grant, "approval_digest": "a" * 64}
        with self.assertRaisesRegex(PrevisVideoError, "egress_approval_required"):
            await self.runtime.quote(
                self.scope, "final", self.snapshot, egress_approval=grant
            )
        self.assertEqual(self.storage.reads, [])

    async def test_estimate_sends_only_approved_pins_and_exact_settings(self):
        quote = await self.runtime.quote(
            self.scope, "final", self.snapshot, egress_approval=self.grant
        )
        self.assertEqual(self.storage.reads, ["depth", "character"])
        sent = self.runtime.comfy.requests[0].to_payload()
        self.assertEqual(
            [item["role"] for item in sent["content"][1:]],
            ["reference_video", "reference_image"],
        )
        self.assertEqual(sent["content"][0]["text"], self.snapshot["actual_prompt"])
        self.assertEqual(quote["maximum_cost_micros"], 120)
        self.assertNotIn("https://", str(quote))
        self.assertIsNone(quote["actual_cost_micros"])
        self.assertFalse(sent["generate_audio"])

    async def test_changed_cas_bytes_stop_before_provider_call(self):
        self.storage.data["depth"] = b"changed"
        with self.assertRaisesRegex(PrevisVideoError, "checksum_changed"):
            await self.runtime.quote(
                self.scope, "final", self.snapshot, egress_approval=self.grant
            )
        self.assertEqual(self.runtime.comfy.uploads, [])

    async def test_changed_asset_binding_or_scope_is_rejected(self):
        asset = self.runs.assets[self.snapshot["depth"]["source_id"]]
        asset.asset_id = "ast_unexpected0001"
        with self.assertRaisesRegex(PrevisVideoError, "source_changed"):
            await self.runtime.quote(
                self.scope, "final", self.snapshot, egress_approval=self.grant
            )
        asset.asset_id = self.snapshot["depth"]["asset_id"]
        asset.workspace_id = "wsp_other"
        with self.assertRaisesRegex(PrevisVideoError, "source_changed"):
            await self.runtime.resolve_asset(self.scope, self.snapshot["depth"])
        self.assertEqual(self.storage.reads, [])

    async def test_unknown_comfy_estimate_remains_unknown(self):
        self.runtime.comfy.known = False
        quote = await self.runtime.quote(
            self.scope, "final", self.snapshot, egress_approval=self.grant
        )
        self.assertIsNone(quote["estimated_cost_micros"])
        self.assertIsNone(quote["maximum_cost_micros"])

    async def test_production_factory_never_silently_uses_memory(self):
        service, runtime = build_previs_video_service(
            self.runs, self.storage, self.root
        )
        self.assertIsNone(service)
        self.assertIn(".runtime", runtime.work_root.parts)
        service, _ = build_previs_video_service(
            self.runs, self.storage, self.root, explicit_fake=True
        )
        self.assertEqual(type(service.store).__name__, "InMemoryPrevisVideoStore")
        factory = object()
        service, _ = build_previs_video_service(
            self.runs, self.storage, self.root, session_factory=factory
        )
        self.assertEqual(type(service.store).__name__, "PostgresPrevisVideoStore")
        self.assertIs(service.store.session_factory, factory)

    async def test_capabilities_do_not_claim_live_generation(self):
        with (
            patch(
                "generation_studio.previs_video_runtime.depth_capability",
                return_value={"available": False, "reason": "missing"},
            ),
            patch.dict("os.environ", {"FAL_KEY": ""}),
        ):
            value = await self.runtime.capabilities(self.scope)
        self.assertFalse(value["previs"]["available"])
        self.assertFalse(value["depth"]["available"])
        self.assertIn("unverified", value["final"]["reason"])
        self.assertEqual(self.runtime.comfy.uploads, [])


def test_entrypoints_compile_and_wire_existing_authenticated_boundaries():
    root = Path(__file__).resolve().parents[2]
    api = (root / "apps/api/main.py").read_text(encoding="utf-8")
    worker = (root / "apps/worker/main.py").read_text(encoding="utf-8")
    ast.parse(api)
    ast.parse(worker)
    assert "create_previs_video_router(state, scope_dependency)" in api
    assert "session_factory=session_factory, explicit_fake=explicit_fake_runtime" in api
    assert "and not isinstance(cas_storage, StoreUnavailable)" in api
    for dependency in (
        "previs_video_service",
        "previs_video_provider_registry",
        "previs_depth_config",
        "previs_work_root",
    ):
        assert dependency + "=" in worker
    assert "session_factory=factory" in worker
    assert '"fal": ("fal.ai プレビズ", "FAL_KEY")' in api
    assert '"comfy": ("Comfy Seedance 2.0", "COMFY_API_KEY")' in api
