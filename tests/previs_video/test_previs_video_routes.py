"""ASGI契約。実外部生成/実Depthではない。"""

import unittest
from types import SimpleNamespace

import httpx
import test_previs_video_service as fixture_module
from fastapi import FastAPI

from apps.api.previs_video_routes import create_previs_video_router


class PrevisRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fixture = fixture_module.PrevisServiceTests()
        await self.fixture.asyncSetUp()
        state = SimpleNamespace(previs_video_service=self.fixture.service)
        self.app = FastAPI()
        self.app.include_router(
            create_previs_video_router(lambda: state, lambda: self.fixture.scope)
        )
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test"
        )

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_routes_use_existing_scope_and_closed_body(self):
        response = await self.client.get("/api/v1/video/previs/sessions")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["items"][0]["session_id"], self.fixture.session_id
        )
        denied = await self.client.post(
            "/api/v1/video/previs/sessions",
            json={
                "idempotency_key": "create-extra-001",
                "provider_api_key": "not-accepted",
            },
        )
        self.assertEqual(denied.status_code, 422)
        missing = await self.client.get("/api/v1/video/previs/sessions/pvp_missing0001")
        self.assertEqual(missing.status_code, 404)

    async def test_final_egress_route_does_not_submit_generation(self):
        f = self.fixture
        stage = await f.finish_depth(await f.prepare("final", "route-final-0001"))
        prefix = (
            f"/api/v1/video/previs/sessions/{f.session_id}/stages/{stage['stage_id']}"
        )
        response = await self.client.post(
            prefix + "/approve-egress",
            json={
                "idempotency_key": "route-egress-001",
                "expected_request_digest": stage["request_digest"],
                "external_egress_approved": True,
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["egress_approval"]["billing_approved"])
        self.assertEqual(len(f.runs.runs), 1)  # Depth only
        self.assertIsNotNone(response.json()["quote"])

    async def test_budget_error_is_sanitized_and_false_consent_rejected(self):
        f = self.fixture
        stage = await f.prepare("previs", "route-previz-001")
        body = {
            "idempotency_key": "route-billing01",
            "expected_request_digest": stage["request_digest"],
            "external_egress_approved": True,
            "billing_approved": True,
            "max_cost_micros": 1,
            "currency": stage["quote"]["currency"],
            "quote_id": stage["quote"]["quote_id"],
        }
        prefix = f"/api/v1/video/previs/sessions/{f.session_id}/stages/{stage['stage_id']}/approve"
        response = await self.client.post(prefix, json=body)
        self.assertEqual(response.status_code, 409)
        self.assertEqual(
            response.json()["detail"]["code"], "previs_budget_insufficient"
        )
        body["billing_approved"] = False
        self.assertEqual((await self.client.post(prefix, json=body)).status_code, 422)
        self.assertFalse(f.runs.runs)

    async def test_agent_work_order_and_uploaded_candidate_routes_do_not_submit(self):
        f = self.fixture
        prefix = f"/api/v1/video/previs/sessions/{f.session_id}"
        exported = await self.client.post(
            prefix + "/agent-work-orders",
            json={"expected_revision": f.session["revision"], "agent": "codex"},
        )
        self.assertEqual(exported.status_code, 200)
        order = exported.json()
        self.assertFalse(order["delivery_contract"]["external_execution_started"])
        asset = f.runs.add_asset("ast_routeagent0001")
        payload = {
            "expected_revision": f.session["revision"],
            "idempotency_key": "route-agent-import-01",
            "agent": "codex",
            "source_revision": order["source_revision"],
            "work_order_digest": order["work_order_digest"],
            "output": asset,
            "duration_ms": 5000,
            "duration_basis": "browser_media_metadata",
            "fps": 24.0,
            "camera_timing": [
                {"start_ms": 0, "end_ms": 5000, "description": "locked"}
            ],
            "action_timing": [
                {"start_ms": 0, "end_ms": 5000, "description": "walk"}
            ],
        }
        missing_timing = await self.client.post(
            prefix + "/agent-candidates",
            json={**payload, "idempotency_key": "route-agent-missing-01", "action_timing": []},
        )
        self.assertEqual(missing_timing.status_code, 422)
        self.assertFalse(f.runs.runs)
        imported = await self.client.post(prefix + "/agent-candidates", json=payload)
        self.assertEqual(imported.status_code, 201)
        self.assertEqual(imported.json()["stages"][-1]["origin"], "agent_import")
        self.assertFalse(f.runs.runs)
        unsafe = await self.client.post(
            prefix + "/agent-work-orders",
            json={
                "expected_revision": imported.json()["revision"],
                "agent": "unknown_agent",
            },
        )
        self.assertEqual(unsafe.status_code, 422)


if __name__ == "__main__":
    unittest.main()
