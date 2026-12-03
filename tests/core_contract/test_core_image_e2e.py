from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import Any

import pytest
from aiohttp import ClientSession
from fastapi.testclient import TestClient

from tests.fake_comfy import FakeComfyServer
from packages.contracts.validate import _collect_effective_route_methods


ID = lambda prefix, n=1: f"{prefix}_" + f"{n:012d}"

PNG_FIXTURE = (
    b"\x89PNG\r\n\x1a\n"
    + (13).to_bytes(4, "big")
    + b"IHDR"
    + (1).to_bytes(4, "big")
    + (1).to_bytes(4, "big")
    + bytes([8, 2, 0, 0, 0])
    + b"\x00\x00\x00\x00"
)


@dataclass(frozen=True)
class CoreImageFixture:
    """Deterministic 1 character × 3 patterns × 2 seeds matrix.

    The fixture contains only public opaque IDs and relative asset keys.  It
    deliberately does not carry a prompt or provider graph; the fake Comfy
    server receives a server-owned minimal payload per matrix item.
    """

    workspace_id: str = ID("wsp")
    project_id: str = ID("prj")
    identity_pack_id: str = ID("idp")
    identity_version_id: str = ID("idv")
    reference_asset_ids: tuple[str, str, str] = (ID("ast", 1), ID("ast", 2), ID("ast", 3))
    pattern_version_ids: tuple[str, str, str] = (ID("ptv", 1), ID("ptv", 2), ID("ptv", 3))
    render_profile_id: str = ID("rpf")
    seeds: tuple[int, int] = (101, 202)

    @property
    def jobs(self) -> list[dict[str, Any]]:
        return [
            {
                "pattern_version_id": pattern,
                "identity_version_id": self.identity_version_id,
                "seed": seed,
                "prompt_id": ID("pmt", index),
                "idempotency_key": f"core-image-{index:02d}",
                "filename": f"pattern-{pattern[-1]}-seed-{seed}.png",
            }
            for index, (pattern, seed) in enumerate(
                ((pattern, seed) for pattern in self.pattern_version_ids for seed in self.seeds),
                start=1,
            )
        ]


@pytest.mark.asyncio
async def test_core_image_fake_e2e_cancel_retry_ingest_and_unique_outputs() -> None:
    fixture = CoreImageFixture()
    assert len(fixture.jobs) == 6
    assert len(fixture.reference_asset_ids) == 3
    assert len({job["prompt_id"] for job in fixture.jobs}) == 6
    assert all("prompt" not in job for job in fixture.jobs)
    assert all(not re.search(r"(?:[A-Za-z]:[\\/]|^/|\\\\)", job["filename"]) for job in fixture.jobs)

    async with FakeComfyServer(delay_seconds=0.05) as fake:
        async with ClientSession() as client:
            submitted: list[dict[str, Any]] = []
            jobs = fixture.jobs
            for index, job in enumerate(jobs):
                payload = {
                    "prompt": {"seed": job["seed"], "pattern_version_id": job["pattern_version_id"]},
                    "idempotency_key": job["idempotency_key"],
                    "filename": job["filename"],
                }
                if index == 1:
                    payload["fake_scenario"] = "error"
                elif index == 0:
                    # Keep the cancellation target in a deterministic
                    # delayed/running state.  Under a loaded CI event loop a
                    # short default delay can complete before DELETE /queue
                    # is handled, making the test incorrectly flaky.
                    payload["fake_scenario"] = "delayed"
                    payload["delay_seconds"] = 1.0
                response = await client.post(fake.url + "/prompt", json=payload)
                assert response.status == 200
                submitted.append(await response.json())

            # Cancel exactly one provider prompt.  A global interrupt would
            # violate the per-item batch contract and is intentionally unused.
            canceled_provider_id = submitted[0]["prompt_id"]
            canceled = await client.delete(fake.url + "/queue", params={"prompt_id": canceled_provider_id})
            assert canceled.status == 200

            await asyncio.sleep(0.06)
            history: dict[str, dict[str, Any]] = {}
            for result in submitted:
                response = await client.get(fake.url + "/history/" + result["prompt_id"])
                body = await response.json()
                history[result["prompt_id"]] = body[result["prompt_id"]]
            assert history[canceled_provider_id]["status"] == "canceled"
            error_provider_id = submitted[1]["prompt_id"]
            assert history[error_provider_id]["status"] == "error"
            assert sum(value["status"] == "completed" for value in history.values()) == 4

            # Retry the failed item with a new idempotency key; the original
            # error record remains immutable and the retry receives a new ID.
            retry_payload = {
                "prompt": {"seed": jobs[1]["seed"], "pattern_version_id": jobs[1]["pattern_version_id"]},
                "idempotency_key": "core-image-02-retry",
                "filename": "pattern-1-seed-202-retry.png",
            }
            retry_response = await client.post(fake.url + "/prompt", json=retry_payload)
            retry = await retry_response.json()
            assert retry["prompt_id"] != error_provider_id
            await asyncio.sleep(0.06)
            retry_history = await (await client.get(fake.url + "/history/" + retry["prompt_id"])).json()
            retry_entry = retry_history[retry["prompt_id"]]
            assert retry_entry["status"] == "completed"

            # Ingest all completed outputs through the safe /view boundary.
            output_names: list[str] = []
            for provider_id, entry in history.items():
                if entry["status"] != "completed":
                    continue
                image = entry["outputs"]["1"]["images"][0]
                output_names.append(image["filename"])
                view = await client.get(fake.url + "/view", params={"filename": image["filename"]})
                assert view.status == 200
                assert view.headers["Content-Type"].startswith("image/png")
            retry_image = retry_entry["outputs"]["1"]["images"][0]
            output_names.append(retry_image["filename"])
            assert len(output_names) == 5
            assert len(set(output_names)) == len(output_names)
            assert all(name.startswith("fake/") and "\\" not in name and ".." not in name for name in output_names)


def test_core_backend_routes_are_testclient_reachable() -> None:
    """Route smoke used by the contracts gate once backend Phase 3 lands."""

    try:
        from apps.api.main import create_app
        from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
    except ImportError as exc:  # pragma: no cover - repository import guard
        pytest.skip(f"backend imports unavailable: {exc}")

    scope = ScopeContext(
        principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"), role=MembershipRole.OWNER,
    )
    app = create_app(scope=scope)
    mounted = set(_collect_effective_route_methods(app.routes))
    required = {
        "/api/v1/assets/upload", "/api/v1/identity-packs", "/api/v1/identity-packs/{identity_pack_id}",
        "/api/v1/identity-packs/{identity_pack_id}/versions", "/api/v1/identity-packs/{identity_pack_id}/versions/{identity_version_id}/publish",
        "/api/v1/patterns", "/api/v1/patterns/{pattern_id}/versions", "/api/v1/patterns/{pattern_id}/versions/{pattern_version_id}/promote-good",
        "/api/v1/pattern-sets", "/api/v1/pattern-sets/{pattern_set_id}/promote", "/api/v1/render-profiles",
        "/api/v1/workflow-selectors/resolve", "/api/v1/compose/preview", "/api/v1/batches", "/api/v1/batches/{batch_id}",
        "/api/v1/batches/{batch_id}/cancel", "/api/v1/batches/{batch_id}/items/{batch_item_id}/retry", "/api/v1/gallery",
        "/api/v1/evaluations", "/api/v1/evaluations/{evaluation_id}", "/api/v1/jobs/{run_id}/reroll",
        "/api/v1/revisions", "/api/v1/revisions/{revision_id}", "/api/v1/manifests/{manifest_id}/diff",
        "/api/v1/image-tools/runs", "/api/v1/image-tools/masks",
        "/api/v1/image-tools/metadata/{source_type}/{source_id}", "/api/v1/image-tools/batch/preview",
    }
    missing = sorted(required - mounted)
    if missing:
        pytest.skip("backend Phase 3 routes are not mounted: " + ", ".join(missing))
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
    assert response.status_code == 200


def test_core_backend_testclient_vertical_slice_1x3x2() -> None:
    """Exercise the public Core Image slice through FastAPI TestClient.

    The worker/Comfy provider is represented by ``FakeComfyAdapter``.  The
    contract test still goes through the real request DTO, scope resolver,
    CAS ingest, immutable version endpoints, batch matrix, cancel/retry, and
    parent/child reroll manifest lineage.
    """

    try:
        from apps.api.main import create_app
        from generation_studio.comfy import ComfyCapabilities, FakeComfyAdapter
        from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
        from generation_studio.queue import InMemoryRunQueue
    except ImportError as exc:  # pragma: no cover - backend import guard
        pytest.skip(f"backend imports unavailable: {exc}")

    scope = ScopeContext(
        principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"), role=MembershipRole.OWNER,
    )
    class VerifiedFakeComfyAdapter(FakeComfyAdapter):
        async def capabilities(self) -> ComfyCapabilities:
            return ComfyCapabilities("fake-contract", "fake-object-info", ("FakeSampler",), available=True)

    app = create_app(scope=scope, queue=InMemoryRunQueue(), adapter=VerifiedFakeComfyAdapter())
    with TestClient(app) as client:
        assets = []
        for index in range(3):
            response = client.post("/api/v1/assets/upload", content=PNG_FIXTURE + bytes([index]), headers={"content-type": "image/png"})
            assert response.status_code == 201, response.text
            assets.append(response.json()["asset_id"])
        assert len(set(assets)) == 3

        references = [
            {"asset_id": asset_id, "role": role, "weight": 1.0, "decision": "approved"}
            for asset_id, role in zip(assets, ("face", "body", "style"))
        ]
        pack_response = client.post(
            "/api/v1/identity-packs",
            json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "label": "fixture-character", "references": references},
        )
        assert pack_response.status_code == 201, pack_response.text
        pack_id = pack_response.json()["identity_pack_id"]
        version_response = client.post(f"/api/v1/identity-packs/{pack_id}/versions", json={"references": references})
        assert version_response.status_code == 201, version_response.text
        version_payload = version_response.json()
        identity_version_id = version_payload["identity_version_id"]
        profile_response = client.post(
            f"/api/v1/identity-packs/{pack_id}/versions/{identity_version_id}/strategy-profiles",
            json={
                "adapter_id": "adapter/fake",
                "model_id": "gmd_fakeidentity",
                "workflow_version_id": opaque_id("wfv"),
                "idempotency_key": "core-e2e-identity-create-001",
            },
        )
        assert profile_response.status_code == 201, profile_response.text
        profile = profile_response.json()
        verify_response = client.post(
            f"/api/v1/identity-strategy-profiles/{profile['strategy_profile_id']}/verify",
            json={"calibration_results": {"source": "fake"}, "compatibility": {"source": "fake"}, "idempotency_key": "core-e2e-identity-verify-001"},
        )
        assert verify_response.status_code == 200, verify_response.text
        publish_response = client.post(
            f"/api/v1/identity-packs/{pack_id}/versions/{identity_version_id}/publish",
            json={"strategy_profile_id": profile["strategy_profile_id"], "idempotency_key": "core-e2e-identity-publish-001"},
        )
        assert publish_response.status_code == 200, publish_response.text

        pattern_version_ids: list[str] = []
        for index in range(3):
            pattern_response = client.post(
                "/api/v1/patterns",
                json={
                    "workspace_id": scope.workspace_id, "project_id": scope.project_id, "label": f"pattern-{index}",
                    "take": ["keep pose"], "do_not_take": ["bad crop"], "composition": {"pose": "standing"},
                    "character_slots": ["slot_aaaaaaaaaaaa"], "source_asset_id": assets[0],
                },
            )
            assert pattern_response.status_code == 201, pattern_response.text
            pattern = pattern_response.json()
            pattern_id = pattern["pattern_id"]
            version_id = pattern["current_version_id"]
            promote_response = client.post(f"/api/v1/patterns/{pattern_id}/versions/{version_id}/promote-good")
            assert promote_response.status_code == 200, promote_response.text
            pattern_version_ids.append(version_id)
        assert len(set(pattern_version_ids)) == 3

        set_response = client.post(
            "/api/v1/pattern-sets",
            json={
                "workspace_id": scope.workspace_id, "project_id": scope.project_id, "label": "fixture-set",
                "pattern_version_ids": pattern_version_ids, "ordering": pattern_version_ids,
                "keep_change_preview": {"keep": {"pose": ["keep"]}, "change": {"seed": ["change"]}},
            },
        )
        assert set_response.status_code == 201, set_response.text
        set_id = set_response.json()["pattern_set_id"]
        assert client.post(f"/api/v1/pattern-sets/{set_id}/promote").status_code == 200

        profile_response = client.post(
            "/api/v1/render-profiles",
            json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "label": "fake-profile", "workflow_version_id": "wfv_aaaaaaaaaaaa", "capability_ids": []},
        )
        assert profile_response.status_code == 201, profile_response.text
        profile_id = profile_response.json()["render_profile_id"]
        assert client.post("/api/v1/workflow-selectors/resolve", json={"render_profile_id": profile_id}).status_code == 200

        preview_response = client.post(
            "/api/v1/compose/preview",
            json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "identity_version_id": identity_version_id, "pattern_version_ids": pattern_version_ids, "render_profile_id": profile_id, "seeds": [101, 202]},
        )
        assert preview_response.status_code == 200, preview_response.text
        preview = preview_response.json()
        assert len(preview["matrix"]) == 6

        batch_response = client.post(
            "/api/v1/batches",
            json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "compose_plan_id": preview["compose_plan_id"], "idempotency_key": "core-image-test-batch-1"},
        )
        assert batch_response.status_code == 202, batch_response.text
        batch = batch_response.json()
        assert len(batch["items"]) == 6
        assert len({item["prompt_id"] for item in batch["items"]}) == 6
        first_item = batch["items"][0]
        cancel_response = client.post(f"/api/v1/batches/{batch['batch_id']}/cancel", json={"batch_item_ids": [first_item["batch_item_id"]]})
        assert cancel_response.status_code == 200, cancel_response.text
        retry_response = client.post(f"/api/v1/batches/{batch['batch_id']}/items/{first_item['batch_item_id']}/retry")
        assert retry_response.status_code == 202, retry_response.text

        reroll_response = client.post(f"/api/v1/jobs/{first_item['run_id']}/reroll", json={"seed": 303, "seed_only": True, "idempotency_key": "core-image-reroll-1"})
        assert reroll_response.status_code == 202, reroll_response.text
        reroll = reroll_response.json()
        assert reroll["seed_only"] is True and reroll["parent_run_id"] == first_item["run_id"]
        diff_response = client.get(f"/api/v1/manifests/{reroll['parent_manifest_id']}/diff", params={"child_manifest_id": reroll["child_manifest_id"]})
        assert diff_response.status_code == 200, diff_response.text
        assert diff_response.json()["seed_only"] is True
