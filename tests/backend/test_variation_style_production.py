"""本番create_appからV2/Style/Run/workerへ到達する回帰。外部推論は行わない。"""

import io
from types import SimpleNamespace

import httpx
import pytest
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.image_provider import ImageGenerationProviderResult, ImageProviderRegistry
from generation_studio.queue import InMemoryRunQueue
from generation_studio.qwen_image21_provider import (
    QWEN_IMAGE21_MODEL_ID,
    QWEN_IMAGE21_PROVIDER_ID,
    QwenImage21Config,
    qwen_image21_payload,
)
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage
from generation_studio.variation_program import (
    builtin_direct_compose_program_input,
    builtin_prompt_schema_input,
)
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore
from generation_studio.variation_style import MAX_SEED, StyleError, assert_seed_supported, digest
from PIL import Image

from apps.api.main import StoreUnavailable, create_app
from apps.api.variation_style_routes import BASE
from apps.worker.runner import StudioWorker, WorkerConfig, _variation_lineage


@pytest.fixture
async def production_style(tmp_path, monkeypatch):
    monkeypatch.delenv("GENERATION_STUDIO_DATABASE_URL", raising=False)
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    scope = ScopeContext(
        principal_id="prn_styleproduction",
        session_id="ses_styleproduction",
        workspace_id="wsp_styleproduction",
        project_id="prj_styleproduction",
        role=MembershipRole.OWNER,
    )
    auth, queue = FakeScopeResolver(scope), InMemoryRunQueue()
    store, storage = InMemoryPromptProgramStore(), CasStorage(tmp_path / "cas")
    app = create_app(
        queue=queue,
        scope=scope,
        auth_resolver=auth,
        storage=storage,
        variation_program_store=store,
        image_generation_capabilities=({"enabled": False, "configured": False},),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        catalog = (await client.get("/api/v1/image-generation/catalog")).json()
        selection = next(
            row
            for row in catalog["selections"]
            if row.get("provider_family") == "qwen" and row.get("max_reference_assets") == 10
        )
        program = await store.create_program(
            scope,
            builtin_direct_compose_program_input().model_dump(mode="json"),
            idempotency_key="production-style-program",
        )
        schema = await store.create_schema(
            scope,
            builtin_prompt_schema_input().model_dump(mode="json"),
            idempotency_key="production-style-schema",
        )
        styles = []
        for index, prompt in enumerate(("watercolor texture", "ink lines")):
            response = await client.post(
                "/api/v1/variation-components",
                json={
                    "role_id": "style",
                    "namespace_path": f"style/production-{index}",
                    "label": f"Style {index}",
                    "template_source": prompt,
                    "default_category": "positive",
                    "idempotency_key": f"production-style-{index}",
                },
            )
            assert response.status_code == 201, response.text
            row = response.json()
            styles.append(
                {
                    "component_id": row["component_id"],
                    "component_revision_id": row["latest_revision_id"],
                }
            )
        response = await client.post(
            "/api/v1/variation-program-previews",
            json={
                "program_revision_id": program["latest_revision"]["program_revision_id"],
                "prompt_schema_revision_id": schema["latest_revision"]["schema_revision_id"],
                "requested_party_size": 1,
                "sample_count": 1,
                "stage_overrides": [],
                "image_request": {
                    "prompt": "a quiet garden",
                    "image_model_selection_id": selection["image_model_selection_id"],
                    "width": 512,
                    "height": 512,
                    "size_preset_id": "custom",
                    "generation_settings": {"steps": 40, "scale": 1.0},
                },
                "idempotency_key": "production-style-preview",
            },
        )
        assert response.status_code == 201, response.text
        preview = response.json()
        preview = (
            await client.get(f"/api/v1/variation-program-previews/{preview['preview_id']}")
        ).json()
        request = {
            "source_preview_id": preview["preview_id"],
            "source_combination_id": preview["combinations"][0]["combination_id"],
            "styles": styles,
            "image_seeds": ["0", str(MAX_SEED)],
            "idempotency_key": "production-style-comparison",
        }
        yield SimpleNamespace(
            app=app,
            client=client,
            auth=auth,
            scope=scope,
            queue=queue,
            store=store,
            storage=storage,
            request=request,
            selection=selection,
        )


async def test_production_style_http_to_canonical_worker_and_reroll(production_style):
    h = production_style
    response = await h.client.post(BASE, json=h.request)
    assert response.status_code == 201, response.text
    comparison = response.json()
    cid = comparison["comparison_id"]
    assert len(comparison["cells"]) == 4
    assert h.queue._runs == {}
    assert (await h.client.get(BASE)).json()[0]["cell_count"] == 4
    assert (await h.client.get(f"{BASE}/{cid}")).json() == comparison
    for cell in comparison["cells"]:
        assert (
            not {"canonical_request", "semantic_request", "variation_lineage", "reference_pins"}
            & cell.keys()
        )
        assert cell["requires_metered_confirmation"] is False
    submit = {
        "cell_ids": [c["cell_id"] for c in comparison["cells"]],
        "idempotency_key": "production-style-submit",
    }
    response = await h.client.post(f"{BASE}/{cid}/submit", json=submit)
    assert response.status_code == 202, response.text
    submitted = response.json()
    assert len(h.queue._runs) == 4
    assert (await h.client.post(f"{BASE}/{cid}/submit", json=submit)).json() == submitted
    assert len(h.queue._runs) == 4
    for cell in submitted["cells"]:
        job = cell["attempts"][0]["job"]
        assert job["run_id"] == cell["attempts"][0]["run_id"]
        assert job["executor_kind"] == "remote_image"
        assert not {"request_json", "prompt", "provider_id", "creation_artifact_pin"} & job.keys()
        run = await h.queue.get_run(h.scope, job["run_id"])
        request = run.request_json
        lineage = _variation_lineage(request)
        assert lineage["style_comparison"]["canonical_request_checksum"] == digest(
            {k: v for k, v in request.items() if k != "variation_lineage"}
        )
        assert (
            request["seed"]
            == request["generation_settings"]["seed"]
            == request["image_selection"]["settings"]["seed"]
            == int(cell["image_seed"])
        )
        assert request["provider_id"] == QWEN_IMAGE21_PROVIDER_ID
        assert request["prompt"].startswith("a quiet garden, ")
        assert request["accept_metered_generation"] is False
    seen = []
    output = io.BytesIO()
    Image.new("RGB", (512, 512), "white").save(output, format="PNG")

    class Provider:
        provider_id, model_id, status = QWEN_IMAGE21_PROVIDER_ID, QWEN_IMAGE21_MODEL_ID, True

        async def generate(self, request):
            raise AssertionError("Qwenはprogress対応境界を使う")

        async def generate_with_progress(self, request, progress_callback):
            seen.append(qwen_image21_payload(request))
            await progress_callback(0.5)
            return ImageGenerationProviderResult(
                image_bytes=output.getvalue(),
                mime_type="image/png",
                width=512,
                height=512,
                provider_generation_id=request.run_id,
            )

        async def cancel(self, generation_id):
            pass

    provider = Provider()
    worker = StudioWorker(
        h.queue,
        FakeComfyAdapter(),
        h.storage,
        h.scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("wrk_styleproduction"),
        image_provider=provider,
        image_provider_registry=ImageProviderRegistry([provider]),
        core_store=h.app.state.studio.core_store,
    )
    for cell in submitted["cells"]:
        run_id = cell["attempts"][0]["run_id"]
        assert await worker.run_once() == run_id
        finished = await h.queue.get_run(h.scope, run_id)
        assert finished.status.value == "succeeded", finished.quarantine_reason
    assert [row["seed"] for row in seen] == [0, 0, MAX_SEED, MAX_SEED]
    assert all(row["steps"] == 40 for row in seen)
    completed = (await h.client.get(f"{BASE}/{cid}")).json()
    assert all(c["attempts"][0]["job"]["output_asset_ids"] for c in completed["cells"])
    previous = completed["cells"][0]["attempts"][-1]
    for action in ("same_seed", "new_seed"):
        reroll = {
            "cell_ids": [completed["cells"][0]["cell_id"]],
            "action": action,
            "expected_attempt_id": previous["attempt_id"],
            "idempotency_key": f"production-style-{action}",
        }
        response = await h.client.post(f"{BASE}/{cid}/submit", json=reroll)
        assert response.status_code == 202, response.text
        value = response.json()
        assert value["cells"][1:] == completed["cells"][1:]
        previous = value["cells"][0]["attempts"][-1]
        assert await worker.run_once() == previous["run_id"]
        assert (await h.queue.get_run(h.scope, previous["run_id"])).status.value == "succeeded"
    assert seen[4]["seed"] == 0
    assert seen[5]["seed"] != 0
    assert seen[4]["prompt"] == seen[5]["prompt"] == seen[0]["prompt"]
    assert len(h.queue._runs) == 6


async def test_production_style_auth_scope_and_viewer_guards(production_style):
    h = production_style
    created = await h.client.post(BASE, json=h.request)
    assert created.status_code == 201, created.text
    cid = created.json()["comparison_id"]
    assert (
        await h.client.get(BASE, headers={"Authorization": "Bearer invalid"})
    ).status_code == 401
    assert (
        await h.client.get(BASE, headers={"X-Project-ID": h.scope.project_id})
    ).status_code == 401
    for key, value in (
        ("principal_id", "prn_otherowner"),
        ("workspace_id", "wsp_otherscope"),
        ("project_id", "prj_otherscope"),
    ):
        h.auth.scope = h.scope.model_copy(update={key: value})
        assert (await h.client.get(BASE)).json() == []
        assert (await h.client.get(f"{BASE}/{cid}")).status_code == 404
    h.auth.scope = h.scope.model_copy(update={"role": MembershipRole.VIEWER})
    assert (await h.client.get(f"{BASE}/{cid}")).status_code == 200
    assert (await h.client.post(BASE, json=h.request)).status_code == 403
    assert (
        await h.client.post(
            f"{BASE}/{cid}/submit",
            json={
                "cell_ids": [created.json()["cells"][0]["cell_id"]],
                "idempotency_key": "viewer-submit-denied",
            },
        )
    ).status_code == 403
    assert h.queue._runs == {}


async def test_production_style_fail_closed_store_and_auth(monkeypatch):
    monkeypatch.delenv("GENERATION_STUDIO_DATABASE_URL", raising=False)
    app = create_app()
    paths = set(app.openapi()["paths"])
    assert {
        BASE,
        BASE + "/{comparison_id}",
        BASE + "/{comparison_id}/submit",
        BASE + "/enable-style-program",
    } <= paths
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        assert (await client.get(BASE)).status_code == 401
    scope = ScopeContext(
        principal_id="prn_styleproduction",
        session_id="ses_styleproduction",
        workspace_id="wsp_styleproduction",
        project_id="prj_styleproduction",
        role=MembershipRole.OWNER,
    )
    app = create_app(
        scope=scope,
        auth_resolver=FakeScopeResolver(scope),
        variation_program_store=StoreUnavailable(),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        response = await client.get(BASE)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "style_store_unavailable"


@pytest.mark.parametrize(
    "provider", ["openai", "gemini", "chatgpt_browser", "gemini_browser", "unknown", "qwen"]
)
def test_style_seed_gate_rejects_unattested_remote_providers(provider):
    with pytest.raises(StyleError) as exc:
        assert_seed_supported({"executor_kind": "remote_image", "provider_id": provider}, 0)
    assert exc.value.code == "style_seed_unsupported"


@pytest.mark.parametrize("seed", [0, MAX_SEED])
def test_style_qwen_seed_gate_matches_driver_range(seed):
    assert_seed_supported(
        {"executor_kind": "remote_image", "provider_id": QWEN_IMAGE21_PROVIDER_ID}, seed
    )
    with pytest.raises(ValueError):
        assert_seed_supported(
            {"executor_kind": "remote_image", "provider_id": QWEN_IMAGE21_PROVIDER_ID}, MAX_SEED + 1
        )


async def test_production_style_missing_and_cross_project_sources_are_404(production_style):
    h = production_style
    missing = {**h.request, "source_preview_id": "vpre_missing_source"}
    response = await h.client.post(BASE, json=missing)
    assert response.status_code == 404, response.text
    assert response.json()["error"]["code"] == "style_source_not_found"
    h.auth.scope = h.scope.model_copy(update={"project_id": "prj_otherproduction"})
    response = await h.client.post(BASE, json=h.request)
    assert response.status_code == 404, response.text
    assert response.json()["error"]["code"] == "style_source_not_found"
    assert h.queue._runs == {}


async def test_production_style_viewer_can_read_response_loss_without_writing(
    production_style, monkeypatch
):
    h = production_style
    response = await h.client.post(BASE, json=h.request)
    assert response.status_code == 201, response.text
    created = response.json()
    cid = created["comparison_id"]
    submit = {
        "cell_ids": [created["cells"][0]["cell_id"]],
        "idempotency_key": "style-response-loss",
    }
    original = h.store.bind_run
    calls = []

    async def broken_bind(*args, **kwargs):
        calls.append(True)
        raise RuntimeError("synthetic private store detail must not leave the API")

    monkeypatch.setattr(h.store, "bind_run", broken_bind)
    response = await h.client.post(f"{BASE}/{cid}/submit", json=submit)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "style_submit_incomplete"
    assert "Resume" in response.json()["error"]["message"]
    assert "private store detail" not in response.text
    assert len(h.queue._runs) == 1
    h.auth.scope = h.scope.model_copy(update={"role": MembershipRole.VIEWER})
    response = await h.client.get(f"{BASE}/{cid}")
    assert response.status_code == 200, response.text
    attempt = response.json()["cells"][0]["attempts"][0]
    assert attempt["run_id"] in h.queue._runs
    assert attempt["dispatch_pending"] is False
    assert len(calls) == 1
    monkeypatch.setattr(h.store, "bind_run", original)
    h.auth.scope = h.scope
    assert (await h.client.get(f"{BASE}/{cid}")).status_code == 200
    assert (await h.client.post(f"{BASE}/{cid}/submit", json=submit)).status_code == 202
    assert len(h.queue._runs) == 1


async def test_production_style_submit_rechecks_live_capability(production_style, monkeypatch):
    h = production_style
    response = await h.client.post(BASE, json=h.request)
    assert response.status_code == 201, response.text
    created = response.json()
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: "model_missing")
    response = await h.client.post(
        f"{BASE}/{created['comparison_id']}/submit",
        json={
            "cell_ids": [created["cells"][0]["cell_id"]],
            "idempotency_key": "style-capability-removed",
        },
    )
    assert response.status_code == 503, response.text
    assert h.queue._runs == {}
