"""画像生成で素材 binding をサーバー展開する HTTP 回帰。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore

from apps.api.main import create_app
from tests.backend.test_anima_model_profiles import Adapter, BF16, resolve


@pytest.fixture
def image_context(monkeypatch: pytest.MonkeyPatch):
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"),
                         workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.OWNER)
    queue = InMemoryRunQueue()
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope),
                                   adapter=Adapter(), variation_program_store=InMemoryPromptProgramStore()))
    _, selection, _ = resolve(BF16)
    material = client.post("/api/v1/variation-components", json={
        "component_kind": "fragment", "namespace_path": "materials/mina", "label": "ミナ",
        "material_category": "character", "handle": "ミナ", "template_source": "silver hair, maid",
        "default_category": "subject", "negative_template_source": "bad hands", "idempotency_key": "material-mina-http-001",
    })
    assert material.status_code == 201, material.text
    row = material.json()
    binding = {"handle": "ミナ", "component_id": row["component_id"],
               "component_revision_id": row["latest_revision_id"], "checksum": row["latest_revision"]["checksum"]}
    return client, queue, selection.image_model_selection_id, binding


@pytest.mark.parametrize("with_pin", [False, True])
def test_image_generation_expands_bound_material_in_effective_prompt(image_context, with_pin: bool):
    client, queue, selection_id, binding = image_context
    prompt = "@ミナ dances with @artist and @ミナ"
    payload = {"prompt": prompt, "image_model_selection_id": selection_id,
               "accept_metered_generation": True, "material_bindings": [binding],
               "idempotency_key": f"material-http-generate-{with_pin}"}
    if with_pin:
        created = client.post("/api/v1/assistant/artifacts", json={"media": "image", "prompt": prompt,
                              "idempotency_key": "material-http-create"})
        assert created.status_code == 201, created.text
        artifact = created.json()
        saved = client.post(f"/api/v1/assistant/artifacts/{artifact['artifact_id']}/save", json={
            "prompt": prompt, "settings": {"image_model_selection_id": selection_id, "material_bindings": [binding]},
            "expected_revision_id": artifact["current_revision_id"],
            "expected_revision_checksum": artifact["current_revision_checksum"],
            "idempotency_key": "material-http-save"})
        assert saved.status_code == 200, saved.text
        row = saved.json()
        payload["creation_artifact_pin"] = {"artifact_id": artifact["artifact_id"],
            "revision_id": row["current_revision_id"], "revision_checksum": row["current_revision_checksum"], "media": "image"}
        payload["prompt"] = "request prompt must not replace saved draft"
        del payload["material_bindings"]
        conflict = client.post("/api/v1/image-generations", json={**payload, "material_bindings": [],
                               "idempotency_key": "material-http-pin-conflict"})
        assert conflict.status_code == 409, conflict.text
        assert "material_binding_conflict" in conflict.text
    response = client.post("/api/v1/image-generations", json=payload)
    assert response.status_code == 202, response.text
    request = queue._runs[response.json()["run_id"]].request_json
    assert "silver hair, maid" in request["prompt"]
    assert request["prompt"].count("silver hair, maid") == 1
    assert "@ミナ" not in request["prompt"]
    assert "@artist" in request["prompt"]
    assert "bad hands" in request["negative_prompt"]
    assert request["material_expansion"]
    assert request["material_bindings"] == [binding]


def test_image_generation_rejects_changed_material_checksum(image_context):
    client, _, selection_id, binding = image_context
    response = client.post("/api/v1/image-generations", json={
        "prompt": "@ミナ dances", "image_model_selection_id": selection_id,
        "accept_metered_generation": True, "material_bindings": [{**binding, "checksum": "0" * 64}],
        "idempotency_key": "material-http-conflict-001"})
    assert response.status_code == 409, response.text
    assert "material_binding_conflict" in response.text


