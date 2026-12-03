from __future__ import annotations

import asyncio
import hashlib
import io

import pytest
from fastapi.testclient import TestClient
from generation_studio.assistant_editing import AssistantEditingService, InMemoryAssistantStore, PromptStoreAssistantPatchGenerator
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import FakeLLMProvider, InMemoryPromptStore, ProviderRegistry
from generation_studio.material_asset_resolution import create_material_asset_resolver
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore
from apps.api.main import FakeRunStore, create_app

SCOPE = ScopeContext(principal_id="prn_test_12345678", session_id="ses_test_12345678", workspace_id="wsp_test_12345678", project_id="prj_test_12345678", role=MembershipRole.OWNER)
RAW = b"synthetic image"
CHECKSUM = hashlib.sha256(RAW).hexdigest()

class Storage:
    def verify(self, key, checksum):
        return key == "image" and checksum == CHECKSUM

    def open(self, key):
        return io.BytesIO(RAW)

class RunStore(FakeRunStore):
    def __init__(self):
        super().__init__()
        self.row = dict(workspace_id=SCOPE.workspace_id, project_id=SCOPE.project_id, asset_id="ast_test", checksum=CHECKSUM, mime_type="image/png", storage_key="image", byte_size=len(RAW))

    async def resolve_asset_metadata(self, scope, asset_id):
        return self.row

@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["scope", "checksum", "mime", "size", "cas_checksum"])
async def test_resolver_rejects_invalid_assets(change):
    store = RunStore()
    checksum = CHECKSUM
    if change == "scope": store.row["project_id"] = "prj_other"
    if change == "checksum": store.row["checksum"] = "b" * 64
    if change == "mime": store.row["mime_type"] = "image/gif"
    if change == "size": store.row["byte_size"] = 8 * 1024 * 1024 + 1
    if change == "cas_checksum":
        checksum = "b" * 64
        store.row["checksum"] = checksum
    with pytest.raises(ValueError):
        await create_material_asset_resolver(store, Storage())(SCOPE, "ast_test", checksum, include_bytes=True)

@pytest.mark.asyncio
async def test_resolver_reads_verified_bytes():
    result = await create_material_asset_resolver(RunStore(), Storage())(SCOPE, "ast_test", CHECKSUM, include_bytes=True)
    assert result == dict(asset_id="ast_test", checksum=CHECKSUM, mime_type="image/png", image_bytes=RAW)


def test_api_composition_and_material_proposal_reach_provider():
    class Provider(FakeLLMProvider):
        def __init__(self): self.requests = []
        async def generate(self, request, assets, cancel=None):
            self.requests.append(request)
            return await super().generate(request, assets, cancel)

    provider = Provider()
    registry = ProviderRegistry(include_fake=True)
    registry._providers[("fake", "fake-v1")] = provider
    prompt_store = InMemoryPromptStore(providers=registry)
    program_store = InMemoryPromptProgramStore()
    component = asyncio.run(program_store.create_component(SCOPE, dict(component_kind="fragment", namespace_path="materials/alice", label="Alice", material_category="character", handle="Alice", natural_text="blue coat"), idempotency_key="material-component-test-01"))
    binding = dict(handle="Alice", component_id=component["component_id"], component_revision_id=component["latest_revision_id"], checksum=component["latest_revision"]["checksum"])
    assistant_store = InMemoryAssistantStore()
    service = AssistantEditingService(assistant_store, prompt_store=prompt_store, patch_generator=PromptStoreAssistantPatchGenerator(prompt_store))
    artifact = asyncio.run(assistant_store.create_artifact(SCOPE, "image", {"positive": "portrait"}, settings={"material_bindings": [binding]}))
    session = asyncio.run(service.create_session(SCOPE, artifact.artifact_id))
    app = create_app(scope=SCOPE, run_store=RunStore(), storage=Storage(), llm_store=prompt_store, variation_program_store=program_store, assistant_editing_service=service)
    assert app.state.studio.llm_store is prompt_store
    assert prompt_store.material_store is program_store
    assert callable(prompt_store.material_asset_resolver)
    with TestClient(app) as client:
        response = client.post("/api/v1/assistant/proposals", json=dict(session_id=session.session_id, instruction="@Alice in a garden", base_revision_id=artifact.current_revision_id, base_revision_checksum=artifact.current_revision_checksum, idempotency_key="material-proposal-test-01", provider_id="llp_fake_local", model_id="lmd_fake_local"))
    assert response.status_code == 201, response.text
    assert len(provider.requests) == 1
    assert provider.requests[0].material_bindings[0].handle == "Alice"


