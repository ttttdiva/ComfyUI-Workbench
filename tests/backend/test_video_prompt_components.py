from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.video_prompt_component_routes import create_video_prompt_component_router
from generation_studio.creative_prompt import VideoCreativePrompt
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3 import H3DirectorDraft, H3Store
from generation_studio.prompt_profiles import resolve_video_prompt_profile
from generation_studio.variation_program import PromptComponentRevision
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore, PromptProgramNotFound
from generation_studio.video_prompt_components import compose_video_prompt, to_h3_composer


def revision(key, role, text, natural=None):
    return PromptComponentRevision(component_revision_id=key, component_id="component_" + key,
        label=key, role_id=role, template_source=text, natural_text=natural, checksum="a" * 64)


@pytest.mark.parametrize(("kwargs", "expected"), [
    ({"family": "minimax_h3"}, "minimax_h3"), ({"workflow": "wad_local_ltx23_i2v"}, "ltx"),
    ({"workflow": "wad_local_wan_s2v_lipsync"}, "wan"), ({"provider": "seedance"}, "seedance"),
    ({"provider": "unknown"}, "generic_video"), ({"family": "swanky"}, "generic_video"),
])
def test_profile(kwargs, expected):
    profile = resolve_video_prompt_profile(**kwargs)
    assert (profile.profile_id, profile.media, profile.weight_syntax, profile.text_mode) == (expected, "video", "none", "natural")


def test_composition_and_provenance():
    a = revision("one", "situation", "(forest:1.2)", "A forest at dusk")
    b = revision("two", "pose", "1.4::running::, (smile:1.2)")
    c = revision("three", "camera", "wide shot")
    result = compose_video_prompt({"situation": [a], "pose": [b], "camera": [c]}, resolve_video_prompt_profile())
    assert (result.prompt.scene, result.prompt.subject_action, result.prompt.camera) == ("A forest at dusk", "running, smile", "wide shot")
    assert result.provenance.profile_id == "generic_video"
    assert result.provenance.components[0].model_dump() == {"role": "situation", "component_id": a.component_id, "component_revision_id": "one", "checksum": "a" * 64}


def test_h3_conversion_preserves_unmapped():
    prompt = VideoCreativePrompt(scene="forest", subject_action="running", camera="pan", motion="fast", timeline="later", audio_dialogue="speech", constraints=("no text",), reference_alignment="same coat")
    result = to_h3_composer(prompt)
    draft = H3DirectorDraft.model_validate(result["draft"])
    assert draft.shots[0].description_ja == "forest\nrunning\nfast"
    assert draft.shots[0].camera.freeform == "pan"
    assert result["unmapped_fields"] == {"timeline": "later", "audio_dialogue": "speech", "constraints": ["no text"], "reference_alignment": "same coat", "camera_preset": "Static は既定値です。カメラの動きに合わせて選択してください。"}


def test_api_atomic_scope_and_h3():
    item = revision("visible", "pose", "(run:1.2)")
    class Store:
        async def get_component_revision(self, scope, key):
            if key != "visible":
                raise PromptProgramNotFound("not found")
            return item
        async def get_component(self, scope, key, include_revisions=False):
            return SimpleNamespace(role_id="pose", component_kind=item.component_kind)
    state = SimpleNamespace(variation_program_store=Store(), h3_store=SimpleNamespace(guide_for=lambda kind: H3Store.guides()[0]))
    app = FastAPI()
    def scope(): return "scope"
    app.include_router(create_video_prompt_component_router(lambda: state, scope))
    client = TestClient(app)
    response = client.post('/api/v1/video/prompt-from-components', json={"selections": {"pose": ["visible"]}, "family": "minimax_h3"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["prompt"]["subject_action"] == "run"
    assert body["h3_composer"]["draft"]["shots"][0]["description_ja"] == "run"
    assert body["provenance"]["components"][0]["checksum"] == "a" * 64
    for missing in ("unknown", "other_scope"):
        response = client.post('/api/v1/video/prompt-from-components', json={"selections": {"pose": ["visible", missing]}})
        assert response.status_code == 404 and "prompt" not in response.json()


def test_api_accepts_mapping_component_view():
    # PostgreSQL store は revision / component を dict の view で返す。
    item = revision("visible", "pose", "(run:1.2)")
    class Store:
        async def get_component_revision(self, scope, key):
            return item.model_dump(mode="json")
        async def get_component(self, scope, key, include_revisions=False):
            return {"component_id": item.component_id, "role_id": "pose", "component_kind": "selectable"}
    state = SimpleNamespace(variation_program_store=Store(), h3_store=SimpleNamespace(guide_for=lambda kind: H3Store.guides()[0]))
    app = FastAPI()
    def scope(): return "scope"
    app.include_router(create_video_prompt_component_router(lambda: state, scope))
    response = TestClient(app).post('/api/v1/video/prompt-from-components', json={"selections": {"pose": ["visible"]}, "provider": "wan"})
    assert response.status_code == 200, response.text
    assert response.json()["prompt"]["subject_action"] == "run"
    assert response.json()["provenance"]["profile_id"] == "wan"


@pytest.mark.asyncio
async def test_real_store_scope_isolation():
    def new_scope():
        return ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"),
                            workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.OWNER)
    owner, other = new_scope(), new_scope()
    store = InMemoryPromptProgramStore()
    component = await store.create_component(owner, {"component_kind": "fragment", "namespace_path": "test/fragment", "label": "test", "template_source": "(tree:1.2)", "default_category": "positive"}, idempotency_key="video-component-test")
    revision_id = component["latest_revision"]["component_revision_id"]
    app = FastAPI()
    def scope(): return owner
    app.include_router(create_video_prompt_component_router(lambda: SimpleNamespace(variation_program_store=store), scope))
    client = TestClient(app)
    assert client.post('/api/v1/video/prompt-from-components', json={"selections": {"fragment": [revision_id]}}).json()["prompt"]["constraints"] == ["tree"]
    app.dependency_overrides[scope] = lambda: other
    assert client.post('/api/v1/video/prompt-from-components', json={"selections": {"fragment": [revision_id]}}).status_code == 404
