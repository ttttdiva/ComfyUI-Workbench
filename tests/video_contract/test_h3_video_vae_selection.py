from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from generation_studio.h3_video_vae import VIDEO_VAE_FILES
from generation_studio.queue import InMemoryRunQueue
from generation_studio.video import InMemoryVideoStore, VideoWorkflowSelection, VideoWorkflowSelector, VideoWorkflowUnavailable
from tests.video_contract.test_video_contract import _plan


def _native_pair(mode):
    roles = {'T2VA': [], 'I2VA': ['first_frame'], 'FL2VA': ['first_frame', 'last_frame']}[mode]
    shared = {'workspace_id': 'wsp_test', 'project_id': 'prj_test', 'generation_model_ids': ['gmd_model'],
              'adapter_ids': ['wad_adapter'], 'input_roles': [], 'required_binding_roles': roles,
              'supported_binding_roles': roles, 'enabled': True, 'verification': 'verified'}
    official = {**shared, 'video_profile_id': 'vpf_official', 'workflow_version_id': 'wfv_official', 'render_profile_id': 'rpf_official'}
    variant = {**shared, 'video_profile_id': 'vpf_variant', 'workflow_version_id': 'wfv_variant', 'render_profile_id': 'rpf_variant'}
    source = {'native_h3': True, 'video_vae_id': 'official', 'compiled_graph_hash': 'a' * 64, 'supported_binding_roles': roles}
    lineage = {'official_video_profile_id': 'vpf_official', 'official_workflow_id': 'wfv_official',
               'official_render_id': 'rpf_official', 'official_graph_hash': 'a' * 64, 'mode': mode}
    proof = {'native_h3': True, 'video_vae_id': 'seamless_anime', 'native_vae_lineage': lineage, 'supported_binding_roles': roles}
    return official, variant, source, proof


@pytest.mark.parametrize('mode', ['T2VA', 'I2VA', 'FL2VA'])
def test_native_verified_pairs_project_same_group_and_mode(mode):
    from generation_studio.video import _project_native_vae_families
    official, variant, source, proof = _native_pair(mode)
    _project_native_vae_families([(official, source), (variant, proof)])
    assert official['mode'] == variant['mode'] == mode
    assert official['variant_group'] == variant['variant_group']
    assert official['variant_group'].startswith('h3_native_vae_')


@pytest.mark.parametrize('mutation', ['scope', 'source', 'hash', 'model', 'adapter', 'roles', 'mode', 'official_mode', 'ambiguous', 'canvas', 'disabled', 'unverified'])
def test_native_pair_projection_rejects_unmatched_contract(mutation):
    from generation_studio.video import _project_native_vae_families
    official, variant, source, proof = _native_pair('I2VA')
    rows = [(official, source), (variant, proof)]
    if mutation == 'scope': variant['project_id'] = 'prj_other'
    elif mutation == 'source': proof['native_vae_lineage']['official_workflow_id'] = 'wfv_other'
    elif mutation == 'hash': proof['native_vae_lineage']['official_graph_hash'] = 'b' * 64
    elif mutation == 'model': variant['generation_model_ids'] = ['gmd_other']
    elif mutation == 'adapter': variant['adapter_ids'] = ['wad_other']
    elif mutation == 'roles': variant['required_binding_roles'] = ['last_frame']
    elif mutation == 'mode': proof['native_vae_lineage']['mode'] = 'unknown'
    elif mutation == 'official_mode': source['h3_mode'] = 'T2VA'
    elif mutation == 'canvas': variant['verified_canvas'] = {'width': 768}
    elif mutation == 'disabled': variant['enabled'] = False
    elif mutation == 'unverified': variant['verification'] = 'unverified'
    else: rows.append((dict(variant), proof))
    _project_native_vae_families(rows)
    assert 'variant_group' not in official and 'variant_group' not in variant


@pytest.mark.asyncio
async def test_profile_projection_pairs_only_validated_selectors():
    from tests.backend.test_video_h3_lora import fixture
    f = fixture()
    official = dict(f.profile)
    f.selector.evidence['compiled_graph_hash'] = 'a' * 64
    variant = {**official, 'video_profile_id': 'vpf_variant', 'workflow_selector_id': 'wsl_variant01',
               'workflow_version_id': 'wfv_variant01', 'render_profile_id': 'rpf_variant01'}
    evidence = {'native_h3': True, 'profile_id': 'vpf_variant', 'video_vae_id': 'seamless_anime',
                'supported_binding_roles': [], 'compiled_graph_hash': 'b' * 64,
                'native_vae_lineage': {'official_video_profile_id': official['video_profile_id'],
                    'official_workflow_id': official['workflow_version_id'], 'official_render_id': official['render_profile_id'],
                    'official_graph_hash': 'a' * 64, 'mode': 'T2VA'}}
    selection = f.selector.model_copy(update={'selector_id': variant['workflow_selector_id'],
        'workflow_version_id': variant['workflow_version_id'], 'render_profile_id': variant['render_profile_id'],
        'evidence': evidence})
    f.registry.register(selection, workspace_id=f.scope.workspace_id, project_id=f.scope.project_id)
    rows = await f.store.project_profile_options(f.scope, [official, variant])
    assert rows[0]['video_vae_id'] == 'official' and rows[1]['video_vae_id'] == 'seamless_anime'
    assert rows[0]['variant_group'] == rows[1]['variant_group'] and rows[0]['mode'] == rows[1]['mode'] == 'T2VA'
    variant['enabled'] = False
    rows = await f.store.project_profile_options(f.scope, [official, variant])
    assert all('variant_group' not in row for row in rows)


def test_unrelated_candidate_group_is_unchanged():
    from generation_studio.video import _project_native_vae_families
    profile = {'variant_group': 'h3_t2va_960x544_124f', 'mode': 'T2VA'}
    _project_native_vae_families([(profile, {'native_h3': True, 'h3_candidate': {'recipe_id': 'relay'}})])
    assert profile == {'variant_group': 'h3_t2va_960x544_124f', 'mode': 'T2VA'}


def test_selection_is_typed_and_legacy_serialization_is_unchanged():
    original = _plan()["workflow_selection"]
    assert VideoWorkflowSelection.model_validate(original).model_dump(mode="json") == original
    for value in ("other", VIDEO_VAE_FILES["official"]):
        with pytest.raises(ValidationError):
            VideoWorkflowSelection.model_validate({**original, "h3_video_vae": value})


@pytest.mark.asyncio
async def test_selected_vae_requires_profile_and_fresh_inventory():
    class Adapter:
        async def fresh_capabilities(self):
            return SimpleNamespace(available=True, node_input_enums={"VAELoader": {"vae_name": [VIDEO_VAE_FILES["official"]]}})

    selector = VideoWorkflowSelector(
        selector_id="wsl_test_selection", workflow_version_id="wfv_test_selection",
        model_id="gmd_test_selection", adapter_id="wad_test_selection",
        render_profile_id="rpf_test_selection", verified=True,
        evidence={"native_h3": True},
    )
    store = InMemoryVideoStore(InMemoryRunQueue(), h3_runtime_adapter=Adapter())
    await store._validate_selection_controls(selector, {"h3_video_vae": "official"})
    with pytest.raises(VideoWorkflowUnavailable, match="profile"):
        await store._validate_selection_controls(selector, {"h3_video_vae": "seamless_anime"})
    variant = selector.model_copy(update={"evidence": {"native_h3": True, "video_vae_id": "seamless_anime"}})
    with pytest.raises(VideoWorkflowUnavailable, match="unavailable"):
        await store._validate_selection_controls(variant, {"h3_video_vae": "seamless_anime"})

@pytest.mark.asyncio
async def test_registry_projects_only_pika_proof_matching_immutable_variant():
    import copy
    from generation_studio.comfy import comfy_unet_model_id
    from generation_studio.models import RenderProfileRecord, WorkflowCapability
    from generation_studio.pika_h3_flex import build_pika_vae_variant, pika_variant_graph_hash, SEAMLESS_VAE_SHA256
    from tests.h3_contract.test_pika_h3_flex_candidate import graph
    from tests.video_contract.test_video_registry_matrix import _registry_fixture, _scope

    scope = _scope()
    source = build_pika_vae_variant(graph("fl2va"), "FL2VA", video_vae_id="seamless_anime")
    model = comfy_unet_model_id(source["1"]["inputs"]["unet_name"])
    registry, workflow, profile, _ = _registry_fixture(scope, model_id=model)
    profile.supported_binding_roles_json = []
    workflow.compiled_graph_json = source
    workflow.compiled_graph_hash = pika_variant_graph_hash(source, "FL2VA", video_vae_id="seamless_anime")
    workflow.studio_definition_json = {"runtime_bindings": {"pika_h3_mode": "T2VA", "video_vae_id": "seamless_anime"}}
    smoke = {"status": "verified", "source_hash": workflow.compiled_graph_hash, "provider_graph_hash": "a" * 64, "output_sha256": "b" * 64, "prompt_id": "prompt"}
    proof = {"mode": "T2VA", "video_vae_id": "seamless_anime", "video_vae_sha256": SEAMLESS_VAE_SHA256, "graph_hash": workflow.compiled_graph_hash, "provider_graph_hash": smoke["provider_graph_hash"], "output_sha256": smoke["output_sha256"], "prompt_id": "prompt"}
    render = SimpleNamespace(enabled=True, verification="verified", workflow_version_id=workflow.id, evidence_json={"pika_runtime_proof": proof})
    session = registry.session_factory.session
    async def scalar(query):
        entity = query.column_descriptions[0].get("entity")
        if entity is RenderProfileRecord: return render
        if entity is WorkflowCapability: return SimpleNamespace(evidence_json=smoke)
        return workflow
    session.scalar = scalar
    async def resolve():
        return await registry.resolve_video_selector(scope, profile.workflow_selector_id, workflow_version_id=workflow.id, model_id=model, adapter_id=profile.adapter_ids_json[0])
    assert (await resolve()).evidence["video_vae_id"] == "seamless_anime"
    for key in ("video_vae_id", "video_vae_sha256", "graph_hash", "provider_graph_hash", "output_sha256", "prompt_id", "mode"):
        previous = proof[key]
        proof[key] = "wrong"
        with pytest.raises(VideoWorkflowUnavailable): await resolve()
        proof[key] = previous
    workflow.compiled_graph_json = copy.deepcopy(source)
    workflow.compiled_graph_json["5"]["inputs"]["vae_name"] = VIDEO_VAE_FILES["official"]
    with pytest.raises(VideoWorkflowUnavailable): await resolve()


@pytest.mark.asyncio
async def test_registry_projects_relay_only_with_exact_variant_proof():
    import hashlib
    import json
    from generation_studio.comfy import comfy_unet_model_id
    from generation_studio.h3_relay import RECIPE_ID, build_relay_candidate, candidate_runtime_bindings
    from generation_studio.models import RenderProfileRecord, WorkflowCapability
    from generation_studio.pika_h3_flex import SEAMLESS_VAE_SHA256
    from tests.video_contract.test_video_registry_matrix import _registry_fixture, _scope

    scope = _scope()
    graph = build_relay_candidate(recipe_id=RECIPE_ID, method="h3", seed=0, video_vae_id="seamless_anime").graph
    model = comfy_unet_model_id(graph["1"]["inputs"]["unet_name"])
    registry, workflow, profile, _ = _registry_fixture(scope, model_id=model)
    profile.supported_binding_roles_json = []
    workflow.compiled_graph_json = graph
    workflow.compiled_graph_hash = hashlib.sha256(json.dumps(graph, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    workflow.studio_definition_json = {"runtime_bindings": candidate_runtime_bindings(recipe_id=RECIPE_ID, method="h3", video_vae_id="seamless_anime")}
    smoke = {"status": "verified", "source_hash": workflow.compiled_graph_hash, "compiled_graph_hash": workflow.compiled_graph_hash, "provider_graph_hash": "a" * 64, "output_sha256": "b" * 64, "prompt_id": "prompt"}
    proof = {"mode": "T2VA", "video_vae_id": "seamless_anime", "video_vae_sha256": SEAMLESS_VAE_SHA256, "graph_hash": workflow.compiled_graph_hash, "provider_graph_hash": smoke["provider_graph_hash"], "output_sha256": smoke["output_sha256"], "prompt_id": "prompt", "workflow_version_id": workflow.id, "render_profile_id": profile.render_profile_id}
    proof["video_vae_winner_path_sha256"] = "c" * 64
    render = SimpleNamespace(enabled=True, verification="verified", workflow_version_id=workflow.id, evidence_json={"h3_vae_runtime_proof": proof})
    async def scalar(query):
        entity = query.column_descriptions[0].get("entity")
        if entity is RenderProfileRecord: return render
        if entity is WorkflowCapability: return SimpleNamespace(evidence_json=smoke)
        return workflow
    registry.session_factory.session.scalar = scalar
    async def resolve():
        return await registry.resolve_video_selector(scope, profile.workflow_selector_id, workflow_version_id=workflow.id, model_id=model, adapter_id=profile.adapter_ids_json[0])
    assert (await resolve()).evidence["video_vae_id"] == "seamless_anime"
    proof["render_profile_id"] = "rpf_wrong_profile"
    with pytest.raises(VideoWorkflowUnavailable): await resolve()


@pytest.mark.asyncio
async def test_registry_projects_native_only_with_matching_official_and_role_proof(monkeypatch):
    from generation_studio import h3_video_vae
    from generation_studio.comfy import comfy_unet_model_id
    from generation_studio.models import RenderProfileRecord, WorkflowCapability
    from generation_studio.pika_h3_flex import SEAMLESS_VAE_SHA256
    from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph
    from tests.video_contract.test_video_registry_matrix import _registry_fixture, _scope

    official = h3_native_t2va_graph()
    official_hash = h3_video_vae.native_graph_hash(official)
    source = h3_video_vae.build_native_vae_variant(official, official_graph_hash=official_hash, mode="T2VA", video_vae_id="seamless_anime")
    scope = _scope()
    model = comfy_unet_model_id(source["1"]["inputs"]["unet_name"])
    registry, workflow, profile, _ = _registry_fixture(scope, model_id=model)
    profile.supported_binding_roles_json = []
    workflow.compiled_graph_json = source
    workflow.compiled_graph_hash = h3_video_vae.native_graph_hash(source)
    workflow.studio_definition_json = {"runtime_bindings": {"video_vae_id": "seamless_anime", "native_h3_mode": "T2VA", "native_h3_official_workflow_version_id": "wfv_official_native", "native_h3_official_render_profile_id": "rpf_official_native", "native_h3_official_graph_hash": official_hash}}
    smoke = {"status": "verified", "source_hash": workflow.compiled_graph_hash, "compiled_graph_hash": workflow.compiled_graph_hash, "provider_graph_hash": "a" * 64, "output_sha256": "b" * 64, "prompt_id": "prompt"}
    proof = {"mode": "T2VA", "video_vae_id": "seamless_anime", "video_vae_sha256": SEAMLESS_VAE_SHA256, "video_vae_winner_path_sha256": "c" * 64, "graph_hash": workflow.compiled_graph_hash, "provider_graph_hash": smoke["provider_graph_hash"], "output_sha256": smoke["output_sha256"], "prompt_id": "prompt", "workflow_version_id": workflow.id, "render_profile_id": profile.render_profile_id}
    render = SimpleNamespace(enabled=True, verification="verified", workflow_version_id=workflow.id, evidence_json={"h3_vae_runtime_proof": proof, "h3_vae_proven_roles": [], "native_h3_official_video_profile_id": "vpf_official_native"})
    async def official_source(*args, **kwargs): return SimpleNamespace(compiled_graph_json=official)
    monkeypatch.setattr(h3_video_vae, "resolve_official_native_source", official_source)
    async def scalar(query):
        entity = query.column_descriptions[0].get("entity")
        if entity is RenderProfileRecord: return render
        if entity is WorkflowCapability: return SimpleNamespace(evidence_json=smoke)
        return workflow
    registry.session_factory.session.scalar = scalar
    async def resolve(): return await registry.resolve_video_selector(scope, profile.workflow_selector_id, workflow_version_id=workflow.id, model_id=model, adapter_id=profile.adapter_ids_json[0])
    resolved = await resolve()
    assert resolved.evidence["video_vae_id"] == "seamless_anime"
    assert resolved.evidence["native_vae_lineage"]["official_video_profile_id"] == "vpf_official_native"
    render.evidence_json["h3_vae_proven_roles"] = ["first_frame"]
    with pytest.raises(VideoWorkflowUnavailable): await resolve()

@pytest.mark.asyncio
async def test_profile_projection_uses_only_matching_verified_selector():
    from tests.backend.test_video_h3_lora import fixture
    f = fixture()
    f.profile["video_vae_id"] = "seamless_anime"
    row = (await f.store.project_profile_options(f.scope, [f.profile]))[0]
    assert row["video_vae_id"] == "official"
    assert row["h3_denoise_fixed"] == 1.0
    f.selector.evidence["video_vae_id"] = "seamless_anime"
    assert (await f.store.project_profile_options(f.scope, [f.profile]))[0]["video_vae_id"] == "seamless_anime"
    f.selector.evidence["profile_id"] = "vpf_wrong_profile"
    row = (await f.store.project_profile_options(f.scope, [f.profile]))[0]
    assert "video_vae_id" not in row
    assert "h3_denoise_fixed" not in row


@pytest.mark.asyncio
async def test_explicit_choice_requires_h3_even_when_inventory_contains_file():
    class Adapter:
        async def fresh_capabilities(self):
            return SimpleNamespace(available=True, node_input_enums={"VAELoader": {"vae_name": list(VIDEO_VAE_FILES.values())}})
    selector = VideoWorkflowSelector(selector_id="wsl_test_selection", workflow_version_id="wfv_test_selection", model_id="gmd_test_selection", adapter_id="wad_test_selection", render_profile_id="rpf_test_selection", verified=True, evidence={})
    store = InMemoryVideoStore(InMemoryRunQueue(), h3_runtime_adapter=Adapter())
    with pytest.raises(VideoWorkflowUnavailable):
        await store._validate_selection_controls(selector, {"h3_video_vae": "official"})

@pytest.mark.parametrize("extra", [
    {"_h3_mode": "I2VA"}, {"h3_mode": "RF2VA"},
    {"asset_bindings": [{"role": "first_frame"}]},
    {"input_bindings": [{"role": "first_frame"}]},
    {"reference_bindings": [{"role": "reference_picture"}]},
])
def test_relay_preflight_rejects_actual_mode_and_all_binding_aliases(extra):
    from generation_studio.h3_relay import BASE_RECIPE_ID
    from generation_studio.video import VideoSettingsUnsupported, _validate_selector_capability
    selector = VideoWorkflowSelector(
        selector_id="wsl_test_selection", workflow_version_id="wfv_test_selection",
        model_id="gmd_test_selection", adapter_id="wad_test_selection",
        render_profile_id="rpf_test_selection", verified=True,
        evidence={"native_h3": True, "h3_mode": "T2VA", "supported_binding_roles": [],
                  "h3_candidate": {"recipe_id": BASE_RECIPE_ID, "generation_method": "h3", "relay_hires": False}},
    )
    payload = {"prompt": "test", "workflow_selection": {}, "media_settings": {}, **extra}
    with pytest.raises(VideoSettingsUnsupported):
        _validate_selector_capability(selector, payload)
    _validate_selector_capability(selector, {"prompt": "test", "workflow_selection": {}, "media_settings": {}, "_h3_mode": "T2VA"})
