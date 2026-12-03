import copy
from types import SimpleNamespace

import pytest

from generation_studio.h3_native_vae_operator import build_native_registration
from generation_studio.h3_video_vae import native_graph_hash, video_vae_filename
from tests.h3_contract.h3_graph_fixtures import h3_native_rf2va_graph, h3_native_t2va_graph


@pytest.mark.parametrize('field', ['workflow_selector_ids_json', 'workflow_version_ids_json',
    'render_profile_ids_json', 'generation_model_ids_json', 'adapter_ids_json', 'enabled', 'verification'])
def test_reverse_capability_rejects_missing_or_unverified_association(field):
    from generation_studio.h3_native_vae_operator import _matches_official_capability
    video = SimpleNamespace(workflow_selector_id='sel', workflow_version_id='wfv', render_profile_id='rpf',
                            generation_model_ids_json=['model'], adapter_ids_json=['adapter'])
    capability = SimpleNamespace(workflow_selector_ids_json=['sel'], workflow_version_ids_json=['wfv'],
        render_profile_ids_json=['rpf'], generation_model_ids_json=['model'], adapter_ids_json=['adapter'],
        enabled=True, verification='verified')
    assert _matches_official_capability(capability, video)
    setattr(capability, field, False if field == 'enabled' else 'unverified' if field == 'verification' else [])
    assert not _matches_official_capability(capability, video)


@pytest.mark.parametrize("mode", ["T2VA", "I2VA", "L2VA", "FL2VA", "RF2VA"])
def test_registration_preserves_official_source_and_pins_variant(mode):
    graph = h3_native_rf2va_graph() if mode == "RF2VA" else h3_native_t2va_graph()
    definition = {"runtime_bindings": {}, "required_models": ["unet", video_vae_filename(), "audio"], "graph_template": graph}
    official = SimpleNamespace(id="wfv_official", compiled_graph_json=graph,
                               compiled_graph_hash=native_graph_hash(graph), studio_definition_json=definition)
    before = copy.deepcopy(definition)
    plan = build_native_registration(official, official_render_profile_id="rpf_official", mode=mode)
    assert definition == before
    assert plan["definition"]["runtime_bindings"] == {"video_vae_id": "seamless_anime", "native_h3_mode": mode,
        "native_h3_official_workflow_version_id": "wfv_official", "native_h3_official_render_profile_id": "rpf_official",
        "native_h3_official_graph_hash": native_graph_hash(graph)}
    assert plan["definition"]["required_models"] == ["unet", video_vae_filename("seamless_anime"), "audio"]
    assert plan["graph_hash"] == native_graph_hash(plan["api_graph"])


def test_registration_rejects_untrusted_or_ambiguous_metadata():
    graph = h3_native_t2va_graph()
    official = SimpleNamespace(id="wfv_official", compiled_graph_json=graph, compiled_graph_hash=native_graph_hash(graph),
        studio_definition_json={"runtime_bindings": {}, "required_models": [video_vae_filename()]})
    for choice in ("official", "arbitrary.safetensors"):
        with pytest.raises(ValueError):
            build_native_registration(official, official_render_profile_id="rpf_official", mode="T2VA", video_vae_id=choice)
    official.studio_definition_json["runtime_bindings"] = {"unknown": True}
    with pytest.raises(ValueError):
        build_native_registration(official, official_render_profile_id="rpf_official", mode="T2VA")
    official.studio_definition_json = {"required_models": [video_vae_filename(), video_vae_filename()]}
    with pytest.raises(ValueError):
        build_native_registration(official, official_render_profile_id="rpf_official", mode="T2VA")

@pytest.mark.asyncio
async def test_stage_refuses_unverified_official_video(monkeypatch):
    import generation_studio.h3_native_vae_operator as operator
    official = SimpleNamespace()
    async def source(*args, **kwargs):
        return official
    async def rows(*args, **kwargs):
        return official, SimpleNamespace(), SimpleNamespace(enabled=True, verification="unverified")
    monkeypatch.setattr(operator, "resolve_official_native_source", source)
    monkeypatch.setattr(operator, "_rows", rows)
    scope = SimpleNamespace(can_admin=lambda: True, workspace_id="wsp_test", project_id="prj_test")
    with pytest.raises(ValueError, match="official video profile"):
        await operator.stage_native_variant(None, scope, official_workflow_id="wfv_official01",
            official_render_id="rpf_official01", official_video_id="vpf_official01", official_hash="a" * 64,
            mode="T2VA", workflow_id="wfv_candidate1", render_id="rpf_candidate1", video_id="vpf_candidate1", proven_roles=[])


@pytest.mark.asyncio
async def test_promotion_rejects_fabricated_metadata_before_proof(monkeypatch):
    import generation_studio.h3_native_vae_operator as operator
    import generation_studio.workflow as registry
    async def rows(*args, **kwargs):
        return (SimpleNamespace(immutable=True, studio_definition_json={"runtime_bindings": {"video_vae_id": "seamless_anime"}}),
                SimpleNamespace(), SimpleNamespace())
    monkeypatch.setattr(operator, "_rows", rows)
    monkeypatch.setattr(registry, "_assert_immutable_hashes", lambda row: None)
    scope = SimpleNamespace(can_admin=lambda: True)
    with pytest.raises(ValueError, match="metadata"):
        await operator.promote_native_variant(None, scope, workflow_id="wfv_test", render_id="rpf_test", video_id="vpf_test", adapter=None, probe_output=lambda _: None)


def test_fl2va_promotion_requires_variant_receipt_and_matching_output(monkeypatch):
    import generation_studio.video_mode_evidence as evidence
    from generation_studio.h3_native_vae_operator import _verify_fl2va_proof
    observed = {}
    class Proof:
        output_sha256 = "a" * 64
        def model_dump(self, *, mode):
            return {"mode": "FL2VA", "output_sha256": self.output_sha256}
    def verify(**kwargs):
        observed.update(kwargs)
        return Proof()
    monkeypatch.setattr(evidence, "verify_fl2va_registry_evidence", verify)
    args = dict(selector="sel_variant", workflow_id="wfv_variant", source_hash="b" * 64,
                model_ids=["model"], output_sha256="a" * 64)
    with pytest.raises(ValueError, match="strict Registry receipt"):
        _verify_fl2va_proof(smoke={"status": "verified"}, **args)
    result = _verify_fl2va_proof(smoke={"video_mode_evidence": {"mode": "FL2VA"}}, **args)
    assert result["mode"] == "FL2VA"
    assert observed["selector"]["selector_id"] == "sel_variant"
    assert observed["selector"]["workflow_version_id"] == "wfv_variant"
    assert observed["workflow_version"]["compiled_graph_hash"] == "b" * 64
    with pytest.raises(ValueError, match="output differs"):
        _verify_fl2va_proof(smoke={"video_mode_evidence": {"mode": "FL2VA"}}, **{**args, "output_sha256": "c" * 64})


def test_legacy_fl2va_missing_vae_inventory_adds_only_variant_weight():
    graph = h3_native_t2va_graph()
    definition = {"required_models": ["legacy-unet"], "graph_template": graph}
    official = SimpleNamespace(id="wfv_official", compiled_graph_json=graph,
        compiled_graph_hash=native_graph_hash(graph), studio_definition_json=definition)
    before = copy.deepcopy(definition)
    plan = build_native_registration(official, official_render_profile_id="rpf_official", mode="FL2VA")
    assert plan["definition"]["required_models"] == ["legacy-unet", video_vae_filename("seamless_anime")]
    assert definition == before


@pytest.mark.asyncio
async def test_promotion_requires_video_probe():
    from generation_studio.h3_native_vae_operator import promote_native_variant
    scope = SimpleNamespace(can_admin=lambda: True)
    with pytest.raises(ValueError, match="trusted video probe"):
        await promote_native_variant(None, scope, workflow_id="wfv_test", render_id="rpf_test",
                                     video_id="vpf_test", adapter=None, probe_output=None)
