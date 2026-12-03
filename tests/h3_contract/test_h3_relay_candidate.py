import json

import generation_studio.h3_relay as relay
import pytest
from generation_studio.h3_relay import RelayContractError, build_relay_candidate


def build(**kwargs):
    return build_relay_candidate(recipe_id=relay.RECIPE_ID, method="h3", seed=42, **kwargs)


def test_recipe_preserves_preview_and_final_and_separates_dmad():
    result = build()
    g = result.graph
    assert result.preview_output_node == "14" and result.final_output_node == "21"
    assert g["14"]["inputs"]["images"] == ["12", 0]
    assert g["21"]["inputs"]["images"] == ["20", 0]
    assert g["21"]["inputs"]["audio"] == g["14"]["inputs"]["audio"] == ["13", 0]
    assert g["18"]["inputs"]["latent"] == ["11", 0]
    assert g["15"]["inputs"]["model"] == ["1", 0]
    assert g["15"]["inputs"]["strength_model"] == 0.8
    assert g["18"]["inputs"]["model"] == ["16", 0]
    assert (g["18"]["inputs"]["sigma_start"], g["18"]["inputs"]["steps"], g["18"]["inputs"]["window"], g["18"]["inputs"]["anchor_stride"]) == (0.6, 1, 4, 8)
    assert g["9"]["class_type"] == "BetaSamplingScheduler" and g["9"]["inputs"] == {"model": ["2", 0], "steps": 20, "alpha": 0.5, "beta": 0.7}


def test_fast_tail_changes_only_sampler():
    a = build().graph
    b = build_relay_candidate(recipe_id=relay.RECIPE_ID, method="h3_fast_tail", seed=42).graph
    assert b.pop("8")["inputs"] == {"decide_above": 0.79, "tail_steps": 4, "tail_solver": "dpmpp_2m_flow"}
    a.pop("8")
    assert a == b


@pytest.mark.parametrize("method", ["pika_h3_flex", "unknown"])
def test_unsupported_method(method):
    with pytest.raises(RelayContractError):
        build_relay_candidate(recipe_id=relay.RECIPE_ID, method=method, seed=1)


@pytest.mark.parametrize("seed", [-1, True, 2**64])
def test_invalid_seed(seed):
    with pytest.raises(RelayContractError):
        build_relay_candidate(recipe_id=relay.RECIPE_ID, method="h3", seed=seed)


def test_external_upscaler_fails_closed():
    with pytest.raises(RelayContractError):
        build(upscale_model=["1", 0])


@pytest.mark.parametrize("mutation", ["pika", "class", "edge", "dmad"])
def test_tampered_recipe_rejected(monkeypatch, tmp_path, mutation):
    graph = json.loads(relay.RECIPE_PATH.read_text(encoding="utf-8"))
    if mutation == "pika": graph["15"]["inputs"]["model"] = ["8", 0]
    if mutation == "class": graph["18"]["class_type"] = "VAEDecode"
    if mutation == "edge": graph["18"]["inputs"]["latent"] = ["11", 8]
    if mutation == "dmad": graph["15"]["inputs"]["strength_model"] = 0
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(graph), encoding="utf-8")
    monkeypatch.setattr(relay, "RECIPE_PATH", path)
    with pytest.raises(RelayContractError): build()


@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
def test_base_candidate_has_no_relay_dependencies(method):
    result = build_relay_candidate(recipe_id=relay.BASE_RECIPE_ID, method=method, seed=9)
    assert result.preview_output_node is None and result.final_output_node == "14"
    assert not {"H3RelayHires", "LoraLoaderModelOnly", "FastDeropeTAELoader"} & {node["class_type"] for node in result.graph.values()}
    assert result.graph["8"]["class_type"] == ("H3FastTailSampler" if method == "h3_fast_tail" else "KSamplerSelect")
    assert result.graph["9"]["inputs"]["alpha"] == 0.5 and result.graph["9"]["inputs"]["beta"] == 0.7


def test_relay_uses_core_taeh3_loader():
    assert build().graph["17"] == {"class_type": "VAELoader", "inputs": {"vae_name": "taeh3.safetensors"}}

@pytest.mark.parametrize("recipe_id", [relay.BASE_RECIPE_ID, relay.RECIPE_ID])
@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
def test_registry_candidate_compiles_immutable_graph(recipe_id, method):
    from generation_studio.workflow import WorkflowRegistry
    definition = relay.candidate_workflow_definition(recipe_id=recipe_id, method=method)
    record = WorkflowRegistry().register(definition)
    assert record.compiled_graph == build_relay_candidate(recipe_id=recipe_id, method=method, seed=0).graph
    assert len(record.compiled_graph_hash) == 64
    assert record.definition.runtime_bindings["candidate_outputs"]["final"] == ("21" if recipe_id == relay.RECIPE_ID else "14")


def test_base_and_relay_share_the_identical_twenty_step_pass_one():
    for method in ("h3", "h3_fast_tail"):
        base = build_relay_candidate(recipe_id=relay.BASE_RECIPE_ID, method=method, seed=17).graph
        hires = build_relay_candidate(recipe_id=relay.RECIPE_ID, method=method, seed=17).graph
        assert all(hires[node_id] == node for node_id, node in base.items())

@pytest.mark.parametrize("recipe_id", [relay.BASE_RECIPE_ID, relay.RECIPE_ID])
@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
def test_exact_graph_and_metadata_are_certified(recipe_id, method):
    candidate = build_relay_candidate(recipe_id=recipe_id, method=method, seed=0)
    relay.validate_relay_candidate(candidate.graph, recipe_id=recipe_id, method=method)
    metadata = relay.candidate_workflow_definition(recipe_id=recipe_id, method=method).runtime_bindings
    relay.validate_candidate_metadata(metadata, recipe_id=recipe_id, method=method)
    assert metadata["candidate_seed_targets"] == ([{"node_id": "7", "input_name": "noise_seed"}, {"node_id": "18", "input_name": "seed"}] if recipe_id == relay.RECIPE_ID else [{"node_id": "7", "input_name": "noise_seed"}])
    assert metadata["candidate_canvas"]["width"] == 960


def _valid_bound():
    graph = build_relay_candidate(recipe_id=relay.RECIPE_ID, method="h3", seed=101).graph
    graph["6"]["inputs"]["prompt"] = "A public synthetic scene"
    graph["14"]["inputs"]["filename_prefix"] = "studio/run_01/preview"
    graph["21"]["inputs"]["filename_prefix"] = "studio/run_01/final"
    return graph


def _validate_bound(graph, prefixes=None):
    return relay.validate_bound_relay_candidate(graph, recipe_id=relay.RECIPE_ID, method="h3", output_prefixes=prefixes or {"14": "studio/run_01/preview", "21": "studio/run_01/final"})


def test_bound_candidate_accepts_only_trusted_prefix_and_symmetric_audio():
    graph = _valid_bound()
    assert _validate_bound(graph) is None
    del graph["14"]["inputs"]["audio"]
    del graph["21"]["inputs"]["audio"]
    assert _validate_bound(graph) is None


@pytest.mark.parametrize("mutation", ["extra_node", "extra_input", "node_class", "model", "lora", "lora_strength", "edge", "sampler", "shift", "sigma", "window", "anchor", "bool_seed", "seed_mismatch", "canvas", "length", "target", "audio", "codec", "fps_bool", "nan", "prefix", "prompt_null", "prompt_nul"])
def test_bound_candidate_rejects_untrusted_mutations(mutation):
    g = _valid_bound()
    if mutation == "extra_node": g["999"] = {"class_type": "Other", "inputs": {}}
    if mutation == "extra_input": g["6"]["inputs"]["first_frame"] = ["12", 0]
    if mutation == "node_class": g["18"]["class_type"] = "VAEDecode"
    if mutation == "model": g["1"]["inputs"]["unet_name"] = "other.safetensors"
    if mutation == "lora": g["15"]["inputs"]["lora_name"] = "pika.safetensors"
    if mutation == "lora_strength": g["15"]["inputs"]["strength_model"] = 1.0
    if mutation == "edge": g["15"]["inputs"]["model"] = ["2", 0]
    if mutation == "sampler": g["8"]["inputs"]["sampler_name"] = "lcm"
    if mutation == "shift": g["2"]["inputs"]["shift_video"] = 11
    if mutation == "sigma": g["18"]["inputs"]["sigma_start"] = 0.7
    if mutation == "window": g["18"]["inputs"]["window"] = 0
    if mutation == "anchor": g["18"]["inputs"]["anchor_stride"] = 0
    if mutation == "bool_seed": g["7"]["inputs"]["noise_seed"] = True
    if mutation == "seed_mismatch": g["18"]["inputs"]["seed"] = 102
    if mutation == "canvas": g["6"]["inputs"]["width"] = 768
    if mutation == "length": g["6"]["inputs"]["length"] = 125
    if mutation == "target": g["18"]["inputs"]["height"] = 1024
    if mutation == "audio": del g["21"]["inputs"]["audio"]
    if mutation == "codec": g["21"]["inputs"]["codec"] = "VP9"
    if mutation == "fps_bool": g["14"]["inputs"]["frame_rate"] = True
    if mutation == "nan": g["18"]["inputs"]["sigma_start"] = float("nan")
    if mutation == "prefix": g["14"]["inputs"]["filename_prefix"] = "../escape"
    if mutation == "prompt_null": g["6"]["inputs"]["prompt"] = None
    if mutation == "prompt_nul": g["6"]["inputs"]["prompt"] = "bad\0prompt"
    with pytest.raises(RelayContractError): _validate_bound(g)


@pytest.mark.parametrize("prefix", ["../escape", "/absolute", "C:/escape", "folder/../file", "folder\\file", "file.mp4"])
def test_bound_candidate_rejects_unsafe_server_prefix(prefix):
    graph = _valid_bound(); graph["14"]["inputs"]["filename_prefix"] = prefix
    with pytest.raises(RelayContractError): _validate_bound(graph, {"14": prefix, "21": "studio/run_01/final"})


def test_candidate_metadata_tampering_and_pika_are_rejected():
    metadata = relay.candidate_runtime_bindings(recipe_id=relay.RECIPE_ID, method="h3")
    metadata["candidate_seed_targets"].pop()
    with pytest.raises(RelayContractError): relay.validate_candidate_metadata(metadata, recipe_id=relay.RECIPE_ID, method="h3")
    with pytest.raises(RelayContractError): relay.validate_relay_candidate({}, recipe_id=relay.RECIPE_ID, method="pika_h3_flex")

@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
def test_lanczos_candidate_has_its_own_identity_and_certification(method):
    graph = build_relay_candidate(recipe_id=relay.LANCZOS_RECIPE_ID, method=method, seed=0).graph
    relay.validate_relay_candidate(graph, recipe_id=relay.LANCZOS_RECIPE_ID, method=method)
    relay.validate_bound_relay_candidate(graph, recipe_id=relay.LANCZOS_RECIPE_ID, method=method)
    with pytest.raises(RelayContractError): relay.validate_relay_candidate(graph, recipe_id=relay.RECIPE_ID, method=method)
    with pytest.raises(RelayContractError): relay.validate_bound_relay_candidate(graph, recipe_id=relay.RECIPE_ID, method=method)

@pytest.mark.parametrize("method,preview,final,expected_hash", [
    ("h3", "codex_validation/h3_relay_A_20261103/preview", "codex_validation/h3_relay_A_20261103/final", "864da946acf2ef7d0e03fee130ed20a95726da1996a272932ffeef9fbb092ee9"),
    ("h3_fast_tail", "codex_validation/h3_relay_A_20261103/fast_tail_preview", "codex_validation/h3_relay_A_20261103/fast_tail_final", "e69051c3712fdbbf4922c665d02c41800f27c750554ff765f9d1a3ede4c133d0"),
])
def test_bound_validator_matches_public_synthetic_proof_graph_hash(method, preview, final, expected_hash):
    import hashlib
    graph = build_relay_candidate(recipe_id=relay.RECIPE_ID, method=method, seed=101).graph
    graph["6"]["inputs"]["prompt"] = ("A lively hand-drawn anime action scene: two friendly robot couriers race across a sunny rooftop, leap between buildings, and land together. Smooth camera tracking, expressive motion, crisp ink lines. Bright upbeat instrumental music with footsteps and wind sounds.")
    graph["14"]["inputs"]["filename_prefix"] = preview
    graph["21"]["inputs"]["filename_prefix"] = final
    encoded = json.dumps(graph, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    assert hashlib.sha256(encoded).hexdigest() == expected_hash
    relay.validate_bound_relay_candidate(graph, recipe_id=relay.RECIPE_ID, method=method, output_prefixes={"14": preview, "21": final})


def test_relay_rejects_colliding_preview_and_final_prefixes():
    graph = _valid_bound()
    graph["21"]["inputs"]["filename_prefix"] = "studio/run_01/preview"
    with pytest.raises(RelayContractError):
        _validate_bound(graph, {"14": "studio/run_01/preview", "21": "studio/run_01/preview"})


def test_fast_tail_parameter_mutation_is_rejected():
    graph = build_relay_candidate(recipe_id=relay.RECIPE_ID, method="h3_fast_tail", seed=1).graph
    graph["8"]["inputs"]["tail_steps"] = 3
    with pytest.raises(RelayContractError):
        relay.validate_bound_relay_candidate(graph, recipe_id=relay.RECIPE_ID, method="h3_fast_tail")


@pytest.mark.parametrize("recipe_id", [relay.BASE_RECIPE_ID, relay.RECIPE_ID, relay.LANCZOS_RECIPE_ID])
@pytest.mark.parametrize("method", ["h3", "h3_fast_tail"])
def test_seamless_variant_is_certified_without_changing_other_nodes(recipe_id, method):
    from generation_studio.h3_video_vae import VIDEO_VAE_FILES, SEAMLESS_ANIME
    official = build_relay_candidate(recipe_id=recipe_id, method=method, seed=0).graph
    variant = build_relay_candidate(recipe_id=recipe_id, method=method, seed=0, video_vae_id=SEAMLESS_ANIME).graph
    assert variant["4"]["inputs"]["vae_name"] == VIDEO_VAE_FILES[SEAMLESS_ANIME]
    assert {k: v for k, v in variant.items() if k != "4"} == {k: v for k, v in official.items() if k != "4"}
    metadata = relay.candidate_workflow_definition(recipe_id=recipe_id, method=method, video_vae_id=SEAMLESS_ANIME).runtime_bindings
    assert metadata["video_vae_id"] == SEAMLESS_ANIME
    relay.validate_candidate_metadata(metadata, recipe_id=recipe_id, method=method, video_vae_id=SEAMLESS_ANIME)
    relay.validate_relay_candidate(variant, recipe_id=recipe_id, method=method, video_vae_id=SEAMLESS_ANIME)
    relay.validate_bound_relay_candidate(variant, recipe_id=recipe_id, method=method, video_vae_id=SEAMLESS_ANIME)
    with pytest.raises(RelayContractError): relay.validate_relay_candidate(variant, recipe_id=recipe_id, method=method)
    with pytest.raises(RelayContractError): relay.validate_candidate_metadata(metadata, recipe_id=recipe_id, method=method)
    variant["5"]["inputs"]["vae_name"] = "other.safetensors"
    with pytest.raises(RelayContractError): relay.validate_bound_relay_candidate(variant, recipe_id=recipe_id, method=method, video_vae_id=SEAMLESS_ANIME)


def test_seamless_rejects_unknown_ids_and_unrelated_graph_mutation():
    from generation_studio.h3_video_vae import SEAMLESS_ANIME, VIDEO_VAE_FILES
    for value in ("unknown", VIDEO_VAE_FILES[SEAMLESS_ANIME]):
        with pytest.raises(RelayContractError):
            build(video_vae_id=value)
    graph = build(video_vae_id=SEAMLESS_ANIME).graph
    graph["18"]["inputs"]["sigma_start"] = 0.7
    with pytest.raises(RelayContractError):
        relay.validate_bound_relay_candidate(graph, recipe_id=relay.RECIPE_ID, method="h3", video_vae_id=SEAMLESS_ANIME)
