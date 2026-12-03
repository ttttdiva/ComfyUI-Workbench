"""CPU契約: source入力のframe 0を外部slotを増やさず参照する。"""
from graphlib import TopologicalSorter
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace

import pytest

from generation_studio import h3_production_graphs as graphs
from generation_studio.h3_production import ProductionError, digest
from generation_studio.h3_production_runtime import SOURCE_MOTION_ROLES, Profile, WorkflowPin, build_graph
from generation_studio.h3 import render_h3_plain
from generation_studio.h3_character_swap import character_swap_content_mapping


@pytest.fixture
def build(monkeypatch):
    native_node = graphs.node_from_schema

    def synthetic_node(info, class_type, **inputs):
        if class_type == "ImageFromBatch":
            # 公開ComfyUI ImageFromBatchのinput型と名前。
            info[class_type] = {"output": ["IMAGE"], "input": {"required": {
                "image": ["IMAGE"], "batch_index": ["INT", {"default": 0}],
                "length": ["INT", {"default": 1}],
            }}}
            return native_node(info, class_type, **inputs)
        info.setdefault(class_type, {"output": ["ANY"] * 16})
        return {"class_type": class_type, "inputs": inputs}

    monkeypatch.setattr(graphs, "node_from_schema", synthetic_node)

    def make(**options):
        args = dict(model_name="synthetic.safetensors", text_encoder_name="clip.safetensors",
                    video_vae_name="video.safetensors", audio_vae_name="audio.safetensors",
                    width=512, height=1152, steps=8, frame_count=192, context_length=17,
                    audio_context_length=17, generation_fingerprint="synthetic-base",
                    include_refmod_creation=False, masked_video_inpaint=True)
        args.update(options)
        return graphs.build_graphs({}, **args)["generation"]

    return make


def test_default_false_preserves_graph_fingerprint_and_slots(build):
    implicit = build()
    explicit = build(masked_source_input_frame0_reference=False)
    assert implicit.graph == explicit.graph
    assert digest(implicit.graph) == digest(explicit.graph)
    assert implicit.graph["plan"]["inputs"]["generation_fingerprint"] == explicit.graph["plan"]["inputs"]["generation_fingerprint"]
    assert implicit.references == explicit.references
    assert "source_input_frame0" not in implicit.graph


def test_frame0_reference_is_acyclic_and_preserves_target_and_external_slots(build):
    old = build()
    new = build(masked_source_input_frame0_reference=True)
    g = new.graph
    assert g["source_input_frame0"] == {"class_type": "ImageFromBatch", "inputs": {
        "image": ["source_video_components", 0], "batch_index": 0, "length": 1}}
    assert g["conditioning"]["inputs"]["ref_images.ref_image_0"] == ["appearance_reference", 0]
    assert g["conditioning"]["inputs"]["ref_images.ref_image_1"] == ["source_input_frame0", 0]
    assert new.references == old.references
    assert sum(slot.media == "image" for slot in new.references) == 1
    for node in ("source_video", "source_video_components", "source_target", "mask_video",
                 "mask_video_components", "mask", "mask_slice", "mask_preview", "masked_target", "context", "sample"):
        assert g[node] == old.graph[node]
    assert g["source_target"]["inputs"]["latent"] == ["conditioning", 1]
    assert g["context"]["inputs"]["latent"] == ["source_target", 0]
    assert g["masked_target"]["inputs"]["target_latent"] == ["context", 3]
    assert g["sample"]["inputs"]["latent_image"] == ["masked_target", 0]
    assert g["plan"]["inputs"]["generation_fingerprint"] != old.graph["plan"]["inputs"]["generation_fingerprint"]
    assert new.pin("wfv_synthetic").compiled_graph_hash != old.pin("wfv_synthetic").compiled_graph_hash

    edges = {}
    for node_id, node in g.items():
        edges[node_id] = set()
        for value in node["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and type(value[1]) is int:
                assert value[0] in g
                edges[node_id].add(value[0])
    order = list(TopologicalSorter(edges).static_order())
    assert order.index("source_video_components") < order.index("source_input_frame0") < order.index("conditioning")


def test_source_frame0_rejects_static_extra_and_nonmasked_mode(build):
    with pytest.raises(ProductionError) as conflict:
        build(masked_source_input_frame0_reference=True, masked_extra_appearance_files=("extra.png",))
    assert conflict.value.code == "source_frame_reference_conflict"
    with pytest.raises(ProductionError) as wrong_mode:
        build(masked_source_input_frame0_reference=True, masked_video_inpaint=False)
    assert wrong_mode.value.code == "source_frame_reference_requires_masked_inpaint"
    with pytest.raises(ProductionError) as invalid:
        build(masked_source_input_frame0_reference="false")
    assert invalid.value.code == "source_frame_reference_invalid"


def test_fingerprint_distinct_with_motion_guide(build):
    options = dict(masked_motion_guide_file="guide.mp4", masked_motion_guide_base_fingerprint="a" * 64)
    base = build(**options)
    candidate = build(**options, masked_source_input_frame0_reference=True)
    assert base.graph["plan"]["inputs"]["generation_fingerprint"] != candidate.graph["plan"]["inputs"]["generation_fingerprint"]


def test_optional_source_frame_mask_routes_white_generate_to_black_fill(build):
    legacy = build(masked_source_input_frame0_reference=True)
    candidate = build(masked_source_input_frame0_reference=True, masked_source_input_frame0_apply_mask=True)
    g = candidate.graph
    assert g["source_input_mask_frame0"]["inputs"] == {"image": ["mask_video_components", 0], "batch_index": 0, "length": 1}
    assert g["source_input_mask"]["inputs"] == {"image": ["source_input_mask_frame0", 0], "channel": "red"}
    assert g["source_input_mask_fill"]["inputs"] == {"width": 512, "height": 1152, "batch_size": 1, "color": 0}
    assert g["source_input_frame0_masked"]["inputs"] == {
        "destination": ["source_input_frame0", 0], "source": ["source_input_mask_fill", 0],
        "x": 0, "y": 0, "resize_source": True, "mask": ["source_input_mask", 0],
    }
    assert g["conditioning"]["inputs"]["ref_images.ref_image_1"] == ["source_input_frame0_masked", 0]
    assert legacy.graph["conditioning"]["inputs"]["ref_images.ref_image_1"] == ["source_input_frame0", 0]
    assert legacy.references == candidate.references
    assert g["plan"]["inputs"]["generation_fingerprint"] != legacy.graph["plan"]["inputs"]["generation_fingerprint"]


def test_source_frame_mask_requires_explicit_reference(build):
    with pytest.raises(ProductionError) as missing:
        build(masked_source_input_frame0_apply_mask=True)
    assert missing.value.code == "source_frame_mask_requires_reference"
    with pytest.raises(ProductionError) as invalid:
        build(masked_source_input_frame0_apply_mask="true")
    assert invalid.value.code == "source_frame_mask_invalid"


def test_source_motion_role_connects_independent_interval_without_extra_slot(build):
    base = build(frame_count=175)
    template = build(frame_count=175, masked_motion_guide_role="source-motion")
    graph = template.graph
    assert graph["conditioning"]["inputs"]["ref_videos.ref_video_0"] == ["source_motion_interval", 0]
    assert "ref_video_audios.ref_video_audio_0" not in graph["conditioning"]["inputs"]
    assert graph["source_motion_interval"]["inputs"] == {
        "state": ["current", 0], "source_frames": ["source_video_components", 0],
        "source_fps": ["source_video_components", 2], "width": ["current", 8],
        "height": ["current", 9], "crop": "center"}
    assert graph["source_target"]["inputs"]["latent"] == ["conditioning", 1]
    assert graph["masked_target"]["inputs"]["target_latent"] == ["context", 3]
    assert template.references == base.references
    assert "motion_guide_video" not in graph
    assert graph["plan"]["inputs"]["generation_fingerprint"] != base.graph["plan"]["inputs"]["generation_fingerprint"]
    dependencies = {key: {value[0] for value in node["inputs"].values()
                    if isinstance(value, list) and len(value) == 2 and value[0] in graph}
                    for key, node in graph.items()}
    list(TopologicalSorter(dependencies).static_order())


@pytest.mark.parametrize("options", [
    {"masked_motion_guide_role": "bad"},
    {"masked_motion_guide_role": "source-motion", "masked_video_inpaint": False},
    {"masked_motion_guide_role": "source-motion", "masked_motion_guide_file": "studio_source.mp4"},
    {"masked_motion_guide_role": "source-motion", "masked_motion_guide_file": "other.mp4"},
    {"masked_motion_guide_role": "source-motion", "masked_depth_guide_file": "depth.mp4"},
    {"masked_motion_guide_role": "source-motion", "masked_motion_guide_base_fingerprint": "a" * 64},
    {"masked_motion_guide_role": "source-motion", "reference_video_input": True},
])
def test_source_motion_rejects_invalid_combinations(build, options):
    with pytest.raises(ProductionError):
        build(**options)


def _request():
    return {"action": "generate", "profile": {"adapter_revision": "context-loop/0.7"},
            "native_run_name": "synthetic", "brief": " 前置き ‘引用’\n次行 \n",
            "scenes": [{"scene_id": "scene_1", "prompt": " 行 ‘猫’\n終わり \n",
                        "frame_count": 175, "seed": "123"}], "scene_index": 1}


def test_existing_renderer_uses_same_subject_role_format():
    content = character_swap_content_mapping()
    rendered = render_h3_plain(content)
    for role in content["subject_definitions"]:
        assert f"{role['label']}: {role['description']}" in rendered
    assert SOURCE_MOTION_ROLES.startswith("subject_definitions:\n\n<Video 1>:")
    assert "\n\n<Picture 1>:" in SOURCE_MOTION_ROLES


def test_source_motion_role_plan_resume_and_graph_contract(build):
    template = build(frame_count=175, masked_motion_guide_role="source-motion")
    pin = template.pin("wfv_synthetic")
    request = _request()
    before = deepcopy(request)
    first = build_graph(template.graph, pin, request)
    repeated = build_graph(template.graph, pin, request)
    assert request == before and first == repeated
    inputs = first["plan"]["inputs"]
    plan = json.loads(inputs["plan_json"])
    assert plan["prompt_prefix"] == SOURCE_MOTION_ROLES + "\n\n" + request["brief"]
    assert plan["prompt_prefix"].count(SOURCE_MOTION_ROLES) == 1
    assert plan["shots"][0]["prompt"] == request["scenes"][0]["prompt"]
    assert plan["shots"][0]["length"] == 175 and plan["shots"][0]["seed"] == 123
    assert SOURCE_MOTION_ROLES.index("<Video 1>") < SOURCE_MOTION_ROLES.index("<Picture 1>")
    resumed = build_graph(template.graph, pin, {**request, "action": "resume", "saved_plan_inputs": inputs})
    assert resumed["plan"]["inputs"]["plan_json"] == inputs["plan_json"]
    for name in ("source_motion_interval", "source_target", "mask", "mask_slice", "masked_target"):
        assert first[name] == template.graph[name]
    assert pin.model_dump()["prompt_role"] == "source-motion-v1"
    base = build(frame_count=175).graph["plan"]["inputs"]["generation_fingerprint"]
    old = digest({"base_generation_fingerprint": base, "masked_motion_guide_role": "source-motion"})
    assert inputs["generation_fingerprint"] == digest({"base_generation_fingerprint": base,
        "masked_motion_guide_role": "source-motion", "prompt_role_contract": "source-motion-v1"})
    assert inputs["generation_fingerprint"] != old
    with pytest.raises(ProductionError, match="保存設定"):
        build_graph(template.graph, pin, {**request, "action": "resume",
            "saved_plan_inputs": {**inputs, "generation_fingerprint": old}})
    with pytest.raises(ProductionError, match="保存設定"):
        build_graph(template.graph, pin, {**request, "action": "resume",
            "saved_plan_inputs": {k: v for k, v in inputs.items() if k != "generation_fingerprint"}})


@pytest.mark.parametrize("change", ["image", "video", "prompt", "interval", "source"])
def test_source_motion_role_rejects_mismatched_wiring(build, change):
    template = build(masked_motion_guide_role="source-motion")
    graph = deepcopy(template.graph)
    if change == "image":
        graph["conditioning"]["inputs"]["ref_images.ref_image_0"] = ["source_input_frame0", 0]
    elif change == "video":
        graph["conditioning"]["inputs"]["ref_videos.ref_video_0"] = ["source_video_components", 0]
    elif change == "prompt":
        graph["conditioning"]["inputs"]["prompt"] = ["current", 3]
    elif change == "interval":
        graph["source_motion_interval"]["inputs"]["source_fps"] = ["current", 0]
    else:
        graph["source_video_components"]["inputs"]["video"] = ["mask_video", 0]
    with pytest.raises(ProductionError) as exc:
        build_graph(graph, template.pin("wfv_synthetic"), _request())
    assert exc.value.code == "prompt_role_binding_invalid"


@pytest.mark.parametrize("options", [{}, {"masked_motion_guide_file": "guide.mp4"},
    {"masked_depth_guide_file": "depth.mp4"}, {"masked_video_inpaint": False, "reference_video_input": True}])
def test_other_modes_do_not_add_roles(build, options):
    template = build(**options)
    pin = template.pin("wfv_synthetic")
    assert "prompt_role" not in pin.model_dump()
    request = _request()
    plan = json.loads(build_graph(template.graph, pin, request)["plan"]["inputs"]["plan_json"])
    assert plan["prompt_prefix"] == request["brief"]
    assert plan["shots"][0]["prompt"] == request["scenes"][0]["prompt"]


@pytest.mark.parametrize("legacy", [False, True])
def test_source_motion_rejects_roleless_pin_with_either_fingerprint(build, legacy):
    template = build(masked_motion_guide_role="source-motion")
    graph = deepcopy(template.graph)
    if legacy:
        base = build().graph["plan"]["inputs"]["generation_fingerprint"]
        graph["plan"]["inputs"]["generation_fingerprint"] = digest({
            "base_generation_fingerprint": base, "masked_motion_guide_role": "source-motion"})
    raw = template.pin("wfv_synthetic").model_dump()
    raw.pop("prompt_role")
    raw["compiled_graph_hash"] = digest(graph)
    with pytest.raises(ProductionError) as exc:
        build_graph(graph, WorkflowPin.model_validate(raw), _request())
    assert exc.value.code == "prompt_role_binding_invalid"


@pytest.mark.parametrize("change", ["swap", "image_type", "image_source", "current", "mask", "width", "crop", "extra_video"])
def test_source_motion_rejects_slot_and_topology_mismatch(build, change):
    template = build(masked_motion_guide_role="source-motion")
    graph = deepcopy(template.graph)
    raw = template.pin("wfv_synthetic").model_dump()
    if change == "swap":
        raw["references"][1]["source"], raw["references"][2]["source"] = raw["references"][2]["source"], raw["references"][1]["source"]
    elif change == "image_type":
        raw["references"][0]["media"] = "video"
    elif change == "image_source":
        raw["references"][0]["source"] = {"node": "mask_video", "input": "file"}
    elif change == "current":
        graph["current"]["inputs"]["state"] = ["start", 0]
    elif change == "mask":
        graph["mask_video_components"]["inputs"]["video"] = ["source_video", 0]
    elif change == "width":
        graph["source_motion_interval"]["inputs"]["width"] = ["current", 9]
    elif change == "crop":
        graph["source_motion_interval"]["inputs"]["crop"] = "other"
    else:
        graph["conditioning"]["inputs"]["ref_videos.ref_video_1"] = ["mask_video_components", 0]
    raw["compiled_graph_hash"] = digest(graph)
    with pytest.raises(ProductionError) as exc:
        build_graph(graph, WorkflowPin.model_validate(raw), _request())
    assert exc.value.code == "prompt_role_binding_invalid"


def test_source_motion_optional_frame_cannot_be_replaced(build):
    template = build(masked_motion_guide_role="source-motion", masked_source_input_frame0_reference=True)
    graph = deepcopy(template.graph)
    graph["source_input_frame0"]["inputs"]["image"] = ["mask_video_components", 0]
    with pytest.raises(ProductionError) as exc:
        build_graph(graph, template.pin("wfv_synthetic"), _request())
    assert exc.value.code == "prompt_role_binding_invalid"


@pytest.mark.parametrize("options", [
    {"masked_source_input_frame0_reference": True},
    {"masked_source_input_frame0_reference": True, "masked_source_input_frame0_apply_mask": True},
    {"masked_extra_appearance_files": ("extra.png",)},
])
def test_source_motion_existing_optional_image_bindings(build, options):
    template = build(masked_motion_guide_role="source-motion", **options)
    result = build_graph(template.graph, template.pin("wfv_synthetic"), _request())
    assert result["conditioning"] == template.graph["conditioning"]


@pytest.mark.parametrize("case", ["valid", "swapped", "invalid_crop"])
@pytest.mark.asyncio
async def test_candidate_profile_roundtrip_worker_preparation(monkeypatch, case):
    import test_masked_initial_provision as author
    from generation_studio import h3_production_execution as execution, h3_production_submission as submission
    from generation_studio import h3_production_editorial as editorial
    from generation_studio.comfy import ComfyAdapterError

    spec, refs = author.inputs.__wrapped__(monkeypatch)
    refs = [refs[0], *refs[-2:]]
    spec["graph_settings"]["masked_motion_guide_role"] = "source-motion"
    spec["snapshot"]["brief"] = "合成 ‘引用’\n先頭 \n"
    spec["snapshot"]["scenes"][0]["prompt"] = "合成 ‘場面’\n末尾 \n"
    original = deepcopy(spec)
    candidate = author.mod.build_candidate(spec, {}, refs)
    graph_template = deepcopy(candidate["templates"]["generation"].graph)
    profile = Profile.model_validate_json(candidate["profile"].model_dump_json())
    if case != "valid":
        raw = profile.model_dump(mode="json")
        if case == "swapped":
            slots = raw["generation"]["references"]
            slots[1]["source"], slots[2]["source"] = slots[2]["source"], slots[1]["source"]
        else:
            graph_template["source_motion_interval"]["inputs"]["crop"] = "other"
            graph_template["source_target"]["inputs"]["crop"] = "other"
            raw["generation"]["compiled_graph_hash"] = digest(graph_template)
        profile = Profile.model_validate(raw)
    frozen = profile.model_dump(mode="json")
    payloads = [(b"synthetic image", "image/png"), (b"synthetic source", "video/mp4"), (b"synthetic mask", "video/mp4")]
    media = {f"ast_synthetic_{i}": value for i, value in enumerate(payloads)}
    references = [{"asset_id": key, "reference_id": "h3ref_" + str(i+1)*32, "revision": 1,
                   "checksum": hashlib.sha256(value[0]).hexdigest(), "mime_type": value[1], "strength": 1}
                  for i, (key, value) in enumerate(media.items())]
    snapshot = {**spec["snapshot"], "profile": frozen, "profile_checksum": digest(profile),
                "references": references, "production_id": "h3prod_synthetic", "revision": 1, "scene_id": "shot1"}
    async def noop(*_): return None
    monkeypatch.setattr(submission, "validate_intent", noop)
    monkeypatch.setattr(editorial, "ensure_scene_editorial", noop)
    monkeypatch.setattr(execution, "ExecutionManifest", lambda **value: value)
    staged = []
    class Adapter:
        async def stage_image_input(self, name, data, mime): staged.append(name); return name
        async def stage_video_input(self, name, data, mime): staged.append(name); return name
    class Profiles:
        def get(self, *_): return profile
        async def verify(self, *_): return None
    resolved = []
    async def resolve(scope, *, source_type, source_id, expected_checksum):
        resolved.append(source_id)
        data, mime = media[source_id]
        assert source_type == "asset" and hashlib.sha256(data).hexdigest() == expected_checksum
        return data, mime
    worker = SimpleNamespace(scope=SimpleNamespace(workspace_id=profile.workspace_id, project_id=profile.project_id),
        adapter=Adapter(), h3_production_profiles=Profiles(), _resolve_h3_media_bytes=resolve,
        _manifest_for_workflow=lambda *_: SimpleNamespace(provenance={}, model_dump=lambda **_: {"provenance": {}}))
    run = SimpleNamespace(run_id="run_synthetic", prompt_id=None,
        request_json={"h3_production": snapshot, "prompt": "synthetic", "seed": 1, "input_asset_ids": list(media)})
    if case != "valid":
        with pytest.raises(ComfyAdapterError) as exc:
            await execution.prepare_execution(worker, run, graph_template,
                {"compiled_graph_hash": profile.generation.compiled_graph_hash}, None)
        assert isinstance(exc.value.__cause__, ProductionError)
        assert exc.value.__cause__.code == "prompt_role_binding_invalid" and staged == [] and resolved == []
        assert spec == original and profile.model_dump(mode="json") == frozen
        return
    graph, _ = await execution.prepare_execution(worker, run, graph_template,
        {"compiled_graph_hash": profile.generation.compiled_graph_hash}, None)
    plan = json.loads(graph["plan"]["inputs"]["plan_json"])
    assert plan["prompt_prefix"] == SOURCE_MOTION_ROLES + "\n\n" + original["snapshot"]["brief"]
    assert plan["shots"][0]["prompt"] == original["snapshot"]["scenes"][0]["prompt"]
    assert graph["source_video"]["inputs"]["file"] == staged[1]
    assert graph["mask_video"]["inputs"]["file"] == staged[2]
    assert graph["conditioning"]["inputs"]["prompt"] == ["current", 4]
    assert graph["current"]["inputs"]["state"] == ["start", 1]
    assert spec == original and profile.model_dump(mode="json") == frozen


@pytest.mark.parametrize("crop", ["center", "disabled", None])
def test_source_motion_native_crop_values_and_default(build, crop):
    template = build(masked_motion_guide_role="source-motion", masked_source_crop=crop or "center")
    graph = deepcopy(template.graph)
    if crop is None:
        graph["source_motion_interval"]["inputs"].pop("crop")
        graph["source_target"]["inputs"].pop("crop")
    before = deepcopy(graph)
    result = build_graph(graph, template.pin("wfv_synthetic"), _request())
    assert graph == before
    assert result["source_motion_interval"] == before["source_motion_interval"]
    assert result["plan"]["inputs"]["generation_fingerprint"] == before["plan"]["inputs"]["generation_fingerprint"]
