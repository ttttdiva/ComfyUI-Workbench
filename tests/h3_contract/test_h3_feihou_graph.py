"""FeiHou の参照は manifest 名だけでなく実 socket に届く。"""
import pytest

from generation_studio import h3_feihou_graph as feihou
from generation_studio.h3_production import ProductionError


@pytest.fixture
def schema(monkeypatch):
    def node(_schema, kind, **inputs):
        return {"class_type": kind, "inputs": inputs}
    monkeypatch.setattr(feihou, "node_from_schema", node)
    names = ("FeiHouEasyH3RemixLoader FeiHouEasyH3MediaBridge LoadImage LoadVideo LoadAudio "
             "MiniMaxH3RefModsLoader MiniMaxH3RefModExtract VAELoader FeiHouEasyH3Setup FeiHouEasyH3SampleEnhancer1st RandomNoise "
             "SamplerCustomAdvanced FeiHouEasyH3SampleEnhancer2nd FeiHouEasyH3Output VAEDecode "
             "VAEDecodeAudio CreateVideo SaveVideo").split()
    return {name: {"output": ["*"] * 10} for name in names}


def build(schema, **kwargs):
    return feihou.build_feihou_graph(schema, model_name="FeiHou_MiniMax-H3_Remix_v0.6_int8_convrot_v2.safetensors", text_encoder_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        video_vae_name="video_vae", audio_vae_name="audio_vae", latent_upscaler_name="upscaler",
        prompt="shot", seed=7, width=640, height=384, **kwargs)


def test_reference_edges_and_two_pass(schema):
    graph = build(schema, images=tuple(f"image{i}.png" for i in range(9)),
        videos=tuple(f"video{i}.mp4" for i in range(3)),
        audios=tuple(f"audio{i}.wav" for i in range(3)), refmods=(("portrait", 0.8),))
    media = graph["media"]["inputs"]
    for kind, count in (("image", 9), ("video", 3), ("audio", 3)):
        for index in range(1, count + 1):
            assert media[f"{kind}_{index}"] == [f"{kind}_{index}", 0]
    assert graph["setup"]["inputs"]["refmods"] == ["refmods", 0]
    assert graph["setup"]["inputs"]["mode"] == "reference"
    assert graph["first"]["inputs"]["sampler_name"] == "euler"
    assert graph["first"]["inputs"]["scheduler"] == "beta"
    assert graph["first"]["inputs"]["first_steps"] == 4
    assert graph["second"]["inputs"]["1st_latent"] == ["sample_first", 1]
    assert graph["second"]["inputs"]["second_steps"] == 4
    assert graph["second"]["inputs"]["upscale_by"] == 2
    assert graph["sample_second"]["inputs"]["noise"] == ["noise", 0]


def test_keyframe_mode_and_conflict(schema):
    graph = build(schema, first_frame="first.png", last_frame="last.png")
    assert graph["setup"]["inputs"]["mode"] == "image"
    assert graph["media"]["inputs"]["image_1"] == ["image_1", 0]
    assert graph["media"]["inputs"]["image_2"] == ["image_2", 0]
    assert "model" not in graph["second"]["inputs"]
    with pytest.raises(ProductionError):
        build(schema, first_frame="first.png", images=("ref.png",))
    with pytest.raises(ProductionError):
        build(schema, images=("../ref.png",))


def test_inline_refmod_binds_single_image_without_media_duplicate(schema):
    graph = build(schema, images=("ref.png",), inline_refmod=True)
    assert "image_1" not in graph["media"]["inputs"]
    assert graph["refmod_vae"]["inputs"]["vae_name"] == "video_vae"
    extract = graph["refmod_extract"]["inputs"]
    assert extract["refs_image.ref_image_0"] == ["image_1", 0]
    assert extract["vae"] == ["refmod_vae", 0]
    assert extract["mode"] == "Full Reference" and extract["save"] is False
    assert graph["setup"]["inputs"]["refmods"] == ["refmod_extract", 0]
    assert graph["setup"]["inputs"]["mode"] == "reference"
    assert build(schema, images=("ref.png",)) == build(schema, images=("ref.png",), inline_refmod=False)


@pytest.mark.parametrize("inputs", [
    {}, {"images": ("a.png", "b.png")}, {"images": ("a.png",), "videos": ("v.mp4",)},
    {"images": ("a.png",), "audios": ("a.wav",)},
    {"images": ("a.png",), "refmods": (("other", 1.0),)},
    {"images": ("a.png",), "first_frame": "f.png"},
    {"images": ("a.png",), "last_frame": "l.png"},
])
def test_inline_refmod_rejects_incompatible_inputs(schema, inputs):
    with pytest.raises(ProductionError):
        build(schema, inline_refmod=True, **inputs)


def test_inline_refmod_rejects_unverified_bf16(schema):
    with pytest.raises(ProductionError):
        feihou.build_feihou_graph(schema,
            model_name="FeiHou_MiniMax-H3_Remix_v0.6.safetensors",
            text_encoder_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            video_vae_name="video_vae", audio_vae_name="audio_vae", latent_upscaler_name="upscaler",
            prompt="shot", seed=7, width=640, height=384, images=("ref.png",), inline_refmod=True)
