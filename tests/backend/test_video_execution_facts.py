"""動画workerのbound graphから実績情報だけを投影するpure helperの回帰。"""

from __future__ import annotations

from typing import Any

from generation_studio.video_execution_facts import build_video_execution_facts

CHECKSUM = "a" * 64


def _request(*, prompt: str | None = "a quiet lake") -> dict[str, Any]:
    return {
        "prompt": prompt,
        "seed": None,
        "video_mode": "manual",
        "h3_mode": "I2VA",
        "media_settings": {
            "duration_ms": 1000,
            "fps": 24,
            "width": 640,
            "height": 360,
            "codec": "h264",
            "audio": {"enabled": False, "codec": "none"},
        },
        "asset_bindings": [
            {
                "source_type": "asset",
                "source_id": "ast_source01",
                "source_checksum": CHECKSUM,
                "media_type": "image",
                "role": "first_frame",
                "label": "<Picture 1>",
            },
            {
                "source_type": "output_version",
                "source_id": "outv_parent01",
                "source_checksum": "b" * 64,
                "media_type": "video",
                "role": "reference_video",
                "label": "<Video 1>",
            },
        ],
    }


def _prompt_binding() -> dict[str, Any]:
    return {"named_inputs": {"prompt": [{"node_id": "prompt", "input_name": "text"}]}}


def test_bound_graph_reports_zero_seed_even_when_static_request_seed_is_none() -> None:
    graph = {
        "model": {"class_type": "UNETLoader", "inputs": {"unet_name": "diffusion_models/wan.safetensors"}},
        "prompt": {"class_type": "CLIPTextEncode", "inputs": {"text": "a quiet lake"}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
    }

    facts = build_video_execution_facts(_request(), graph, _prompt_binding())

    assert facts["prompt"] == "a quiet lake"
    assert facts["prompt_provenance"] == "consistent"
    assert facts["actual_seed"] == 0
    assert facts["actual_seeds"] == [0]
    assert facts["seed_provenance"] == "unreported"
    assert facts["seed_status"] == "reported"
    assert facts["seed_evidence"] == "comfy_bound_graph"


def test_multiple_noise_seeds_are_explicitly_unreported_and_never_collapsed() -> None:
    graph = {
        "sampler_a": {"class_type": "KSampler", "inputs": {"seed": 11}},
        "sampler_b": {"class_type": "KSamplerAdvanced", "inputs": {"noise_seed": 22}},
    }

    facts = build_video_execution_facts(_request(prompt=None), graph)

    assert facts["actual_seed"] is None
    assert facts["actual_seeds"] == [11, 22]
    assert facts["noise_seeds"] == [11, 22]
    assert facts["seed_status"] == "multiple"
    assert facts["seed_provenance"] == "unreported"


def test_native_h3_conditioning_prompt_is_actual_when_it_matches_request() -> None:
    graph = {
        "h3": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {"prompt": "a quiet lake"},
        },
    }

    facts = build_video_execution_facts(_request(), graph)

    assert facts["prompt"] == "a quiet lake"
    assert facts["prompt_provenance"] == "consistent"


def test_native_h3_conditioning_prompt_mismatch_is_unknown() -> None:
    graph = {
        "h3": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {"prompt": "a different lake"},
        },
    }

    facts = build_video_execution_facts(_request(), graph)

    assert facts["prompt"] is None
    assert facts["prompt_provenance"] == "mismatch"


def test_overlong_h3_prompt_remains_safe_unknown() -> None:
    long_prompt = "p" * 20_001
    request = _request(prompt=long_prompt)
    graph = {
        "h3": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {"prompt": long_prompt},
        },
    }

    facts = build_video_execution_facts(request, graph)

    assert facts["prompt"] is None
    assert facts["prompt_provenance"] == "unreported"


def test_negative_prompt_is_recorded_only_from_declared_connected_clip_node() -> None:
    request = _request()
    request["negative_prompt"] = "request negative"
    graph = {
        "negative": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "connected negative"},
        },
    }

    unbound = build_video_execution_facts(request, graph)
    connected = build_video_execution_facts(
        request,
        graph,
        {"scalar_inputs": {"negative_prompt": [{"node_id": "negative", "input_name": "text"}]}},
    )

    assert unbound["negative_prompt"] is None
    assert unbound["negative_prompt_provenance"] == "unreported"
    assert connected["negative_prompt"] is None
    assert connected["negative_prompt_provenance"] == "mismatch"

    request["negative_prompt"] = "connected negative"
    connected = build_video_execution_facts(
        request,
        graph,
        {"named_inputs": {"negative_prompt": [{"node_id": "negative", "input_name": "text"}]}},
    )
    assert connected["negative_prompt"] == "connected negative"
    assert connected["negative_prompt_provenance"] == "bound_graph"


def test_models_and_model_only_loras_preserve_bound_order_and_strength() -> None:
    graph = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan/high.safetensors"}},
        "lora_a": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"lora_name": "loras/motion-a.safetensors", "strength_model": 0.35},
        },
        "lora_b": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"lora_name": "loras/motion-b.safetensors", "strength_model": 1.25},
        },
        "checkpoint": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "checkpoints/aux.safetensors"},
        },
    }

    facts = build_video_execution_facts(_request(), graph)

    assert [item["lora_name"] for item in facts["loras"]] == [
        "loras/motion-a.safetensors",
        "loras/motion-b.safetensors",
    ]
    assert [item["strength_model"] for item in facts["loras"]] == [0.35, 1.25]
    assert [item["model_name"] for item in facts["models"]] == [
        "wan/high.safetensors",
        "checkpoints/aux.safetensors",
    ]


def test_sources_are_identity_checksum_links_and_processing_intent_is_small() -> None:
    graph = {"noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 7}}}

    facts = build_video_execution_facts(_request(), graph)

    assert facts["source_bindings"] == [
        {
            "source_type": "asset",
            "source_id": "ast_source01",
            "source_checksum": CHECKSUM,
            "media_type": "image",
            "role": "first_frame",
        },
        {
            "source_type": "output_version",
            "source_id": "outv_parent01",
            "source_checksum": "b" * 64,
            "media_type": "video",
            "role": "reference_video",
        },
    ]
    assert facts["processing_intent"] == {
        "mode": "manual",
        "h3_mode": "I2VA",
        "media_settings": {
            "duration_ms": 1000,
            "width": 640,
            "height": 360,
            "fps": 24,
            "codec": "h264",
            "audio": {"enabled": False, "codec": "none"},
        },
    }
    assert "label" not in facts["source_bindings"][0]


def test_secret_fields_and_absolute_model_fragments_never_enter_snapshot() -> None:
    secret = "Bearer should-never-be-recorded"
    graph = {
        "safe": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": r"C:\\models\\private.safetensors",
                "api_key": secret,
            },
        },
        "unsafe_lora": {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"lora_name": "/private/secret.safetensors", "strength_model": 0.5},
        },
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 3, "token": secret}},
    }

    facts = build_video_execution_facts(_request(), graph)
    rendered = repr(facts)

    assert facts["models"] == []
    assert facts["loras"] == []
    assert secret not in rendered
    assert r"C:\\models" not in rendered
    assert "/private/secret.safetensors" not in rendered


def test_malformed_graph_returns_unknown_facts_without_raising() -> None:
    facts = build_video_execution_facts({"prompt": "ok"}, {"broken": None})

    assert facts["actual_seed"] is None
    assert facts["seed_status"] == "unreported"
    assert facts["seed_provenance"] == "unreported"
    assert facts["facts_status"] == "partial"
