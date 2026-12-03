"""Minimal official-style H3 API graphs for execution binding tests."""

from __future__ import annotations

from typing import Any


def h3_base_t2va_graph() -> dict[str, Any]:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "EasyCache", "inputs": {"model": ["1", 0], "reuse_threshold": 0.3, "start_percent": 0.2, "end_percent": 0.9, "verbose": False}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "5": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["3", 0], "vae": ["4", 0], "prompt": "", "width": 768, "height": 768, "length": 124}},
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "h3_test"}},
    }


def h3_reference_rf2va_graph() -> dict[str, Any]:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_ref2va_pruned_nvfp4.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "5": {
            "class_type": "MiniMaxH3ReferenceToVideo",
            "inputs": {
                "clip": ["2", 0],
                "vae": ["3", 0],
                "audio_vae": ["4", 0],
                "prompt": "",
                "width": 768,
                "height": 768,
                "length": 124,
                "ref_image_size": "match",
            },
        },
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "h3_ref_test"}},
    }


def h3_native_t2va_graph(*, width: int = 1344, height: int = 768) -> dict[str, Any]:
    """Realistic native H3 API graph used by latent-upscale contract tests.

    The older fixtures above intentionally stay minimal for hydration tests.
    This graph mirrors the server-owned native topology: H3 conditioning emits
    positive conditioning and an AV latent, ``BasicGuider`` carries the final
    model/conditioning edges, ``SamplerCustomAdvanced`` denoises the latent,
    and both video/audio decoders feed one downstream combine node.
    """

    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "weight_dtype": "default",
            },
        },
        "2": {
            "class_type": "MiniMaxH3SigmaShift",
            "inputs": {"model": ["1", 0], "shift_video": 11.0, "shift_audio": 4.0},
        },
        "3": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "type": "minimax",
                "device": "default",
            },
        },
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
        "6": {
            "class_type": "MiniMaxH3ImageToVideo",
            "inputs": {
                "clip": ["3", 0],
                "vae": ["4", 0],
                "prompt": "",
                "width": width,
                "height": height,
                "length": 124,
            },
        },
        "7": {"class_type": "RandomNoise", "inputs": {"noise_seed": 0}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "9": {
            "class_type": "BasicScheduler",
            "inputs": {"model": ["2", 0], "scheduler": "simple", "steps": 20, "denoise": 1.0},
        },
        "10": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["2", 0], "conditioning": ["6", 0]},
        },
        "11": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["7", 0],
                "guider": ["10", 0],
                "sampler": ["8", 0],
                "sigmas": ["9", 0],
                "latent_image": ["6", 1],
            },
        },
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
        "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}},
        "14": {
            "class_type": "DaSiWa_EnhancedVideoCombine",
            "inputs": {
                "images": ["12", 0],
                "audio": ["13", 0],
                "frame_rate": 24.0,
                "filename_prefix": "codex_validation/h3_upscale",
            },
        },
    }


def h3_native_rf2va_graph(*, width: int = 1344, height: int = 768) -> dict[str, Any]:
    """Reference-conditioned counterpart with the same canonical sampler path."""

    graph = h3_native_t2va_graph(width=width, height=height)
    graph["6"] = {
        **graph["6"],
        "class_type": "MiniMaxH3ReferenceToVideo",
        "inputs": {
            **graph["6"]["inputs"],
            "audio_vae": ["5", 0],
            "ref_image_size": "match",
        },
    }
    return graph


# Descriptive aliases keep test call sites readable while preserving one
# canonical fixture implementation.
h3_upscale_t2va_graph = h3_native_t2va_graph
h3_native_h3_graph = h3_native_t2va_graph
