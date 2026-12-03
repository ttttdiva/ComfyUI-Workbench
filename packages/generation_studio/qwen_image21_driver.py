"""専用venvで一回だけ動くQwen-Image-2.1推論。stdoutは結果JSONのみ。"""

from __future__ import annotations

import argparse
import base64
import io
import json
import secrets
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image, ImageOps


def decode_inputs(items: list[dict]) -> list[Image.Image]:
    if not isinstance(items, list) or len(items) > 10:
        raise ValueError("reference limit")
    result, total = [], 0
    for item in items:
        data = base64.b64decode(item["base64"], validate=True)
        total += len(data)
        if not 0 < len(data) <= 8 * 1024 * 1024 or total > 64 * 1024 * 1024:
            raise ValueError("reference size")
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                expected = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}.get(
                    item["mime"]
                )
                if (
                    expected is None
                    or image.format != expected
                    or image.width * image.height > 16_777_216
                    or getattr(image, "n_frames", 1) != 1
                ):
                    raise ValueError("reference format")
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                result.append(ImageOps.exif_transpose(image).convert("RGBA"))
    return result


def pipeline_prompt(prompt: str, alpha: bool, reference_count: int = 0) -> str:
    prefix = ""
    if reference_count:
        slots = "; ".join(
            f"Image {index} = condition image {index}"
            for index in range(1, reference_count + 1)
        )
        prefix = (
            "The condition images above have fixed numbered slots in exactly the input order. "
            + slots
            + ". When the user says Image N, reference image N, the Nth image, or N枚目, "
            "interpret it as that exact numbered slot. Never reorder the reference images. "
            "User instruction: "
        )
    body = prefix + prompt
    if not alpha:
        return body
    return (
        "This is an RGBA image with transparency. "
        + body
        + " The image has alpha channel and the background is transparent."
    )


def emit_progress(value: float) -> None:
    print(f"QWEN_IMAGE21_PROGRESS {max(0.0, min(1.0, value)):.6f}", file=sys.stderr, flush=True)


def select_offload(requested: str, free_bytes: int, references: int) -> str:
    # 32GB環境では多数参照の一括常駐が著しく遅くなったため、保守的に層単位へ退避する。
    if requested == "auto":
        return "model" if free_bytes >= 22 * 1024**3 and references <= 3 else "sequential"
    return requested


def run(
    model_root: Path,
    offload: str,
    request: dict,
    *,
    adapter_file: Path | None = None,
    adapter_name: str | None = None,
    adapter_strength: float | None = None,
    verbatim_prompt: bool = False,
) -> bytes:
    # 重い依存をAPI/workerへimportしない。
    import torch
    from diffusers import QwenImage21Pipeline

    if not torch.cuda.is_available():
        raise RuntimeError("cuda_unavailable")
    images = decode_inputs(request["images"])
    width, height = request["width"], request["height"]
    emit_progress(0.02)
    pipe = QwenImage21Pipeline.from_pretrained(
        str(model_root),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.set_progress_bar_config(disable=True)
    emit_progress(0.05)
    if adapter_file is not None:
        try:
            pipe.load_lora_weights(
                str(adapter_file),
                adapter_name=adapter_name or "anyangle",
                local_files_only=True,
                use_safetensors=True,
                low_cpu_mem_usage=True,
            )
            pipe.set_adapters(
                adapter_name or "anyangle",
                adapter_weights=1.0 if adapter_strength is None else float(adapter_strength),
            )
        except Exception as error:
            raise RuntimeError("adapter_load_failed") from error
        print("Qwen-Image-2.1: adapter=anyangle strength=1.0", file=sys.stderr, flush=True)
    emit_progress(0.08)
    free_bytes, _ = torch.cuda.mem_get_info()
    mode = select_offload(offload, free_bytes, len(images))
    print("Qwen-Image-2.1: CPU offload=" + mode, file=sys.stderr, flush=True)
    if mode == "model":
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    generator = torch.Generator(device="cpu").manual_seed(
        request["seed"] if request["seed"] is not None else secrets.randbits(63)
    )
    def progress_callback(_pipe, step_index: int, _timestep, callback_kwargs: dict):
        steps = max(1, int(request["steps"]))
        emit_progress(0.10 + 0.80 * min(steps, step_index + 1) / steps)
        return callback_kwargs

    # AnyAngleは作者指定の固定promptをそのまま渡す（番号prefix/alpha文を付けない）。
    prompt = (
        request["prompt"]
        if verbatim_prompt
        else pipeline_prompt(request["prompt"], request["alpha_output"], len(images))
    )
    image = pipe(
        prompt=prompt,
        image=images or None,
        negative_prompt=request["negative_prompt"] if request["scale"] > 1 else None,
        true_cfg_scale=request["scale"],
        width=width,
        height=height,
        output_resolution=min(1024, max(width, height)),
        num_inference_steps=request["steps"],
        generator=generator,
        use_kv_cache=True,
        callback_on_step_end=progress_callback,
        callback_on_step_end_tensor_inputs=[],
    ).images[0]
    emit_progress(0.92)
    if image.mode != "RGBA":
        raise RuntimeError("inference_failed")
    if not request["alpha_output"]:
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image).convert("RGB")
    with io.BytesIO() as output:
        image.save(output, format="PNG")
        emit_progress(0.94)
        return output.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--offload", choices=("auto", "model", "sequential"), default="auto")
    parser.add_argument("--adapter-file", type=Path, default=None)
    parser.add_argument("--adapter-name", default=None)
    parser.add_argument("--adapter-strength", type=float, default=None)
    parser.add_argument("--verbatim-prompt", action="store_true")
    args = parser.parse_args()
    try:
        # adapter引数と --verbatim-prompt は全部揃うか全部無いか（中途半端は拒否）。
        adapter_flags = (
            args.adapter_file is not None,
            args.adapter_name is not None,
            args.adapter_strength is not None,
            bool(args.verbatim_prompt),
        )
        if any(adapter_flags) != all(adapter_flags):
            raise ValueError("adapter args")
        if args.adapter_file is not None:
            if args.adapter_name != "anyangle" or float(args.adapter_strength) != 1.0:
                raise ValueError("adapter args")
            if not args.adapter_file.is_file() or not args.adapter_file.is_absolute():
                raise ValueError("adapter args")
        raw = sys.stdin.buffer.read(90 * 1024 * 1024 + 1)
        if len(raw) > 90 * 1024 * 1024:
            raise ValueError("input size")
        request = json.loads(raw)
        if set(request) != {
            "prompt",
            "negative_prompt",
            "seed",
            "width",
            "height",
            "steps",
            "scale",
            "alpha_output",
            "images",
        }:
            raise ValueError("input keys")
        if any(
            type(request[key]) is not int or not 256 <= request[key] <= 2048 or request[key] % 32
            for key in ("width", "height")
        ):
            raise ValueError("dimensions")
        if (
            type(request["steps"]) is not int
            or not 1 <= request["steps"] <= 80
            or type(request["alpha_output"]) is not bool
        ):
            raise ValueError("settings")
        if (
            not isinstance(request["prompt"], str)
            or not 1 <= len(request["prompt"]) <= 32_000
            or not isinstance(request["negative_prompt"], str)
            or len(request["negative_prompt"]) > 32_000
        ):
            raise ValueError("prompt")
        if type(request["scale"]) not in (int, float) or not 1 <= request["scale"] <= 10:
            raise ValueError("guidance")
        if request["seed"] is not None and (
            type(request["seed"]) is not int or not 0 <= request["seed"] < 2**63
        ):
            raise ValueError("seed")
        with redirect_stdout(sys.stderr):
            data = run(
                args.model_root,
                args.offload,
                request,
                adapter_file=args.adapter_file,
                adapter_name=args.adapter_name,
                adapter_strength=args.adapter_strength,
                verbatim_prompt=bool(args.verbatim_prompt),
            )
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("output size")
        print("QWEN_IMAGE21_RESULT " + json.dumps({"ok": True, "image": base64.b64encode(data).decode("ascii")}))
        return 0
    except Exception as error:  # noqa: BLE001 -- 子プロセス境界では例外本文を公開しない
        # 外部ライブラリの例外本文にはprompt/pathを含みうるため、公開しない。
        if isinstance(error, (ValueError, KeyError, TypeError)):
            code = "invalid_input"
        elif type(error).__name__ == "OutOfMemoryError":
            code = "cuda_out_of_memory"
        elif str(error) == "cuda_unavailable":
            code = "cuda_unavailable"
        elif str(error) == "adapter_load_failed":
            code = "adapter_load_failed"
        else:
            code = "inference_failed"
        print("QWEN_IMAGE21_RESULT " + json.dumps({"ok": False, "error": code}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
