"""Operator-configured Image Tools runner for spandrel image-to-image models.

Invoked by ``generation_studio.image_tool_runtime.run_external_profile`` as::

    <python with torch+spandrel> spandrel_runner.py --model <weights> \
        --operation upscale --profile <id> --input in.png --output out.png \
        --options options.json

The weights path is part of the server-owned profile command in the Git-ignored
runtime config and never crosses the HTTP contract. Supported architectures are
whatever the installed spandrel release can load (ESRGAN, RealESRGAN, RCAN,
SwinIR, DAT, ...). RGB is processed by the model in tiles; alpha, when present,
is resized with Lanczos so transparency survives the upscale.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--operation", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--options", required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse()
    import numpy as np
    import torch
    from PIL import Image
    from spandrel import ImageModelDescriptor, ModelLoader

    options = json.loads(Path(args.options).read_text(encoding="utf-8"))
    if not isinstance(options, dict):
        raise SystemExit("options must be an object")
    descriptor = ModelLoader().load_from_file(args.model)
    if not isinstance(descriptor, ImageModelDescriptor):
        raise SystemExit("model is not an image-to-image model")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    descriptor.to(device).eval()
    half = device.type == "cuda" and descriptor.supports_half
    if half:
        descriptor.half()
    scale = int(descriptor.scale)

    with Image.open(args.input) as opened:
        opened.load()
        source = opened.convert("RGBA")
    rgb = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
    height, width = rgb.shape[:2]
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    output = torch.zeros((1, 3, height * scale, width * scale), dtype=torch.float32)
    weight = torch.zeros_like(output)
    tile = max(64, args.tile)
    overlap = max(0, min(args.overlap, tile // 4))
    step = tile - overlap * 2 if tile > overlap * 2 else tile
    with torch.inference_mode():
        for top in range(0, height, step):
            for left in range(0, width, step):
                y0, x0 = max(0, top - overlap), max(0, left - overlap)
                y1, x1 = min(height, top + step + overlap), min(width, left + step + overlap)
                patch = tensor[:, :, y0:y1, x0:x1].to(device)
                if half:
                    patch = patch.half()
                result = descriptor(patch).float().clamp(0, 1).cpu()
                output[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] += result
                weight[:, :, y0 * scale:y1 * scale, x0 * scale:x1 * scale] += 1
    output = (output / weight.clamp(min=1)).squeeze(0).permute(1, 2, 0).numpy()
    upscaled = Image.fromarray((output * 255.0).round().clip(0, 255).astype("uint8"), "RGB").convert("RGBA")
    alpha = source.getchannel("A")
    if alpha.getextrema() != (255, 255):
        upscaled.putalpha(alpha.resize(upscaled.size, Image.Resampling.LANCZOS))
    requested = options.get("scale")
    if isinstance(requested, int) and not isinstance(requested, bool) and requested != scale:
        upscaled = upscaled.resize((width * requested, height * requested), Image.Resampling.LANCZOS)
    upscaled.save(args.output, format="PNG")
    return 0


if __name__ == "__main__":
    sys.exit(main())
