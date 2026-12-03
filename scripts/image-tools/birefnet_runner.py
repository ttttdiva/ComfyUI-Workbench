"""Operator-configured background removal runner for local BiRefNet weights.

Invoked by ``generation_studio.image_tool_runtime.run_external_profile`` as::

    <python with torch+transformers> birefnet_runner.py --model <local model dir> \
        --operation background_remove --profile <id> --input in.png \
        --output out.png --options options.json

``--model`` must be a local Hugging Face snapshot directory (for example a
BiRefNet or BEN2-compatible ``AutoModelForImageSegmentation`` export). The
runner never downloads weights; a missing directory makes the profile
unavailable through ``required_paths`` in the runtime profile config.
"""

from __future__ import annotations

import argparse
import sys


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--operation", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--options", required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse()
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForImageSegmentation

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForImageSegmentation.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    model.to(device).eval()
    with Image.open(args.input) as opened:
        opened.load()
        source = opened.convert("RGBA")
    size = (args.resolution, args.resolution)
    rgb = np.asarray(source.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = torch.from_numpy((rgb - mean) / std).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.inference_mode():
        prediction = model(tensor)
        if isinstance(prediction, (list, tuple)):
            prediction = prediction[-1]
        mask = prediction.sigmoid()[0, 0].float().cpu().numpy()
    alpha = Image.fromarray((mask * 255.0).clip(0, 255).astype("uint8"), "L").resize(source.size, Image.Resampling.BILINEAR)
    original_alpha = source.getchannel("A")
    result = source.copy()
    result.putalpha(Image.fromarray(np.minimum(np.asarray(alpha), np.asarray(original_alpha)), "L"))
    result.save(args.output, format="PNG")
    return 0


if __name__ == "__main__":
    sys.exit(main())
