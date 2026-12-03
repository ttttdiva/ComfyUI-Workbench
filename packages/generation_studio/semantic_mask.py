"""配置済みSAM3.1の意味検出を既存Image Tools Runへ接続する。"""
from __future__ import annotations

import asyncio
import io
import secrets
from collections.abc import Callable

import numpy as np
from PIL import Image

from .body_repair import SAM31_CHECKPOINT
from .body_repair_worker import _output_references
from .image_tools import ImageToolResult


def detection_graph(source: str, target: str) -> dict:
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": SAM31_CHECKPOINT}},
        "2": {"class_type": "LoadImage", "inputs": {"image": source}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": target + ":8"}},
        "4": {"class_type": "SAM3_Detect", "inputs": {"model": ["1", 0], "image": ["2", 0], "conditioning": ["3", 0], "threshold": 0.45, "refine_iterations": 2, "individual_masks": True}},
        "5": {"class_type": "MaskToImage", "inputs": {"mask": ["4", 0]}},
        "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "codex_validation/semantic_masks"}},
    }


def edit_mask(source: bytes, masks: list[bytes]) -> ImageToolResult:
    with Image.open(io.BytesIO(source)) as image:
        size = image.size
    result = np.zeros((size[1], size[0]), dtype=np.uint8)
    found = 0
    for data in masks[:8]:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.size != size:
                raise ValueError("認識マスクの寸法が元画像と異なります")
            mask = opened.convert("L").point(lambda p: 255 if p >= 128 else 0)
            box = mask.getbbox()
        if box:
            x1, y1, x2, y2 = box
            # 細い閉眼などが開く余地と、内側で合成を弱める余地を分ける。
            # 位置・寸法は検出結果から求め、範囲外へblurを広げない。
            short_side = min(x2 - x1, y2 - y1)
            pad = max(2, round(short_side * 0.6))
            feather = max(2, round(short_side * 0.25))
            left, top = max(0, x1 - pad), max(0, y1 - pad)
            right, bottom = min(size[0], x2 + pad), min(size[1], y2 + pad)
            y, x = np.ogrid[top:bottom, left:right]
            # 画像端で切れた対象は、存在しない画像外境界では弱めない。
            dx = np.minimum(x - left if left else feather, right - 1 - x if right < size[0] else feather)
            dy = np.minimum(y - top if top else feather, bottom - 1 - y if bottom < size[1] else feather)
            ramp = np.clip(np.minimum(dx, dy) / feather, 0, 1)
            alpha = np.rint(255 * ramp * ramp * (3 - 2 * ramp)).astype(np.uint8)
            result[top:bottom, left:right] = np.maximum(result[top:bottom, left:right], alpha)
            found += 1
    if not found:
        raise ValueError("指定対象を認識できません。対象を具体的に指定するか手動マスクで補助してください")
    if np.count_nonzero(result) / (size[0]*size[1]) > 0.85:
        raise ValueError("認識領域が画像の大部分です。対象を限定してください")
    buffer = io.BytesIO()
    Image.fromarray(result).save(buffer, format="PNG")
    return ImageToolResult(buffer.getvalue(), "image/png", *size)


async def detect_semantic_mask(adapter, source: bytes, target: str, check_active: Callable, client_id: str) -> ImageToolResult:
    name = await adapter.stage_image_input("semantic_source_" + secrets.token_hex(12) + ".png", source, "image/png")
    submission = await adapter.submit_utility(detection_graph(name, target), client_id=client_id)
    prompt_id = submission.prompt_id
    try:
        for _ in range(240):
            await check_active()
            progress = await adapter.progress(prompt_id)
            state = str(progress.state).lower()
            if state in {"failed", "error", "cancelled"}:
                raise ValueError("領域認識に失敗しました")
            if state in {"succeeded", "completed", "complete", "success"}:
                history = await adapter.history(prompt_id)
                refs = _output_references(prompt_id, history, node_id="6")
                masks = [await adapter.fetch_output(ref) for ref in refs[:8]]
                return edit_mask(source, masks)
            await asyncio.sleep(1)
        raise TimeoutError("領域認識が時間内に完了しませんでした")
    finally:
        # 自分が投入したutilityだけを取消す。確定済みのhistoryは消さない。
        if not locals().get("masks"):
            await adapter.cancel(prompt_id)
