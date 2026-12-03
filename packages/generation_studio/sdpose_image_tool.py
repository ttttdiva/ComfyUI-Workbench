"""生成と同じSDPose graphで骨格の確認用Assetを作る。"""

from __future__ import annotations

import asyncio
import io
import secrets
from collections.abc import Awaitable, Callable
from contextlib import suppress

from PIL import Image, ImageOps

from .anima_role_ref_kv import add_sdpose_chain, inspect_sdpose
from .body_repair_worker import _output_references
from .comfy import ComfyAdapter, ComfyAdapterError
from .image_tools import IMAGE_TOOL_MAX_PIXELS, ImageToolResult


def _source_png(source: bytes) -> bytes:
    with Image.open(io.BytesIO(source)) as opened:
        if opened.width * opened.height > IMAGE_TOOL_MAX_PIXELS or getattr(
            opened, "is_animated", False
        ):
            raise ValueError("SDPoseには静止したポーズ画像を指定してください")
        buffer = io.BytesIO()
        ImageOps.exif_transpose(opened).convert("RGB").save(buffer, format="PNG")
        return buffer.getvalue()


def _skeleton_image(content: bytes) -> ImageToolResult:
    with Image.open(io.BytesIO(content)) as image:
        image.load()
        if image.format != "PNG" or image.convert("RGB").getbbox() is None:
            raise ComfyAdapterError(
                "骨格を検出できません。全身が見える一人分の画像を選んでください",
                code="sdpose_keypoints_missing",
            )
        return ImageToolResult(content, "image/png", image.width, image.height)


async def extract_sdpose_image(
    adapter: ComfyAdapter,
    source: bytes,
    check_active: Callable[[], Awaitable[None]],
    client_id: str,
) -> ImageToolResult:
    readiness = inspect_sdpose(await adapter.capabilities())
    checkpoint = readiness.pose_checkpoint_name
    if not readiness.ready or checkpoint is None:
        raise ComfyAdapterError(readiness.message, code=readiness.reason)
    png = await asyncio.to_thread(_source_png, source)
    await check_active()
    name = await adapter.stage_image_input(
        f"sdpose_source_{secrets.token_hex(12)}.png", png, "image/png"
    )
    graph = {"1": {"class_type": "LoadImage", "inputs": {"image": name}}}
    pose = add_sdpose_chain(graph, image_ref=["1", 0], checkpoint_name=checkpoint)
    save_id = str(max(map(int, graph)) + 1)
    graph[save_id] = {
        "class_type": "SaveImage",
        "inputs": {
            "images": pose,
            "filename_prefix": "generation_studio/sdpose",
        },
    }
    await check_active()
    prompt_id = (await adapter.submit_utility(graph, client_id=client_id)).prompt_id
    terminal = False
    try:
        for _ in range(240):
            await check_active()
            state = str((await adapter.progress(prompt_id)).state).lower()
            if state in {"failed", "error", "cancelled"}:
                terminal = True
                raise ComfyAdapterError(
                    "SDPose骨格抽出に失敗しました", code="sdpose_extract_failed"
                )
            if state in {"succeeded", "completed", "complete", "success"}:
                terminal = True
                refs = _output_references(
                    prompt_id, await adapter.history(prompt_id), node_id=save_id
                )
                if len(refs) != 1:
                    raise ComfyAdapterError(
                        "SDPoseの出力画像を取得できません", code="sdpose_output_missing"
                    )
                return await asyncio.to_thread(_skeleton_image, await adapter.fetch_output(refs[0]))
            await asyncio.sleep(1)
        raise ComfyAdapterError(
            "SDPose骨格抽出が時間内に完了しませんでした", code="sdpose_extract_timeout"
        )
    finally:
        if not terminal:
            with suppress(ComfyAdapterError):
                await adapter.cancel(prompt_id)
