"""checksumとOutputVersionに結び付けた、生成画像の確定情報。"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import warnings
from collections.abc import Mapping
from typing import Any

from PIL import Image, UnidentifiedImageError

from .image_provider import IMAGE_OUTPUT_MAX_BYTES, provider_reported_output_seed
from .storage import StorageError


def comfy_png_facts(payload: bytes, *, output_node_id: str | None = None) -> dict[str, Any]:
    """実画素を検証し、保存nodeの上流にある一意なsampler seedだけを返す。"""
    if not payload or len(payload) > IMAGE_OUTPUT_MAX_BYTES:
        raise ValueError("output PNG byte limit exceeded")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as image:
                if image.format != "PNG":
                    raise ValueError("Comfy output is not PNG")
                width, height = image.size
                if max(width, height) > 16_384 or width * height > 40_000_000:
                    raise ValueError("output PNG dimensions exceed safety limit")
                image.load()
                prompt = image.info.get("prompt")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombWarning,
            Image.DecompressionBombError) as exc:
        raise ValueError("output PNG could not be decoded") from exc
    facts: dict[str, Any] = {
        "width": width, "height": height, "actual_seed": None,
        "seed_provenance": "unreported", "seed_evidence": None,
    }
    if not isinstance(prompt, str) or len(prompt) > 2_000_000:
        return facts
    try:
        graph = json.loads(prompt)
    except (ValueError, RecursionError):
        return facts
    if not isinstance(graph, dict) or len(graph) > 10_000:
        return facts
    saves = [key for key, node in graph.items()
             if isinstance(node, dict) and node.get("class_type") == "SaveImage"]
    if output_node_id is None:
        if len(saves) != 1:
            return facts
        output_node_id = saves[0]
    if output_node_id not in saves:
        return facts
    pending = [output_node_id]
    seen: set[str] = set()
    seeds: list[int] = []
    while pending:
        node_id = pending.pop()
        if node_id in seen:
            continue
        seen.add(node_id)
        node = graph.get(node_id)
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            return facts
        inputs = node["inputs"]
        # 複数sampler、カスタムsampler、動的seedは実績を推測しない。
        if node.get("class_type") in {"KSampler", "KSamplerAdvanced"}:
            seed = inputs.get("seed" if node["class_type"] == "KSampler" else "noise_seed")
            if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
                return facts
            seeds.append(seed)
        for value in inputs.values():
            if (isinstance(value, list) and len(value) == 2
                    and isinstance(value[0], str) and type(value[1]) is int):
                pending.append(value[0])
    if len(seeds) == 1:
        facts.update(actual_seed=seeds[0], seed_provenance="provider_reported",
                     seed_evidence="comfy_output_png_graph", output_node_id=output_node_id)
    return facts


async def resolve_generation_output_facts(
    scope: Any, output_version_id: str, *, expected_run_id: str,
    expected_asset_id: str, expected_checksum: str, run_store: Any, storage: Any,
) -> dict[str, Any]:
    """immutable履歴を保持し、古いComfy出力の不足情報をCASから読み出す。"""
    resolver = getattr(run_store, "resolve_output_version_generation_result", None)
    if not callable(resolver):
        return {}
    binding = await resolver(
        scope, output_version_id, expected_run_id=expected_run_id,
        expected_asset_id=expected_asset_id, expected_checksum=expected_checksum,
    )
    result = binding.get("generation_result", {})
    if not isinstance(result, Mapping):
        result = {}
    seed = provider_reported_output_seed({"generation_result": result})
    facts = {"actual_seed": seed,
             "seed_provenance": "provider_reported" if seed is not None else "unreported"}
    if seed is not None and result.get("seed_evidence") == "comfy_output_png_graph":
        facts["seed_evidence"] = "comfy_output_png_graph"
    if binding.get("executor_kind") != "comfy" or storage is None:
        return facts
    asset = await run_store.resolve_asset_metadata(scope, expected_asset_id)
    if (asset.asset_id != expected_asset_id or asset.checksum != expected_checksum
            or asset.workspace_id != scope.workspace_id or asset.project_id != scope.project_id
            or asset.mime_type != "image/png" or asset.state.value != "ready"):
        raise ValueError("output facts asset binding is invalid")

    def read() -> dict[str, Any]:
        if storage.object_key(expected_checksum) != asset.storage_key:
            raise ValueError("output facts CAS key is invalid")
        try:
            with storage.open(asset.storage_key) as handle:
                payload = handle.read(IMAGE_OUTPUT_MAX_BYTES + 1)
        except (OSError, StorageError) as exc:
            raise ValueError("output facts bytes are unavailable") from exc
        if len(payload) != asset.byte_size or hashlib.sha256(payload).hexdigest() != expected_checksum:
            raise ValueError("output facts checksum verification failed")
        return comfy_png_facts(payload, output_node_id=result.get("output_node_id"))

    decoded = await asyncio.to_thread(read)
    # 共有Asset metadataのseedや要求seedは使わず、Runに属する出力情報を使う。
    if seed is not None:
        decoded.update(facts)
    return decoded
