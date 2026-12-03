"""Registry固定のRefMod抽出とtensorをコピーしない成果物検証。"""
from __future__ import annotations

import asyncio
import hashlib
import json
import struct
from copy import deepcopy

from .comfy import ComfyAdapterError
from .domain import ExecutionManifest
from .h3_production import ProductionError, digest
from .h3_production_runtime import Profile, RuntimeProfiles, set_input, value
from .h3_production_submission import validate_intent


def _profiles(worker):
    return getattr(worker, "h3_production_profiles", None) or RuntimeProfiles()


async def prepare_execution(worker, run, graph, record, manifest):
    transport = await validate_intent(worker, run)
    snapshot = deepcopy(run.request_json["h3_refmod"])
    profile = Profile.model_validate(snapshot["profile"])
    profiles = _profiles(worker)
    query_only = bool(value(run, "prompt_id") or transport)
    current = profile if query_only else profiles.get(worker.scope, profile.profile_id)
    if digest(profile) != snapshot["profile_checksum"] or digest(current) != digest(profile):
        raise ComfyAdapterError("RefMod作成Profileのpinが変わりました。")
    pin = profile.refmod_creation
    if (pin is None or value(record, "compiled_graph_hash") != pin.compiled_graph_hash
            or len(pin.references) != 1 or pin.references[0].media != "image"):
        raise ComfyAdapterError("RefMod抽出workflowのbindingを確認できません。")
    graph = deepcopy(graph)
    if ({node.get("class_type") for node in graph.values()} !=
            {"LoadImage", "VAELoader", "MiniMaxH3RefModExtract"}
            or graph[pin.output_node]["class_type"] != "MiniMaxH3RefModExtract"):
        raise ComfyAdapterError("RefMod抽出には固定の画像/VAE/Extract graphが必要です。")
    ref = snapshot["reference"]
    if not ref["mime_type"].startswith("image/"):
        raise ComfyAdapterError("RefMod作成元は画像に限定しています。")
    ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}.get(ref["mime_type"])
    if ext is None:
        raise ComfyAdapterError("RefMod作成元の画像形式に対応していません。")
    filename = f"studio-{ref['checksum']}.{ext}"
    if not query_only:
        await profiles.verify(profile, worker.adapter)
        # 同名上書きを伴う抽出は初回POST前に拒否する。receipt後の回復は照会だけ。
        try:
            await asyncio.to_thread(profiles.resolve_refmod, snapshot["runtime_logical_name"])
        except ProductionError as exc:
            if exc.code != "runtime_artifact_missing":
                raise
        else:
            raise ComfyAdapterError("同名RefModが既に存在します。上書きせず停止しました。")
        data, mime = await worker._resolve_h3_media_bytes(worker.scope, source_type="asset",
            source_id=ref["asset_id"], expected_checksum=ref["checksum"])
        if hashlib.sha256(data).hexdigest() != ref["checksum"] or mime != ref["mime_type"]:
            raise ComfyAdapterError("元Referenceのchecksumが一致しません。")
        staged = await worker.adapter.stage_image_input(filename, data, mime)
        if staged != filename:
            raise ComfyAdapterError("Runtimeが画像のstaging名を書き換えました。")
    set_input(graph, pin.references[0].source, filename)
    inputs = graph[pin.output_node]["inputs"]
    settings = snapshot["settings"]
    if any(key not in inputs for key in settings):
        raise ComfyAdapterError("RefMod作成設定が固定graphと一致しません。")
    inputs.update(settings, name=snapshot["refmod_id"], subfolder="studio", save=True)
    if snapshot["runtime_logical_name"] != "studio/" + snapshot["refmod_id"]:
        raise ComfyAdapterError("RefMod保存先のidentityが不正です。")
    graph[pin.output_node].setdefault("_meta", {})["studio_run_id"] = run.run_id
    manifest = worker._manifest_for_workflow(run, record, manifest)
    values = manifest.model_dump(mode="python")
    values.update(purpose="h3_refmod", prompt=run.request_json["prompt"], seed=0,
        input_asset_ids=(ref["asset_id"],), model_checksums=tuple(profile.artifacts.values()),
        custom_nodes=tuple(f"{k}@{v}" for k, v in profile.repositories.items() if k != "comfyui"),
        provenance={**manifest.provenance, "h3_refmod": {
            "refmod_id": snapshot["refmod_id"], "reference": ref, "variant": snapshot["variant"],
            "settings": settings, "profile_checksum": digest(profile), "repositories": profile.repositories,
            "video_vae_sha256": profile.artifacts["video_vae"], "object_info_hash": profile.object_info_hash,
            "submitted_graph_hash": digest(graph)}})
    return graph, ExecutionManifest(**values)


def _artifact_receipt(profiles, snapshot):
    resolved = profiles.resolve_refmod(snapshot["runtime_logical_name"])
    with resolved["path"].open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ComfyAdapterError("RefMod headerが不正です。")
        size = struct.unpack("<Q", raw)[0]
        if size > 1024 * 1024 or size < 2:
            raise ComfyAdapterError("RefMod headerが上限を超えています。")
        header = json.loads(stream.read(size))
    metadata = json.loads(header.get("__metadata__", {}).get("refmod_meta", "{}"))
    expected_mode = "encode" if snapshot["variant"] == "full" else "training"
    if metadata.get("name") != snapshot["refmod_id"] or metadata.get("kind") != "image" or metadata.get("mode") != expected_mode:
        raise ComfyAdapterError("RefMod metadataが抽出intentと一致しません。")
    safe = {key: metadata[key] for key in ("name", "kind", "mode", "tokens", "latent_t", "latent_h", "latent_w", "concept_type") if key in metadata}
    profiles.resolve_refmod(snapshot["runtime_logical_name"], resolved["sha256"])
    return {"runtime_file_name": snapshot["runtime_file_name"],
            "runtime_logical_name": snapshot["runtime_logical_name"],
            "sha256": resolved["sha256"], "byte_size": resolved["byte_size"], "metadata": safe}


async def complete_artifact(worker, lease, run, history, manifest):
    if history.get("status", {}).get("status_str") != "success" or history.get("status", {}).get("completed") is not True:
        raise ComfyAdapterError("RefMod抽出の成功historyを確認できません。")
    snapshot = run.request_json["h3_refmod"]
    receipt = await asyncio.to_thread(_artifact_receipt, _profiles(worker), snapshot)
    await worker._complete_runtime_artifact(lease, manifest, receipt)
