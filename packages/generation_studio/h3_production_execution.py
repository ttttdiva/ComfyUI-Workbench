"""既存StudioWorker用H3制作binding。Run/lease/CASを新設しない。"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

from .comfy import ComfyAdapterError
from .domain import ExecutionManifest
from .h3_production import ProductionError, digest
from .h3_production_runtime import (
    ContextLoopClient,
    Profile,
    RuntimeProfiles,
    build_graph,
    set_input,
    value,
)


def validate_reference_slots(pin, references):
    if len(pin.references) != len(references):
        raise ProductionError("reference_slots", f"このProfileには{len(pin.references)}件のReferenceが必要です。", 422)
    for slot, ref in zip(pin.references, references, strict=True):
        media = ref["mime_type"].split("/", 1)[0]
        if slot.media == "refmod":
            if media != "image":
                raise ProductionError("reference_media_mismatch", "RefModには画像Referenceを指定してください。", 422)
            if not ref.get("refmod") and ref["checksum"] not in slot.refmod_choices:
                raise ProductionError("refmod_not_prepared", "このReferenceの承認済みRefMod cacheがRuntimeにありません。", 422)
        elif ref.get("refmod"):
            raise ProductionError("reference_media_mismatch", "RefModに対応するProfileを選択してください。", 422)
        elif slot.media != media:
            raise ProductionError("reference_media_mismatch", "Referenceの順番・種類がProfileと一致しません。", 422)
        if slot.strength is None and ref["strength"] != 1:
            raise ProductionError("reference_strength_unsupported", "このReference slotは強度変更に対応していません。", 422)


async def prepare_execution(worker, run, graph, record, manifest):
    try:
        from .h3_production_submission import validate_intent
        transport = await validate_intent(worker, run)
        snapshot = deepcopy(run.request_json["h3_production"])
        profile = Profile.model_validate(snapshot["profile"])
        profiles = getattr(worker, "h3_production_profiles", None) or RuntimeProfiles()
        query_only = bool(getattr(run, "prompt_id", None) or transport)
        current = profile if query_only else profiles.get(worker.scope, profile.profile_id)
        if digest(profile) != snapshot["profile_checksum"] or digest(current) != digest(profile):
            raise ProductionError("profile_drift", "RunのRuntime Profileと現在のpinが異なります。")
        if not query_only:
            await profiles.verify(profile, worker.adapter)
            if snapshot.get("saved_plan_inputs"):
                saved = await ContextLoopClient(worker.adapter).saved_run(snapshot["native_run_name"])
                if saved.get("plan_inputs", {}).get("plan_json") != snapshot["saved_plan_inputs"]["plan_json"]:
                    raise ProductionError("resume_changed", "投入後にRuntimeの保存済みPlanが変更されました。")
        pin = profile.assembly if snapshot["action"] == "assemble" else profile.generation
        if pin is None or value(record, "compiled_graph_hash") != pin.compiled_graph_hash:
            raise ProductionError("workflow_drift", "Runのworkflow pinが一致しません。")
        validate_reference_slots(pin, snapshot["references"])
        graph = build_graph(graph, pin, snapshot)
        for slot, ref in zip(pin.references, snapshot["references"], strict=True):
            if slot.media == "refmod":
                if ref.get("refmod"):
                    artifact = ref["refmod"]
                    filename = artifact["runtime_logical_name"]
                    if not query_only:
                        import asyncio
                        await asyncio.to_thread(profiles.resolve_refmod, filename, artifact["sha256"])
                else:
                    filename = slot.refmod_choices[ref["checksum"]].file_name
            else:
                mime = ref["mime_type"]
                if not query_only:
                    data, actual_mime = await worker._resolve_h3_media_bytes(worker.scope, source_type="asset",
                        source_id=ref["asset_id"], expected_checksum=ref["checksum"])
                    if hashlib.sha256(data).hexdigest() != ref["checksum"] or mime != actual_mime:
                        raise ProductionError("reference_drift", "Referenceの内容がpinと異なります。")
                ext = {"image/png":"png", "image/jpeg":"jpg", "image/webp":"webp", "video/mp4":"mp4",
                       "video/webm":"webm", "audio/wav":"wav", "audio/x-wav":"wav", "audio/mpeg":"mp3",
                       "audio/flac":"flac", "audio/ogg":"ogg"}.get(mime)
                if ext is None:
                    raise ProductionError("reference_format", "このmedia形式はruntime staging未対応です。")
                filename = f"studio-{ref['checksum']}.{ext}"
                if not query_only:
                    staged = await getattr(worker.adapter, f"stage_{slot.media}_input")(filename, data, mime)
                    if staged != filename:
                        raise ProductionError("staging_identity", "RuntimeがReference名を書き換えました。送信を中止します。")
            set_input(graph, slot.source, filename)
            if slot.strength:
                set_input(graph, slot.strength, ref["strength"])
        # Transport correlation is per canonical Run, not a copied checkpoint ID.
        if profile.adapter_revision == "context-loop/0.7":
            # 別Scene/別Runのhistoryが後続出力の同名copyを指さないようにする。
            graph[pin.output_node]["inputs"]["filename"] = run.run_id
        editorial = None
        if profile.adapter_revision == "context-loop/0.7":
            from .h3_production_editorial import ensure_scene_editorial
            editorial = await ensure_scene_editorial(worker, run, snapshot)
        graph[pin.output_node].setdefault("_meta", {})["studio_run_id"] = run.run_id
        manifest = worker._manifest_for_workflow(run, record, manifest)
        values = manifest.model_dump(mode="python")
        values.update(prompt=run.request_json["prompt"], seed=run.request_json["seed"], purpose="h3_production",
            input_asset_ids=tuple(run.request_json["input_asset_ids"]),
            model_checksums=tuple(profile.artifacts.values()) + tuple(
                ref["refmod"]["sha256"] for ref in snapshot["references"] if ref.get("refmod")),
            custom_nodes=tuple(f"{k}@{v}" for k,v in profile.repositories.items() if k != "comfyui"),
            provenance={**manifest.provenance, "h3_production": {
                "production_id": snapshot["production_id"], "revision": snapshot["revision"],
                "scene_id": snapshot["scene_id"], "action": snapshot["action"],
                "profile_checksum": snapshot["profile_checksum"], "repositories": profile.repositories,
                "artifacts": profile.artifacts, "references": snapshot["references"],
                **({"editorial": editorial} if editorial else {}),
                "execution_authority": "context_loop", "semantic_snapshot_checksum": digest(snapshot),
                "submitted_graph_hash": hashlib.sha256(json.dumps(graph, ensure_ascii=False, sort_keys=True, separators=(',',':')).encode()).hexdigest()}})
        return graph, ExecutionManifest(**values)
    except (ValueError, KeyError, TypeError) as exc:
        raise ComfyAdapterError("H3 Productionのpin/inputを検証できません。runtimeへ生成は送信していません。") from exc


def select_output_history(history, snapshot):
    profile = Profile.model_validate(snapshot["profile"])
    pin = profile.assembly if snapshot["action"] == "assemble" else profile.generation
    outputs = history.get("outputs", {})
    if pin is None or pin.output_node not in outputs:
        raise ComfyAdapterError("H3 Productionの指定output nodeが結果を返していません。")
    return {**history, "outputs": {pin.output_node: outputs[pin.output_node]}}


async def poll_production(worker, lease, run, submission):
    """Review待ちをGPU timeoutから除外。checkpointの進行は複製しない。"""
    import asyncio
    import time

    snapshot = run.request_json["h3_production"]
    profile = Profile.model_validate(snapshot["profile"])
    runtime = ContextLoopClient(worker.adapter)
    last = time.monotonic()
    active_seconds = waiting_seconds = 0.0
    active_attempts = 0
    next_review_check = 0.0
    waiting = False
    while True:
        stop = getattr(worker, "_stop", None)
        if stop is not None and stop.is_set():
            # Leave the known prompt to the existing lease recovery path.
            raise asyncio.CancelledError
        current = await worker._get(run.run_id)
        if current.cancel_requested:
            await worker.adapter.cancel(submission.prompt_id)
            await worker._cancel(lease)
            return lease, None
        progress = await worker.adapter.progress(submission.prompt_id)
        if progress.state in {"cancelled", "canceled", "cancel_requested"}:
            await worker._cancel(lease)
            return lease, None
        if progress.state in {"failed", "error", "failure"}:
            await worker._fail(lease, "h3_runtime_failed")
            return lease, None
        if progress.state in {"succeeded", "completed", "done"}:
            return lease, progress
        current_time = time.monotonic()
        if current_time >= next_review_check:
            reviews = await runtime.reviews(snapshot["native_run_name"])
            was_waiting = waiting
            waiting = bool(reviews)
            next_review_check = current_time + 2.0
            if was_waiting and not waiting:
                active_seconds = 0.0
                active_attempts = 0
        elapsed = current_time - last
        last = current_time
        if waiting:
            tick = getattr(worker, "_review_remote_tick", None)
            if callable(tick):
                tick()
            waiting_seconds += elapsed
        else:
            active_seconds += elapsed
            active_attempts += 1
        if (waiting_seconds >= profile.review_wait_seconds
                or active_seconds >= worker.config.max_poll_seconds
                or active_attempts >= worker.config.max_poll_attempts):
            # Cancel the exact known prompt through the existing guarded
            # adapter. Never invoke a process-wide interrupt directly.
            await worker.adapter.cancel(submission.prompt_id)
            await worker._fail(lease, "h3_review_timeout" if waiting else "h3_generation_timeout")
            return lease, None
        lease = await worker._heartbeat(lease)
        delay = max(worker.config.poll_seconds, 0.25) if waiting else worker.config.poll_seconds
        if stop is None:
            await asyncio.sleep(delay)
        else:
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
            except TimeoutError:
                pass
