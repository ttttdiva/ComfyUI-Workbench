"""Scoped proof checks for a Turbo graph derived from a certified native graph.

Only server-owned reservation, fenced worker events and observed history are
inputs.  This module does not issue runtime observations or change readiness.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any


def validate_turbo_history_graph(*, source_graph: Mapping[str, Any], source_hash: str,
                                 history: Mapping[str, Any], provider_hash: str,
                                 mode: str, steps: int, runtime_bindings: Mapping[str, Any],
                                 expected_output_prefix: str | None = None) -> Mapping[str, Any]:
    """Validate actual history as the exact Turbo transform of a valid native binding."""
    from .comfy import _history_provider_graph_hash
    from .h3_turbo import validate_h3_turbo_graph
    from .h3_video_vae import native_graph_hash, validate_bound_native_vae_variant

    if (mode not in {"T2VA", "I2VA"} or not isinstance(source_graph, Mapping)
            or native_graph_hash(source_graph) != source_hash or not isinstance(history, Mapping)
            or _history_provider_graph_hash(history) != provider_hash
            or history.get("provider_graph_hash") != provider_hash):
        raise ValueError("Turbo source or provider graph hash mismatch")
    status = history.get("status")
    if not isinstance(status, Mapping) or status.get("completed") is not True or status.get("status_str") != "success":
        raise ValueError("Turbo history did not succeed")
    raw = history.get("prompt")
    bound = raw[2] if isinstance(raw, (list, tuple)) and len(raw) >= 3 else raw
    if not isinstance(bound, Mapping):
        bound = history.get("prompt_graph")
    if not isinstance(bound, Mapping):
        raise ValueError("Turbo history graph missing")

    def one(graph: Mapping[str, Any], name: str) -> str:
        ids = [k for k, v in graph.items() if isinstance(v, Mapping) and v.get("class_type") == name]
        if len(ids) != 1:
            raise ValueError("Turbo graph node ambiguous")
        return ids[0]

    # Undo only the known transformation; validate the native binder separately,
    # then reconstruct the transform byte-for-byte. This prevents accepting an
    # arbitrary graph merely because its hash was stored at submission.
    native = deepcopy(dict(bound))
    lora = native.pop("__studio_h3_turbo_lora", None)
    if not isinstance(lora, Mapping) or not isinstance(lora.get("inputs"), Mapping):
        raise ValueError("Turbo LoRA node missing")
    guider, scheduler, sampler = (one(source_graph, name) for name in
        ("BasicGuider", "BasicScheduler", "KSamplerSelect"))
    try:
        model = lora["inputs"]["model"]
        native[guider]["inputs"]["model"] = deepcopy(model)
        native[scheduler]["inputs"]["model"] = deepcopy(model)
        native[scheduler]["inputs"]["steps"] = deepcopy(source_graph[scheduler]["inputs"]["steps"])
        native[sampler] = deepcopy(source_graph[sampler])
    except (KeyError, TypeError) as exc:
        raise ValueError("Turbo graph transform malformed") from exc
    roles = [] if mode == "T2VA" else ["first_frame"]
    validation_graph = deepcopy(native)
    if expected_output_prefix is not None:
        output_id = one(source_graph, "DaSiWa_EnhancedVideoCombine")
        try:
            output = validation_graph[output_id]["inputs"]
            source_output = source_graph[output_id]["inputs"]
            if output.get("filename_prefix") != expected_output_prefix:
                raise ValueError("Turbo technical output prefix mismatch")
            if "filename_prefix" in source_output:
                output["filename_prefix"] = deepcopy(source_output["filename_prefix"])
            else:
                output.pop("filename_prefix", None)
        except (KeyError, TypeError) as exc:
            raise ValueError("Turbo output node malformed") from exc
    validate_bound_native_vae_variant(validation_graph, source_graph, mode=mode,
                                      video_vae_id="official", proven_roles=roles)
    validate_h3_turbo_graph(bound, native, h3_mode=mode, generation_method="h3_turbo",
                            relay_hires=False, runtime_bindings=runtime_bindings, steps=steps)
    return bound

async def verify_turbo_technical_run(session: Any, scope: Any, storage: Any, *, workflow_id: str,
                                     initial: Mapping[str, Any], source_graph: Mapping[str, Any],
                                     runtime_bindings: Mapping[str, Any], history: Mapping[str, Any],
                                     output_sha256: str, adapter: Any) -> None:
    """Recheck one completed, fenced technical Run before smoke or promotion.

    The scoped caller must independently resolve the certified native parent and
    staged target profiles. No observer is constructed and no receipt is issued.
    """
    import asyncio
    import hashlib
    from sqlalchemy import select
    from .comfy import (comfy_unet_model_id, comfy_h3_unet_name_for_model,
        reconstruct_diffusion_models_search_roots, resolve_comfy_diffusion_enum_file)
    from .h3_native_fl2va_proof import (_reserved_request_without_outputs,
        resolve_native_technical_assets, validate_fl2va_fenced_events)
    from .h3_turbo import BASE_MODEL_FILENAME
    from . import h3_turbo_readiness as readiness
    from .h3_video_vae import native_graph_hash
    from .models import Asset, ExecutionManifest, OutputVersion, Run, RunEvent, VideoProfileRecord
    from .queue import _validate_turbo_execution_receipt
    from .repository import PostgresRunRepository, body_digest

    binding = initial.get("binding") if isinstance(initial, Mapping) else None
    if (not isinstance(binding, Mapping) or binding.get("kind") != "turbo_technical"
            or initial.get("state") not in {"submitted", "verified"}):
        raise ValueError("Turbo reservation missing")
    mode = binding.get("mode")
    roles = {"T2VA": [], "I2VA": ["first_frame"]}.get(mode)
    if roles is None or binding.get("model_id") != comfy_unet_model_id(BASE_MODEL_FILENAME):
        raise ValueError("Turbo model or mode mismatch")
    run = await session.scalar(select(Run).where(Run.id == initial.get("run_id"),
        Run.workspace_id == scope.workspace_id, Run.project_id == scope.project_id).with_for_update())
    profile = await session.scalar(select(VideoProfileRecord).where(VideoProfileRecord.id == binding.get("video_profile_id"),
        VideoProfileRecord.workspace_id == scope.workspace_id, VideoProfileRecord.project_id == scope.project_id).with_for_update())
    source_hash = native_graph_hash(source_graph)
    if (run is None or run.status != "succeeded" or run.prompt_id != initial.get("prompt_id")
            or run.idempotency_key != binding.get("run_key") or profile is None
            or profile.workflow_version_id != workflow_id or profile.render_profile_id != binding.get("render_profile_id")
            or profile.workflow_selector_id != binding.get("selector_id")
            or profile.generation_model_ids_json != [binding.get("model_id")]
            or profile.supported_binding_roles_json != roles):
        raise ValueError("Turbo scoped Run or profile mismatch")
    request = run.request_json or {}
    original = await _reserved_request_without_outputs(session, scope, run, request, output_sha256)
    if (body_digest(original) != binding.get("request_digest") or run.request_digest != binding.get("request_digest")
            or original.get("workflow_version_id") != workflow_id or original.get("model_id") != binding.get("model_id")
            or original.get("video_selector_id") != binding.get("selector_id") or original.get("h3_mode") != mode
            or original.get("compiled_graph_hash") != source_hash or original.get("generation_method") != "h3_turbo"
            or original.get("relay_hires") is not False
            or original.get("h3_turbo_technical") != {"proof_id": initial.get("proof_id"), "run_key": run.idempotency_key}):
        raise ValueError("Turbo reservation request mismatch")
    manifest = await session.scalar(select(ExecutionManifest).where(ExecutionManifest.id == run.manifest_id,
        ExecutionManifest.run_id == run.id, ExecutionManifest.workspace_id == scope.workspace_id,
        ExecutionManifest.project_id == scope.project_id).with_for_update())
    if (manifest is None or manifest.immutable is not True or manifest.workflow_version_id != workflow_id
            or manifest.compiled_graph_hash != source_hash or not isinstance(manifest.manifest_json, Mapping)
            or body_digest(manifest.manifest_json) != binding.get("manifest_digest")):
        raise ValueError("Turbo manifest mismatch")
    manifest_scope = manifest.manifest_json.get("scope")
    if (not isinstance(manifest_scope, Mapping) or manifest_scope.get("workspace_id") != scope.workspace_id
            or manifest_scope.get("project_id") != scope.project_id or manifest_scope.get("principal_id") != run.principal_id):
        raise ValueError("Turbo manifest scope mismatch")
    events = list((await session.scalars(select(RunEvent).where(RunEvent.run_id == run.id,
        RunEvent.workspace_id == scope.workspace_id, RunEvent.project_id == scope.project_id,
        RunEvent.event_type.in_(["run.h3_fl2va_pre_submit", "run.h3_turbo_execution_receipt"]))
        .order_by(RunEvent.sequence).with_for_update())).all())
    pres = [e for e in events if e.event_type == "run.h3_fl2va_pre_submit"]
    receipts = [e for e in events if e.event_type == "run.h3_turbo_execution_receipt"]
    if len(pres) != 1 or len(receipts) != 1 or pres[0].sequence >= receipts[0].sequence:
        raise ValueError("Turbo fenced evidence missing or ambiguous")
    versions = list((await session.scalars(select(OutputVersion).where(OutputVersion.run_id == run.id,
        OutputVersion.workspace_id == scope.workspace_id, OutputVersion.project_id == scope.project_id,
        OutputVersion.manifest_id == run.manifest_id))).all())
    receipt = _validate_turbo_execution_receipt(run, receipts[0].payload_json, output_versions=versions)
    runtime = receipt["runtime_receipt"]["evidence"]
    dependencies = runtime.get("dependency_hashes")
    if (not isinstance(dependencies, Mapping) or dependencies.get("node_source_sha256") != readiness.NODE_SOURCE_SHA256
            or dependencies.get("grid_sha256") != readiness.GRID_SHA256
            or dependencies.get("lora_sha256") != readiness.MODEL_SHA256
            or dependencies.get("base_sha256") != readiness.BASE_MODEL_SHA256
            or dependencies.get("base_name") != BASE_MODEL_FILENAME
            or runtime.get("runtime_issuer") != "local-comfy-observer-v1"
            or runtime.get("registry") != original.get("h3_turbo_registry")
            or receipt["compiled_graph_hash"] != initial.get("graph_hash")):
        raise ValueError("Turbo worker observation mismatch")
    settings = original.get("h3_turbo_settings")
    if not isinstance(settings, Mapping):
        raise ValueError("Turbo settings missing")
    bound = validate_turbo_history_graph(source_graph=source_graph, source_hash=source_hash, history=history,
        provider_hash=initial.get("graph_hash"), mode=mode, steps=settings.get("steps"), runtime_bindings=runtime_bindings,
        expected_output_prefix="codex_validation/turbo_" + hashlib.sha256(run.id.encode("utf-8")).hexdigest()[:24])
    pre = pres[0].payload_json
    if not isinstance(pre, Mapping):
        raise ValueError("Turbo pre-submit evidence missing")
    # The reserved provider UUID is stored atomically with the submission state.
    # Validate its fenced pre-submit pins using the existing native contract.
    post = {"prompt_id": run.prompt_id, "provider_graph_hash": initial.get("graph_hash"),
            "attempt": pre.get("attempt"), "fencing_token": pre.get("fencing_token")}
    pins = validate_fl2va_fenced_events(run=run, pre=pre, submitted=post, workflow_id=workflow_id,
        render_id=binding["render_profile_id"], source_hash=source_hash, provider_hash=initial["graph_hash"],
        prompt_id=run.prompt_id, bound_graph=bound, mode=mode)
    expected_assets = [{"role": r, "asset_id": pins[r]["asset_id"], "checksum": pins[r]["checksum"]} for r in roles]
    expected_inputs = [{"role": r, "source_type": "asset", "source_id": pins[r]["asset_id"],
                        "source_checksum": pins[r]["checksum"]} for r in roles]
    if (binding.get("assets") != expected_assets or original.get("asset_bindings") != expected_inputs
            or original.get("input_bindings") != expected_inputs or pre.get("model_id") != binding["model_id"]
            or pre.get("model_sha256") != readiness.BASE_MODEL_SHA256):
        raise ValueError("Turbo input or model reservation mismatch")
    fresh = getattr(adapter, "fresh_capabilities", None)
    if not callable(fresh):
        raise ValueError("fresh Turbo model inventory unavailable")
    name = comfy_h3_unet_name_for_model(binding["model_id"], await fresh(), adapter=adapter)
    if name != BASE_MODEL_FILENAME:
        raise ValueError("Turbo base model inventory mismatch")
    winner = resolve_comfy_diffusion_enum_file(name, reconstruct_diffusion_models_search_roots())
    if winner is None:
        raise ValueError("Turbo base model search winner missing")
    def digest_winner() -> str:
        before = winner.stat()
        with winner.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        after = winner.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError("Turbo model changed during read")
        return digest
    if await asyncio.to_thread(digest_winner) != pre["model_sha256"]:
        raise ValueError("Turbo base model winner checksum mismatch")
    assets = await resolve_native_technical_assets(store=PostgresRunRepository(session), storage=storage,
        scope=scope, asset_bindings=expected_inputs, mode=mode)
    if any(any(assets[r][k] != pins[r][k] for k in ("asset_id", "checksum", "mime_type", "width", "height")) for r in roles):
        raise ValueError("Turbo staged asset mismatch")
    primary = next((v for v in versions if v.id == run.output_version_id), None)
    asset = await session.scalar(select(Asset).where(Asset.id == getattr(primary, "asset_id", None),
        Asset.workspace_id == scope.workspace_id, Asset.project_id == scope.project_id))
    if (asset is None or asset.state != "ready" or asset.checksum != output_sha256
            or asset.storage_key != storage.object_key(output_sha256)):
        raise ValueError("Turbo output CAS metadata mismatch")
    with storage.open(asset.storage_key) as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != output_sha256:
        raise ValueError("Turbo output CAS bytes mismatch")
