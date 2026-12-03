"""公式 alias native source の限定検査。これ単独では実行を許可しない。"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

from .h3_turbo import BASE_MODEL_FILENAME
from .h3_turbo_registry import _source_graph
from .h3_video_vae import _video_node, VIDEO_VAE_FILES
from .workflow import _assert_immutable_hashes


@dataclass(frozen=True)
class OfficialAliasPin:
    """operator が scoped Registry row を解決して固定する識別子と hash。"""
    definition_id: str
    version_id: str
    definition_hash: str
    graph_hash: str
    compiler_version: str


def validate_official_alias_source(version: Any, scope: Any, pin: OfficialAliasPin, *, mode: str) -> None:
    if (scope.project_id is None or getattr(version, 'workspace_id', None) != scope.workspace_id
            or getattr(version, 'project_id', None) != scope.project_id
            or getattr(version, 'id', None) != pin.version_id
            or getattr(version, 'definition_id', None) != pin.definition_id
            or getattr(version, 'immutable', None) is not True
            or getattr(version, 'compiled_graph_hash', None) != pin.graph_hash
            or getattr(version, 'definition_hash', None) != pin.definition_hash
            or getattr(version, 'compiler_version', None) != pin.compiler_version
            or pin.compiler_version != 'studio-compiler/1'):
        raise ValueError('official alias source pin mismatch')
    _assert_immutable_hashes(version)
    graph = _source_graph(version, mode)
    if version.studio_definition_json.get('graph_template') != graph:
        raise ValueError('official alias semantic graph mismatch')
    _video_node(graph, 'native', VIDEO_VAE_FILES['official'])
    loaders = [node for node in graph.values() if isinstance(node, dict)
               and node.get('class_type') == 'UNETLoader']
    if len(loaders) != 1 or loaders[0].get('inputs', {}).get('unet_name') != BASE_MODEL_FILENAME:
        raise ValueError('official alias loader mismatch')


async def _original_request(session, scope, run):
    from sqlalchemy import select
    from .models import OutputVersion
    from .h3_native_fl2va_proof import _reserved_request_without_outputs
    request = run.request_json or {}
    fields = {"output_asset_ids", "output_version_ids", "related_asset_ids"} & set(request)
    if not fields:
        if run.status == "succeeded":
            raise ValueError("successful Run has no outputs")
        return request
    if run.status != "succeeded":
        raise ValueError("unfinished Run has output links")
    primary = await session.scalar(select(OutputVersion).where(OutputVersion.id == run.output_version_id,
        OutputVersion.workspace_id == scope.workspace_id, OutputVersion.project_id == scope.project_id))
    if primary is None or not primary.checksum:
        raise ValueError("primary output missing")
    return await _reserved_request_without_outputs(session, scope, run, request, primary.checksum)


def _record(version):
    from .workflow import WorkflowVersionRecord, WorkflowDefinitionInput
    return WorkflowVersionRecord(definition_id=version.definition_id, version_id=version.id, version=version.version,
        definition_hash=version.definition_hash, compiled_graph_hash=version.compiled_graph_hash,
        compiler_version=version.compiler_version, definition=WorkflowDefinitionInput.model_validate(version.studio_definition_json),
        compiled_graph=dict(version.compiled_graph_json))


def _check_manifest(manifest, run, scope, version, request, binding):
    from .domain import ScopeContext
    from .repository import body_digest
    from .workflow import build_manifest
    if manifest is None or not manifest.immutable or manifest.id != run.manifest_id:
        raise ValueError("proof manifest missing")
    data = manifest.manifest_json
    if not isinstance(data, dict) or body_digest(data) != binding["manifest_digest"]:
        raise ValueError("proof manifest digest mismatch")
    saved_scope = ScopeContext.model_validate(data.get("scope"))
    if (saved_scope.workspace_id != scope.workspace_id or saved_scope.project_id != scope.project_id
            or saved_scope.principal_id != run.principal_id):
        raise ValueError("proof manifest scope mismatch")
    expected = build_manifest(scope=saved_scope, run_id=run.id, record=_record(version),
        prompt=request["prompt"], seed=request["named_inputs"]["seed"],
        input_asset_ids=tuple(request["input_asset_ids"])).model_dump(mode="json")
    expected["manifest_id"] = manifest.id
    expected["created_at"] = data.get("created_at")
    if (expected != data or manifest.run_id != run.id or manifest.workspace_id != scope.workspace_id
            or manifest.project_id != scope.project_id or manifest.workflow_definition_id != version.definition_id
            or manifest.workflow_version_id != version.id or manifest.workflow_hash != version.definition_hash
            or manifest.compiled_graph_hash != version.compiled_graph_hash or manifest.compiler_version != version.compiler_version
            or manifest.prompt_pin_json is not None):
        raise ValueError("proof manifest content mismatch")


async def _load(session, scope, pin, lock=False):
    from sqlalchemy import select
    from .models import WorkflowVersion, WorkflowDefinition, WorkflowCapability
    q = select(WorkflowVersion).where(WorkflowVersion.id == pin.version_id,
        WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id)
    version = await session.scalar(q.with_for_update() if lock else q)
    if version is None:
        raise ValueError("official alias version missing")
    validate_official_alias_source(version, scope, pin, mode="T2VA")
    definition = await session.scalar(select(WorkflowDefinition).where(WorkflowDefinition.id == version.definition_id,
        WorkflowDefinition.workspace_id == scope.workspace_id, WorkflowDefinition.project_id == scope.project_id))
    if definition is None:
        raise ValueError("official alias definition missing")
    q = select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == version.id)
    rows = list((await session.scalars(q.with_for_update() if lock else q)).all())
    return version, definition, rows


def _request(pin, *, model_id, prompt, seed, media, key, proof_id):
    return {"purpose": "h3_official_alias_proof", "output_kind": "video", "video_mode": "T2VA",
        "h3_mode": "T2VA", "h3_video_vae": "official", "workflow_version_id": pin.version_id,
        "model_id": model_id, "prompt": prompt, "named_inputs": {"seed": seed}, "media_settings": media,
        "asset_bindings": [], "input_bindings": [], "input_asset_ids": [],
        "h3_official_alias_technical": {"proof_id": proof_id, "run_key": key}}


async def _read(session, scope, version, rows, key, expected=None, run_id=None):
    from sqlalchemy import select
    from .models import Run, ExecutionManifest
    from .repository import PostgresRunRepository, body_digest
    from .workflow import _initial_proof_payload
    proofs = [x for x in rows if x.capability == "runtime_initial_proof"]
    if len(proofs) != 1:
        raise ValueError("proof reservation missing or ambiguous")
    receipt = _initial_proof_payload(proofs[0], version.id)
    binding = receipt["binding"]
    dto = await PostgresRunRepository(session).get_run_by_idempotency(scope, key)
    if dto is None or (run_id is not None and dto.run_id != run_id):
        raise ValueError("proof Run missing")
    run = await session.scalar(select(Run).where(Run.id == dto.run_id, Run.workspace_id == scope.workspace_id,
        Run.project_id == scope.project_id))
    from .domain import MembershipRole
    if run is None or (scope.role != MembershipRole.WORKER and run.principal_id != scope.principal_id) or run.status in {"failed", "cancelled"}:
        raise ValueError("proof Run failed")
    original = await _original_request(session, scope, run)
    if (binding.get("kind") != "official_alias_technical" or binding.get("run_key") != key
            or run.idempotency_key != key or receipt.get("run_id") not in (None, run.id)
            or original.get("h3_official_alias_technical") != {"proof_id": receipt["proof_id"], "run_key": key}
            or binding["request_digest"] != body_digest(original) or run.request_digest != body_digest(original)
            or (expected is not None and original != expected)):
        raise ValueError("proof request mismatch")
    manifest = await session.get(ExecutionManifest, run.manifest_id) if run.manifest_id else None
    _check_manifest(manifest, run, scope, version, original, binding)
    return dto, receipt


async def create_official_alias_technical_run(session, scope, *, pin: OfficialAliasPin, model_id: str,
        prompt: str, seed: int, media_settings, idempotency_key: str):
    """Scoped 管理者の初回予約。transaction と commit は呼出側が所有する。"""
    import hashlib
    from .comfy import comfy_unet_model_id
    from .domain import opaque_id
    from .h3_execution import validate_h3_video_settings
    from .models import WorkflowCapability, Run, ExecutionManifest
    from .repository import PostgresRunRepository, body_digest
    from .video import VideoMediaSettings
    from .workflow import _initial_proof_payload, _is_runtime_verified, build_manifest
    if not scope.can_admin() or scope.project_id is None:
        raise ValueError("project administrator required")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
        raise ValueError("invalid prompt")
    if model_id != comfy_unet_model_id(BASE_MODEL_FILENAME):
        raise ValueError("official alias model mismatch")
    media = VideoMediaSettings.model_validate(media_settings).model_dump(mode="json")
    validate_h3_video_settings(media, {"seed": seed})
    version, definition, rows = await _load(session, scope, pin, lock=True)
    proofs = [x for x in rows if x.capability == "runtime_initial_proof"]
    if proofs:
        if len(proofs) != 1:
            raise ValueError("ambiguous reservation")
        receipt = _initial_proof_payload(proofs[0], version.id)
        request = _request(pin, model_id=model_id, prompt=prompt, seed=seed, media=media,
                           key=idempotency_key, proof_id=receipt["proof_id"])
        return (await _read(session, scope, version, rows, idempotency_key, expected=request))[0]
    if definition.active_version_id == version.id or _is_runtime_verified(rows):
        raise ValueError("candidate already active or verified")
    proof_id = opaque_id("h3proof")
    request = _request(pin, model_id=model_id, prompt=prompt, seed=seed, media=media,
                       key=idempotency_key, proof_id=proof_id)
    binding = {"kind": "official_alias_technical", "run_key": idempotency_key,
               "request_digest": body_digest(request), "manifest_digest": "0" * 64}
    capability = WorkflowCapability(id="wfc_" + hashlib.sha256(("official-alias-proof:" + version.id).encode()).hexdigest()[:32],
        workflow_version_id=version.id, capability="runtime_initial_proof", available=False,
        evidence_json={"proof_id": proof_id, "state": "reserved", "binding": binding})
    session.add(capability)
    await session.flush()
    repo = PostgresRunRepository(session)
    run = await repo.create_run(scope, request, idempotency_key)
    manifest = build_manifest(scope=scope, run_id=run.run_id, record=_record(version), prompt=prompt,
                              seed=seed, input_asset_ids=())
    binding = {**binding, "manifest_digest": body_digest(manifest.model_dump(mode="json"))}
    capability.evidence_json = {"proof_id": proof_id, "state": "reserved", "binding": dict(binding)}
    await repo._ensure_workflow_refs(scope, manifest)
    session.add(ExecutionManifest(id=manifest.manifest_id, run_id=run.run_id, workspace_id=scope.workspace_id,
        project_id=scope.project_id, workflow_definition_id=manifest.workflow_definition_id,
        workflow_version_id=manifest.workflow_version_id, workflow_hash=manifest.workflow_hash,
        compiled_graph_hash=manifest.compiled_graph_hash, compiler_version=manifest.compiler_version,
        prompt_pin_json=None, manifest_json=manifest.model_dump(mode="json"), immutable=True))
    (await session.get(Run, run.run_id)).manifest_id = manifest.manifest_id
    await session.flush()
    return run


async def get_official_alias_technical_proof(factory, scope, *, version_id: str, run_id: str, run_key: str):
    """Worker は scoped Registry row から pin を解決し、Run 全体を再検証する。"""
    from .domain import MembershipRole
    if scope.project_id is None or (not scope.can_admin() and scope.role != MembershipRole.WORKER):
        raise ValueError("proof access denied")
    async with factory() as session:
        pin = await _server_pin(session, scope, version_id)
        version, definition, rows = await _load(session, scope, pin)
        run, receipt = await _read(session, scope, version, rows, run_key, run_id=run_id)
        return {"definition_id": version.definition_id, "workflow_definition_id": version.definition_id,
                "version_id": version.id, "workflow_version_id": version.id,
                "workspace_id": scope.workspace_id, "project_id": scope.project_id,
                "version": version.version, "definition_hash": version.definition_hash,
                "compiled_graph_hash": version.compiled_graph_hash, "compiler_version": version.compiler_version,
                "definition": version.studio_definition_json, "compiled_graph": version.compiled_graph_json,
                "immutable": True, "active": receipt["state"] == "verified", "initial_runtime_proof": receipt,
                "run_id": run.run_id}


async def _server_pin(session, scope, version_id):
    """認可された scoped Registry row からのみ pin を構成する。"""
    from sqlalchemy import select
    from .models import WorkflowVersion
    version = await session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == version_id,
        WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id).with_for_update())
    if version is None:
        raise ValueError("official alias version missing")
    return OfficialAliasPin(version.definition_id, version.id, version.definition_hash,
                            version.compiled_graph_hash, version.compiler_version)


async def reserve_official_alias_submission(store, registry, scope, lease, *, version_id, proof_id,
                                            run_key, graph_hash, prompt_id, provider_graph, runtime_receipt):
    """同一 transaction で fenced Run の UUID と予約 submitting を固定する。"""
    import re
    from uuid import UUID
    from .domain import MembershipRole
    from .repository import PostgresRunRepository
    if provider_graph is None or runtime_receipt is None:
        raise ValueError("official alias graph and runtime evidence required")
    factory = getattr(store, "session_factory", None)
    if (scope.role != MembershipRole.WORKER or scope.project_id is None or not callable(factory)
            or factory is not getattr(registry, "session_factory", None)):
        raise ValueError("shared worker session factory required")
    if not isinstance(graph_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", graph_hash):
        raise ValueError("invalid provider graph hash")
    try:
        if not isinstance(prompt_id, str) or str(UUID(prompt_id)) != prompt_id:
            raise ValueError("invalid UUID")
    except (ValueError, AttributeError) as exc:
        raise ValueError("invalid provider UUID") from exc
    async with factory() as session:
        async with session.begin():
            pin = await _server_pin(session, scope, version_id)
            version, _, rows = await _load(session, scope, pin, lock=True)
            repo = PostgresRunRepository(session, getattr(store, "lease_seconds", 30))
            run = await repo._fenced_run(scope, lease.run_id, lease.worker_id, lease.fencing_token)
            if run.status != "running" or run.prompt_id is not None or run.cancel_requested:
                raise ValueError("Run is not eligible for initial submission")
            _, receipt = await _read(session, scope, version, rows, run_key, run_id=run.id)
            if receipt["state"] != "reserved" or receipt["proof_id"] != proof_id:
                raise ValueError("official alias reservation changed")
            if provider_graph is not None or runtime_receipt is not None:
                from .h3_video_vae import native_graph_hash
                from .h3_official_alias_runtime import validate_official_alias_runtime_receipt
                validate_official_alias_runtime_receipt(runtime_receipt)
                validate_official_alias_bound_graph(version.compiled_graph_json, provider_graph, await _original_request(session, scope, run))
                if native_graph_hash(provider_graph) != graph_hash:
                    raise ValueError("official alias provider graph hash mismatch")
                repo._emit(run, _ALIAS_EVENT, {"prompt_id":prompt_id, "graph_hash":graph_hash,
                    "runtime_receipt":runtime_receipt, "request_digest":receipt["binding"]["request_digest"],
                    "manifest_digest":receipt["binding"]["manifest_digest"]})
            capability = next(row for row in rows if row.capability == "runtime_initial_proof")
            capability.evidence_json = {"proof_id": proof_id, "state": "submitting", "binding": receipt["binding"],
                                        "run_id": run.id, "graph_hash": graph_hash}
            await session.flush()
            return await repo.set_prompt_id(scope, run.id, lease.worker_id, lease.fencing_token, prompt_id)


async def require_official_alias_succeeded_output(session, scope, *, version_id, receipt, output_sha256, storage, allow_verified=False):
    """昇格前の Run、immutable manifest、出力 row と CAS 実体の検査。"""
    import hashlib
    import re
    from sqlalchemy import select
    from .models import Run, OutputVersion, Asset
    if not isinstance(output_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", output_sha256) or storage is None:
        raise ValueError("output checksum and storage required")
    if not isinstance(receipt, dict) or receipt.get("state") not in ({"submitted", "verified"} if allow_verified else {"submitted"}):
        raise ValueError("submitted proof required")
    pin = await _server_pin(session, scope, version_id)
    version, _, rows = await _load(session, scope, pin, lock=True)
    binding = receipt.get("binding") or {}
    dto, checked = await _read(session, scope, version, rows, binding.get("run_key"), run_id=receipt.get("run_id"))
    if checked != receipt:
        raise ValueError("reservation changed")
    run = await session.scalar(select(Run).where(Run.id == dto.run_id, Run.workspace_id == scope.workspace_id,
        Run.project_id == scope.project_id).with_for_update())
    if run is None or run.status != "succeeded" or not run.prompt_id or run.prompt_id != receipt.get("prompt_id"):
        raise ValueError("proof Run is not successful")
    output = await session.scalar(select(OutputVersion).where(OutputVersion.id == run.output_version_id,
        OutputVersion.workspace_id == scope.workspace_id, OutputVersion.project_id == scope.project_id,
        OutputVersion.run_id == run.id, OutputVersion.manifest_id == run.manifest_id))
    if output is None or output.immutable is not True or output.checksum != output_sha256:
        raise ValueError("scoped output version mismatch")
    asset = await session.scalar(select(Asset).where(Asset.id == output.asset_id,
        Asset.workspace_id == scope.workspace_id, Asset.project_id == scope.project_id))
    if (asset is None or asset.state != "ready" or asset.checksum != output_sha256
            or asset.storage_key != storage.object_key(output_sha256)):
        raise ValueError("scoped output asset mismatch")
    digest = hashlib.sha256()
    size = 0
    with storage.open(asset.storage_key) as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    if digest.hexdigest() != output_sha256 or size != asset.byte_size:
        raise ValueError("CAS output bytes mismatch")
    return {"run_id": run.id, "prompt_id": run.prompt_id, "output_version_id": output.id,
            "asset_id": asset.id, "checksum": output_sha256}


_ALIAS_EVENT = "h3_official_alias_pre_submit"


def validate_official_alias_bound_graph(source, bound, request):
    from .h3_video_vae import validate_bound_native_vae_variant
    from .h3_execution import normalize_h3_canvas, normalize_h3_length
    validate_bound_native_vae_variant(bound, source, mode="T2VA", video_vae_id="official",
                                      proven_roles=(), expected_unet_name=BASE_MODEL_FILENAME)
    target = next(v["inputs"] for v in bound.values() if v.get("class_type") == "MiniMaxH3ImageToVideo")
    media = request["media_settings"]
    width, height = normalize_h3_canvas(media.get("width") or 1344, media.get("height") or 768)
    length = normalize_h3_length(duration_seconds=media["duration_ms"] / 1000)
    seed = next(v["inputs"]["noise_seed"] for v in bound.values() if v.get("class_type") == "RandomNoise")
    if (target["prompt"] != request["prompt"].strip() or target["width"] != width
            or target["height"] != height or target["length"] != length
            or seed != request["named_inputs"]["seed"]):
        raise ValueError("official alias graph differs from reserved request")


async def _execution_event(session, scope, run, receipt):
    from sqlalchemy import select
    from .models import RunEvent
    from .h3_official_alias_runtime import validate_official_alias_runtime_receipt
    events = list((await session.scalars(select(RunEvent).where(RunEvent.run_id == run.id,
        RunEvent.workspace_id == scope.workspace_id, RunEvent.project_id == scope.project_id,
        RunEvent.event_type == _ALIAS_EVENT))).all())
    if len(events) != 1:
        raise ValueError("official alias durable runtime evidence missing or ambiguous")
    data = events[0].payload_json
    if (not isinstance(data, dict) or data.get("prompt_id") != run.prompt_id
            or data.get("graph_hash") != receipt.get("graph_hash")
            or data.get("request_digest") != receipt["binding"]["request_digest"]
            or data.get("manifest_digest") != receipt["binding"]["manifest_digest"]):
        raise ValueError("official alias durable runtime binding mismatch")
    validate_official_alias_runtime_receipt(data.get("runtime_receipt"))
    return data


async def record_official_alias_submitted(store, registry, scope, lease, *, version_id, run_key, prompt_id):
    from .repository import PostgresRunRepository
    from .domain import MembershipRole
    factory = getattr(store, "session_factory", None)
    if scope.role != MembershipRole.WORKER or not callable(factory) or factory is not getattr(registry, "session_factory", None):
        raise ValueError("shared worker session factory required")
    async with factory() as session:
        async with session.begin():
            pin = await _server_pin(session, scope, version_id)
            version, _, rows = await _load(session, scope, pin, lock=True)
            run = await PostgresRunRepository(session)._fenced_run(scope, lease.run_id, lease.worker_id, lease.fencing_token)
            _, receipt = await _read(session, scope, version, rows, run_key, run_id=run.id)
            if run.prompt_id != prompt_id or receipt["state"] not in {"submitting", "submitted"}:
                raise ValueError("official alias submitted UUID mismatch")
            await _execution_event(session, scope, run, receipt)
            cap = next(row for row in rows if row.capability == "runtime_initial_proof")
            cap.evidence_json = {k: v for k, v in receipt.items() if k != "workflow_version_id"} | {"state":"submitted", "prompt_id":prompt_id}


async def check_official_alias_history(factory, scope, *, version_id, run_id, run_key, history):
    from sqlalchemy import select
    from .models import Run
    from .comfy import _history_provider_graph_hash
    async with factory() as session:
        pin = await _server_pin(session, scope, version_id)
        version, _, rows = await _load(session, scope, pin)
        _, receipt = await _read(session, scope, version, rows, run_key, run_id=run_id)
        run = await session.scalar(select(Run).where(Run.id == run_id, Run.workspace_id == scope.workspace_id,
            Run.project_id == scope.project_id))
        data = await _execution_event(session, scope, run, receipt)
        status = history.get("status") or {}
        prompt = history.get("prompt")
        bound = prompt[2] if isinstance(prompt, (list, tuple)) and len(prompt) >= 3 else history.get("prompt_graph")
        events = await _recovery_events(session, scope, run)
        if events:
            if len(events) != 1 or events[0].payload_json != await _recovery_evidence(
                    session, scope, run, data, history, version):
                raise ValueError("official alias recovery evidence mismatch")
        else:
            if (status.get("completed") is not True or status.get("status_str") != "success"
                    or _history_provider_graph_hash(history) != data["graph_hash"]
                    or history.get("provider_graph_hash") != data["graph_hash"]):
                raise ValueError("official alias successful history does not match durable graph")
            validate_official_alias_bound_graph(version.compiled_graph_json, bound, await _original_request(session, scope, run))
        return data


_RECOVERY_EVENT = "h3_official_alias_history_recovery"
_RECOVERY_REQUEST_EVENT = "run.h3_official_alias_output_recovery_requested"


async def _recovery_request(session, scope, run):
    import re

    from sqlalchemy import select

    from .models import RunEvent
    events = list((await session.scalars(select(RunEvent).where(
        RunEvent.run_id == run.id, RunEvent.workspace_id == scope.workspace_id,
        RunEvent.project_id == scope.project_id, RunEvent.event_type == _RECOVERY_REQUEST_EVENT))).all())
    if len(events) != 1 or not isinstance(events[0].payload_json, dict):
        raise ValueError("official alias recovery request missing or ambiguous")
    data = events[0].payload_json
    if (set(data) != {"prompt_id", "idempotency_key", "expected_sha256"}
            or data["prompt_id"] != run.prompt_id
            or not isinstance(data["idempotency_key"], str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{7,255}", data["idempotency_key"])
            or not isinstance(data["expected_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", data["expected_sha256"])):
        raise ValueError("official alias recovery request invalid")
    return data


async def _recovery_evidence(session, scope, run, data, history, version):
    from .h3_official_alias_recovery_graph import validate_alias_recovery_history
    request = await _recovery_request(session, scope, run)
    graph, evidence = validate_alias_recovery_history(history, prompt_id=run.prompt_id,
                                                        fenced_graph_hash=data["graph_hash"])
    validate_official_alias_bound_graph(version.compiled_graph_json, graph,
                                        await _original_request(session, scope, run))
    return evidence | {"request_digest": data["request_digest"],
                       "manifest_digest": data["manifest_digest"],
                       "recovery_idempotency_key": request["idempotency_key"],
                       "expected_sha256": request["expected_sha256"]}


async def _recovery_events(session, scope, run):
    from sqlalchemy import select

    from .models import RunEvent
    return list((await session.scalars(select(RunEvent).where(
        RunEvent.run_id == run.id, RunEvent.workspace_id == scope.workspace_id,
        RunEvent.project_id == scope.project_id, RunEvent.event_type == _RECOVERY_EVENT))).all())


async def record_official_alias_recovery_history(store, registry, scope, lease, *, version_id,
                                                  run_key, history, adapter):
    """Fresh runtime challenge 後、fenced worker が回復検証証拠を追記する。"""
    from .domain import MembershipRole
    from .h3_official_alias_runtime import confirm_official_alias_runtime
    from .repository import PostgresRunRepository
    factory = getattr(store, "session_factory", None)
    if (scope.role != MembershipRole.WORKER or scope.project_id is None or not callable(factory)
            or factory is not getattr(registry, "session_factory", None)):
        raise ValueError("shared worker session factory required")
    async with factory() as session:
        pin = await _server_pin(session, scope, version_id)
        version, _, rows = await _load(session, scope, pin)
        _, receipt = await _read(session, scope, version, rows, run_key, run_id=lease.run_id)
        run = await PostgresRunRepository(session)._fenced_run(
            scope, lease.run_id, lease.worker_id, lease.fencing_token)
        if (run.status != "running" or run.cancel_requested or receipt.get("state") != "submitted"
                or receipt.get("prompt_id") != run.prompt_id):
            raise ValueError("submitted recovery reservation required")
        data = await _execution_event(session, scope, run, receipt)
        await _recovery_request(session, scope, run)
    await confirm_official_alias_runtime(adapter, data["runtime_receipt"])
    async with factory() as session, session.begin():
        current_pin = await _server_pin(session, scope, version_id)
        if current_pin != pin:
            raise ValueError("official alias source pin changed")
        version, _, rows = await _load(session, scope, current_pin, lock=True)
        repo = PostgresRunRepository(session, getattr(store, "lease_seconds", 30))
        run = await repo._fenced_run(scope, lease.run_id, lease.worker_id, lease.fencing_token)
        _, checked = await _read(session, scope, version, rows, run_key, run_id=run.id)
        if (run.status != "running" or run.cancel_requested or checked != receipt
                or checked.get("state") != "submitted" or run.prompt_id != checked.get("prompt_id")):
            raise ValueError("official alias recovery reservation changed")
        current = await _execution_event(session, scope, run, checked)
        if current != data:
            raise ValueError("official alias runtime evidence changed")
        evidence = await _recovery_evidence(session, scope, run, current, history, version)
        events = await _recovery_events(session, scope, run)
        if len(events) > 1 or (events and events[0].payload_json != evidence):
            raise ValueError("official alias recovery evidence changed or ambiguous")
        if not events:
            repo._emit(run, _RECOVERY_EVENT, evidence)
            await session.flush()
        return evidence


async def verify_official_alias_promotion(session, scope, *, version_id, receipt, evidence, adapter, storage, allow_verified=False):
    from .models import Run
    from .h3_official_alias_runtime import confirm_official_alias_runtime
    output = await require_official_alias_succeeded_output(session, scope, version_id=version_id,
        receipt=receipt, output_sha256=evidence.get("output_sha256"), storage=storage, allow_verified=allow_verified)
    run = await session.get(Run, output["run_id"])
    data = await _execution_event(session, scope, run, receipt)
    await confirm_official_alias_runtime(adapter, data["runtime_receipt"])
    history = await adapter.history(run.prompt_id)
    from .comfy import _history_provider_graph_hash
    status = history.get("status") or {}
    prompt = history.get("prompt")
    bound = prompt[2] if isinstance(prompt, (list, tuple)) and len(prompt) >= 3 else history.get("prompt_graph")
    pin = await _server_pin(session, scope, version_id)
    version, _, _ = await _load(session, scope, pin)
    events = await _recovery_events(session, scope, run)
    if events:
        if len(events) != 1:
            raise ValueError("official alias recovery evidence ambiguous")
        recovered = await _recovery_evidence(session, scope, run, data, history, version)
        if events[0].payload_json != recovered or recovered["expected_sha256"] != output["checksum"]:
            raise ValueError("official alias recovery evidence mismatch")
        output["recovery_evidence"] = recovered
    else:
        if (status.get("completed") is not True or status.get("status_str") != "success"
                or _history_provider_graph_hash(history) != data["graph_hash"]
                or history.get("provider_graph_hash") != data["graph_hash"]):
            raise ValueError("official alias promotion history mismatch")
        validate_official_alias_bound_graph(version.compiled_graph_json, bound, await _original_request(session, scope, run))
    return output
