"""Comfy POSTの永続send fence。checkpointやRun lifecycleは所有しない。"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import UTC, datetime
import re

from .comfy import (
    ComfyAdapterError,
    SubmittedPrompt,
    _history_provider_graph_hash,
    _validate_prompt_id,
)
from .h3_production import digest, now
from .h3_production_store import PostgresProductionStore


class SubmissionUncertain(ComfyAdapterError):
    code = "h3_submission_uncertain"


def receipt_store(runs):
    factory = getattr(runs, "session_factory", None)
    if factory is not None:
        return PostgresProductionStore(factory)
    store = getattr(runs, "_h3_production_store", None)
    if store is None or not getattr(store, "is_fake", False):
        raise ComfyAdapterError("H3 Productionの永続操作storeがありません。")
    return store


def bound_operation(tx, run):
    op = next((x for x in tx.operations if x["kind"] == "command"
               and x.get("run_key") == run.idempotency_key), None)
    if (op is None or digest(op["request"]) != digest(run.request_json)
            or op.get("run_id") not in (None, run.run_id)):
        raise ComfyAdapterError("H3 Productionのserver発行intentとRunが一致しません。")
    return op


def author_scope(worker, run):
    # The Run was authenticated and claimed by the existing Queue. Its
    # creator owns authoring documents, which a WORKER principal may execute.
    return worker.scope.model_copy(update={"principal_id": run.principal_id, "project_id": run.project_id})


async def validate_intent(worker, run):
    store = receipt_store(worker.store)
    async with store.locked(author_scope(worker, run), document_id(run)) as tx:
        return deepcopy(bound_operation(tx, run).get("transport"))


def document_id(run):
    if run.request_json.get("purpose") == "h3_refmod":
        return run.request_json["h3_refmod"]["refmod_id"]
    return run.request_json["h3_production"]["production_id"]


def initial_runtime_proof_request(run):
    """Return the exact Run binding for its optional first-proof reservation."""
    request_json = getattr(run, "request_json", None)
    snapshot = request_json.get("h3_production") if isinstance(request_json, Mapping) else None
    if not isinstance(snapshot, Mapping) or "initial_workflow_proof" not in snapshot:
        return None
    proof = snapshot.get("initial_workflow_proof")
    run_key = getattr(run, "idempotency_key", None)
    run_id = getattr(run, "run_id", None)
    required_strings = {
        "proof_id": proof.get("proof_id") if isinstance(proof, Mapping) else None,
        "version_id": proof.get("version_id") if isinstance(proof, Mapping) else None,
        "compiled_graph_hash": proof.get("compiled_graph_hash") if isinstance(proof, Mapping) else None,
        "production_id": snapshot.get("production_id"),
        "scene_id": snapshot.get("scene_id"),
        "run_key": run_key,
        "run_id": run_id,
    }
    if any(not isinstance(value, str) or not value for value in required_strings.values()):
        raise ComfyAdapterError("H3 initial workflow proof binding is invalid")
    revision = snapshot.get("revision")
    if type(revision) is not int or revision < 1:
        raise ComfyAdapterError("H3 initial workflow proof revision is invalid")
    references = snapshot.get("references")
    if not isinstance(references, list):
        raise ComfyAdapterError("H3 initial workflow proof references are invalid")
    reference_pins = []
    for reference in references:
        if not isinstance(reference, Mapping) or any(
            key not in reference for key in ("reference_id", "revision", "asset_id", "checksum")
        ):
            raise ComfyAdapterError("H3 initial workflow proof reference binding is invalid")
        reference_pins.append({
            "reference_id": reference["reference_id"],
            "revision": reference["revision"],
            "asset_id": reference["asset_id"],
            "checksum": reference["checksum"],
        })
    snapshot_without_proof = deepcopy(dict(snapshot))
    snapshot_without_proof.pop("initial_workflow_proof", None)
    return {
        **required_strings,
        "production_revision": revision,
        "snapshot_sha256": digest(snapshot_without_proof),
        "reference_pins": reference_pins,
    }


def initial_proof_recovery_graph_hash(record, run):
    """提出済みの同一Run/promptに限定し、実送信graphのhashを返す。"""
    receipt = record.get("initial_runtime_proof") if isinstance(record, Mapping) else None
    graph_hash = receipt.get("graph_hash") if isinstance(receipt, Mapping) else None
    if (not isinstance(receipt, Mapping) or receipt.get("state") not in {"submitted", "verified"}
            or receipt.get("run_id") != getattr(run, "run_id", None)
            or not isinstance(getattr(run, "prompt_id", None), str)
            or not run.prompt_id or receipt.get("prompt_id") != run.prompt_id
            or not isinstance(graph_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", graph_hash)):
        raise ComfyAdapterError("H3 initial proof recovery transport binding is invalid")
    return graph_hash


async def find_accepted(adapter, expected_hash):
    """既存Comfy queue/historyの完全graph hashで照合。推測や再POSTをしない。"""
    candidates = set()
    queue = await adapter.queue()
    for key in ("queue_running", "queue_pending"):
        for row in queue.get(key, []):
            if (isinstance(row, (list, tuple)) and len(row) >= 3
                    and _history_provider_graph_hash({"prompt": row}) == expected_hash):
                candidates.add(_validate_prompt_id(row[1]))
    requester = getattr(adapter, "_request", None)
    if requester is not None:
        response = await requester("GET", "/history", params={"max_items": 200})
        if len(response.content) > 16 * 1024 * 1024:
            raise SubmissionUncertain("H3受付照合のhistoryが上限を超えました。再送しません。")
        history = response.json()
        if not isinstance(history, dict) or len(history) > 200:
            raise SubmissionUncertain("H3受付照合のhistory契約が不正です。再送しません。")
        for prompt_id, entry in history.items():
            if isinstance(entry, dict) and _history_provider_graph_hash(entry) == expected_hash:
                candidates.add(_validate_prompt_id(prompt_id))
    if len(candidates) != 1:
        raise SubmissionUncertain("Comfyの受付を一意に確認できません。再送せず、同じRunの照合を待ちます。")
    return next(iter(candidates))


async def _initial_proof_registry_record(worker, run, binding):
    registry = getattr(worker, "workflow_registry", None)
    getter = getattr(registry, "get_initial_runtime_proof", None)
    if not callable(getter):
        raise ComfyAdapterError("H3 initial workflow proof Registry is unavailable")
    args = dict(binding)
    version_id = args.pop("version_id")
    expected_hash = args.pop("compiled_graph_hash")
    proof_id = args.pop("proof_id")
    args["expected_compiled_graph_hash"] = expected_hash
    result = getter(author_scope(worker, run), version_id, proof_id, **args)
    if hasattr(result, "__await__"):
        result = await result
    if not isinstance(result, Mapping):
        raise ComfyAdapterError("H3 initial workflow proof Registry record is invalid")
    receipt = result.get("initial_runtime_proof")
    if not isinstance(receipt, Mapping):
        raise ComfyAdapterError("H3 initial workflow proof reservation is missing")
    return registry, version_id, proof_id, receipt


async def _record_initial_proof_transport(registry, scope, version_id, proof_id, run, graph_hash, state, prompt_id=None):
    writer = getattr(registry, "record_initial_proof_transport", None)
    if not callable(writer):
        raise ComfyAdapterError("H3 initial workflow proof transport Registry is unavailable")
    result = writer(
        scope,
        version_id,
        proof_id,
        run_key=run.idempotency_key,
        run_id=run.run_id,
        graph_hash=graph_hash,
        state=state,
        prompt_id=prompt_id,
    )
    if hasattr(result, "__await__"):
        await result


async def _persist_initial_proof_prompt(store, scope, doc_id, run, graph_hash, prompt_id):
    async with store.locked(scope, doc_id) as tx:
        op = bound_operation(tx, run)
        prior = op.get("transport")
        if prior and prior.get("graph_hash") != graph_hash:
            raise ComfyAdapterError("再接続graphが元のH3送信intentと異なります。")
        if prior and prior.get("prompt_id") not in (None, prompt_id):
            raise ComfyAdapterError("Comfy prompt受付identityが競合しました。")
        op["transport"] = {
            "graph_hash": graph_hash,
            "started_at": (prior or {}).get("started_at") or now(),
            "prompt_id": prompt_id,
        }


async def _submit_initial_proof_once(worker, run, graph, manifest, store, doc_id, graph_hash, binding):
    scope = author_scope(worker, run)
    registry, version_id, proof_id, proof_receipt = await _initial_proof_registry_record(worker, run, binding)
    receipt_hash = proof_receipt.get("graph_hash")
    receipt_prompt = proof_receipt.get("prompt_id")
    if receipt_hash is not None and receipt_hash != graph_hash:
        raise ComfyAdapterError("再接続graphが元のH3 proof送信intentと異なります。")
    if receipt_prompt is not None and not isinstance(receipt_prompt, str):
        raise ComfyAdapterError("H3 proof prompt受付identityが不正です。")
    if receipt_prompt is not None:
        receipt_prompt = _validate_prompt_id(receipt_prompt)

    async with store.locked(scope, doc_id) as tx:
        op = bound_operation(tx, run)
        prior = deepcopy(op.get("transport"))
        if prior and prior.get("graph_hash") != graph_hash:
            raise ComfyAdapterError("再接続graphが元のH3送信intentと異なります。")
        if prior and prior.get("prompt_id") not in (None, receipt_prompt):
            raise ComfyAdapterError("Comfy prompt受付identityが競合しました。")
        if not prior:
            # A crash after this write is query-only on replay; it can never
            # authorize a second POST for this Run.
            op["transport"] = {"graph_hash": graph_hash, "started_at": now(), "prompt_id": None}

    if receipt_prompt:
        await _record_initial_proof_transport(
            registry, scope, version_id, proof_id, run, graph_hash, "submitted", receipt_prompt
        )
        await _persist_initial_proof_prompt(store, scope, doc_id, run, graph_hash, receipt_prompt)
        return SubmittedPrompt(receipt_prompt, datetime.now(UTC))
    if prior and prior.get("prompt_id"):
        prompt_id = prior["prompt_id"]
        await _record_initial_proof_transport(
            registry, scope, version_id, proof_id, run, graph_hash, "submitted", prompt_id
        )
        return SubmittedPrompt(prompt_id, datetime.now(UTC))

    if prior:
        # A previous attempt crossed the local send fence.  Reconcile only;
        # never issue a second Comfy POST, even if no match is found.
        try:
            prompt_id = await find_accepted(worker.adapter, graph_hash)
        except Exception as exc:
            if proof_receipt.get("state") != "reserved":
                try:
                    await _record_initial_proof_transport(
                        registry, scope, version_id, proof_id, run, graph_hash, "uncertain"
                    )
                except Exception:
                    pass
            if isinstance(exc, SubmissionUncertain):
                raise
            raise SubmissionUncertain("H3 proof受付が未確認です。再送せず、同じRunの照合を待ちます。") from exc
        await _record_initial_proof_transport(
            registry, scope, version_id, proof_id, run, graph_hash, "submitted", prompt_id
        )
        await _persist_initial_proof_prompt(store, scope, doc_id, run, graph_hash, prompt_id)
        return SubmittedPrompt(prompt_id, datetime.now(UTC))

    # First attempt: the durable Registry receipt must accept the send fence
    # before the worker is allowed to post to Comfy.
    await _record_initial_proof_transport(
        registry, scope, version_id, proof_id, run, graph_hash, "submitting"
    )
    try:
        submission = await worker.adapter.submit(graph, manifest)
    except Exception as exc:
        # The POST may have reached Comfy even when its response was lost.
        # Record uncertainty and reconcile immediately before allowing any
        # continuation of this Run.
        try:
            await _record_initial_proof_transport(
                registry, scope, version_id, proof_id, run, graph_hash, "uncertain"
            )
        except Exception:
            pass
        try:
            prompt_id = await find_accepted(worker.adapter, graph_hash)
        except Exception as reconcile_error:
            if isinstance(reconcile_error, SubmissionUncertain):
                raise reconcile_error from exc
            raise SubmissionUncertain("H3 proof受付が未確認です。再送せず、同じRunの照合を待ちます。") from reconcile_error
        submission = SubmittedPrompt(prompt_id, datetime.now(UTC))

    prompt_id = _validate_prompt_id(submission.prompt_id)
    await _record_initial_proof_transport(
        registry, scope, version_id, proof_id, run, graph_hash, "submitted", prompt_id
    )
    await _persist_initial_proof_prompt(store, scope, doc_id, run, graph_hash, prompt_id)
    return submission


async def submit_once(worker, run, graph, manifest):
    store = receipt_store(worker.store)
    doc_id = document_id(run)
    graph_hash = _history_provider_graph_hash({"prompt_graph": graph})
    proof_binding = initial_runtime_proof_request(run)
    if proof_binding is not None:
        if graph_hash is None:
            raise ComfyAdapterError("H3 initial workflow proof graph is invalid")
        return await _submit_initial_proof_once(
            worker, run, graph, manifest, store, doc_id, graph_hash, proof_binding
        )
    async with store.locked(author_scope(worker, run), doc_id) as tx:
        op = bound_operation(tx, run)
        prior = deepcopy(op.get("transport"))
        if not prior:
            # Commit this receipt BEFORE any network POST. A crash here may
            # sacrifice liveness but can never authorize an automatic second POST.
            op["transport"] = {"graph_hash": graph_hash, "started_at": now(), "prompt_id": None}
        elif prior["graph_hash"] != graph_hash:
            raise ComfyAdapterError("再接続graphが元のH3送信intentと異なります。")
    if prior and prior.get("prompt_id"):
        return SubmittedPrompt(prior["prompt_id"], datetime.now(UTC))
    try:
        if prior:
            prompt_id = await find_accepted(worker.adapter, graph_hash)
            submission = SubmittedPrompt(prompt_id, datetime.now(UTC))
        else:
            submission = await worker.adapter.submit(graph, manifest)
        async with store.locked(author_scope(worker, run), doc_id) as tx:
            op = bound_operation(tx, run)
            known = op["transport"].get("prompt_id")
            if known not in (None, submission.prompt_id):
                raise ComfyAdapterError("Comfy prompt受付identityが競合しました。")
            op["transport"]["prompt_id"] = submission.prompt_id
        return submission
    except Exception as exc:
        raise SubmissionUncertain("H3送信の受付応答が未確認です。同じRunを照合し、自動再送しません。") from exc
