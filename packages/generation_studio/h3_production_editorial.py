"""0.7 Chapter Delivery用native編集情報の一度だけの初期化と照合。"""
from __future__ import annotations

from copy import deepcopy
import re

from .comfy import ComfyAdapterError
from .h3_production import ProductionError, digest, now
from .h3_production_runtime import ContextLoopClient
from .h3_production_submission import SubmissionUncertain, author_scope, bound_operation, receipt_store


_EMPTY_EDITING = {"placements": [], "trims": [], "locked_scene_ids": [], "alternate_draft": None,
    "replacements": [], "subtitles": {"mode": "off", "asset_id": "", "offset_seconds": 0.0}}
_METADATA = {"format", "updated_at", "revision"}


def scene_editorial(snapshot: dict) -> dict:
    """公開Scene契約からのみ作る。checkpointやtensorの形式は複製しない。"""
    scenes = snapshot["scenes"]
    name = snapshot["native_run_name"]
    if not scenes or not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", name):
        raise ProductionError("runtime_editorial_invalid", "制作のScene/Runtime identityが不正です。")
    return {"run_name": name,
        "scene_order": [{"scene": i, "scene_id": scene["scene_id"]} for i, scene in enumerate(scenes, 1)],
        "chapters": [{"id": f"delivery_{i}", "title": str(scene.get("title") or f"Scene {i}").strip()[:160] or f"Chapter {i}",
                      "start_scene_id": scene["scene_id"], "start_scene": i, "text": ""}
                     for i, scene in enumerate(scenes, 1)], **deepcopy(_EMPTY_EDITING)}


def _projection(editorial: dict, name: str) -> tuple[dict, str]:
    allowed = {"run_name", "scene_order", "chapters", *_EMPTY_EDITING, *_METADATA}
    if (not isinstance(editorial, dict) or editorial.get("run_name") != name
            or set(editorial) - allowed or editorial.get("format") != "h3_chain_editorial_v1"):
        raise ProductionError("runtime_editorial_invalid", "Runtimeの編集情報を安全に照合できません。")
    revision = editorial.get("revision")
    if not isinstance(revision, str) or (revision and not re.fullmatch(r"[a-f0-9]{32}", revision)):
        raise ProductionError("runtime_editorial_invalid", "Runtimeの編集revisionが不正です。")
    # nativeが追加する日時・revisionはsemantic checksumへ含めない。
    projection = {key: deepcopy(editorial.get(key, value)) for key, value in _EMPTY_EDITING.items()}
    projection.update(run_name=name, scene_order=deepcopy(editorial.get("scene_order")),
                      chapters=deepcopy(editorial.get("chapters")))
    return projection, revision


def _recorded_result(prior: dict | None, expected: str, name: str) -> dict:
    if not prior or prior.get("checksum") != expected or prior.get("native_run_name") != name:
        raise ComfyAdapterError("Scene deliveryの永続intentが一致しません。")
    result = prior.get("result")
    if (not isinstance(result, dict) or set(result) != {"revision", "checksum"}
            or result.get("checksum") != expected or not isinstance(result.get("revision"), str)
            or not re.fullmatch(r"[a-f0-9]{32}", result["revision"])):
        raise SubmissionUncertain("Scene deliveryの初期化receiptが未確認です。照会だけで回復してください。")
    return deepcopy(result)


async def ensure_scene_editorial(worker, run, snapshot) -> dict:
    """既存operationへPOST前receiptを保存し、応答消失後はGETだけで回復する。"""
    if digest(snapshot) != digest(run.request_json.get("h3_production")):
        raise ComfyAdapterError("Scene deliveryの入力がRun intentと一致しません。")
    if snapshot.get("profile", {}).get("adapter_revision") != "context-loop/0.7":
        raise ComfyAdapterError("Scene delivery初期化はContext Loop 0.7専用です。")
    desired = scene_editorial(snapshot)
    expected = digest(desired)
    name = desired["run_name"]
    doc_id = snapshot["production_id"]
    store = receipt_store(worker.store)
    scope = author_scope(worker, run)
    async with store.locked(scope, doc_id) as tx:
        operation = bound_operation(tx, run)
        prior = deepcopy(operation.get("editorial_transport"))
        if getattr(run, "prompt_id", None) or operation.get("transport"):
            # Comfy送信後は外部編集状態を再解釈してsubmitted graphを変えない。
            return _recorded_result(prior, expected, name)
        if prior and (prior.get("checksum") != expected or prior.get("native_run_name") != name):
            raise ComfyAdapterError("Scene deliveryの送信intentが変わりました。再送しません。")
    runtime = ContextLoopClient(worker.adapter)

    async def current():
        result = await runtime.call("GET", "checkpoints", params={"run_name": name, "include_graph": "false"})
        if result.get("run_name") != name:
            raise ProductionError("runtime_editorial_invalid", "別の制作の編集情報は使用できません。")
        return _projection(result.get("editorial"), name)

    async def remember(revision: str):
        receipt = {"revision": revision, "checksum": expected}
        async with store.locked(scope, doc_id) as tx:
            operation = bound_operation(tx, run)
            known = operation.get("editorial_transport")
            if known and (known.get("checksum") != expected or known.get("native_run_name") != name):
                raise ComfyAdapterError("Scene deliveryの受付identityが競合しました。")
            if operation.get("transport") or getattr(run, "prompt_id", None):
                return _recorded_result(known, expected, name)
            if known is None:
                known = {"checksum": expected, "native_run_name": name, "started_at": now(), "mode": "observed"}
                operation["editorial_transport"] = known
            known["result"] = receipt
        return receipt

    actual, revision = await current()
    if digest(actual) == expected and revision:
        return await remember(revision)
    empty = {"run_name": name, "scene_order": [], "chapters": [], **deepcopy(_EMPTY_EDITING)}
    if digest(actual) != digest(empty) or revision:
        raise ProductionError("runtime_editorial_drift", "Runtimeに異なる章・順番・編集があります。上書きせず停止しました。")
    if prior:
        raise SubmissionUncertain("Scene deliveryの初期化応答が未確認です。再POSTせず照会だけを行います。")
    # 空のnative初期状態にだけCAS書込を許可する。commit完了前にPOSTしない。
    async with store.locked(scope, doc_id) as tx:
        operation = bound_operation(tx, run)
        known = operation.get("editorial_transport")
        if operation.get("transport") or getattr(run, "prompt_id", None):
            return _recorded_result(known, expected, name)
        send = known is None
        if send:
            operation["editorial_transport"] = {"checksum": expected, "native_run_name": name,
                "started_at": now(), "mode": "sending", "result": None}
        elif known.get("checksum") != expected or known.get("native_run_name") != name:
            raise ComfyAdapterError("Scene deliveryの送信intentが競合しました。")
    if send:
        try:
            response = await runtime.call("POST", "editorial", json={**desired, "base_revision": ""})
            if response.get("ok") is True:
                accepted, accepted_revision = _projection(response.get("editorial"), name)
                if digest(accepted) == expected and accepted_revision:
                    return await remember(accepted_revision)
        except Exception:
            # 受付応答を失っても同じRunからもう一度POSTしない。
            pass
    try:
        actual, revision = await current()
        if digest(actual) == expected and revision:
            return await remember(revision)
    except Exception as exc:
        raise SubmissionUncertain("Scene delivery初期化の応答が未確認です。再送していません。") from exc
    raise SubmissionUncertain("Scene delivery初期化の受付を確認できません。再送していません。")
