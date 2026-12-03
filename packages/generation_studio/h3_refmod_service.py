"""画像Referenceからのruntime artifact作成。Queue状態は既存Runから投影する。"""
from __future__ import annotations

import asyncio
from copy import deepcopy

from .h3_production import ProductionError, digest, identity, now, require_write, scope_key
from .h3_production_runtime import value, workflow_record


def run_status(run):
    status = value(run, "status", "pending")
    return str(getattr(status, "value", status))


class RefModServiceMixin:
    async def refmods(self, scope):
        return {"refmods": [await self.get_refmod(scope, doc["id"])
                            for doc in await self.store.list(scope, "refmod")]}

    async def get_refmod(self, scope, doc_id):
        doc = await self.store.get(scope, doc_id)
        if doc["kind"] != "refmod":
            raise ProductionError("not_found", "RefModが見つかりません。", 404)
        ops = await self._operations(scope, doc_id)
        operation = next((op for op in ops if op["kind"] == "command"), None)
        run = await self._lookup(scope, operation) if operation else None
        state = run_status(run) if run else "pending"
        if operation and operation.get("transport") and not operation["transport"].get("prompt_id"):
            state = "submission_uncertain"
        elif state in {"queued", "claimed", "created", "retrying"}:
            state = "pending"
        elif state in {"submitting", "submitted", "output_pending"}:
            state = "running"
        elif state == "quarantined":
            state = "failed"
        receipt = doc.get("artifact", {})
        # 公開projectionはallowlist。内部file名やmachine-local設定を返さない。
        return {"refmod_id": doc["id"], "revision": doc["revision"],
                **{k: doc[k] for k in ("source_reference_id", "source_reference_revision",
                    "source_asset_id", "source_checksum", "variant", "created_at")},
                "status": state, "run_id": value(run, "run_id"),
                "profile_id": doc["_snapshot"]["profile"]["profile_id"],
                "profile_checksum": doc["_snapshot"]["profile_checksum"],
                "sha256": receipt.get("sha256"), "byte_size": receipt.get("byte_size"),
                "error_code": value(run, "error_code"),
                "provenance": {"repositories": doc["_snapshot"]["profile"]["repositories"],
                    "video_vae_sha256": doc["_snapshot"]["profile"]["artifacts"]["video_vae"],
                    "object_info_hash": doc["_snapshot"]["profile"]["object_info_hash"],
                    "settings": doc["_snapshot"]["settings"]}}

    async def saved_video_refmod(self, scope, pin):
        """保存文書と実体を再照合し、動画用の内部snapshotを返す。"""
        from .h3_feihou_runtime import EXPECTED_HASHES
        try:
            doc = await self.store.get(scope, pin["refmod_id"])
            if doc["revision"] != pin["revision"]:
                raise ValueError("revision changed")
            artifact = doc["artifact"]
            profile = doc["_snapshot"]["profile"]
            revision = profile["repositories"]["refmod"]
            vae = profile["artifacts"]["video_vae"]
            if (doc["kind"] != "refmod" or artifact["sha256"] != pin["sha256"]
                    or doc["source_checksum"] != pin["source_checksum"]
                    or revision != "6131c1f62c612a074d6aac8435c26ffa19c00563"
                    or vae != EXPECTED_HASHES["video_vae_name"]):
                raise ValueError("pin or compatibility mismatch")
            public = await self.get_refmod(scope, doc["id"])
            if public["status"] != "succeeded":
                raise ValueError("extraction is not completed")
            await asyncio.to_thread(self.profiles.resolve_refmod, artifact["runtime_logical_name"], artifact["sha256"])
            return {"refmod_id": doc["id"], "revision": doc["revision"], "sha256": artifact["sha256"],
                    "source_checksum": doc["source_checksum"], "source_asset_id": doc["source_asset_id"],
                    "source_reference_id": doc["source_reference_id"], "source_reference_revision": doc["source_reference_revision"],
                    "runtime_logical_name": artifact["runtime_logical_name"], "video_vae_sha256": vae,
                    "extractor_revision": revision, "variant": doc["variant"]}
        except (KeyError, TypeError, ValueError, ProductionError) as exc:
            raise ProductionError("saved_refmod_unavailable", "保存済みRefModの完成状態、互換性、またはファイルを確認できません。") from exc

    async def share_saved_video_refmod(self, scope, pin, connection_id):
        require_write(scope)
        resolved = await self.saved_video_refmod(scope, pin)
        async with self.store.locked(scope, pin["refmod_id"]) as tx:
            if tx.document.get("revision") != pin["revision"]:
                raise ProductionError("saved_refmod_unavailable", "RefModのrevisionが変更されました。")
            key = "refmod-share-" + digest({"connection_id": connection_id, "pin": pin})
            tx.reserve(key, {"connection_id": connection_id, "pin": pin}, kind="refmod_companion_share",
                       connection_id=connection_id, pin=deepcopy(pin))
        return {**pin, "connection_id": connection_id, "variant": resolved["variant"],
                "label": ("Full" if resolved["variant"] == "full" else "Compressed") + " RefMod · " + pin["refmod_id"][-8:]}

    async def shared_video_refmod(self, scope, pin, connection_id):
        # caller は対象connectionの現行grantを検証する。scope全体の読取権は与えない。
        owner = await self.store.shared_owner(scope, pin["refmod_id"], connection_id, pin)
        owner_scope = scope.model_copy(update={"principal_id": owner})
        return await self.saved_video_refmod(owner_scope, pin)

    async def saved_video_refmods(self, scope):
        result = []
        for doc in await self.store.list(scope, "refmod"):
            artifact = doc.get("artifact") or {}
            try:
                item = await self.saved_video_refmod(scope, {"refmod_id": doc["id"], "revision": doc["revision"],
                    "sha256": artifact.get("sha256"), "source_checksum": doc.get("source_checksum")})
            except ProductionError:
                continue
            result.append({key: item[key] for key in ("refmod_id", "revision", "sha256", "source_checksum", "source_asset_id", "variant")}
                          | {"label": ("Full" if item["variant"] == "full" else "Compressed") + " RefMod · " + item["refmod_id"][-8:]})
        return {"refmods": result}

    async def create_refmod(self, scope, request):
        require_write(scope)
        ref = await self.store.get(scope, request.source_reference_id)
        async with self.store.locked(scope, ref["id"]) as tx:
            prior = deepcopy(tx.prior(request.idempotency_key, digest(request)))
        if prior:
            # document作成直前の停止でも、保存済みintentから同じ抽出を復元する。
            await self.store.create(scope, prior["refmod_document"])
            return await self.dispatch_refmod(scope, prior["refmod_id"])
        if ref["kind"] != "reference" or ref["revision"] != request.source_reference_revision:
            raise ProductionError("source_revision_stale", "元Referenceが更新されました。再選択してください。")
        if not ref["mime_type"].startswith("image/"):
            raise ProductionError("refmod_image_required", "RefModは画像Referenceから作成できます。", 422)
        asset = await self.runs.resolve_h3_media_metadata(scope, source_type="asset",
            source_id=ref["asset_id"], expected_checksum=ref["checksum"])
        if value(asset, "checksum") != ref["checksum"] or str(value(asset, "state")) != "ready":
            raise ProductionError("reference_unavailable", "元画像を確認できません。")
        profile = self.profiles.get(scope, request.profile_id)
        pin = profile.refmod_creation
        if profile.adapter_revision != "context-loop/0.7" or pin is None:
            raise ProductionError("refmod_creation_unavailable", "このProfileはRefMod作成に対応していません。")
        record = await workflow_record(self.registry, scope, pin)
        graph = value(record, "compiled_graph")
        extract = graph.get(pin.output_node, {})
        if extract.get("class_type") != "MiniMaxH3RefModExtract":
            raise ProductionError("refmod_graph_invalid", "RefMod抽出workflowを確認できません。")
        settings = {k: deepcopy(v) for k, v in extract["inputs"].items()
                    if k not in {"name", "subfolder", "vae", "refs_image.ref_image_0"}
                    and not isinstance(v, (list, dict))}
        settings.update(mode="Full Reference" if request.variant == "full" else "Compressed Reference", save=True)
        if request.variant == "full":
            settings["identity"] = 0
        semantic = request.model_dump(exclude={"idempotency_key"}) | {"profile_checksum": digest(profile), "settings": settings}
        doc_id = identity("h3mod", scope_key(scope), semantic)
        # 同じsource/pin/variantは操作キーが違っても同じ抽出を再利用する。
        try:
            previous = await self.store.get(scope, doc_id)
        except ProductionError as exc:
            if exc.code != "not_found":
                raise
            previous = None
        if previous:
            async with self.store.locked(scope, ref["id"]) as tx:
                tx.reserve(request.idempotency_key, request.model_dump(), kind="refmod_create",
                    refmod_id=doc_id, refmod_document=previous)
            return await self.dispatch_refmod(scope, doc_id)
        await self.profiles.verify(profile, self.adapter)
        logical = "studio/" + doc_id
        snapshot = {"refmod_id": doc_id, "revision": 1,
                    "profile": profile.model_dump(mode="json"), "profile_checksum": digest(profile),
                    "reference": {"reference_id": ref["id"], "revision": ref["revision"],
                        "asset_id": ref["asset_id"], "checksum": ref["checksum"], "mime_type": ref["mime_type"]},
                    "variant": request.variant, "settings": settings,
                    "runtime_file_name": logical + ".safetensors", "runtime_logical_name": logical}
        run_request = {"purpose": "h3_refmod", "executor_kind": "comfy", "output_kind": None,
            "prompt": "RefMod " + request.variant, "seed": 0,
            "workflow_version_id": pin.version_id, "workflow_definition_id": value(record, "definition_id"),
            "workflow_definition_hash": value(record, "definition_hash"), "compiled_graph_hash": pin.compiled_graph_hash,
            "compiler_version": value(record, "compiler_version"), "input_asset_ids": [ref["asset_id"]],
            "h3_refmod": snapshot}
        doc = {"id": doc_id, "kind": "refmod", "revision": 1, "asset_id": ref["asset_id"],
            "source_reference_id": ref["id"], "source_reference_revision": ref["revision"],
            "source_asset_id": ref["asset_id"], "source_checksum": ref["checksum"], "variant": request.variant,
            "created_at": now(), "updated_at": now(), "_snapshot": snapshot,
            "_create_digest": digest(semantic), "_run_request": run_request}
        async with self.store.locked(scope, ref["id"]) as tx:
            intent = tx.reserve(request.idempotency_key, request.model_dump(), kind="refmod_create",
                refmod_id=doc_id, refmod_document=doc)
            doc = deepcopy(intent["refmod_document"])
        await self.store.create(scope, doc)
        return await self.dispatch_refmod(scope, doc["id"])

    async def dispatch_refmod(self, scope, doc_id):
        require_write(scope)
        async with self.store.locked(scope, doc_id) as tx:
            if tx.document["kind"] != "refmod":
                raise ProductionError("not_found", "RefModが見つかりません。", 404)
            op = next((x for x in tx.operations if x["kind"] == "command"), None)
            if op is None:
                op = tx.reserve("refmod-create", tx.document["_run_request"], kind="command", action="extract",
                    run_key=identity("h3run", scope_key(scope), doc_id),
                    request=tx.document["_run_request"], run_id=None)
            operation = deepcopy(op)
        run = await self._lookup(scope, operation)
        if run is not None and run_status(run) in {"failed", "quarantined"}:
            # POST前失敗は同じintentで再試行できる。POST receiptがあればworkerは照会だけ行う。
            # 同じsource/pin/variantは同じ文書へ集約するため、quarantinedを除外すると
            # そのRefModを二度と作成できない。二重POST防止はRun状態ではなくreceiptで担保する。
            run = await self.runs.retry(scope, value(run, "run_id"))
        if run is None:
            try:
                result = await self.runs.create_run(scope, operation["request"], idempotency_key=operation["run_key"])
                run = value(result, "run", result)
            except Exception as exc:
                raise ProductionError("dispatch_pending", "作成Runの受付を確認中です。同じRefModの照合を実行してください。", 503) from exc
        async with self.store.locked(scope, doc_id) as tx:
            op = next(x for x in tx.operations if x["key"] == operation["key"])
            if op.get("run_id") not in (None, value(run, "run_id")):
                raise ProductionError("binding_conflict", "抽出Runのidentityが競合しました。")
            op["run_id"] = value(run, "run_id")
        return await self.get_refmod(scope, doc_id)

    async def selected_refmod(self, scope, use, ref, profile=None):
        data = use.model_dump() if hasattr(use, "model_dump") else use
        if not data.get("refmod_id"):
            return None
        doc = await self.store.get(scope, data["refmod_id"], data["refmod_revision"])
        if (doc["kind"] != "refmod" or not doc.get("artifact")
                or (doc["source_reference_id"], doc["source_reference_revision"], doc["source_asset_id"], doc["source_checksum"])
                != (ref["id"], ref["revision"], ref["asset_id"], ref["checksum"])):
            raise ProductionError("refmod_source_mismatch", "完成済みで元Referenceが一致するRefModを選択してください。")
        if profile is not None and doc["_snapshot"]["profile_checksum"] != digest(profile):
            raise ProductionError("refmod_profile_mismatch", "選択Profileで作成したRefModを選択してください。")
        if profile is not None:
            await asyncio.to_thread(self.profiles.resolve_refmod,
                doc["artifact"]["runtime_logical_name"], doc["artifact"]["sha256"])
        return {"refmod_id": doc["id"], "revision": doc["revision"], "variant": doc["variant"],
                **deepcopy(doc["artifact"])}
