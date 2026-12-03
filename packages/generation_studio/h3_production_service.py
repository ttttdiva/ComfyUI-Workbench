"""H3制作control plane。runtime操作intentと既存Runの冪等な接続。"""
from __future__ import annotations

from copy import deepcopy

from .h3_production import (
    TERMINAL,
    Command,
    InitialWorkflowProofRequest,
    ProductionDraft,
    ProductionError,
    ReferenceCreate,
    ReviewDecision,
    RuntimeMetadataResponse,
    RuntimeMetadataReview,
    SaveProduction,
    ValidationDraftRequest,
    ValidationDraftResponse,
    digest,
    identity,
    now,
    public_document,
    require_admin,
    require_write,
    scope_key,
)
from .h3_production_runtime import (
    ContextLoopClient,
    Profile,
    RuntimeProfiles,
    build_graph,
    public_review,
    value,
    workflow_record,
)
from .h3_refmod_service import RefModServiceMixin


def status(run) -> str:
    state = value(run, "status", "unknown")
    return str(getattr(state, "value", state))


class ProductionService(RefModServiceMixin):
    def __init__(self, store, runs, registry, adapter, *, profiles=None):
        self.store, self.runs, self.registry, self.adapter = store, runs, registry, adapter
        self.profiles = profiles or RuntimeProfiles()
        if getattr(store, "is_fake", False):
            # Share only an explicitly injected fake with the in-process worker.
            runs._h3_production_store = store
        self.runtime = ContextLoopClient(adapter)

    async def list(self, scope):
        return [public_document(x) for x in await self.store.list(scope, "production")]

    async def references(self, scope):
        return [public_document(x) for x in await self.store.list(scope, "reference")]

    async def create_reference(self, scope, request: ReferenceCreate):
        require_write(scope)
        try:
            asset = await self.runs.resolve_h3_media_metadata(scope, source_type="asset", source_id=request.asset_id)
        except Exception as exc:
            raise ProductionError("asset_unavailable", "このProjectの利用可能なAssetを選択してください。", 404) from exc
        mime = value(asset, "mime_type", "")
        expected = request.category if request.category in {"video", "audio"} else "image"
        if not mime.startswith(expected + "/") or str(value(asset, "state")) != "ready":
            raise ProductionError("asset_kind_mismatch", "Reference分類とAssetの種類・状態が一致しません。", 422)
        doc = request.model_dump(exclude={"idempotency_key"}) | {
            "id": identity("h3ref", scope_key(scope), request.idempotency_key), "kind": "reference",
            "revision": 1, "checksum": value(asset, "checksum"), "mime_type": mime,
            "content_url": f"/api/v1/assets/{request.asset_id}/content",
            "created_at": now(), "updated_at": now(), "_create_digest": digest(request)}
        return public_document(await self.store.create(scope, doc))

    async def _validate_references(self, scope, draft):
        for scene in draft.scenes:
            for use in scene.references:
                ref = await self.store.get(scope, use.reference_id, use.revision)
                if ref["kind"] != "reference":
                    raise ProductionError("reference_invalid", "Referenceを取得できません。", 404)
                asset = await self.runs.resolve_h3_media_metadata(scope, source_type="asset", source_id=ref["asset_id"], expected_checksum=ref["checksum"])
                if value(asset, "checksum") != ref["checksum"] or str(value(asset, "state")) != "ready":
                    raise ProductionError("reference_unavailable", "Reference Assetのchecksumまたは利用状態が変わりました。")
                await self.selected_refmod(scope, use, ref)

    async def save(self, scope, doc_id: str | None, request: SaveProduction):
        require_write(scope)
        draft = ProductionDraft.model_validate(request.model_dump(exclude={"expected_revision", "idempotency_key"}))
        await self._validate_references(scope, draft)
        if doc_id is None:
            if request.expected_revision != 0:
                raise ProductionError("revision_conflict", "新規制作のrevisionは0である必要があります。")
            doc = draft.model_dump(mode="json") | {
                "id": identity("h3prod", scope_key(scope), request.idempotency_key), "kind": "production",
                "revision": 1, "published": False, "created_at": now(), "updated_at": now(),
                "_create_digest": digest(request)}
            return public_document(await self.store.create(scope, doc))
        async with self.store.locked(scope, doc_id) as tx:
            prior = tx.prior(request.idempotency_key, digest(request))
            if prior:
                return deepcopy(prior["response"])
            if tx.document["kind"] != "production":
                raise ProductionError("not_found", "制作が見つかりません。", 404)
            if tx.document["revision"] != request.expected_revision:
                raise ProductionError("revision_conflict", "別の編集が保存されました。再読込してください。")
            if tx.document.get("published"):
                raise ProductionError("production_published", "実行済み計画は固定されています。Forkして編集してください。")
            tx.document.update(draft.model_dump(mode="json"), revision=request.expected_revision + 1, updated_at=now())
            response = public_document(tx.document)
            tx.reserve(request.idempotency_key, request.model_dump(), kind="save", response=response)
            return response

    async def fork(self, scope, doc_id, key):
        require_write(scope)
        doc = await self.store.get(scope, doc_id)
        fields = ProductionDraft.model_validate({k: doc[k] for k in ProductionDraft.model_fields}).model_dump()
        fields["title"] = fields["title"][:150] + " — Fork"
        return await self.save(scope, None, SaveProduction(**fields, expected_revision=0, idempotency_key=key))

    async def prepare_validation_draft(self, scope, request: ValidationDraftRequest):
        """同一ownerの制作から、本文を返さず検証用Sceneを固定する。"""
        require_write(scope)
        source = await self.store.get(scope, request.source_production_id)
        if source.get("kind") != "production":
            raise ProductionError("unsupported_source", "対応する制作を選択してください。", 422)
        try:
            draft = ProductionDraft.model_validate({k: source[k] for k in ProductionDraft.model_fields})
        except (KeyError, ValueError):
            raise ProductionError("unsupported_source", "対応する制作を選択してください。", 422) from None
        scene = next((s for s in draft.scenes if s.scene_id == request.scene_id), None)
        if scene is None:
            raise ProductionError("scene_not_found", "選択したSceneがありません。", 404)
        profile = self.profiles.get(scope, request.profile_id)
        if profile.workspace_id != scope.workspace_id or profile.project_id != scope.project_id:
            raise ProductionError("workflow_scope", "ProfileはこのProjectにありません。", 404)
        if profile.purpose != "validation":
            raise ProductionError("validation_profile_required", "validation Profileが必要です。", 422)
        if request.frame_count > scene.frame_count or request.frame_count > profile.max_frames or request.frame_count not in profile.frame_lengths:
            raise ProductionError("duration_unsupported", "指定したframe数は使用できません。", 422)
        if self.registry is None or not hasattr(self.registry, "get_version"):
            raise ProductionError("workflow_unavailable", "Workflow Registryを利用できません。", 503)
        pin = profile.generation
        record = await self.registry.get_version(scope, pin.version_id)
        graph = value(record, "compiled_graph")
        if (value(record, "workflow_version_id", value(record, "version_id")) != pin.version_id
                or value(record, "workspace_id") != scope.workspace_id
                or value(record, "project_id") != scope.project_id):
            raise ProductionError("workflow_scope", "WorkflowはこのProjectにありません。", 404)
        if (value(record, "immutable") is not True or value(record, "verification") != "unverified"
                or value(record, "active") is not False or not isinstance(graph, dict)
                or value(record, "compiled_graph_hash") != pin.compiled_graph_hash
                or digest(graph) != pin.compiled_graph_hash):
            raise ProductionError("workflow_proof_state", "validation Workflowの固定状態を確認できません。", 409)

        # Sourceとdestinationの明示された入力targetが一致する場合だけ対応付ける。
        # slotの位置やmedia種別から意味を推測しない。
        source_profile = self.profiles.get(scope, draft.profile_id)
        old_slots = source_profile.generation.references
        new_slots = pin.references
        def target(slot):
            return (slot.source.node, slot.source.input)
        if (len(old_slots) != len(scene.references)
                or len({target(s) for s in old_slots}) != len(old_slots)
                or len({target(s) for s in new_slots}) != len(new_slots)):
            raise ProductionError("unsupported_source", "Reference bindingを確認できません。", 422)
        by_target = {target(slot): (slot, ref) for slot, ref in zip(old_slots, scene.references, strict=True)}
        source_graph = None
        if new_slots:
            source_record = await self.registry.get_version(scope, source_profile.generation.version_id)
            source_graph = value(source_record, "compiled_graph")
            if (value(source_record, "workspace_id") != scope.workspace_id
                    or value(source_record, "project_id") != scope.project_id
                    or value(source_record, "workflow_version_id", value(source_record, "version_id")) != source_profile.generation.version_id
                    or not isinstance(source_graph, dict)
                    or value(source_record, "compiled_graph_hash") != source_profile.generation.compiled_graph_hash
                    or digest(source_graph) != source_profile.generation.compiled_graph_hash):
                raise ProductionError("unsupported_source", "Source Workflowの固定状態を確認できません。", 422)
        selected = []
        for slot in new_slots:
            match = by_target.get(target(slot))
            old_node = source_graph.get(slot.source.node, {}) if source_graph else {}
            new_node = graph.get(slot.source.node, {})
            if (match is None or match[0].media != slot.media
                    or not isinstance(old_node, dict) or not isinstance(new_node, dict)
                    or not old_node.get("class_type") or old_node.get("class_type") != new_node.get("class_type")
                    or slot.source.input not in old_node.get("inputs", {})
                    or slot.source.input not in new_node.get("inputs", {})):
                raise ProductionError("unsupported_source", "Reference bindingを確認できません。", 422)
            selected.append(match[1])
        scene = scene.model_copy(update={"frame_count": request.frame_count, "references": selected})
        prepared = ProductionDraft(title=draft.title, brief=draft.brief, profile_id=profile.profile_id, scenes=[scene])
        await self._validate_references(scope, prepared)
        document = prepared.model_dump(mode="json") | {
            "id": identity("h3prod", scope_key(scope), "validation", request.idempotency_key),
            "kind": "production", "revision": 1, "published": False,
            "created_at": now(), "updated_at": now(), "_create_digest": digest(request),
        }
        # 実行時と同じsnapshot/slot/graph検証をCPU上で行う。Runは作成しない。
        command = Command(action="generate", scene_id=scene.scene_id, expected_revision=1,
                          idempotency_key=request.idempotency_key)
        snapshot = await self._snapshot(scope, document, command, profile)
        from .h3_production_execution import validate_reference_slots
        validate_reference_slots(pin, snapshot["references"])
        build_graph(graph, pin, snapshot)
        stored = await self.store.create(scope, document)
        return ValidationDraftResponse(source_ref=request.source_production_id, production_id=stored["id"],
            revision=1, scene_id=scene.scene_id, profile_id=profile.profile_id,
            frame_count=request.frame_count).model_dump()

    async def _lookup(self, scope, op):
        return await self.runs.get_run(scope, op["run_id"]) if op.get("run_id") else await self.runs.get_run_by_idempotency(scope, op["run_key"])

    async def _operations(self, scope, doc_id):
        async with self.store.locked(scope, doc_id) as tx:
            return deepcopy(tx.operations)

    async def get(self, scope, doc_id):
        document = await self.store.get(scope, doc_id)
        if document["kind"] != "production":
            raise ProductionError("not_found", "制作が見つかりません。", 404)
        operations = await self._operations(scope, doc_id)
        runs = []
        for op in operations:
            if op["kind"] != "command":
                continue
            run = await self._lookup(scope, op)
            runs.append({"operation_key": op["key"], "action": op["action"], "scene_id": op.get("scene_id"),
                         "run_id": value(run, "run_id"), "status": status(run) if run else "dispatch_pending",
                         "output_asset_ids": list(value(run, "output_asset_ids", ()) or ()),
                         "output_version_id": value(run, "output_version_id"), "submission_uncertain": bool(op.get("transport") and not op["transport"].get("prompt_id")), "created_at": op["created_at"]})
            runs[-1]["references"] = [{
                **{k: ref[k] for k in ("reference_id", "revision", "asset_id", "checksum", "strength")},
                **({"refmod": {k: ref["refmod"][k] for k in ("refmod_id", "revision", "variant", "sha256")}}
                   if ref.get("refmod") else {})}
                for ref in op.get("request", {}).get("h3_production", {}).get("references", [])]
            if op.get("editorial_transport") and not op["editorial_transport"].get("result"):
                runs[-1]["submission_uncertain"] = True
        return public_document(document) | {"runs": runs,
            "review_receipts": [{"operation_key": o["key"], "action": o["action"],
                                 "acknowledged": bool(o.get("response")), "created_at": o["created_at"]}
                                for o in operations if o["kind"] == "review"]}

    async def readiness(self, scope, doc_id=None):
        profiles = self.profiles.profiles(scope)
        response = {"profiles": [p.public() for p in profiles], "ready": False, "issues": [],
                    "execution_authority": "context_loop", "run_authority": "generation_studio"}
        if not doc_id:
            if not profiles:
                response["issues"].append({"code": "profile_unavailable", "message": "承認済みRuntime Profileが未設定です。計画とReferenceは保存できます。"})
            return response
        document = await self.store.get(scope, doc_id)
        try:
            profile = self.profiles.get(scope, document["profile_id"])
            verify_readiness = getattr(self.profiles, "verify_readiness", self.profiles.verify)
            if (isinstance(self.profiles, RuntimeProfiles)
                    and type(self.profiles).verify is not RuntimeProfiles.verify):
                # Preserve explicit operator/test adapters that override verify().
                verify_readiness = self.profiles.verify
            await verify_readiness(profile, self.adapter)
            await workflow_record(self.registry, scope, profile.generation)
            if profile.assembly:
                await workflow_record(self.registry, scope, profile.assembly)
            draft = ProductionDraft.model_validate({k: document[k] for k in ProductionDraft.model_fields})
            await self._validate_references(scope, draft)
            if not draft.scenes or any(not s.prompt.strip() and not draft.brief.strip() for s in draft.scenes):
                raise ProductionError("prompt_required", "Sceneと動画プロンプトを入力してください。", 422)
            if any(s.frame_count not in profile.frame_lengths for s in draft.scenes):
                raise ProductionError("duration_unsupported", "Profileに対応するSceneの長さを選択してください。", 422)
            from .h3_production_execution import validate_reference_slots
            for scene in draft.scenes:
                refs = [await self.store.get(scope, use.reference_id, use.revision) for use in scene.references]
                validate_reference_slots(profile.generation, [dict(ref, strength=use.strength,
                    refmod=await self.selected_refmod(scope, use, ref, profile))
                    for ref, use in zip(refs, scene.references, strict=True)])
            response["ready"] = True
        except ProductionError as exc:
            response["issues"].append({"code": exc.code, "message": str(exc)})
        return response

    def native_name(self, scope, doc):
        return identity("studio", scope_key(scope), doc["id"])

    async def runtime_state(self, scope, doc_id):
        doc = await self.store.get(scope, doc_id)
        name = self.native_name(scope, doc)
        if not doc.get("published"):
            return {"reviews": [], "checkpoints": [], "authority": "context_loop"}
        reviews = await self.runtime.reviews(name)
        checkpoints = await self.runtime.checkpoints(name)
        # Only the native ready/ordinal identifiers are projected. No copied
        # manifest, conditioning tensor, filesystem path or mutable local head.
        return {"authority": "context_loop", "reviews": [public_review(r, name) for r in reviews],
                "checkpoints": [{k: x[k] for k in ("clip_index", "scene", "index", "shot_id", "ready", "scene_id") if k in x}
                                for x in checkpoints.get("checkpoints", []) if isinstance(x, dict)]}

    async def runtime_metadata(self, scope, doc_id):
        """通常runtimeを同じscopeで読み、許可metadataだけを返す。"""
        state = await self.runtime_state(scope, doc_id)
        reviews = [RuntimeMetadataReview(
            review_id=review["review_id"],
            scene_index=review.get("scene_index"),
            scene_id=review.get("scene_id"),
            actionable=review["actionable"],
            candidate_batch=review["candidate_batch"],
            has_preview=review["has_preview"],
            durable=review["durable"],
        ) for review in state["reviews"]]
        return RuntimeMetadataResponse(authority="context_loop", reviews=reviews,
                                       checkpoint_count=len(state["checkpoints"])).model_dump()

    async def _snapshot(self, scope, doc, command, profile):
        if not doc["scenes"]:
            raise ProductionError("scene_required", "Sceneを追加してください。", 422)
        index = next((i + 1 for i, s in enumerate(doc["scenes"]) if s["scene_id"] == command.scene_id), None)
        if command.action != "assemble" and index is None:
            raise ProductionError("scene_not_found", "選択したSceneがありません。", 404)
        name = self.native_name(scope, doc)
        snapshot = {"production_id": doc["id"], "revision": doc["revision"], "action": command.action,
                    "scene_id": command.scene_id, "scene_index": index, "brief": doc["brief"],
                    "scenes": deepcopy(doc["scenes"]), "native_run_name": name,
                    "profile": profile.model_dump(mode="json"), "profile_checksum": digest(profile)}
        if command.action == "resume" or (index and index > 1) or command.action == "assemble":
            inventory = await self.runtime.checkpoints(name)
            ready = [x for x in inventory.get("checkpoints", []) if isinstance(x, dict) and x.get("ready")]
            # Native v0.6 identifies checkpoints by scene, not a local counter.
            ready_indices = {int(x["scene"]) for x in ready if isinstance(x.get("scene"), int)}
            needed = set(range(1, len(doc["scenes"]) + 1)) if command.action == "assemble" else set(range(1, index))
            if not needed <= ready_indices:
                raise ProductionError("checkpoint_not_ready", "必要な先行SceneのcheckpointがRuntimeにありません。")
            saved = await self.runtime.saved_run(name)
            inputs = saved.get("plan_inputs")
            if not isinstance(inputs, dict) or not isinstance(inputs.get("plan_json"), str):
                raise ProductionError("saved_plan_unavailable", "Runtimeの保存済みPlanを取得できません。")
            # JSON authoring fields/scalars only; never persist runtime file
            # paths, conditioning or tensor payloads in a Studio request.
            record = await workflow_record(self.registry, scope, profile.generation)
            allowed = value(record, "compiled_graph")[profile.generation.plan_node]["inputs"]
            snapshot["saved_plan_inputs"] = {key: val for key, val in inputs.items()
                if key in allowed and not isinstance(val, (dict, list))}
            if "plan_json" not in snapshot["saved_plan_inputs"]:
                raise ProductionError("saved_plan_unavailable", "Plan bindingを確認できません。")
        refs = []
        if index:
            for use in doc["scenes"][index - 1]["references"]:
                ref = await self.store.get(scope, use["reference_id"], use["revision"])
                asset = await self.runs.resolve_h3_media_metadata(scope, source_type="asset", source_id=ref["asset_id"], expected_checksum=ref["checksum"])
                if value(asset, "checksum") != ref["checksum"] or str(value(asset, "state")) != "ready":
                    raise ProductionError("reference_unavailable", "ReferenceのAssetを使用できません。")
                refs.append({"reference_id": ref["id"], "revision": ref["revision"], "category": ref["category"],
                             "asset_id": ref["asset_id"], "checksum": ref["checksum"], "mime_type": ref["mime_type"], "strength": use["strength"]})
                selected = await self.selected_refmod(scope, use, ref, profile)
                if selected:
                    refs[-1]["refmod"] = selected
        snapshot["references"] = refs
        return snapshot

    async def submit(self, scope, doc_id, request: Command):
        require_write(scope)
        # Replay/recovery first. It never replaces the frozen request with a
        # newer profile or reuses an idempotency key for changed user intent.
        async with self.store.locked(scope, doc_id) as tx:
            prior = tx.prior(request.idempotency_key, digest(request))
            if prior:
                operation = deepcopy(prior)
            else:
                operation = None
        if operation is None:
            doc = await self.store.get(scope, doc_id)
            if doc["revision"] != request.expected_revision or doc["kind"] != "production":
                raise ProductionError("revision_conflict", "制作計画が変わりました。再読込してください。")
            profile = self.profiles.get(scope, doc["profile_id"])
            gate = await self.readiness(scope, doc_id)
            if not gate["ready"]:
                raise ProductionError(gate["issues"][0]["code"], gate["issues"][0]["message"])
            if doc.get("published") and await self.runtime.reviews(self.native_name(scope, doc)):
                raise ProductionError("review_pending", "Runtimeに判断待ちのReviewがあります。先にReviewを完了してください。")
            pin = profile.assembly if request.action == "assemble" else profile.generation
            if pin is None:
                raise ProductionError("assembly_unavailable", "このProfileにはAssembly workflowがありません。")
            record = await workflow_record(self.registry, scope, pin)
            snapshot = await self._snapshot(scope, doc, request, profile)
            if len(snapshot["references"]) != len(pin.references):
                raise ProductionError("reference_slots", f"このProfileには順番通りに{len(pin.references)}件のReferenceが必要です。", 422)
            from .h3_production_execution import validate_reference_slots
            validate_reference_slots(pin, snapshot["references"])
            build_graph(value(record, "compiled_graph"), pin, snapshot)
            run_request = {"purpose": "h3_production", "executor_kind": "comfy", "output_kind": "video",
                           "prompt": doc["scenes"][snapshot["scene_index"] - 1]["prompt"] if snapshot["scene_index"] else "Assembly",
                           "seed": int(doc["scenes"][snapshot["scene_index"] - 1]["seed"]) if snapshot["scene_index"] else 0,
                           "workflow_version_id": pin.version_id, "workflow_definition_id": value(record, "definition_id"),
                           "workflow_definition_hash": value(record, "definition_hash"), "compiled_graph_hash": pin.compiled_graph_hash,
                           "compiler_version": value(record, "compiler_version"),
                           "input_asset_ids": [r["asset_id"] for r in snapshot["references"]], "h3_production": snapshot}
            async with self.store.locked(scope, doc_id) as tx:
                prior = tx.prior(request.idempotency_key, digest(request))
                if prior:
                    operation = deepcopy(prior)
                else:
                    if tx.document["revision"] != request.expected_revision:
                        raise ProductionError("revision_conflict", "確認中に制作計画が変更されました。")
                    for op in tx.operations:
                        if op["kind"] != "command":
                            continue
                        run = await self._lookup(scope, op)
                        if op.get("transport") and not op["transport"].get("prompt_id"):
                            raise ProductionError("submission_uncertain", "Comfyの受付未確認Runがあります。同じRunを照合してください。")
                        if run is not None and value(run, "prompt_id") and status(run) in TERMINAL:
                            progress = await self.adapter.progress(value(run, "prompt_id"))
                            if progress.state not in {"succeeded", "completed", "done", "failed", "error", "failure", "cancelled", "canceled"}:
                                raise ProductionError("runtime_still_active", "Studio停止後もRuntimeが動作中です。同じRunを復旧してください。")
                        if run is None or status(run) not in TERMINAL:
                            raise ProductionError("production_busy", "実行中または投入確認待ちのRunがあります。Resume dispatchで確認してください。")
                        if op.get("scene_id") == request.scene_id and request.action == "generate":
                            raise ProductionError("scene_already_started", "生成済みSceneはReviewのRetry、またはResumeを使用してください。")
                    operation = deepcopy(tx.reserve(request.idempotency_key, request.model_dump(), kind="command",
                        action=request.action, scene_id=request.scene_id,
                        run_key=identity("h3run", scope_key(scope), doc_id, request.idempotency_key),
                        request=run_request, run_id=None))
                    tx.document["published"] = True
        return await self.dispatch(scope, doc_id, operation["key"])

    @staticmethod
    def _sanitize_initial_proof_projection(projection):
        # The saved prompt is used only by the server-authored Run request;
        # proof command responses do not echo it.
        result = deepcopy(projection)
        result.pop("brief", None)
        for scene in result.get("scenes", []):
            if isinstance(scene, dict):
                scene.pop("prompt", None)
        return result

    async def dispatch(self, scope, doc_id, key):
        require_write(scope)
        async with self.store.locked(scope, doc_id) as tx:
            op = next((x for x in tx.operations if x["key"] == key and x["kind"] == "command"), None)
            if op is None:
                raise ProductionError("operation_not_found", "投入intentが見つかりません。", 404)
            operation = deepcopy(op)
        if operation.get("action") == "initial_workflow_proof":
            require_admin(scope)
        run = await self._lookup(scope, operation)
        if run is not None and status(run) == "failed" and (operation.get("transport") or operation.get("editorial_transport")):
            # Retry the canonical Run, whose worker receipt is query-only.
            run = await self.runs.retry(scope, value(run, "run_id"))
        if run is None:
            try:
                result = await self.runs.create_run(scope, operation["request"], idempotency_key=operation["run_key"])
                run = value(result, "run", result)
            except Exception as exc:
                raise ProductionError("dispatch_pending", "Run投入の応答が未確認です。Resume dispatchは同じintentだけを再確認します。", 503) from exc
        async with self.store.locked(scope, doc_id) as tx:
            op = next(x for x in tx.operations if x["key"] == key)
            if op.get("run_id") not in (None, value(run, "run_id")):
                raise ProductionError("binding_conflict", "操作に別Runが関連付けられています。")
            op["run_id"] = value(run, "run_id")
        projection = await self.get(scope, doc_id)
        if operation.get("action") == "initial_workflow_proof":
            return self._sanitize_initial_proof_projection(projection)
        return projection

    async def submit_initial_workflow_proof(self, scope, doc_id, request: InitialWorkflowProofRequest):
        """Reserve one owner/admin proof Run for an unpublished, one-scene draft."""
        require_admin(scope)
        async with self.store.locked(scope, doc_id) as tx:
            prior = tx.prior(request.idempotency_key, digest(request))
            if prior:
                if prior.get("kind") != "command" or prior.get("action") != "initial_workflow_proof":
                    raise ProductionError("idempotency_conflict", "この操作キーは別の制作操作に使われています。")
                operation = deepcopy(prior)
            else:
                operation = None
        if operation is not None:
            return await self.dispatch(scope, doc_id, operation["key"])

        doc = await self.store.get(scope, doc_id)
        if doc.get("kind") != "production":
            raise ProductionError("not_found", "制作が見つかりません。", 404)
        if doc.get("revision") != request.expected_revision:
            raise ProductionError("revision_conflict", "制作計画が変わりました。再読込してください。")
        if doc.get("published"):
            raise ProductionError("production_published", "初回proofには未公開の専用draftが必要です。")
        if len(doc.get("scenes", ())) != 1 or doc["scenes"][0].get("scene_id") != request.scene_id:
            raise ProductionError("initial_proof_scene", "初回proofは保存済みのSceneが1件だけのdraftに限られます。", 422)

        profile = self.profiles.get(scope, doc["profile_id"])
        if profile.purpose != "validation":
            raise ProductionError("validation_profile_required", "初回proofには登録済みのvalidation Profileが必要です。", 422)
        pin = profile.generation
        if (pin.version_id != request.workflow_version_id
                or pin.compiled_graph_hash != request.expected_compiled_graph_hash):
            raise ProductionError("workflow_pin_mismatch", "要求されたWorkflow version/hashがdraftのvalidation Profile pinと一致しません。", 409)

        # Validate all operator-owned runtime pins before any Run reservation.
        verify = getattr(self.profiles, "verify_readiness", self.profiles.verify)
        if (isinstance(self.profiles, RuntimeProfiles)
                and type(self.profiles).verify is not RuntimeProfiles.verify):
            verify = self.profiles.verify
        await verify(profile, self.adapter)
        if self.registry is None or not hasattr(self.registry, "get_version"):
            raise ProductionError("workflow_unavailable", "Workflow Registryを利用できません。", 503)
        record = await self.registry.get_version(scope, pin.version_id)
        if (value(record, "workflow_version_id", value(record, "version_id")) != pin.version_id
                or value(record, "workspace_id") != scope.workspace_id
                or value(record, "project_id") != scope.project_id):
            raise ProductionError("workflow_scope", "WorkflowはこのProjectのversionではありません。", 404)
        if (value(record, "immutable") is not True
                or value(record, "verification") != "unverified"
                or value(record, "active") is not False):
            raise ProductionError("workflow_proof_state", "初回proofの対象はimmutable・未検証・inactive versionに限られます。", 409)
        if value(record, "compiled_graph_hash") != pin.compiled_graph_hash:
            raise ProductionError("workflow_drift", "Registryのcompiled graph hashがProfile pinと一致しません。", 409)

        # A fresh Registry validate is a read/preflight operation. It does not
        # verify or promote the immutable version.
        validation = await self.registry.validate(scope, pin.version_id, adapter=self.adapter)
        if value(validation, "preflight") != "ready" or value(validation, "missing_capabilities", ()):
            raise ProductionError("workflow_preflight_failed", "Workflow Registryの最新CPU validateでacceptされませんでした。", 409)
        # Re-read after preflight so an intervening verification/promotion
        # cannot turn this command into a second or ordinary production Run.
        record = await self.registry.get_version(scope, pin.version_id)
        if (value(record, "workflow_version_id", value(record, "version_id")) != pin.version_id
                or value(record, "workspace_id") != scope.workspace_id
                or value(record, "project_id") != scope.project_id
                or value(record, "compiled_graph_hash") != pin.compiled_graph_hash
                or value(record, "immutable") is not True
                or value(record, "verification") != "unverified"
                or value(record, "active") is not False):
            raise ProductionError("workflow_proof_state", "Registry versionのimmutable・未検証・inactive状態が変わりました。", 409)

        proof_command = Command(action="generate", scene_id=request.scene_id,
                                expected_revision=request.expected_revision,
                                idempotency_key=request.idempotency_key)
        snapshot = await self._snapshot(scope, doc, proof_command, profile)
        if snapshot["scene_index"] != 1 or len(snapshot["scenes"]) != 1:
            raise ProductionError("initial_proof_scene", "初回proofでは1件目のSceneだけを実行できます。", 422)
        if len(snapshot["references"]) != len(pin.references):
            raise ProductionError("reference_slots", f"このProfileには順番通りに{len(pin.references)}件のReferenceが必要です。", 422)
        from .h3_production_execution import validate_reference_slots
        validate_reference_slots(pin, snapshot["references"])
        graph = value(record, "compiled_graph")
        build_graph(graph, pin, snapshot)

        run_key = identity("h3run", scope_key(scope), doc_id, request.idempotency_key)
        proof_id = identity("h3proof", scope_key(scope), doc_id, request.idempotency_key)
        snapshot_sha256 = digest(snapshot)
        binding = {
            "production_id": doc_id,
            "production_revision": doc["revision"],
            "scene_id": request.scene_id,
            "run_key": run_key,
            "snapshot_sha256": snapshot_sha256,
            "reference_pins": [{key: ref[key] for key in ("reference_id", "revision", "asset_id", "checksum")}
                                for ref in snapshot["references"]],
        }
        run_request = {
            "purpose": "h3_production", "executor_kind": "comfy", "output_kind": "video",
            "prompt": doc["scenes"][0]["prompt"], "seed": int(doc["scenes"][0]["seed"]),
            "workflow_version_id": pin.version_id,
            "workflow_definition_id": value(record, "workflow_definition_id", value(record, "definition_id")),
            "workflow_definition_hash": value(record, "definition_hash"),
            "compiled_graph_hash": pin.compiled_graph_hash,
            "compiler_version": value(record, "compiler_version"),
            "input_asset_ids": [ref["asset_id"] for ref in snapshot["references"]],
            "h3_production": snapshot | {"initial_workflow_proof": {
                "proof_id": proof_id,
                "version_id": pin.version_id,
                "compiled_graph_hash": pin.compiled_graph_hash,
            }},
        }

        async with self.store.locked(scope, doc_id) as tx:
            prior = tx.prior(request.idempotency_key, digest(request))
            if prior:
                if prior.get("kind") != "command" or prior.get("action") != "initial_workflow_proof":
                    raise ProductionError("idempotency_conflict", "この操作キーは別の制作操作に使われています。")
                operation = deepcopy(prior)
            else:
                if (tx.document.get("kind") != "production"
                        or tx.document.get("revision") != request.expected_revision
                        or tx.document.get("published")
                        or len(tx.document.get("scenes", ())) != 1
                        or tx.document["scenes"][0].get("scene_id") != request.scene_id):
                    raise ProductionError("revision_conflict", "proof予約中に未公開の1-scene draftが変わりました。")
                if any(op.get("kind") == "command" for op in tx.operations):
                    raise ProductionError("initial_proof_exists", "このdraftには初回proofまたはRunの操作が既にあります。", 409)
                proof_reservation = await self.registry.reserve_initial_proof(
                    scope, pin.version_id, request.expected_compiled_graph_hash,
                    proof_id=proof_id, binding=binding,
                    idempotency_key=identity("h3proofkey", scope_key(scope), doc_id, request.idempotency_key),
                )
                if value(proof_reservation, "proof_id") != proof_id:
                    raise ProductionError("workflow_proof_reservation", "Registry proof reservationを確認できません。", 503)
                operation = deepcopy(tx.reserve(
                    request.idempotency_key, request.model_dump(), kind="command",
                    action="initial_workflow_proof", scene_id=request.scene_id,
                    run_key=run_key, request=run_request, run_id=None,
                    proof_id=proof_id, snapshot_sha256=snapshot_sha256,
                ))
                tx.document["published"] = True
        return await self.dispatch(scope, doc_id, operation["key"])

    async def review(self, scope, doc_id, request: ReviewDecision):
        require_write(scope)
        doc = await self.store.get(scope, doc_id)
        name = self.native_name(scope, doc)
        # A durable send reservation is written BEFORE the POST. Replaying an
        # uncertain reservation is query-only; never POST another GPU retry.
        async with self.store.locked(scope, doc_id) as tx:
            prior = tx.prior(request.idempotency_key, digest(request))
            if prior:
                if prior.get("response"):
                    return prior["response"]
                raise ProductionError("review_uncertain", "前回のReview操作は応答未確認です。Runtime状態を更新してください。再送はしません。")
        native = next((x for x in await self.runtime.reviews(name) if public_review(x, name)["review_id"] == request.token), None)
        if native is None or not public_review(native, name)["actionable"]:
            raise ProductionError("review_stale", "このReviewは終了済み、またはRuntime側で候補生成中です。")
        operations = await self._operations(scope, doc_id)
        snapshots = [op["request"]["h3_production"] for op in operations
            if op["kind"] == "command" and op.get("request", {}).get("h3_production")
            and op["request"]["h3_production"].get("action") != "assemble"]
        # 実行済みRunのadapterを現在のoperator設定で再解釈しない。
        profile = (Profile.model_validate(snapshots[-1]["profile"]) if snapshots
                   else self.profiles.get(scope, doc["profile_id"]))
        async with self.store.locked(scope, doc_id) as tx:
            prior = tx.prior(request.idempotency_key, digest(request))
            if prior:
                if prior.get("response"):
                    return prior["response"]
                raise ProductionError("review_uncertain", "同じReview操作を確認中です。")
            if any(x["kind"] == "review" and x.get("review_id") == request.token for x in tx.operations):
                raise ProductionError("review_already_sent", "このReviewへの操作は送信済みです。状態を更新してください。")
            tx.reserve(request.idempotency_key, request.model_dump(), kind="review", action=request.action,
                       review_id=request.token, response=None)
        is_v07 = profile.adapter_revision == "context-loop/0.7"
        # 0.7のsingle Scene promptは元々次Sceneを投入しない。native stopの
        # ExecutionBlockerでdeliveryを失わないよう現在Sceneのapproveへ変換する。
        action = "approve" if is_v07 and request.action == "stop" else request.action
        payload = {"token": native["token"], "action": action, "seed": request.seed}
        payload["scene_prompt"] = str(native.get("scene_prompt", "")) if is_v07 else request.scene_prompt
        receipt = await self.runtime.call("POST", "review", json=payload)
        expected_action = "retry" if action == "reroll" else action
        if receipt.get("ok") is not True or receipt.get("action") != expected_action:
            raise ProductionError("review_uncertain", "RuntimeのReview受付を確認できません。自動再送せず状態を再確認してください。", 503)
        response = {"acknowledged": True, "action": request.action}
        if is_v07:
            response["native_action"] = action
        async with self.store.locked(scope, doc_id) as tx:
            next(x for x in tx.operations if x["key"] == request.idempotency_key)["response"] = response
        return response

    async def cancel(self, scope, doc_id, operation_key):
        require_write(scope)
        operations = await self._operations(scope, doc_id)
        op = next((x for x in operations if x["key"] == operation_key and x["kind"] == "command"), None)
        if not op:
            raise ProductionError("operation_not_found", "この制作のRunではありません。", 404)
        run = await self._lookup(scope, op)
        if run is None:
            raise ProductionError("dispatch_pending", "投入の成否をResume dispatchで確認してから停止してください。")
        await self.runs.cancel(scope, value(run, "run_id"))
        return await self.get(scope, doc_id)
