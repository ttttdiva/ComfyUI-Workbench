"""永続試行と既存Image Runの調停。Provider通信や新Queueは作らない。"""
from __future__ import annotations
from copy import deepcopy
from typing import Any
from .domain import normalize_creation_artifact_pin
from .variation_style import (
    StyleComparisonCreate, StyleSubmit, StyleError, StyleLineage, digest, identity,
    public_plan, seed_value, set_image_seed, assert_seed_supported, check_fixed,
)
from .variation_style_store import scope_key


def field(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def run_id_of(value: Any) -> str | None:
    return next((field(value, key) for key in ("run_id", "image_generation_id", "job_id", "id") if field(value, key)), None)


class StyleComparisonService:
    def __init__(self, store: Any, bridge: Any):
        self.store, self.bridge = store, bridge

    async def enable_program(self, scope, revision_id):
        return await self.bridge.enable_program(scope,revision_id)

    async def create(self, scope: Any, request: StyleComparisonCreate) -> dict[str, Any]:
        fingerprint = digest(request)
        prior = await self.store.find(scope, request.idempotency_key, fingerprint)
        if prior:
            return await self.get(scope, prior["comparison_id"])
        comparison_id = identity("vsc", scope_key(scope), request.idempotency_key)
        plan = await self.bridge.build(scope, request, comparison_id)
        # Verify what is about to become authoritative, including private pins.
        plan["checksum"] = digest({k:v for k,v in plan.items() if k != "checksum"})
        await self.store.create(scope, plan, request.idempotency_key, fingerprint)
        return await self.get(scope, comparison_id)

    async def list(self, scope: Any) -> list[dict[str, Any]]:
        return [{k:v for k,v in public_plan(p).items() if k != "cells"} | {"cell_count":len(p["cells"])}
                for p in await self.store.list(scope)]

    async def _plan(self, scope: Any, comparison_id: str) -> dict[str, Any]:
        plan = await self.store.get(scope, comparison_id)
        if plan["checksum"] != digest({k:v for k,v in plan.items() if k != "checksum"}):
            raise StyleError("style_snapshot_corrupt", "比較計画のchecksumが一致しません。", 409)
        check_fixed(plan["fixed_snapshot"])
        return plan

    async def get(self, scope: Any, comparison_id: str) -> dict[str, Any]:
        plan = await self._plan(scope, comparison_id)
        result = public_plan(plan)
        by_cell = {c["cell_id"]:c for c in result["cells"]}
        private = {c["cell_id"]:c for c in plan["cells"]}
        for c in by_cell.values():
            c["attempts"] = []
        for a in await self.store.history(scope, comparison_id):
            # Recovery after Run commit but before binding: lookup only; GET
            # never creates a Run, performs inference or retries a provider.
            job = await self.bridge.lookup(scope, run_id=a["run_id"], idempotency_key=None) if a["run_id"] else await self.bridge.lookup(scope,run_id=None,idempotency_key=a["run_key"])
            projected = await self.bridge.project_job(scope,job) if job is not None else None
            run_id = a["run_id"] or run_id_of(job)
            # viewerへ降格後も既存Runを閲覧できる。失われたbindの永続復旧は
            # write権限がある次の要求へ残し、GETで権限を昇格させない。
            if run_id and not a["run_id"] and scope.can_write():
                await self._bind(scope,plan,private[a["cell_id"]],a,run_id)
            by_cell[a["cell_id"]]["attempts"].append({k:deepcopy(a[k]) for k in (
                "attempt_id","ordinal","image_seed","created_at","parent_attempt_id"
            )} | {"run_id":run_id,"job":projected,"dispatch_pending":not bool(run_id)})
        return result

    async def _bind(self, scope: Any, plan: dict, cell: dict, attempt: dict, run_id: str) -> None:
        # The canonical Variation binding also gives Style members ordinary
        # Evaluation-backed feedback. Both binds are safe to repeat.
        await self.bridge.bind_variation(scope,plan,cell,attempt,run_id)
        await self.store.bind(scope,plan["comparison_id"],attempt["attempt_id"],run_id)

    async def submit(self, scope: Any, comparison_id: str, request: StyleSubmit) -> dict[str, Any]:
        plan = await self._plan(scope,comparison_id)
        cells = {c["cell_id"]:c for c in plan["cells"]}
        if any(cid not in cells for cid in request.cell_ids):
            raise StyleError("style_cell_not_found","比較に含まれないセルです。",404)
        if request.action in {"same_seed","new_seed"}:
            history = await self.store.history(scope,comparison_id)
            latest = next((a for a in reversed(history) if a["cell_id"]==request.cell_ids[0]),None)
            if latest:
                job = await self.bridge.lookup(scope,run_id=latest["run_id"],idempotency_key=None) if latest["run_id"] else await self.bridge.lookup(scope,run_id=None,idempotency_key=latest["run_key"])
                state = str(getattr(field(job,"status"),"value",field(job,"status","pending")))
                if state not in {"succeeded","failed","cancelled","quarantined"}:
                    # Same-key replay must still be allowed by store.reserve;
                    # distinguish an actual new reroll from response-loss replay.
                    if latest.get("operation_key") != request.idempotency_key:
                        raise StyleError("style_attempt_busy","対象の生成が完了してから再生成してください。",409)
        attempts = await self.store.reserve(scope,plan,request)
        pending = []
        completed = []
        # Recover all already-created Runs first. A response-loss replay does
        # not depend on the current catalog still being available.
        for a in attempts:
            c=cells[a["cell_id"]]
            existing=await self.bridge.lookup(scope,run_id=a["run_id"],idempotency_key=None) if a["run_id"] else await self.bridge.lookup(scope,run_id=None,idempotency_key=a["run_key"])
            if existing is not None:
                rid=run_id_of(existing)
                if not rid:
                    raise StyleError("style_invalid_run","既存Runのidentityが不正です。",503)
                await self._bind(scope,plan,c,a,rid)
                completed.append(a["cell_id"])
                continue
            if a["run_id"]:
                raise StyleError("style_run_missing","関連付け済みRunを取得できません。再生成はしていません。",409)
            if c["requires_metered_confirmation"] and not request.accept_metered_generation:
                raise StyleError("style_metered_confirmation","この操作には従量課金の確認が必要です。")
            prepared=set_image_seed(c["canonical_request"],seed_value(a["image_seed"]))
            assert_seed_supported(prepared,seed_value(a["image_seed"]))
            # All new targets are preflighted before the first new enqueue.
            verified = await self.bridge.preflight(scope,c,prepared,request.accept_metered_generation)
            if verified is not None:
                # 今回の同意を再検証したcanonical requestを投入する。Previewの同意を流用しない。
                prepared = verified
            # 両RunStoreが保存時に行うowner pin正規化をchecksumより先に適用する。
            # nullの除去やlegacy pin補完後も、実在するpinはchecksumで保護する。
            prepared = deepcopy(prepared)
            pin = normalize_creation_artifact_pin(
                prepared.get("creation_artifact_pin"), prompt_pin=prepared.get("prompt_pin"),
                default_media=prepared.get("output_kind") if prepared.get("output_kind") in {"image", "video"} else None,
            )
            if pin is not None:
                prepared["creation_artifact_pin"] = pin
            else:
                prepared.pop("creation_artifact_pin", None)
            lineage=deepcopy(c["variation_lineage"])
            lineage["style_comparison"]=StyleLineage(
                comparison_id=comparison_id,cell_id=c["cell_id"],attempt_id=a["attempt_id"],
                fixed_snapshot_checksum=plan["fixed_snapshot_checksum"],
                style_component_id=c["style_component_id"],style_revision_id=c["style_revision_id"],
                style_checksum=c["style_checksum"],image_seed=a["image_seed"],original_image_seed=c["image_seed"],
                canonical_request_checksum=digest(prepared),
            ).model_dump(mode="json")
            pending.append((a,c,prepared,lineage))
        for a,c,prepared,lineage in pending:
            try:
                job=await self.bridge.enqueue(scope,prepared,a["run_key"],lineage)
                rid=run_id_of(job)
                if not rid:
                    raise StyleError("style_invalid_run","作成したRunのidentityが不正です。",503)
                await self._bind(scope,plan,c,a,rid)
                completed.append(c["cell_id"])
            except Exception as exc:
                # No raw provider text or credential-bearing exception is exposed.
                raise StyleError("style_submit_incomplete",f"投入は途中です（関連付け済み{len(completed)}件）。Resumeで未投入分を再開できます。",503) from exc
        return await self.get(scope,comparison_id)
