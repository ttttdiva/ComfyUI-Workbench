from __future__ import annotations

import asyncio
import io
import secrets
from collections.abc import Mapping
from typing import Any

from PIL import Image

from .body_repair import (
    ANIMA_STRUCTURE_PATCH_FILENAME,
    BodyRepairLease,
    BodyRepairStage,
    SAM31_CHECKPOINT,
)
from .body_repair_masks import (
    derive_auto_repair_mask,
    mask_descriptor,
)
from .body_repair_postgres import PostgresBodyRepairStore
from .comfy import ComfyAdapter, OutputReference
from .domain import AssetMetadata, AssetState, ProvenanceKind, ScopeContext
from .storage import CasStorage


class BodyRepairWorkerError(Exception):
    pass


def _safe_stage_name(prefix: str) -> str:
    return f"{prefix}_{secrets.token_urlsafe(12)}.png"


def _output_references(
    prompt_id: str,
    history: Mapping[str, Any],
    *,
    node_id: str,
) -> tuple[OutputReference, ...]:
    outputs = history.get("outputs") if isinstance(history, Mapping) else None
    if not isinstance(outputs, Mapping):
        return ()

    node = outputs.get(node_id)
    if not isinstance(node, Mapping):
        return ()

    images = node.get("images")
    if not isinstance(images, list):
        return ()

    refs: list[OutputReference] = []
    for image in images:
        if not isinstance(image, Mapping):
            continue
        ref = OutputReference(
            prompt_id=prompt_id,
            node_id=node_id,
            filename=str(image.get("filename") or ""),
            subfolder=str(image.get("subfolder") or ""),
            file_type=str(image.get("type") or "output"),
        )
        ref.relative_query()
        refs.append(ref)
    return tuple(refs)


def _image_size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as image:
        return image.width, image.height


class BodyRepairProcessor:
    def __init__(
        self,
        *,
        store: Any,
        run_store: Any,
        adapter: ComfyAdapter,
        storage: CasStorage,
        scope: ScopeContext,
        sam3d_model_id: str | None,
    ) -> None:
        self.store = store
        self.run_store = run_store
        self.adapter = adapter
        self.storage = storage
        self.scope = scope
        self.sam3d_model_id = sam3d_model_id

    async def _asset_bytes(self, asset_id: str) -> tuple[bytes, AssetMetadata]:
        metadata = await self.run_store.resolve_asset_metadata(
            self.scope,
            asset_id,
        )
        with self.storage.open(metadata.storage_key) as handle:
            data = handle.read()
        return data, metadata

    async def _persist_png(
        self,
        data: bytes,
        *,
        role: str,
        plan_id: str,
    ) -> str:
        width, height = _image_size(data)
        obj = self.storage.ingest(
            data,
            mime_type="image/png",
            width=width,
            height=height,
            metadata={
                "body_repair_role": role,
                "body_repair_plan_id": plan_id,
            },
            provenance={
                "source": ProvenanceKind.EXACT,
                "operation": ProvenanceKind.INFERRED,
            },
        )
        metadata = AssetMetadata(
            asset_id=obj.asset_id,
            workspace_id=self.scope.workspace_id,
            project_id=self.scope.project_id,
            checksum=obj.checksum,
            mime_type=obj.mime_type,
            byte_size=obj.byte_size,
            width=obj.width,
            height=obj.height,
            duration_ms=None,
            storage_key=obj.storage_key,
            state=AssetState.READY,
            source="body_repair",
            metadata=obj.metadata or {},
            provenance=obj.provenance or {},
        )
        return await self.run_store.create_asset(
            self.scope,
            metadata.model_dump(mode="json"),
        )

    async def _stage_png(self, data: bytes, prefix: str) -> str:
        return await self.adapter.stage_image_input(
            _safe_stage_name(prefix),
            data,
            "image/png",
        )

    async def _wait(
        self,
        prompt_id: str,
        lease: BodyRepairLease,
    ) -> Mapping[str, Any]:
        heartbeat_deadline = asyncio.get_running_loop().time() + 20.0

        for _ in range(1200):
            progress = await self.adapter.progress(prompt_id)
            state = str(getattr(progress, "state", "")).lower()

            if state in {"completed", "succeeded", "success"}:
                return await self.adapter.history(prompt_id)
            if state in {"failed", "error", "cancelled"}:
                raise BodyRepairWorkerError(
                    f"ComfyUI Body Repair preprocessing failed: {state}"
                )

            now = asyncio.get_running_loop().time()
            if now >= heartbeat_deadline:
                await self.store.heartbeat(self.scope, lease)
                heartbeat_deadline = now + 20.0

            await asyncio.sleep(0.5)

        raise BodyRepairWorkerError(
            "ComfyUI Body Repair preprocessing timed out"
        )

    async def _submit_graph(
        self,
        graph: Mapping[str, Any],
        lease: BodyRepairLease,
    ) -> tuple[str, Mapping[str, Any]]:
        submit_utility = getattr(self.adapter, "submit_utility", None)
        if not callable(submit_utility):
            raise BodyRepairWorkerError(
                "Comfy adapter does not support server-owned utility prompts"
            )

        submitted = await submit_utility(
            graph,
            client_id=self.scope.principal_id,
        )
        prompt_id = str(submitted.prompt_id)
        history = await self._wait(prompt_id, lease)
        return prompt_id, history

    async def run_once(self, worker_id: str) -> str | None:
        lease = await self.store.claim_next(
            self.scope,
            worker_id=worker_id,
        )
        if lease is None:
            return None

        try:
            plan = await self.store.get_plan(
                self.scope,
                lease.plan_id,
            )
            if lease.stage == BodyRepairStage.DETECT:
                await self._detect(plan, lease)
            else:
                await self._analyze(plan, lease)
            return lease.plan_id
        except Exception as exc:
            code = (
                str(exc)
                if str(exc) in {
                    "no_person_detected",
                    "repair_mask_too_large",
                    "sam3d_model_unconfigured",
                }
                else "body_repair_preprocess_failed"
            )
            await self.store.fail_claim(
                self.scope,
                lease,
                code=code,
                message=str(exc)[:320],
            )
            return lease.plan_id

    async def _detect(
        self,
        plan: Any,
        lease: BodyRepairLease,
    ) -> None:
        source_data, _ = await self._asset_bytes(plan.source_asset_id)
        source_name = await self._stage_png(
            source_data,
            "body_repair_source",
        )

        graph = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {
                    "ckpt_name": SAM31_CHECKPOINT,
                },
            },
            "2": {
                "class_type": "LoadImage",
                "inputs": {
                    "image": source_name,
                },
            },
            "3": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "person:8",
                    "clip": ["1", 1],
                },
            },
            "4": {
                "class_type": "SAM3_Detect",
                "inputs": {
                    "model": ["1", 0],
                    "image": ["2", 0],
                    "conditioning": ["3", 0],
                    "threshold": 0.45,
                    "refine_iterations": 2,
                    "individual_masks": True,
                },
            },
            "5": {
                "class_type": "MaskToImage",
                "inputs": {
                    "mask": ["4", 0],
                },
            },
            "6": {
                "class_type": "SaveImage",
                "inputs": {
                    "images": ["5", 0],
                    "filename_prefix": "body_repair_person",
                },
            },
        }

        prompt_id, history = await self._submit_graph(graph, lease)
        refs = _output_references(
            prompt_id,
            history,
            node_id="6",
        )
        if not refs:
            raise ValueError("no_person_detected")

        persons = []
        for index, ref in enumerate(refs[:8]):
            data = await self.adapter.fetch_output(ref)
            descriptor = mask_descriptor(data)
            if descriptor.bbox_xyxy is None or descriptor.area_ratio <= 0:
                continue

            asset_id = await self._persist_png(
                data,
                role=f"observed_person_{index}",
                plan_id=plan.plan_id,
            )
            metadata = await self.run_store.resolve_asset_metadata(
                self.scope,
                asset_id,
            )

            from .body_repair import BodyRepairPerson

            persons.append(
                BodyRepairPerson(
                    person_index=len(persons),
                    mask_asset_id=asset_id,
                    mask_checksum=metadata.checksum,
                    mask_content_url=f"/api/v1/assets/{asset_id}/content",
                    bbox_xyxy=descriptor.bbox_xyxy,
                    area_ratio=descriptor.area_ratio,
                )
            )

        if not persons:
            raise ValueError("no_person_detected")

        await self.store.complete_detect(
            self.scope,
            lease,
            persons=tuple(persons),
            detect_model={
                "checkpoint": SAM31_CHECKPOINT,
                "prompt": "person:8",
                "threshold": 0.45,
                "refine_iterations": 2,
            },
        )

    async def _analyze(
        self,
        plan: Any,
        lease: BodyRepairLease,
    ) -> None:
        if self.sam3d_model_id is None:
            raise BodyRepairWorkerError(
                "sam3d_model_unconfigured"
            )

        if plan.observed_mask_asset_id is None:
            raise BodyRepairWorkerError(
                "selected person mask is missing"
            )

        source_data, _ = await self._asset_bytes(
            plan.source_asset_id
        )
        observed_data, _ = await self._asset_bytes(
            plan.observed_mask_asset_id
        )

        source_name = await self._stage_png(
            source_data,
            "body_repair_source",
        )
        observed_name = await self._stage_png(
            observed_data,
            "body_repair_observed",
        )

        graph = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {
                    "ckpt_name": SAM31_CHECKPOINT,
                },
            },
            "2": {
                "class_type": "LoadImage",
                "inputs": {
                    "image": source_name,
                },
            },
            "3": {
                "class_type": "LoadImage",
                "inputs": {
                    "image": observed_name,
                },
            },
            "4": {
                "class_type": "ImageToMask",
                "inputs": {
                    "image": ["3", 0],
                    "channel": "red",
                },
            },
            "5": {
                "class_type": "SAM3_VideoTrack",
                "inputs": {
                    "images": ["2", 0],
                    "model": ["1", 0],
                    "initial_mask": ["4", 0],
                    "detection_threshold": 0.5,
                    "max_objects": 1,
                    "detect_interval": 1,
                },
            },
            "6": {
                "class_type": "SAM3DBody_Loader",
                "inputs": {
                    "model_file": self.sam3d_model_id,
                },
            },
            "7": {
                "class_type": "SAM3DBody_Predict",
                "inputs": {
                    "sam3d_body_model": ["6", 0],
                    "image": ["2", 0],
                    "track_data": ["5", 0],
                    "run_hand_refinement": True,
                    "fov": 0.0,
                    "batch_size": 1,
                },
            },
            "8": {
                "class_type": "SAM3DBody_Render",
                "inputs": {
                    "pose_data": ["7", 0],
                    "width": 0,
                    "height": 0,
                    "render_style": "silhouette",
                },
            },
            "9": {
                "class_type": "SaveImage",
                "inputs": {
                    "images": ["8", 0],
                    "filename_prefix": "body_repair_inferred",
                },
            },
            "10": {
                "class_type": "SAM3DBody_Render",
                "inputs": {
                    "pose_data": ["7", 0],
                    "background": ["2", 0],
                    "width": 0,
                    "height": 0,
                    "render_style": "mesh",
                    "render_style.opacity": 0.35,
                    "render_style.person_palette_falloff": 1.0,
                    "render_style.region": "full_body",
                    "render_style.shader": "default",
                },
            },
            "11": {
                "class_type": "SaveImage",
                "inputs": {
                    "images": ["10", 0],
                    "filename_prefix": "body_repair_overlay",
                },
            },
        }

        prompt_id, history = await self._submit_graph(graph, lease)

        inferred_refs = _output_references(
            prompt_id,
            history,
            node_id="9",
        )
        overlay_refs = _output_references(
            prompt_id,
            history,
            node_id="11",
        )

        if not inferred_refs or not overlay_refs:
            raise BodyRepairWorkerError(
                "SAM3D Body analysis did not return required images"
            )

        inferred_data = await self.adapter.fetch_output(
            inferred_refs[0]
        )
        overlay_data = await self.adapter.fetch_output(
            overlay_refs[0]
        )

        auto = derive_auto_repair_mask(
            observed_data,
            inferred_data,
            plan.cleanup,
        )

        inferred_asset_id = await self._persist_png(
            inferred_data,
            role="inferred_body_mask",
            plan_id=plan.plan_id,
        )
        overlay_asset_id = await self._persist_png(
            overlay_data,
            role="inferred_body_overlay",
            plan_id=plan.plan_id,
        )
        auto_asset_id = await self._persist_png(
            auto.png,
            role="auto_repair_mask",
            plan_id=plan.plan_id,
        )

        final_asset_id = (
            auto_asset_id
            if auto.descriptor.area_ratio > 0
            else None
        )

        await self.store.complete_analysis(
            self.scope,
            lease,
            inferred_mask_asset_id=inferred_asset_id,
            auto_mask_asset_id=auto_asset_id,
            final_mask_asset_id=final_asset_id,
            overlay_asset_id=overlay_asset_id,
            analyze_model={
                "sam31_checkpoint": SAM31_CHECKPOINT,
                "sam3d_model": self.sam3d_model_id,
                "hand_refinement": True,
                "target_source": "sam31_selected_person_track",
            },
            warnings=auto.warnings,
        )
