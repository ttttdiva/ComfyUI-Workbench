from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from generation_studio.body_repair import (
    BodyRepairCleanupPolicy,
    BodyRepairLease,
    BodyRepairStage,
    BodyRepairStatus,
    SAM3D_INT8_MODEL,
)
from generation_studio.body_repair_postgres import BodyRepairConflict
from generation_studio.body_repair_worker import BodyRepairProcessor
from generation_studio.comfy import (
    ComfyAdapterError,
    FakeComfyAdapter,
    OutputReference,
    Progress,
    SubmittedPrompt,
)
from generation_studio.domain import (
    AssetMetadata,
    AssetState,
    MembershipRole,
    ScopeContext,
    opaque_id,
    utc_now,
)
from generation_studio.storage import CasStorage
from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.queue import InMemoryRunQueue


def _png(
    width: int,
    height: int,
    rectangles: tuple[tuple[int, int, int, int], ...],
    *,
    mode: str = "L",
) -> bytes:
    image = Image.new(mode, (width, height), 0)
    pixels = image.load()
    for x1, y1, x2, y2 in rectangles:
        for y in range(y1, y2):
            for x in range(x1, x2):
                if mode == "L":
                    pixels[x, y] = 255
                else:
                    pixels[x, y] = (255, 255, 255)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.WORKER,
    )


class RecordingComfyAdapter:
    """Small fake utility adapter exposing the same history contract as Comfy."""

    def __init__(self, *, person_masks: tuple[bytes, ...], inferred: bytes, overlay: bytes) -> None:
        self.person_masks = person_masks
        self.inferred = inferred
        self.overlay = overlay
        self.graphs: list[dict[str, Any]] = []
        self.histories: dict[str, dict[str, Any]] = {}
        self.outputs: dict[tuple[str, str, str], bytes] = {}
        self.staged_inputs: dict[str, bytes] = {}
        self._counter = 0

    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str:
        del mime
        self.staged_inputs[filename] = data
        return filename

    async def submit_utility(self, graph: dict[str, Any], *, client_id: str) -> SubmittedPrompt:
        del client_id
        self._counter += 1
        prompt_id = f"body-test-{self._counter}"
        self.graphs.append(graph)
        if graph["4"]["class_type"] == "SAM3_Detect":
            entries = []
            for index, data in enumerate(self.person_masks):
                filename = f"person-{index}.png"
                entries.append({"filename": filename, "subfolder": "", "type": "output"})
                self.outputs[(prompt_id, "6", filename)] = data
            self.histories[prompt_id] = {
                "status": {"completed": True, "status_str": "success"},
                "outputs": {"6": {"images": entries}},
            }
        else:
            inferred_filename = "inferred.png"
            overlay_filename = "overlay.png"
            self.outputs[(prompt_id, "9", inferred_filename)] = self.inferred
            self.outputs[(prompt_id, "11", overlay_filename)] = self.overlay
            self.histories[prompt_id] = {
                "status": {"completed": True, "status_str": "success"},
                "outputs": {
                    "9": {
                        "images": [
                            {"filename": inferred_filename, "subfolder": "", "type": "output"}
                        ]
                    },
                    "11": {
                        "images": [
                            {"filename": overlay_filename, "subfolder": "", "type": "output"}
                        ]
                    },
                },
            }
        return SubmittedPrompt(prompt_id, utc_now())

    async def progress(self, prompt_id: str) -> Progress:
        return Progress(prompt_id, "succeeded", 1.0)

    async def history(self, prompt_id: str) -> dict[str, Any]:
        return self.histories[prompt_id]

    async def fetch_output(self, reference: OutputReference) -> bytes:
        return self.outputs[(reference.prompt_id, reference.node_id, reference.filename)]


class InMemoryAssetStore:
    def __init__(self, storage: CasStorage, scope: ScopeContext) -> None:
        self.storage = storage
        self.scope = scope
        self.assets: dict[str, AssetMetadata] = {}
        self.roles: dict[str, str] = {}

    def add(self, data: bytes, *, role: str = "source") -> str:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
        obj = self.storage.ingest(data, mime_type="image/png", width=width, height=height)
        asset_id = obj.asset_id
        self.assets[asset_id] = AssetMetadata(
            asset_id=asset_id,
            workspace_id=self.scope.workspace_id,
            project_id=self.scope.project_id,
            checksum=obj.checksum,
            mime_type="image/png",
            byte_size=obj.byte_size,
            width=width,
            height=height,
            storage_key=obj.storage_key,
            state=AssetState.READY,
            source="test",
            metadata={},
            provenance={},
        )
        self.roles[asset_id] = role
        return asset_id

    async def resolve_asset_metadata(self, scope: ScopeContext, asset_id: str) -> AssetMetadata:
        assert scope.workspace_id == self.scope.workspace_id
        assert scope.project_id == self.scope.project_id
        return self.assets[asset_id]

    async def create_asset(self, scope: ScopeContext, payload: dict[str, Any]) -> str:
        assert scope.workspace_id == self.scope.workspace_id
        metadata = AssetMetadata.model_validate(payload)
        self.assets[metadata.asset_id] = metadata
        role = str(metadata.metadata.get("body_repair_role") or "")
        self.roles[metadata.asset_id] = role
        return metadata.asset_id


class FencedPlanStore:
    def __init__(self, plan: Any) -> None:
        self.plan = plan
        self.current_fencing_token = 1
        self.persisted_persons: tuple[Any, ...] = ()
        self.analysis: dict[str, Any] = {}

    def _check_lease(self, lease: BodyRepairLease) -> None:
        if lease.fencing_token != self.current_fencing_token:
            raise BodyRepairConflict("body repair lease was lost")

    async def complete_detect(self, scope: ScopeContext, lease: BodyRepairLease, *, persons: tuple[Any, ...], detect_model: dict[str, Any]) -> Any:
        del scope, detect_model
        self._check_lease(lease)
        self.persisted_persons = persons
        self.plan.persons = persons
        self.plan.status = BodyRepairStatus.AWAITING_TARGET
        return self.plan

    async def complete_analysis(self, scope: ScopeContext, lease: BodyRepairLease, **values: Any) -> Any:
        del scope
        self._check_lease(lease)
        self.analysis = values
        for key, value in values.items():
            if hasattr(self.plan, key):
                setattr(self.plan, key, value)
        self.plan.status = BodyRepairStatus.READY
        return self.plan


def _plan(source_asset_id: str, source_checksum: str) -> Any:
    return SimpleNamespace(
        plan_id="brp_body_worker_test",
        source_asset_id=source_asset_id,
        source_checksum=source_checksum,
        source_width=64,
        source_height=64,
        cleanup=BodyRepairCleanupPolicy(
            analysis_max_dimension=256,
            observed_guard_px=0,
            connection_radius_px=4,
            min_component_area_ratio=0.0,
            repair_dilate_px=0,
            inferred_margin_px=0,
        ),
        persons=(),
        selected_person_index=None,
        observed_mask_asset_id=None,
        status=BodyRepairStatus.DETECTING,
    )


@pytest.mark.asyncio
async def test_worker_detects_multiple_people_and_persists_each_mask(tmp_path) -> None:
    scope = _scope()
    storage = CasStorage(tmp_path)
    run_store = InMemoryAssetStore(storage, scope)
    source = run_store.add(_png(64, 64, ((28, 16, 38, 50),), mode="RGB"))
    person_a = _png(64, 64, ((5, 8, 18, 44),))
    person_b = _png(64, 64, ((42, 12, 58, 52),))
    adapter = RecordingComfyAdapter(person_masks=(person_a, person_b), inferred=person_b, overlay=person_b)
    plan = _plan(source, run_store.assets[source].checksum)
    store = FencedPlanStore(plan)
    processor = BodyRepairProcessor(
        store=store,
        run_store=run_store,
        adapter=adapter,
        storage=storage,
        scope=scope,
        sam3d_model_id=SAM3D_INT8_MODEL,
    )

    await processor._detect(
        plan,
        BodyRepairLease(
            plan_id=plan.plan_id,
            stage=BodyRepairStage.DETECT,
            worker_id="wrk_worker_a01",
            fencing_token=1,
        ),
    )

    graph = adapter.graphs[0]
    assert graph["3"]["inputs"]["text"] == "person:8"
    assert graph["4"]["class_type"] == "SAM3_Detect"
    assert graph["4"]["inputs"]["individual_masks"] is True
    assert len(store.persisted_persons) == 2
    assert all(person.mask_asset_id in run_store.assets for person in store.persisted_persons)
    assert {run_store.roles[person.mask_asset_id] for person in store.persisted_persons} == {
        "observed_person_0",
        "observed_person_1",
    }


@pytest.mark.asyncio
async def test_worker_analysis_tracks_selected_person_and_builds_auto_mask(tmp_path) -> None:
    scope = _scope()
    storage = CasStorage(tmp_path)
    run_store = InMemoryAssetStore(storage, scope)
    source_data = _png(64, 64, ((28, 16, 38, 50),), mode="RGB")
    source = run_store.add(source_data)
    observed = _png(64, 64, ((28, 16, 38, 50),))
    observed_asset = run_store.add(observed, role="observed_person_1")
    inferred = _png(64, 64, ((28, 16, 38, 50), (38, 28, 49, 35)))
    overlay = _png(64, 64, ((28, 16, 49, 50),), mode="RGB")
    adapter = RecordingComfyAdapter(person_masks=(observed,), inferred=inferred, overlay=overlay)
    plan = _plan(source, run_store.assets[source].checksum)
    plan.selected_person_index = 1
    plan.observed_mask_asset_id = observed_asset
    store = FencedPlanStore(plan)
    processor = BodyRepairProcessor(
        store=store,
        run_store=run_store,
        adapter=adapter,
        storage=storage,
        scope=scope,
        sam3d_model_id=SAM3D_INT8_MODEL,
    )

    await processor._analyze(
        plan,
        BodyRepairLease(
            plan_id=plan.plan_id,
            stage=BodyRepairStage.ANALYZE,
            worker_id="wrk_worker_a01",
            fencing_token=1,
        ),
    )

    graph = adapter.graphs[0]
    assert graph["5"]["class_type"] == "SAM3_VideoTrack"
    assert graph["5"]["inputs"]["initial_mask"] == ["4", 0]
    assert graph["7"]["class_type"] == "SAM3DBody_Predict"
    assert graph["7"]["inputs"]["track_data"] == ["5", 0]
    assert "bbox" not in graph["7"]["inputs"]
    assert graph["8"]["inputs"]["render_style"] == "silhouette"
    assert graph["10"]["inputs"]["render_style"] == "mesh"
    assert graph["10"]["inputs"]["render_style.shader"] == "default"
    assert graph["10"]["inputs"]["render_style.opacity"] == 0.35
    assert graph["10"]["inputs"]["render_style.person_palette_falloff"] == 1.0
    assert graph["10"]["inputs"]["render_style.region"] == "full_body"
    assert store.analysis["inferred_mask_asset_id"] in run_store.assets
    assert store.analysis["auto_mask_asset_id"] in run_store.assets
    assert run_store.roles[store.analysis["inferred_mask_asset_id"]] == "inferred_body_mask"
    assert run_store.roles[store.analysis["auto_mask_asset_id"]] == "auto_repair_mask"
    assert store.analysis["final_mask_asset_id"] == store.analysis["auto_mask_asset_id"]


@pytest.mark.asyncio
async def test_expired_lease_gets_new_fencing_token_and_stale_worker_cannot_commit() -> None:
    plan = SimpleNamespace(status=BodyRepairStatus.DETECTING, persons=())
    store = FencedPlanStore(plan)
    stale = BodyRepairLease(
        plan_id="brp_body_worker_test",
        stage=BodyRepairStage.DETECT,
        worker_id="wrk_worker_old01",
        fencing_token=1,
    )
    store.current_fencing_token = 2  # claim after the original lease expired
    fresh = stale.model_copy(update={"worker_id": "wrk_worker_new01", "fencing_token": 2})

    with pytest.raises(BodyRepairConflict, match="lease was lost"):
        await store.complete_detect(
            _scope(),
            stale,
            persons=(),
            detect_model={},
        )
    await store.complete_detect(
        _scope(),
        fresh,
        persons=("person-0",),
        detect_model={},
    )
    assert store.persisted_persons == ("person-0",)


async def _worker_with_cas_asset(
    tmp_path: Any,
    *,
    role: str = "source",
    width: int | None = None,
    height: int | None = None,
    checksum: str | None = None,
) -> tuple[StudioWorker, str, str, tuple[int, int]]:
    scope = _scope()
    asset_scope = scope.model_copy(update={"role": MembershipRole.OWNER})
    storage = CasStorage(tmp_path)
    queue = InMemoryRunQueue()
    image = _png(832, 1216, ((80, 120, 180, 500),), mode="RGB")
    obj = storage.ingest(image, mime_type="image/png", width=832, height=1216)
    metadata = AssetMetadata(
        asset_id=obj.asset_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        checksum=checksum or obj.checksum,
        mime_type="image/png",
        byte_size=obj.byte_size,
        width=width,
        height=height,
        storage_key=obj.storage_key,
        state=AssetState.READY,
        source="test",
        metadata={"body_repair_role": role},
        provenance={},
    )
    await queue.create_asset(asset_scope, metadata.model_dump(mode="json"))
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        scope,
        WorkerConfig("wrk_worker_cas01"),
    )
    return worker, obj.asset_id, obj.checksum, (832, 1216)


@pytest.mark.asyncio
async def test_read_body_repair_image_asset_materializes_null_dimensions_from_png(
    tmp_path: Any,
) -> None:
    worker, asset_id, checksum, expected_dimensions = await _worker_with_cas_asset(
        tmp_path,
        width=None,
        height=None,
    )
    payload, metadata, width, height = await worker._read_body_repair_image_asset(
        asset_id,
        role="source",
        expected_checksum=checksum,
        expected_dimensions=expected_dimensions,
    )
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    assert metadata.width is None
    assert metadata.height is None
    assert (width, height) == expected_dimensions


@pytest.mark.asyncio
async def test_read_body_repair_image_asset_accepts_null_dimensions_for_all_lineage_roles(
    tmp_path: Any,
) -> None:
    worker, asset_id, checksum, expected_dimensions = await _worker_with_cas_asset(
        tmp_path,
        width=None,
        height=None,
    )
    for role in ("source", "mask", "inferred"):
        _payload, metadata, width, height = await worker._read_body_repair_image_asset(
            asset_id,
            role=role,
            expected_checksum=checksum,
            expected_dimensions=expected_dimensions,
        )
        assert metadata.width is None and metadata.height is None
        assert (width, height) == expected_dimensions


@pytest.mark.asyncio
async def test_read_body_repair_image_asset_rejects_checksum_mismatch(
    tmp_path: Any,
) -> None:
    worker, asset_id, _checksum, _expected_dimensions = await _worker_with_cas_asset(
        tmp_path,
        width=None,
        height=None,
        checksum="f" * 64,
    )
    with pytest.raises(ComfyAdapterError) as caught:
        await worker._read_body_repair_image_asset(
            asset_id,
            role="source",
        )
    assert getattr(caught.value, "code", None) == "body_repair_source_checksum_mismatch"


@pytest.mark.asyncio
async def test_read_body_repair_image_asset_rejects_wrong_encoded_mask_dimensions(
    tmp_path: Any,
) -> None:
    worker, asset_id, checksum, expected_dimensions = await _worker_with_cas_asset(
        tmp_path,
        role="mask",
        width=512,
        height=512,
    )
    with pytest.raises(ComfyAdapterError) as caught:
        await worker._read_body_repair_image_asset(
            asset_id,
            role="mask",
            expected_checksum=checksum,
            expected_dimensions=expected_dimensions,
        )
    assert getattr(caught.value, "code", None) == "body_repair_mask_dimension_mismatch"
