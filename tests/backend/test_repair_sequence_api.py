from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.body_repair import (
    BodyRepairCapability,
    BodyRepairPerson,
    InMemoryBodyRepairStore,
    RepairMaskPresetCatalog,
)
from generation_studio.domain import (
    AssetMetadata,
    AssetState,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
)
from generation_studio.storage import CasStorage
from PIL import Image
from pydantic import BaseModel

from apps.api.body_repair_routes import create_body_repair_router


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_sequence123",
        session_id="ses_sequence123",
        workspace_id="wsp_sequence123",
        project_id="prj_sequence123",
        role=MembershipRole.OWNER,
    )


def _png(color: tuple[int, int, int]) -> bytes:
    output = BytesIO()
    Image.new("RGB", (32, 32), color).save(output, format="PNG")
    return output.getvalue()


class _RunStore:
    def __init__(self, storage: CasStorage, scope: ScopeContext) -> None:
        self.scope = scope
        self.assets: dict[str, AssetMetadata] = {}
        self.sources: dict[str, dict[str, object]] = {}
        self.parents: dict[str, dict[str, object]] = {}
        self.runs: dict[str, SimpleNamespace] = {}
        self.storage = storage

    def add_asset(self, content: bytes, *, color: tuple[int, int, int]) -> AssetMetadata:
        obj = self.storage.ingest(content, mime_type="image/png", width=32, height=32)
        metadata = AssetMetadata(
            asset_id=obj.asset_id,
            workspace_id=self.scope.workspace_id,
            project_id=self.scope.project_id or "",
            checksum=obj.checksum,
            mime_type=obj.mime_type,
            byte_size=obj.byte_size,
            width=obj.width,
            height=obj.height,
            duration_ms=None,
            storage_key=obj.storage_key,
            state=AssetState.READY,
            source="test",
            metadata={"color": color},
            provenance={},
        )
        self.assets[metadata.asset_id] = metadata
        return metadata

    async def resolve_output_version_source(self, scope: ScopeContext, output_version_id: str):
        del scope
        try:
            return self.sources[output_version_id]
        except KeyError as exc:
            raise ScopeViolation("source output version not found") from exc

    async def resolve_asset_metadata(self, scope: ScopeContext, asset_id: str):
        del scope
        return self.assets[asset_id]

    async def resolve_output_version_parent(self, scope: ScopeContext, output_version_id: str):
        del scope
        return self.parents.get(output_version_id)

    async def get_run(self, scope: ScopeContext, run_id: str):
        try:
            run = self.runs[run_id]
        except KeyError as exc:
            raise ScopeViolation("run not found") from exc
        if (
            getattr(run, "workspace_id", scope.workspace_id)
            != scope.workspace_id
            or getattr(run, "project_id", scope.project_id)
            != scope.project_id
        ):
            raise ScopeViolation("run not found")
        return run


def _app(tmp_path):
    scope = _scope()
    storage = CasStorage(tmp_path / "cas")
    run_store = _RunStore(storage, scope)
    source_asset = run_store.add_asset(_png((1, 2, 3)), color=(1, 2, 3))
    mask_asset = run_store.add_asset(_png((255, 255, 255)), color=(255, 255, 255))
    source = {
        "output_version_id": "outv_source12345",
        "output_id": "out_source12345",
        "asset_id": source_asset.asset_id,
        "checksum": source_asset.checksum,
        "width": 32,
        "height": 32,
    }
    focus = {
        "output_version_id": "outv_focus12345",
        "output_id": "out_focus12345",
        "asset_id": source_asset.asset_id,
        "checksum": source_asset.checksum,
        "width": 32,
        "height": 32,
    }
    run_store.sources.update({source["output_version_id"]: source, focus["output_version_id"]: focus})
    run_store.parents[focus["output_version_id"]] = dict(source)
    run_store.runs["run_composite12345"] = SimpleNamespace(
        run_id="run_composite12345",
        status="succeeded",
        purpose="image_tool",
        executor_kind="local_image_tool",
        output_kind="image",
        output_version_id=focus["output_version_id"],
        request_json={
            "image_tool": {
                "operation": "focus_composite",
                "source_type": "output_version",
                "source_id": source["output_version_id"],
                "source_output_version_id": source["output_version_id"],
                "source_output_id": source["output_id"],
                "source_asset_id": source["asset_id"],
                "source_checksum": source["checksum"],
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
            },
        },
    )

    async def capability() -> BodyRepairCapability:
        return BodyRepairCapability(
            enabled=True,
            sam31_ready=True,
            sam3d_ready=True,
            anima_inpaint_ready=True,
            structure_guide_ready=True,
            sam3d_model_id="sam_3d_body_dinov3_int8_convrot.safetensors",
        )

    async def no_selection():
        return "ims_test12345"

    async def unused_prepare(*_args):
        raise AssertionError("sequence endpoint must not enqueue generation directly")

    async def unused_enqueue(*_args):
        raise AssertionError("sequence endpoint must not enqueue generation directly")

    class Job(BaseModel):
        run_id: str

    body_store = InMemoryBodyRepairStore()
    app = FastAPI()
    app.include_router(
        create_body_repair_router(
            auth_context_dependency=lambda: scope,
            store=body_store,
            run_store=run_store,
            storage=storage,
            capability=capability,
            resolve_anima_selection_id=no_selection,
            prepare_image_request=unused_prepare,
            enqueue_image_request=unused_enqueue,
            image_generation_response_model=Job,
        )
    )
    return app, source_asset, mask_asset, run_store, body_store


def test_sequence_endpoint_reuses_body_repair_plan_and_checks_parent(tmp_path) -> None:
    app, source_asset, mask_asset, run_store, body_store = _app(tmp_path)
    with TestClient(app) as client:
        payload = {
            "source_output_version_id": "outv_source12345",
            "focus_output_version_id": "outv_focus12345",
            "mask_asset_id": mask_asset.asset_id,
            "mask_checksum": mask_asset.checksum,
            "source_checksum": source_asset.checksum,
            "idempotency_key": "repair-sequence-api-001",
            "focus_composite_run_id": "run_composite12345",
        }
        first = client.post("/api/v1/body-repairs/sequence", json=payload)
        assert first.status_code == 202, first.text
        assert first.json()["plan"]["cleanup"]["continuation_mask_asset_id"] == mask_asset.asset_id
        assert first.json()["plan"]["cleanup"].get(
            "continuation_creation_artifact_pin"
        ) is None
        replay = client.post("/api/v1/body-repairs/sequence", json=payload)
        assert replay.status_code == 202, replay.text
        assert replay.json()["plan"]["plan_id"] == first.json()["plan"]["plan_id"]

        person_asset = run_store.add_asset(_png((255, 255, 255)), color=(255, 255, 255))
        plan_id = first.json()["plan"]["plan_id"]
        import asyncio

        worker_scope = _scope().model_copy(update={"role": MembershipRole.WORKER})
        lease = asyncio.run(body_store.claim_next(worker_scope, worker_id="wrk_sequence01"))
        assert lease is not None
        detected = asyncio.run(
            body_store.complete_detect(
                worker_scope,
                lease,
                persons=(BodyRepairPerson(
                    person_index=0,
                    mask_asset_id=person_asset.asset_id,
                    mask_checksum=person_asset.checksum,
                    mask_content_url=f"/api/v1/assets/{person_asset.asset_id}/content",
                    bbox_xyxy=(0, 0, 20, 20),
                    area_ratio=0.5,
                ),),
                detect_model={"test": True},
            )
        )
        selected = client.post(
            f"/api/v1/body-repairs/sequence/{plan_id}/target",
            json={
                "mask_asset_id": mask_asset.asset_id,
                "expected_revision": detected.revision,
            },
        )
        assert selected.status_code == 200, selected.text
        assert selected.json()["selected_person_index"] == 0

        invalid = {**payload, "focus_output_version_id": "outv_other12345"}
        rejected = client.post("/api/v1/body-repairs/sequence", json=invalid)
        assert rejected.status_code == 404


def _focus_creation_pin() -> dict[str, str]:
    return {
        "artifact_id": "pdr_sequence_pin12345",
        "revision_id": "prv_sequence_pin12345",
        "revision_checksum": "a" * 64,
        "media": "image",
    }


def test_sequence_persists_verified_focus_creation_pin_and_reloads_it(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, body_store = _app(tmp_path)
    pin = _focus_creation_pin()
    focus_run_id = "run_focus_pin12345"
    overlay_asset_id = "ast_focus_overlay12345"
    run_store.runs[focus_run_id] = SimpleNamespace(
        run_id=focus_run_id,
        workspace_id=_scope().workspace_id,
        project_id=_scope().project_id,
        status="succeeded",
        purpose="image_generation",
        executor_kind="comfy",
        output_kind="image",
        output_asset_ids=(overlay_asset_id,),
        request_json={"creation_artifact_pin": pin},
    )
    run_store.runs["run_composite12345"].request_json["image_tool"].update(
        {
            "focus_run_id": focus_run_id,
            "overlay_asset_id": overlay_asset_id,
            "overlay_checksum": "b" * 64,
        }
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-pin-001",
                "focus_run_id": focus_run_id,
                "focus_composite_run_id": "run_composite12345",
            },
        )
        assert response.status_code == 202, response.text
        plan = response.json()["plan"]
        assert plan["cleanup"]["continuation_creation_artifact_pin"] == pin

        reloaded = client.get(f"/api/v1/body-repairs/{plan['plan_id']}")
        assert reloaded.status_code == 200, reloaded.text
        assert reloaded.json()["cleanup"]["continuation_creation_artifact_pin"] == pin

    assert body_store._records[plan["plan_id"]].snapshot.cleanup.continuation_creation_artifact_pin == pin


def test_sequence_rejects_invalid_verified_focus_pin(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, _body_store = _app(tmp_path)
    focus_run_id = "run_focus_badpin123"
    overlay_asset_id = "ast_focus_overlay_bad"
    run_store.runs[focus_run_id] = SimpleNamespace(
        run_id=focus_run_id,
        workspace_id=_scope().workspace_id,
        project_id=_scope().project_id,
        status="succeeded",
        purpose="image_generation",
        executor_kind="comfy",
        output_kind="image",
        output_asset_ids=(overlay_asset_id,),
        request_json={
            "creation_artifact_pin": {
                "artifact_id": "pdr_sequence_pin12345",
                "revision_id": "prv_sequence_pin12345",
                "revision_checksum": "not-a-checksum",
                "media": "image",
            }
        },
    )
    run_store.runs["run_composite12345"].request_json["image_tool"].update(
        {"focus_run_id": focus_run_id, "overlay_asset_id": overlay_asset_id}
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-badpin-01",
                "focus_run_id": focus_run_id,
                "focus_composite_run_id": "run_composite12345",
            },
        )
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "focus_creation_artifact_pin_invalid"


def test_sequence_rejects_foreign_focus_run_before_pin_copy(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, _body_store = _app(tmp_path)
    focus_run_id = "run_focus_foreign123"
    overlay_asset_id = "ast_focus_overlay_foreign"
    run_store.runs[focus_run_id] = SimpleNamespace(
        run_id=focus_run_id,
        workspace_id="wsp_foreign12345",
        project_id="prj_foreign12345",
        status="succeeded",
        purpose="image_generation",
        executor_kind="comfy",
        output_kind="image",
        output_asset_ids=(overlay_asset_id,),
        request_json={"creation_artifact_pin": _focus_creation_pin()},
    )
    run_store.runs["run_composite12345"].request_json["image_tool"].update(
        {"focus_run_id": focus_run_id, "overlay_asset_id": overlay_asset_id}
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-foreign-01",
                "focus_run_id": focus_run_id,
                "focus_composite_run_id": "run_composite12345",
            },
        )
    assert response.status_code == 404, response.text


def test_sequence_target_probes_missing_mask_dimensions_from_cas(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, body_store = _app(tmp_path)
    run_store.assets[mask_asset.asset_id] = mask_asset.model_copy(
        update={"width": None, "height": None},
    )

    with TestClient(app) as client:
        created = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-missing-dims-01",
                "focus_composite_run_id": "run_composite12345",
            },
        )
        assert created.status_code == 202, created.text

        person_asset = run_store.add_asset(
            _png((255, 255, 255)),
            color=(255, 255, 255),
        )
        import asyncio

        worker_scope = _scope().model_copy(update={"role": MembershipRole.WORKER})
        lease = asyncio.run(
            body_store.claim_next(worker_scope, worker_id="wrk_sequence_missing_dims")
        )
        assert lease is not None
        detected = asyncio.run(
            body_store.complete_detect(
                worker_scope,
                lease,
                persons=(BodyRepairPerson(
                    person_index=0,
                    mask_asset_id=person_asset.asset_id,
                    mask_checksum=person_asset.checksum,
                    mask_content_url=f"/api/v1/assets/{person_asset.asset_id}/content",
                    bbox_xyxy=(0, 0, 20, 20),
                    area_ratio=0.5,
                ),),
                detect_model={"test": True},
            )
        )

        selected = client.post(
            f"/api/v1/body-repairs/sequence/{created.json()['plan']['plan_id']}/target",
            json={
                "mask_asset_id": mask_asset.asset_id,
                "expected_revision": detected.revision,
            },
        )
        assert selected.status_code == 200, selected.text
        assert selected.json()["selected_person_index"] == 0


def test_sequence_target_rejects_declared_mask_dimensions_that_disagree_with_cas(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, body_store = _app(tmp_path)

    with TestClient(app) as client:
        created = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-bad-dims-01",
                "focus_composite_run_id": "run_composite12345",
            },
        )
        assert created.status_code == 202, created.text
        run_store.assets[mask_asset.asset_id] = mask_asset.model_copy(
            update={"width": 16, "height": 16},
        )

        person_asset = run_store.add_asset(
            _png((255, 255, 255)),
            color=(255, 255, 255),
        )
        import asyncio

        worker_scope = _scope().model_copy(update={"role": MembershipRole.WORKER})
        lease = asyncio.run(
            body_store.claim_next(worker_scope, worker_id="wrk_sequence_bad_dims")
        )
        assert lease is not None
        detected = asyncio.run(
            body_store.complete_detect(
                worker_scope,
                lease,
                persons=(BodyRepairPerson(
                    person_index=0,
                    mask_asset_id=person_asset.asset_id,
                    mask_checksum=person_asset.checksum,
                    mask_content_url=f"/api/v1/assets/{person_asset.asset_id}/content",
                    bbox_xyxy=(0, 0, 20, 20),
                    area_ratio=0.5,
                ),),
                detect_model={"test": True},
            )
        )

        rejected = client.post(
            f"/api/v1/body-repairs/sequence/{created.json()['plan']['plan_id']}/target",
            json={
                "mask_asset_id": mask_asset.asset_id,
                "expected_revision": detected.revision,
            },
        )
        assert rejected.status_code == 422, rejected.text
        assert rejected.json()["detail"] == (
            "Repair sequence mask does not match the Body Repair source"
        )


def test_sequence_drops_unverified_focus_generation_run_id(tmp_path) -> None:
    app, _source_asset, mask_asset, _run_store, _body_store = _app(tmp_path)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-unverified-focus-01",
                "focus_run_id": "run_unrelated12345",
                "focus_composite_run_id": "run_composite12345",
            },
        )

    assert response.status_code == 202, response.text
    assert response.json()["sequence"].get("focus_run_id") is None


def test_sequence_rejects_focus_generation_run_when_formal_lineage_disagrees(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, _body_store = _app(tmp_path)
    run_store.runs["run_composite12345"].request_json["image_tool"]["focus_run_id"] = "run_formal12345"
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-focus-lineage-01",
                "focus_run_id": "run_unrelated12345",
                "focus_composite_run_id": "run_composite12345",
            },
        )

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "focus_run_lineage_mismatch"


def test_sequence_keeps_focus_generation_run_when_formal_lineage_matches(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, _body_store = _app(tmp_path)
    run_store.runs["run_composite12345"].request_json["image_tool"]["focus_run_id"] = "run_formal12345"
    run_store.runs["run_formal12345"] = SimpleNamespace(
        run_id="run_formal12345",
        status="succeeded",
        purpose="image_generation",
        executor_kind="comfy",
        output_kind="image",
        output_asset_ids=(),
        request_json={},
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-focus-lineage-02",
                "focus_run_id": "run_formal12345",
                "focus_composite_run_id": "run_composite12345",
            },
        )

    assert response.status_code == 202, response.text
    assert response.json()["sequence"]["focus_run_id"] == "run_formal12345"


def test_sequence_verifies_focus_generation_run_from_overlay_output_lineage(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, _body_store = _app(tmp_path)
    composite_snapshot = run_store.runs["run_composite12345"].request_json["image_tool"]
    composite_snapshot.update({
        "overlay_asset_id": mask_asset.asset_id,
        "overlay_checksum": mask_asset.checksum,
    })
    run_store.runs["run_focus12345"] = SimpleNamespace(
        run_id="run_focus12345",
        status="succeeded",
        purpose="image_generation",
        executor_kind="comfy",
        output_kind="image",
        output_asset_ids=(mask_asset.asset_id,),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-focus-output-lineage-01",
                "focus_run_id": "run_focus12345",
                "focus_composite_run_id": "run_composite12345",
            },
        )

    assert response.status_code == 202, response.text
    assert response.json()["sequence"]["focus_run_id"] == "run_focus12345"


def test_sequence_rejects_same_scope_focus_run_without_overlay_output(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, _body_store = _app(tmp_path)
    composite_snapshot = run_store.runs["run_composite12345"].request_json["image_tool"]
    composite_snapshot.update({
        "overlay_asset_id": mask_asset.asset_id,
        "overlay_checksum": mask_asset.checksum,
    })
    run_store.runs["run_unrelated_focus12345"] = SimpleNamespace(
        run_id="run_unrelated_focus12345",
        status="succeeded",
        purpose="image_generation",
        executor_kind="comfy",
        output_kind="image",
        output_asset_ids=(),
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-focus-output-lineage-02",
                "focus_run_id": "run_unrelated_focus12345",
                "focus_composite_run_id": "run_composite12345",
            },
        )

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "focus_run_lineage_mismatch"


def test_sequence_rejects_a_foreign_derived_operation_as_focus_composite(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, body_store = _app(tmp_path)
    source = run_store.sources["outv_source12345"]
    foreign = {
        **source,
        "output_version_id": "outv_foreign12345",
        "output_id": "out_foreign12345",
    }
    run_store.sources[foreign["output_version_id"]] = foreign
    run_store.parents[foreign["output_version_id"]] = dict(source)
    run_store.runs["run_foreign12345"] = SimpleNamespace(
        run_id="run_foreign12345",
        status="succeeded",
        purpose="image_tool",
        executor_kind="local_image_tool",
        output_kind="image",
        output_version_id=foreign["output_version_id"],
        request_json={
            "image_tool": {
                "operation": "mosaic",
                "source_type": "output_version",
                "source_id": source["output_version_id"],
                "source_output_version_id": source["output_version_id"],
                "source_output_id": source["output_id"],
                "source_asset_id": source["asset_id"],
                "source_checksum": source["checksum"],
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
            },
        },
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": source["output_version_id"],
                "focus_output_version_id": foreign["output_version_id"],
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-foreign-op-01",
                "focus_composite_run_id": "run_foreign12345",
            },
        )

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "focus_composite_required"
    assert body_store._records == {}


def test_sequence_cancel_by_idempotency_persists_terminal_marker_before_child_run(tmp_path) -> None:
    app, _source_asset, mask_asset, _run_store, _body_store = _app(tmp_path)
    key = "repair-sequence-cancel-001"
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": key,
                "focus_composite_run_id": "run_composite12345",
            },
        )
        assert created.status_code == 202, created.text
        cancelled = client.post(
            "/api/v1/body-repairs/sequence/cancel",
            json={"idempotency_key": key, "expected_revision": 1},
        )
        assert cancelled.status_code == 200, cancelled.text
        assert cancelled.json()["status"] == "failed"
        assert cancelled.json()["error_code"] == "cancelled"

        reloaded = client.get(
            f"/api/v1/body-repairs/{cancelled.json()['plan_id']}"
        )
        assert reloaded.status_code == 200
        assert reloaded.json()["error_code"] == "cancelled"

        replay = client.post(
            "/api/v1/body-repairs/sequence/cancel",
            json={"idempotency_key": key},
        )
        assert replay.status_code == 200
        assert replay.json()["plan_id"] == cancelled.json()["plan_id"]


def test_sequence_rejects_focus_snapshot_when_mask_identity_changed(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, body_store = _app(tmp_path)
    source = run_store.sources["outv_source12345"]
    run_store.runs["run_wrong_mask12345"] = SimpleNamespace(
        run_id="run_wrong_mask12345",
        status="succeeded",
        purpose="image_tool",
        executor_kind="local_image_tool",
        output_kind="image",
        output_version_id="outv_focus12345",
        request_json={
            "image_tool": {
                "operation": "focus_composite",
                "source_type": "output_version",
                "source_id": source["output_version_id"],
                "source_output_version_id": source["output_version_id"],
                "source_output_id": source["output_id"],
                "source_asset_id": source["asset_id"],
                "source_checksum": source["checksum"],
                "mask_asset_id": "ast_other_mask12345",
                "mask_checksum": "d" * 64,
            },
        },
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": source["output_version_id"],
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-mask-mismatch-01",
                "focus_composite_run_id": "run_wrong_mask12345",
            },
        )

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "focus_composite_required"
    assert body_store._records == {}


def test_sequence_target_surfaces_manual_selection_for_ambiguous_mask(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, body_store = _app(tmp_path)
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-ambiguous-01",
                "focus_composite_run_id": "run_composite12345",
            },
        )
        assert created.status_code == 202, created.text

        person_a = run_store.add_asset(_png((255, 255, 255)), color=(255, 255, 255))
        person_b = run_store.add_asset(_png((255, 255, 255)), color=(255, 255, 255))
        import asyncio

        worker_scope = _scope().model_copy(update={"role": MembershipRole.WORKER})
        lease = asyncio.run(body_store.claim_next(worker_scope, worker_id="wrk_sequence02"))
        assert lease is not None
        detected = asyncio.run(
            body_store.complete_detect(
                worker_scope,
                lease,
                persons=(
                    BodyRepairPerson(
                        person_index=0,
                        mask_asset_id=person_a.asset_id,
                        mask_checksum=person_a.checksum,
                        mask_content_url=f"/api/v1/assets/{person_a.asset_id}/content",
                        bbox_xyxy=(0, 0, 20, 20),
                        area_ratio=0.5,
                    ),
                    BodyRepairPerson(
                        person_index=1,
                        mask_asset_id=person_b.asset_id,
                        mask_checksum=person_b.checksum,
                        mask_content_url=f"/api/v1/assets/{person_b.asset_id}/content",
                        bbox_xyxy=(10, 10, 30, 30),
                        area_ratio=0.5,
                    ),
                ),
                detect_model={"test": True},
            )
        )

        response = client.post(
            f"/api/v1/body-repairs/sequence/{created.json()['plan']['plan_id']}/target",
            json={"mask_asset_id": mask_asset.asset_id, "expected_revision": detected.revision},
        )
        assert response.status_code == 409, response.text
        assert response.json()["detail"] == {
            "code": "repair_target_ambiguous",
            "message": "The mask overlaps multiple people similarly. Choose a person manually.",
            "manual_selection_required": True,
        }


def test_sequence_target_surfaces_manual_selection_when_no_person_overlaps(tmp_path) -> None:
    app, _source_asset, mask_asset, run_store, body_store = _app(tmp_path)
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/body-repairs/sequence",
            json={
                "source_output_version_id": "outv_source12345",
                "focus_output_version_id": "outv_focus12345",
                "mask_asset_id": mask_asset.asset_id,
                "mask_checksum": mask_asset.checksum,
                "idempotency_key": "repair-sequence-no-person-01",
                "focus_composite_run_id": "run_composite12345",
            },
        )
        assert created.status_code == 202, created.text

        person = run_store.add_asset(_png((0, 0, 0)), color=(0, 0, 0))
        import asyncio

        worker_scope = _scope().model_copy(update={"role": MembershipRole.WORKER})
        lease = asyncio.run(body_store.claim_next(worker_scope, worker_id="wrk_sequence03"))
        assert lease is not None
        detected = asyncio.run(
            body_store.complete_detect(
                worker_scope,
                lease,
                persons=(BodyRepairPerson(
                    person_index=0,
                    mask_asset_id=person.asset_id,
                    mask_checksum=person.checksum,
                    mask_content_url=f"/api/v1/assets/{person.asset_id}/content",
                    bbox_xyxy=(0, 0, 20, 20),
                    area_ratio=0.5,
                ),),
                detect_model={"test": True},
            )
        )

        response = client.post(
            f"/api/v1/body-repairs/sequence/{created.json()['plan']['plan_id']}/target",
            json={"mask_asset_id": mask_asset.asset_id, "expected_revision": detected.revision},
        )
        assert response.status_code == 409, response.text
        assert response.json()["detail"]["code"] == "repair_target_not_found"
        assert response.json()["detail"]["manual_selection_required"] is True


def test_mask_preset_route_projects_bounded_neutral_fixture(tmp_path, monkeypatch) -> None:
    import apps.api.body_repair_routes as routes

    monkeypatch.setattr(
        routes,
        "load_repair_mask_presets",
        lambda: RepairMaskPresetCatalog(
            schema="repair-mask-presets/v1",
            available=True,
            reason="ok",
            presets=({"id": "neutral-area", "label": "Neutral area", "phrase": "a neutral repair area"},),
        ),
    )
    app, _source_asset, _mask_asset, _run_store, _body_store = _app(tmp_path)
    with TestClient(app) as client:
        response = client.get("/api/v1/body-repairs/mask-presets")
    assert response.status_code == 200, response.text
    assert response.json() == {
        "schema": "repair-mask-presets/v1",
        "available": True,
        "reason": "ok",
        "presets": [{"id": "neutral-area", "label": "Neutral area", "phrase": "a neutral repair area"}],
    }
