"""普通のKawai参照の照合済み来歴。旧履歴には値を後付けしない。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from generation_studio.anima_reference import (
    ANYTEST_ID,
    INPAINT_FILENAME,
    INPAINT_ID,
    INPAINT_REVISION,
    INPAINT_SHA256,
    AnimaReferenceError,
    AnimaReferencePatchIdentity,
    attested_inpaint_identity,
)
from generation_studio.comfy import ComfyAdapterError
from generation_studio.domain import ImageExecutionSelection, RunStatus, body_digest
from generation_studio.image_catalog import (
    ImageCatalogRegistry,
    body_repair_anima_selection_id,
    deterministic_image_id,
)
from generation_studio.image_workflows import ANIMA_RUNTIME_BINDINGS, build_anima_image_graph
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage
from pydantic import ValidationError
from test_kawai_migration import BASE, PPP, attestation, caps, scope

from apps.api import main as api
from apps.worker.runner import StudioWorker, WorkerConfig


def identity():
    return attested_inpaint_identity(caps(), lambda name: attestation()).model_dump(mode="json")


def semantic_selection():
    return {
        "image_model_selection_id": body_repair_anima_selection_id(),
        "engine_id": "comfy", "family_id": "anima", "model_id": "imd_kawaimigration",
        "settings": {"reference_patch_id": INPAINT_ID, "reference_mode": "anima_lllite"},
    }


@pytest.mark.parametrize("field,value", [
    ("patch_id", ANYTEST_ID), ("sha256", "0" * 64), ("revision", "0" * 40),
    ("filename", "forged.safetensors"), ("byte_size", 1),
    ("cond_in_channels", 3), ("inpaint_masked_input", False),
])
def test_reference_identity_cannot_mix_release_facts(field, value):
    with pytest.raises(ValidationError):
        AnimaReferencePatchIdentity.model_validate({**identity(), field: value})


@pytest.mark.parametrize("raw", [None, "omitted"])
def test_absent_history_reference_identity_does_not_change_serialized_shape_or_digest(raw):
    old = ImageExecutionSelection.model_validate(semantic_selection()).model_dump(mode="json")
    assert "reference_patch_identity" not in old
    candidate = deepcopy(old)
    if raw is None:
        candidate["reference_patch_identity"] = None
    parsed = ImageExecutionSelection.model_validate(candidate)
    assert parsed.reference_patch_identity is None
    assert parsed.model_dump(mode="json") == old
    assert body_digest(parsed.model_dump(mode="json")) == body_digest(old)
    assert "model_id" in old  # unrelated legacy optional fields are retained


def test_receipt_must_match_selected_patch():
    with pytest.raises(ValidationError, match="does not match"):
        ImageExecutionSelection.model_validate({**semantic_selection(), "settings": {"reference_patch_id": ANYTEST_ID}, "reference_patch_identity": identity()})


@pytest.mark.asyncio
@pytest.mark.parametrize("fact,reason", [
    (None, "anima_reference_file_unreadable"),
    (replace(attestation(), sha256="0" * 64), "anima_reference_hash_mismatch"),
    (replace(attestation(), inpaint_masked_input=False), "anima_reference_metadata_mismatch"),
])
async def test_api_never_produces_identity_from_failed_attestation(fact, reason):
    adapter = SimpleNamespace(model_patch_attestation=AsyncMock(return_value=fact))
    with pytest.raises(AnimaReferenceError) as error:
        await api._attested_kawai_reference_identity(adapter, caps())
    assert error.value.reason == reason
    adapter.model_patch_attestation.assert_awaited_once_with(INPAINT_FILENAME)


@pytest.mark.parametrize("claim", ["reference_patch_identity", "reference_patch_sha256", "reference_patch_revision", "referencePatchIdentity", "referencePatchSha256", "referencePatchRevision"])
def test_public_api_rejects_client_attestation_claims(claim):
    current_scope = scope()
    queue = InMemoryRunQueue()
    app = api.create_app(queue=queue, scope=current_scope, auth_resolver=FakeScopeResolver(current_scope))
    with TestClient(app) as client:
        response = client.post("/api/v1/image-generations", json={
            "prompt": "test", "idempotency_key": "forged-reference-identity",
            "generation_settings": {claim: identity() if claim.casefold().endswith("identity") else INPAINT_SHA256},
        })
    assert response.status_code == 422
    assert not queue._runs


async def canonical_payload(monkeypatch, *, fact=None, with_reference=True):
    selected = ImageCatalogRegistry(capabilities=caps()).resolve({"image_model_selection_id": body_repair_anima_selection_id()}).model_dump(mode="python")
    selected["reference_patch_identity"] = {"sha256": "caller-forgery"}
    adapter = SimpleNamespace(capabilities=AsyncMock(return_value=caps()), model_patch_attestation=AsyncMock(return_value=attestation() if fact is None else fact))
    monkeypatch.setattr(api, "_catalog_runtime_capabilities", AsyncMock(return_value=caps()))
    monkeypatch.setattr(api, "_ensure_image_workflow_refs", AsyncMock(return_value={}))
    request = {
        "purpose": "image_generation", "executor_kind": "comfy", "output_kind": "image",
        "prompt": "reference portrait", "input_asset_ids": ["ast_kawaireference"] if with_reference else [],
        "image_selection": selected, "image_semantics": {},
    }
    prepared = await api.prepare_canonical_image_run(SimpleNamespace(adapter=adapter), scope(), request)
    return prepared, adapter, request


@pytest.mark.asyncio
async def test_canonical_preflight_replaces_caller_claim_only_after_live_file_verification(monkeypatch):
    prepared, adapter, request = await canonical_payload(monkeypatch)
    assert prepared["image_selection"]["reference_patch_identity"] == identity()
    assert request["image_selection"]["reference_patch_identity"] == {"sha256": "caller-forgery"}
    adapter.model_patch_attestation.assert_awaited_once_with(INPAINT_FILENAME)
    with pytest.raises(AnimaReferenceError, match="hash_mismatch"):
        await canonical_payload(monkeypatch, fact=replace(attestation(), sha256="0" * 64))


@pytest.mark.asyncio
async def test_text_only_never_inherits_or_synthesizes_reference_identity(monkeypatch):
    prepared, adapter, _ = await canonical_payload(monkeypatch, with_reference=False)
    assert "reference_patch_identity" not in prepared["image_selection"]
    adapter.model_patch_attestation.assert_not_called()


@pytest.mark.asyncio
async def test_verified_receipt_survives_run_manifest_output_metadata_and_history(monkeypatch, tmp_path):
    prepared, adapter, _ = await canonical_payload(monkeypatch)
    queue = InMemoryRunQueue()
    run = (await queue.create_run(scope(), prepared, idempotency_key="attested-reference-run")).run
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope(), WorkerConfig("wrk_kawaiidentity"))
    manifest = worker._manifest(run)
    assert manifest.image_selection.reference_patch_identity.model_dump(mode="json") == identity()
    monkeypatch.setattr("generation_studio.image_workflows.comfy_model_patch_attestation", lambda *_: attestation())
    graph = await worker._bind_image_graph(build_anima_image_graph(), prepared, runtime_bindings=ANIMA_RUNTIME_BINDINGS, reference_image_name="staged.png")
    assert any(node["class_type"] == "ModelPatchLoader" and node["inputs"]["name"] == INPAINT_FILENAME for node in graph.values())
    queue.ingest_output = AsyncMock()
    await worker._ingest_output(SimpleNamespace(), manifest, {"metadata": {"source": "comfy"}})
    metadata = queue.ingest_output.await_args.args[-1]["metadata"]
    assert metadata == {"source": "comfy", "reference_patch_identity": identity()}
    completed = run.model_copy(update={"status": RunStatus.SUCCEEDED, "manifest_id": manifest.manifest_id})
    history = api._safe_image_generation_snapshot(completed, manifest)
    assert history.reference_patch_identity.model_dump(mode="json") == identity()
    assert history.reference_patch_identity.revision == INPAINT_REVISION
    assert "reference_patch_identity" not in history.settings
    old_manifest = manifest.model_dump(mode="json")
    old_manifest["image_selection"].pop("reference_patch_identity")
    old_history = api._safe_image_generation_snapshot(completed, old_manifest)
    assert "reference_patch_identity" not in old_history.model_dump(mode="json")


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt", [None, {"sha256": "forged"}])
async def test_worker_rejects_missing_or_forged_reference_receipt_before_binder(monkeypatch, tmp_path, receipt):
    worker = StudioWorker(object(), SimpleNamespace(capabilities=AsyncMock(return_value=caps())), CasStorage(tmp_path), scope(), WorkerConfig("wrk_kawaiidentity"))
    request = {"image_selection": {**semantic_selection(), "reference_patch_identity": receipt}, "provider_model_id": BASE}
    with pytest.raises(ComfyAdapterError) as error:
        await worker._bind_image_graph(build_anima_image_graph(), request, runtime_bindings=ANIMA_RUNTIME_BINDINGS, reference_image_name="staged.png")
    assert error.value.code == "anima_inpaint_identity_missing"


@pytest.mark.asyncio
async def test_worker_rechecks_runtime_sha_after_api_receipt(monkeypatch, tmp_path):
    worker = StudioWorker(object(), SimpleNamespace(capabilities=AsyncMock(return_value=caps())), CasStorage(tmp_path), scope(), WorkerConfig("wrk_kawaiidentity"))
    request = {"image_selection": {**semantic_selection(), "reference_patch_identity": identity()}, "provider_model_id": BASE}
    monkeypatch.setattr("generation_studio.image_workflows.comfy_model_patch_attestation", lambda *_: replace(attestation(), sha256="0" * 64))
    with pytest.raises(ComfyAdapterError) as error:
        await worker._bind_image_graph(build_anima_image_graph(), request, runtime_bindings=ANIMA_RUNTIME_BINDINGS, reference_image_name="staged.png")
    assert error.value.code == "unsupported_reference_mode"
    assert "hash_mismatch" in str(error.value.__cause__)


@pytest.mark.parametrize("fact,expected", [(attestation(), 202), (None, 422), (replace(attestation(), sha256="0" * 64), 422)])
@pytest.mark.parametrize("selection_id", [body_repair_anima_selection_id(), deterministic_image_id('ims', f'comfyui-local:anima-ppp:{PPP}')])
def test_http_reference_creates_pinned_run_only_after_current_file_preflight(tmp_path, fact, expected, selection_id):
    from io import BytesIO

    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.domain import AssetMetadata
    from PIL import Image

    class Adapter(FakeComfyAdapter):
        async def capabilities(self):
            return caps()

        def model_patch_attestation(self, name):
            assert name == INPAINT_FILENAME
            return fact

    current_scope = scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)
    buffer = BytesIO()
    Image.new("RGB", (64, 64), "blue").save(buffer, format="PNG")
    cas = storage.ingest(buffer.getvalue(), mime_type="image/png")
    metadata = AssetMetadata(
        asset_id=cas.asset_id, workspace_id=current_scope.workspace_id, project_id=current_scope.project_id,
        checksum=cas.checksum, byte_size=cas.byte_size, mime_type="image/png",
        storage_key=cas.storage_key, width=64, height=64,
    )
    queue._assets[(current_scope.workspace_id, current_scope.project_id, cas.checksum)] = metadata
    app = api.create_app(queue=queue, scope=current_scope, storage=storage, adapter=Adapter(), auth_resolver=FakeScopeResolver(current_scope))
    with TestClient(app) as client:
        response = client.post("/api/v1/image-generations", json={
            "image_model_selection_id": selection_id,
            "prompt": "blue object", "idempotency_key": "real-api-kawai-reference",
            "input_asset_ids": [cas.asset_id],
            "attachment_roles": {cas.asset_id: "reference"},
            "generation_settings": {"reference_patch_id": INPAINT_ID, "reference_mode": "anima_lllite"},
        })
    assert response.status_code == expected, response.text
    if expected == 202:
        run = queue._runs[response.json()["run_id"]]
        assert run.request_json["image_selection"]["reference_patch_identity"] == identity()
    else:
        assert not queue._runs
        assert response.json()["error"]["code"] in {"anima_reference_file_unreadable", "anima_reference_hash_mismatch"}
