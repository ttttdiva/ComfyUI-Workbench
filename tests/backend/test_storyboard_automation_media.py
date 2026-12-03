from types import SimpleNamespace
from io import BytesIO
from hashlib import sha256

import pytest
from PIL import Image

from generation_studio.domain import AssetMetadata
from generation_studio.image_tools import ImageToolSnapshot, apply_image_tool
from generation_studio.storyboard_automation_media import StoryboardAutomationMediaAdapter, advance_postprocess, build_generation_request, describe_selection


class FakeStore:
    def __init__(self):
        self.runs = {}
        self.outputs = {"outv_original1": self.output("original1")}
        self.retry_count = 0

    @staticmethod
    def output(name):
        return {"output_version_id": f"outv_{name}", "output_id": f"out_{name}",
                "asset_id": f"ast_{name}", "checksum": "a" * 64, "mime_type": "image/png", "width": 4, "height": 4}

    async def resolve_output_version_reference(self, scope, output_id, *, expected_media):
        assert expected_media == "image"
        return self.outputs[output_id].copy()

    async def resolve_asset_metadata(self, scope, asset_id):
        return SimpleNamespace(asset_id=asset_id, checksum="b" * 64, width=4, height=4)

    async def create_run(self, scope, request, *, idempotency_key, enqueue):
        assert enqueue
        if idempotency_key in self.runs:
            run, original = self.runs[idempotency_key]
            if original != request:
                raise ValueError("idempotency conflict")
            return SimpleNamespace(run=run, created=False)
        run = SimpleNamespace(run_id=f"run_{len(self.runs)}", status="queued", output_version_id=None)
        self.runs[idempotency_key] = (run, request)
        return SimpleNamespace(run=run, created=True)

    async def retry(self, scope, run_id):
        self.retry_count += 1
        run = next(run for run, _ in self.runs.values() if run.run_id == run_id)
        run.status = "queued"
        return run

    def succeed(self, run, name):
        self.outputs[f"outv_{name}"] = self.output(name)
        run.status, run.output_version_id = "succeeded", f"outv_{name}"


@pytest.mark.asyncio
async def test_stages_follow_output_versions_and_retry_idempotently():
    store = FakeStore()
    stages = [{"operation": "upscale", "parameters": {"scale": 2}},
              {"operation": "mosaic", "mask_asset_id": "ast_maskimage1"}]
    async def advance(**kwargs):
        return await advance_postprocess(store=store, scope=object(), automation_id="story1",
                original_output_version_id="outv_original1", stages=stages, **kwargs)
    first = await advance()
    assert first["status"] == "pending" and len(store.runs) == 1
    assert (await advance())["stages"][0]["run_id"] == first["stages"][0]["run_id"]
    first_run = next(iter(store.runs.values()))[0]
    store.succeed(first_run, "upscaled1")
    second = await advance()
    assert second["status"] == "pending" and len(store.runs) == 2
    second_run, request = list(store.runs.values())[1]
    assert request["image_tool"]["source_output_version_id"] == "outv_upscaled1"
    assert request["image_tool"]["mask_asset_id"] == "ast_maskimage1"
    second_run.status = "failed"
    assert (await advance())["status"] == "failed"
    assert store.retry_count == 0
    assert (await advance(retry_failed=True))["status"] == "pending"
    store.succeed(second_run, "finished1")
    done = await advance()
    assert done["original"]["output_version_id"] == "outv_original1"
    assert done["final"]["output_version_id"] == "outv_finished1"
    assert done["stages"][1]["parent_output_version_id"] == "outv_upscaled1"


@pytest.mark.asyncio
async def test_changed_stage_rejects_key_reuse():
    store = FakeStore()
    args = dict(store=store, scope=object(), automation_id="story1", original_output_version_id="outv_original1")
    await advance_postprocess(**args, stages=[{"operation": "mosaic", "parameters": {"block_size": 8}}])
    with pytest.raises(ValueError, match="idempotency conflict"):
        await advance_postprocess(**args, stages=[{"operation": "mosaic", "parameters": {"block_size": 16}}])


def test_catalog_projection_and_common_generation_request():
    from apps.api.image_generation_contracts import ImageGenerationRequest

    item = {"image_model_selection_id": "ims_12345678", "family_id": "family", "transport": "api",
            "provider_family": "novelai", "available": False,
            "issues": [{"code": "missing_encoder", "message": "encoder missing"}]}
    projected = describe_selection(item)
    assert projected["available"] is False and projected["external_api_acceptance"] == "unverified"
    assert projected["issues"] == item["issues"]
    request = build_generation_request(selection_id="ims_12345678", prompt="adult artist in a garden",
                                       idempotency_key="story-key-1", seed=42)
    assert request["image_model_selection_id"] == "ims_12345678" and request["seed"] == 42
    assert "provider_id" not in request and "workflow" not in request
    ImageGenerationRequest.model_validate(request)
    assert request["generation_settings"]["auto_mosaic_enabled"] is False


class MemoryCas:
    def __init__(self):
        self.data = {}

    def open(self, key):
        return BytesIO(self.data[key])

    def ingest(self, data, *, mime_type, width, height, metadata, provenance):
        checksum = sha256(data).hexdigest()
        self.data[checksum] = data
        return SimpleNamespace(asset_id="ast_" + checksum[:24], checksum=checksum, mime_type=mime_type,
            byte_size=len(data), width=width, height=height, storage_key=checksum,
            state=SimpleNamespace(value="ready"), metadata=metadata, provenance=provenance, created_new=True)


@pytest.mark.asyncio
async def test_real_pixels_scale_original_mask_and_resume_without_reprocessing():
    cas, store = MemoryCas(), FakeStore()
    assets = {}
    scope = SimpleNamespace(workspace_id="wsp_12345678", project_id="prj_12345678")
    async def add_asset(scope, data):
        AssetMetadata.model_validate(data)
        assets[data["asset_id"]] = SimpleNamespace(**data)
        return data["asset_id"]
    async def get_asset(scope, asset_id):
        return assets[asset_id]
    store.create_asset, store.resolve_asset_metadata = add_asset, get_asset
    image = Image.new("RGB", (4, 4))
    image.putdata([(x * 50, y * 50, 20) for y in range(4) for x in range(4)])
    source_io = BytesIO(); image.save(source_io, format="PNG")
    source = source_io.getvalue()
    mask = Image.new("L", (4, 4), 0)
    for y in range(2):
        for x in range(2): mask.putpixel((x, y), 255)
    mask_io = BytesIO(); mask.save(mask_io, format="PNG")
    mask_bytes = mask_io.getvalue()
    mask_obj = cas.ingest(mask_bytes, mime_type="image/png", width=4, height=4, metadata={}, provenance={})
    assets[mask_obj.asset_id] = mask_obj
    adapter = StoryboardAutomationMediaAdapter(store, cas)
    settings = {"stages": [{"operation": "upscale", "parameters": {"scale": 2}},
                           {"operation": "mosaic", "parameters": {"block_size": 4}, "mask_asset_id": mask_obj.asset_id}]}
    args = (scope, "seq_12345678", "item_12345678", "outv_original1", settings, "idem12345")
    assert (await adapter.enqueue(*args))["status"] == "pending"
    first_run, first_request = next(iter(store.runs.values()))
    upscaled = apply_image_tool(source, ImageToolSnapshot.model_validate(first_request["image_tool"]))
    assert (upscaled.width, upscaled.height) == (8, 8)
    store.succeed(first_run, "upscaled1")
    store.outputs["outv_upscaled1"].update(width=8, height=8)
    pending = await adapter.reconcile(*args)
    assert pending["status"] == "pending" and len(store.runs) == 2
    second_run, second_request = list(store.runs.values())[1]
    derived_id = second_request["image_tool"]["mask_asset_id"]
    derived = assets[derived_id]
    assert derived_id != mask_obj.asset_id and cas.data[mask_obj.storage_key] == mask_bytes
    assert (derived.width, derived.height) == (8, 8)
    with Image.open(BytesIO(cas.data[derived.storage_key])) as scaled_mask:
        assert scaled_mask.getpixel((3, 3)) == 255 and scaled_mask.getpixel((4, 4)) == 0
    mosaic = apply_image_tool(upscaled.content, ImageToolSnapshot.model_validate(second_request["image_tool"]), mask_bytes=cas.data[derived.storage_key])
    with Image.open(BytesIO(upscaled.content)) as before, Image.open(BytesIO(mosaic.content)) as after:
        assert before.convert("RGBA").getpixel((6, 6)) == after.convert("RGBA").getpixel((6, 6))
        assert before.convert("RGBA").getpixel((0, 0)) != after.convert("RGBA").getpixel((0, 0))
    second_run.status = "failed"
    assert (await adapter.reconcile(*args))["status"] == "failed"
    retry_settings = {**settings, "retry_failed": True}
    assert (await adapter.reconcile(scope, args[1], args[2], args[3], retry_settings, args[5]))["status"] == "pending"
    assert len(store.runs) == 2 and store.retry_count == 1 and first_run.status == "succeeded"
    assert source_io.getvalue() == source and cas.data[mask_obj.storage_key] == mask_bytes


@pytest.mark.asyncio
async def test_postgres_style_create_run_returns_snapshot_directly():
    store = FakeStore()
    create = store.create_run
    async def direct(*args, **kwargs):
        return (await create(*args, **kwargs)).run
    store.create_run = direct
    result = await advance_postprocess(store=store, scope=object(), automation_id="story1",
        original_output_version_id="outv_original1", stages=[{"operation": "upscale"}])
    assert result["status"] == "pending" and result["stages"][0]["run_id"] == "run_0"
