from base64 import b64decode
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
import json

import httpx
import pytest
from PIL import Image

from generation_studio.domain import ScopeContext
from generation_studio.moss_caption import MOSS_CAPTION_PROFILE, OpenAICompatibleMossCaptionProvider
from generation_studio.storyboard_automation_runtime import StoryboardImageReviewer, StoryboardPostprocessor
from packages.openai_compatible import OpenAICompatibleClient, OpenAICompatibleConfig


def fixture_scope():
    return ScopeContext(principal_id="prn_12345678", session_id="ses_12345678", workspace_id="wsp_12345678", project_id="prj_12345678", role="owner")


@pytest.mark.asyncio
async def test_reviewer_uses_scoped_actual_image_with_existing_vision_transport():
    scope = fixture_scope()
    img = Image.new("RGB", (4, 4), "blue")
    stream = BytesIO(); img.save(stream, format="PNG"); data = stream.getvalue()
    checksum = sha256(data).hexdigest()
    class Store:
        async def resolve_output_version_reference(self, actual_scope, output_id, *, expected_media):
            assert actual_scope == scope and expected_media == "image"
            return {"output_version_id": output_id, "asset_id": "ast_12345678", "checksum": checksum}
        async def resolve_output_version_source(self, actual_scope, output_id):
            assert actual_scope == scope
            return {"output_version_id": output_id, "asset_id": "ast_12345678", "checksum": checksum}
        async def resolve_asset_metadata(self, actual_scope, asset_id):
            assert actual_scope == scope
            return SimpleNamespace(asset_id=asset_id, workspace_id=scope.workspace_id, project_id=scope.project_id,
                checksum=checksum, mime_type="image/png", state="ready", storage_key="image", byte_size=len(data), metadata={})
    class Storage:
        def verify(self, key, digest): return key == "image" and digest == checksum
        def open(self, key): return BytesIO(data)
    def vision_transport(request):
        body = json.loads(request.content)
        url = body["messages"][1]["content"][1]["image_url"]["url"]
        with Image.open(BytesIO(b64decode(url.split(",", 1)[1]))) as actual:
            assert actual.size == (4, 4)
            assert actual.convert("RGB").getpixel((0, 0))[2] > 200
        return httpx.Response(200, json={"id": "fixture", "model": MOSS_CAPTION_PROFILE.model_id,
            "choices": [{"message": {"role": "assistant", "content": '{"long":"青い庭の絵","medium":"青い絵","short":"青"}'}}]}, request=request)
    client = OpenAICompatibleClient(OpenAICompatibleConfig(base_url="http://127.0.0.1:9000/v1",
        allowed_hosts=["127.0.0.1"], allow_loopback_http=True, max_attempts=1), transport=httpx.MockTransport(vision_transport))
    class Decision:
        async def generate(self, request, assets):
            assert "青い庭の絵" in request.request and "青い色" in request.request
            return SimpleNamespace(positive='{"accepted":true,"reason":"合致"}')
    class Registry:
        def validate_request(self, request): assert request.provider_id == "local" and request.model_id == "model1"
        def resolve(self, provider_id, model_id): return Decision()
    reviewer = StoryboardImageReviewer(scope=scope, store=Store(), storage=Storage(),
        caption_provider=OpenAICompatibleMossCaptionProvider(client, MOSS_CAPTION_PROFILE),
        providers=Registry(), criteria="青い色")
    result = await reviewer(output_version_ids=["outv_12345678"], provider_id="local", model_id="model1")
    assert result["accepted"] is True and result["evaluation_basis"] == "image_caption"


@pytest.mark.asyncio
async def test_postprocessor_hook_returns_pending_without_marking_completed():
    seen = []
    class Media:
        async def reconcile(self, scope, sequence_id, item_id, output_id, settings, key):
            seen.append((sequence_id, item_id, output_id, settings, key))
            return {"status": "pending", "stages": [{"run_id": "run_12345678"}], "original": {"output_version_id": output_id}}
    hook = StoryboardPostprocessor(scope=fixture_scope(), store=None, storage=None,
        sequence_id="seq_12345678", stages=[{"operation": "upscale"}])
    hook.media = Media()
    result = await hook(output_version_ids=["outv_12345678"], context={"automation_id": "auto_12345678", "scene_id": "item_12345678"})
    assert result["status"] == "pending" and result["stages"][0]["run_id"] == "run_12345678"
    assert seen[0][3]["stages"] == [{"operation": "upscale"}]


def test_original_and_processed_project_with_independent_checksums(tmp_path):
    from generation_studio.generated_output_projection import GeneratedOutputProjectionConfig, project_generated_output
    from generation_studio.storage import CasStorage

    storage = CasStorage(tmp_path / "cas")
    original = storage.ingest(b"synthetic original", mime_type="image/png")
    processed = storage.ingest(b"synthetic processed", mime_type="image/png", provenance={"source_checksum": original.checksum})
    config = GeneratedOutputProjectionConfig(export_root=(tmp_path / "generated").absolute())
    original_path = project_generated_output(storage, original, config)
    processed_path = project_generated_output(storage, processed, config)
    assert original_path == config.export_root / "image" / (original.checksum + ".png")
    assert processed_path == config.export_root / "image" / (processed.checksum + ".png")
    assert original_path.read_bytes() == b"synthetic original"
    assert processed_path.read_bytes() == b"synthetic processed"
    assert processed.provenance["source_checksum"] == original.checksum
