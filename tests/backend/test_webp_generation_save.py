from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from generation_studio.domain import AssetState, MembershipRole, ScopeContext, opaque_id
from generation_studio.generated_image_save import (
    GeneratedImageSaveError,
    build_generation_studio_projection,
    capture_image_metadata,
    public_image_save_provenance,
    save_generated_image,
)
from generation_studio.image_metadata import extract_image_metadata
from generation_studio.image_save_settings import ImageSaveSettings
from generation_studio.image_tools import inspect_image_metadata
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasObject, CasStorage
from PIL import Image, PngImagePlugin
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
XMP = """<?xpacket begin='\ufeff'?>
<x:xmpmeta xmlns:x='adobe:ns:meta/'>
 <rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>
  <rdf:Description xmlns:dc='http://purl.org/dc/elements/1.1/' rdf:about=''>
   <dc:title>Fixture title</dc:title>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta><?xpacket end='w'?>""".encode("utf-8")


def _source_png(*, include_unsafe: bool = False, xmp: bytes = XMP) -> bytes:
    image = Image.new("RGBA", (32, 24))
    for y in range(image.height):
        for x in range(image.width):
            image.putpixel((x, y), ((x * 19) % 256, (y * 23) % 256, ((x + y) * 11) % 256, (x * 7 + y * 13) % 256))

    graph = json.dumps(
        {"1": {"class_type": "KSampler", "inputs": {"seed": 42}}},
        separators=(",", ":"),
    )
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", graph)
    info.add_text("workflow", graph)
    info.add_text("parameters", "positive prompt\nNegative prompt: low quality\nSteps: 22, Sampler: euler, CFG scale: 4.5, Seed: 42, Size: 32x24")
    info.add_text("Software", "NovelAI")
    info.add_text("Comment", json.dumps({"prompt": "fixture prompt", "uc": "fixture negative", "steps": 22, "sampler": "euler"}))
    info.add_itxt("XML:com.adobe.xmp", xmp.decode("utf-8"))
    if include_unsafe:
        info.add_text("api_key", "sk-fixture-secret-must-not-survive")

    exif = Image.Exif()
    exif[315] = "Fixture Artist"
    exif[305] = "Fixture Encoder"
    output = BytesIO()
    image.save(output, format="PNG", pnginfo=info, exif=exif.tobytes(), icc_profile=b"fixture-icc-profile")
    return output.getvalue()


def _projection(*, model_id: str = "flux-3-image") -> dict[str, Any]:
    selection = {
        "image_model_selection_id": "ims_fixture123456",
        "engine_id": "engine_fixture",
        "family_id": "family_fixture",
        "model_id": "imd_fixture123456",
        "lora_selections": [{"adapter_id": "wad_fixture123456", "strength": 0.75}],
        "settings": {
            "steps": 22,
            "sampler": "euler",
            "scheduler": "normal",
            "cfg": 4.5,
            "seed": 41,
            "width": 32,
            "height": 24,
        },
    }
    return build_generation_studio_projection(
        {
            "prompt": "resolved fixture prompt",
            "negative_prompt": "resolved fixture negative",
            "image_selection": selection,
            "image_save": {"format": "webp"},
            "workflow_definition_id": "wfd_fixture123456",
            "workflow_version_id": "wfv_fixture123456",
            "workflow_hash": "a" * 64,
            "workflow_key": "fixture_workflow",
            "generation_settings": {**selection["settings"], "api_key": "sk-never-embed"},
        },
        manifest={
            "provider_id": "bfl",
            "model_id": model_id,
            "image_selection": selection,
        },
        generation_facts={"actual_seed": 42, "seed_provenance": "provider_reported"},
    )


def test_webp_quality_default_is_q85_and_other_formats_keep_q90() -> None:
    assert ImageSaveSettings(format="webp").model_dump(mode="json") == {
        "format": "webp",
        "quality": 85,
        "jpeg_background": "#ffffff",
    }
    assert ImageSaveSettings(format="png").quality == 90
    assert ImageSaveSettings(format="jpeg").quality == 90
    assert ImageSaveSettings(format="webp", quality=95).quality == 95

    for quality in (True, 0, 101, 85.0, "85"):
        with pytest.raises(ValidationError):
            ImageSaveSettings(format="webp", quality=quality)


def test_webp_encode_preserves_safe_metadata_alpha_icc_exif_xmp_and_studio_projection() -> None:
    source = _source_png()
    projection = _projection()
    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp"},
        source_metadata=capture_image_metadata(source),
        studio_projection=projection,
    )

    assert result.mime_type == "image/webp"
    assert result.width == 32 and result.height == 24
    with Image.open(BytesIO(source)) as source_image, Image.open(BytesIO(result.content)) as output:
        assert output.format == "WEBP"
        assert output.info["icc_profile"] == b"fixture-icc-profile"
        assert output.getchannel("A").tobytes() == source_image.getchannel("A").tobytes()
        assert output.getexif().get(315) == "Fixture Artist"
        assert output.getexif().get(305) == "Fixture Encoder"
        assert output.info.get("xmp")
        restored = extract_image_metadata(output)

    assert restored.xmp == XMP
    assert restored.comfy["workflow"]
    assert restored.comfy["prompt"]
    assert restored.a1111_parameters and "Steps: 22" in restored.a1111_parameters
    assert restored.novelai["Comment"]
    assert restored.text["Software"] == "NovelAI"
    for key, value in projection.items():
        assert restored.studio[key] == value

    inspected = inspect_image_metadata(result.content)
    studio = inspected["studio"]
    assert studio["prompt"] == "resolved fixture prompt"
    assert studio["actual_prompt"] == "resolved fixture prompt"
    assert studio["negative_prompt"] == "resolved fixture negative"
    assert studio["actual_negative_prompt"] == "resolved fixture negative"
    assert studio["seed"] == studio["actual_seed"] == 42
    assert studio["steps"] == 22
    assert studio["sampler"] == "euler"
    assert studio["scheduler"] == "normal"
    assert studio["cfg"] == 4.5
    assert studio["width"] == 32 and studio["height"] == 24
    assert studio["loras"] == [{"adapter_id": "wad_fixture123456", "strength": 0.75}]
    assert studio["workflow"] == projection["workflow"]
    assert studio["image_save"] == {"format": "webp", "quality": 85, "jpeg_background": "#ffffff"}
    assert studio["model_identity"] == {
        "provider_id": "bfl",
        "model_id": "flux-3-image",
        "image_model_selection_id": "ims_fixture123456",
        "engine_id": "engine_fixture",
        "family_id": "family_fixture",
        "catalog_model_id": "imd_fixture123456",
    }


def test_webp_provenance_reports_full_input_and_metadata_inclusive_output_size() -> None:
    source = _source_png()
    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp", "quality": 90},
        source_metadata=capture_image_metadata(source),
        studio_projection=_projection(),
    )
    details = result.provenance["image_save"]
    assert details["input_byte_size"] == len(source)
    assert details["output_byte_size"] == len(result.content)
    assert details["output_smaller"] is (len(result.content) < len(source))
    assert details["output_checksum"] == hashlib.sha256(result.content).hexdigest()
    assert details["format"] == "webp"
    assert details["quality"] == 90

    public = public_image_save_provenance(result)
    assert public["image_save_input_byte_size"] == str(len(source))
    assert public["image_save_output_byte_size"] == str(len(result.content))
    assert public["image_save_output_smaller"] == str(len(result.content) < len(source)).lower()


def test_webp_profile_is_kept_when_metadata_makes_small_image_larger() -> None:
    image = Image.new("RGB", (8, 8), "#e44653")
    source_buffer = BytesIO()
    image.save(source_buffer, format="PNG")
    source = source_buffer.getvalue()
    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp"},
        source_metadata=capture_image_metadata(source),
        studio_projection={"prompt": "small fixture"},
    )
    details = result.provenance["image_save"]
    assert result.mime_type == "image/webp"
    assert details["format"] == "webp"
    assert details["output_byte_size"] > details["input_byte_size"]
    assert details["output_smaller"] is False


def test_unsafe_source_metadata_and_private_model_paths_are_not_embedded() -> None:
    source = _source_png(include_unsafe=True)
    projection = _projection(model_id="C:\\private\\models\\secret.safetensors")
    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp"},
        source_metadata=capture_image_metadata(source),
        studio_projection=projection,
    )
    inspected = inspect_image_metadata(result.content)
    assert "api_key" not in inspected
    assert "model_id" not in inspected["studio"]["model_identity"]
    assert "sk-fixture-secret-must-not-survive" not in result.content.decode("latin-1")
    assert "sk-never-embed" not in result.content.decode("latin-1")
    assert "C:\\private" not in result.content.decode("latin-1")


def test_prompt_credentials_are_omitted_from_generation_studio_projection() -> None:
    projection = build_generation_studio_projection(
        {
            "prompt": "a portrait api_key=sk-prompt-secret",
            "negative_prompt": "bearer abcdefghijklmnop",
            "generation_settings": {"steps": 20, "api_key": "sk-settings-secret"},
        },
        manifest={"provider_id": "bfl", "model_id": "flux-3-image"},
    )
    assert "prompt" not in projection
    assert "negative_prompt" not in projection
    assert "steps" in projection
    assert "api_key" not in projection

    source = _source_png()
    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp"},
        source_metadata=capture_image_metadata(source),
        studio_projection=projection,
    )
    assert "sk-prompt-secret" not in result.content.decode("latin-1")
    assert "sk-settings-secret" not in result.content.decode("latin-1")


@pytest.mark.parametrize(
    "unsafe_value",
    [
        "https://private.example.test/token",
        "C:\\Users\\private\\secret.txt",
        "api_key",
    ],
)
def test_standard_xmp_namespace_uris_are_allowed_but_unsafe_values_are_dropped(unsafe_value: str) -> None:
    unsafe_xmp = XMP.replace(b"Fixture title", unsafe_value.encode("utf-8"))
    source = _source_png(xmp=unsafe_xmp)
    captured = capture_image_metadata(source)
    assert captured.xmp is None

    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp"},
        source_metadata=captured,
        studio_projection=_projection(),
    )
    with Image.open(BytesIO(result.content)) as reopened:
        restored = extract_image_metadata(reopened)
    assert restored.studio["prompt"] == "resolved fixture prompt"
    assert unsafe_value not in result.content.decode("latin-1")


def test_standard_xmp_namespace_uri_is_accepted_as_structure_not_a_url_value() -> None:
    captured = capture_image_metadata(_source_png())
    assert captured.xmp == XMP


@pytest.mark.parametrize(
    "unsafe_namespace",
    [
        "http://private.example.test/api_key=sk-namespace-secret",
        "http://private.example.test/ns/%61pi_key%3Dsk-namespace-secret",
        "https://private.example.test/ns/%2561pi_key%253Dsk-double-encoded-secret",
        "https://public.example/Users/alice/AppData/Local/ComfyUI/config.json",
        "https://private.example.test/ns/%2555sers%252Falice%252FAppData%252FLocal%252FComfyUI/config.json",
        "https://private.example.test/ns/?key=sk-namespace-query-secret",
        "https://private.example.test/C:\\Users\\private\\secret.txt",
    ],
)
def test_xmp_namespace_uri_cannot_hide_credentials_or_private_paths(unsafe_namespace: str) -> None:
    xmp = XMP.replace(
        b"<x:xmpmeta",
        f'<x:xmpmeta xmlns:private="{unsafe_namespace}"'.encode(),
    )
    source = _source_png(xmp=xmp)
    captured = capture_image_metadata(source)
    assert captured.xmp is None

    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp"},
        source_metadata=captured,
        studio_projection=_projection(),
    )
    assert b"sk-namespace-secret" not in result.content
    assert b"sk-namespace-query-secret" not in result.content
    assert b"Users/alice/AppData" not in result.content
    assert b"C:\\Users\\private" not in result.content


def test_metadata_inspector_restores_provider_generation_conditions() -> None:
    source = _source_png()
    projection = build_generation_studio_projection(
        {
            "prompt": "provider controls fixture",
            "aspect_ratio": "16:9",
            "image_save": {"format": "webp"},
            "generation_settings": {
                "quality": "high",
                "size": "large",
                "output_format": "png",
                "resolution": "2k",
                "grounding": True,
                "safety_tolerance": 2,
                "version": "latest",
                "denoise": 0.4,
                "size_preset_id": "portrait",
            },
        }
    )
    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp"},
        source_metadata=capture_image_metadata(source),
        studio_projection=projection,
    )

    inspected = inspect_image_metadata(result.content)["studio"]
    assert inspected["aspect_ratio"] == "16:9"
    assert inspected["quality"] == "high"
    assert inspected["size"] == "large"
    assert inspected["output_format"] == "png"
    assert inspected["resolution"] == "2k"
    assert inspected["grounding"] is True
    assert inspected["safety_tolerance"] == 2
    assert inspected["version"] == "latest"
    assert inspected["denoise"] == 0.4
    assert inspected["size_preset_id"] == "portrait"


def test_xmp_comment_secret_is_scanned_before_webp_preservation() -> None:
    secret_comment = b"<!-- api_key=sk-comment-secret-must-not-survive -->"
    unsafe_xmp = XMP.replace(
        b"<dc:title>Fixture title</dc:title>",
        b"<dc:title>Fixture title</dc:title>" + secret_comment,
    )
    source = _source_png(xmp=unsafe_xmp)
    captured = capture_image_metadata(source)
    assert captured.xmp is None

    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp"},
        source_metadata=captured,
        studio_projection=_projection(),
    )
    assert b"sk-comment-secret-must-not-survive" not in result.content


@pytest.mark.parametrize("source_format", ["GIF", "WEBP"])
def test_webp_save_rejects_animated_input_instead_of_flattening(source_format: str) -> None:
    frames = [Image.new("RGBA", (4, 4), (255, 0, 0, 128)), Image.new("RGBA", (4, 4), (0, 0, 255, 64))]
    output = BytesIO()
    frames[0].save(output, format=source_format, save_all=True, append_images=frames[1:], duration=100, loop=0)
    with pytest.raises(GeneratedImageSaveError, match="animated images"):
        save_generated_image(
            output.getvalue(),
            mime_type="image/gif" if source_format == "GIF" else "image/webp",
            settings={"format": "webp"},
        )


def test_webp_quality_100_uses_lossy_encoding() -> None:
    source = _source_png()
    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp", "quality": 100},
        source_metadata=capture_image_metadata(source),
        studio_projection={"prompt": "quality 100 fixture"},
    )
    with Image.open(BytesIO(source)) as original, Image.open(BytesIO(result.content)) as output:
        assert output.format == "WEBP"
        assert output.convert("RGB").tobytes() != original.convert("RGB").tobytes()


def test_execution_manifest_schema_pins_webp_save_profile_separately() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "packages/contracts/json-schema/execution-manifest.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    definition = schema["$defs"]["imageSaveSettings"]
    validator = jsonschema.Draft202012Validator(definition)
    assert validator.is_valid({"format": "webp"})
    assert validator.is_valid({"format": "webp", "quality": 95})
    assert not validator.is_valid({"format": "webp", "quality": True})
    assert "image_save" in schema["properties"]


class _MemoryCasStorage(CasStorage):
    """Test-only CAS interface that stores bytes in memory and creates no files."""

    def __init__(self) -> None:
        self.root = ROOT / ".runtime" / "webp-generation-20261020" / "cas-memory-test-path"
        self.max_bytes = 128 * 1024 * 1024
        self._objects: dict[str, bytes] = {}

    def ingest(self, source: Any, *, mime_type: str, width: int | None = None, height: int | None = None,
               duration_ms: int | None = None, metadata: dict[str, Any] | None = None,
               provenance: dict[str, Any] | None = None, asset_id: str | None = None) -> CasObject:
        content = source if isinstance(source, bytes) else source.read()
        mime = self._validate_mime(mime_type)
        checksum = hashlib.sha256(content).hexdigest()
        storage_key = self.object_key(checksum)
        created_new = storage_key not in self._objects
        self._objects.setdefault(storage_key, content)
        return CasObject(
            asset_id=asset_id or opaque_id("ast"),
            checksum=checksum,
            mime_type=mime,
            byte_size=len(content),
            storage_key=storage_key,
            state=AssetState.READY,
            width=width,
            height=height,
            duration_ms=duration_ms,
            metadata=dict(metadata or {}),
            provenance=dict(provenance or {}),
            created_new=created_new,
        )

    def open(self, storage_key: str) -> BytesIO:
        return BytesIO(self._objects[storage_key])

    def verify(self, storage_key: str, checksum: str) -> bool:
        content = self._objects.get(storage_key)
        return content is not None and hashlib.sha256(content).hexdigest() == checksum


class _MemoryCasUploadSink:
    def __init__(self, storage: _MemoryCasStorage, *, mime_type: str,
                 metadata: dict[str, Any] | None = None, provenance: dict[str, Any] | None = None) -> None:
        self.storage = storage
        self.mime_type = mime_type
        self.metadata = dict(metadata or {})
        self.provenance = dict(provenance or {})
        self.chunks: list[bytes] = []
        self.published_new = False

    async def write(self, chunk: bytes) -> None:
        self.chunks.append(chunk)

    async def finalize(self, _metadata: Any = None) -> CasObject:
        result = self.storage.ingest(
            b"".join(self.chunks),
            mime_type=self.mime_type,
            metadata=self.metadata,
            provenance=self.provenance,
        )
        self.published_new = result.created_new
        return result

    async def abort(self) -> None:
        self.chunks.clear()

    async def cleanup_published(self) -> bool:
        return False

    async def release_publication(self) -> None:
        return None


def test_webp_content_export_reimport_and_metadata_inspector_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    import apps.api.main as api_main

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    queue = InMemoryRunQueue()
    storage = _MemoryCasStorage()
    monkeypatch.setattr(api_main, "CasUploadSink", _MemoryCasUploadSink)
    app = api_main.create_app(
        queue=queue,
        scope=scope,
        storage=storage,
        auth_resolver=FakeScopeResolver(scope),
    )
    source = _source_png()
    encoded = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "webp"},
        source_metadata=capture_image_metadata(source),
        studio_projection=_projection(),
    )
    expected_checksum = hashlib.sha256(encoded.content).hexdigest()

    with TestClient(app) as client:
        imported = client.post(
            "/api/v1/assets/upload",
            content=encoded.content,
            headers={"Content-Type": "image/webp", "X-Asset-Label": "webp-roundtrip.webp"},
        )
        assert imported.status_code == 201, imported.text
        imported_asset = imported.json()
        assert imported_asset["mime_type"] == "image/webp"
        assert imported_asset["checksum"] == expected_checksum
        assert imported_asset["byte_size"] == len(encoded.content)

        exported = client.get(imported_asset["content_url"])
        assert exported.status_code == 200
        assert exported.content == encoded.content
        assert exported.headers["x-content-checksum"] == expected_checksum

        reimported = client.post(
            "/api/v1/assets/upload",
            content=exported.content,
            headers={"Content-Type": "image/webp", "X-Asset-Label": "webp-reimport.webp"},
        )
        assert reimported.status_code == 201, reimported.text
        assert reimported.json()["asset_id"] == imported_asset["asset_id"]
        assert reimported.json()["checksum"] == expected_checksum

        inspected = client.get(
            f"/api/v1/image-tools/metadata/asset/{imported_asset['asset_id']}"
        )
        assert inspected.status_code == 200, inspected.text
        metadata = inspected.json()["metadata"]
        assert metadata["format"] == "WEBP"
        assert metadata["studio"]["prompt"] == "resolved fixture prompt"
        assert metadata["studio"]["model_identity"] == {
            "provider_id": "bfl",
            "model_id": "flux-3-image",
            "image_model_selection_id": "ims_fixture123456",
            "engine_id": "engine_fixture",
            "family_id": "family_fixture",
            "catalog_model_id": "imd_fixture123456",
        }


@pytest.mark.asyncio
async def test_mock_provider_manifest_cas_and_output_version_webp_lifecycle() -> None:
    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.generated_image_save import normalize_image_save_settings
    from generation_studio.image_provider import (
        ImageGenerationProviderRequest,
        ImageGenerationProviderResult,
        ImageProviderRegistry,
    )

    from apps.worker.runner import StudioWorker, WorkerConfig

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    storage = _MemoryCasStorage()

    class CpuMockProvider:
        provider_id = "fixture_image_provider"
        model_id = "fixture-image-model"

        def __init__(self) -> None:
            self.requests: list[ImageGenerationProviderRequest] = []

        async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
            self.requests.append(request)
            return ImageGenerationProviderResult(
                image_bytes=_source_png(),
                mime_type="image/png",
                width=32,
                height=24,
                provider_generation_id="fixture-generation-01",
                actual_seed=42,
            )

        async def cancel(self, _generation_id: str | None) -> None:
            return None

    provider = CpuMockProvider()
    request = {
        "purpose": "image_generation",
        "output_kind": "image",
        "executor_kind": "remote_image",
        "provider_id": provider.provider_id,
        "model_id": provider.model_id,
        "prompt": "mock provider WebP fixture",
        "negative_prompt": "blur",
        "seed": 41,
        "generation_settings": {"steps": 22, "sampler": "euler", "width": 32, "height": 24},
        "image_save": {"format": "webp"},
        "input_asset_ids": [],
    }
    created = await queue.create_run(scope, request, idempotency_key="webp-mock-provider-01")
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        worker_scope,
        WorkerConfig("webp-mock-provider-worker"),
        image_provider_registry=ImageProviderRegistry((provider,)),
    )
    assert await worker.run_once() == created.run.run_id

    done = await queue.get_run(scope, created.run.run_id)
    assert done.status.value == "succeeded"
    assert len(provider.requests) == 1
    assert "image_save" not in provider.requests[0].generation_settings

    manifest = queue._manifests[done.run_id]
    assert normalize_image_save_settings(request["image_save"]) == manifest.image_save
    assert manifest.image_save is not None
    assert manifest.image_save.model_dump(mode="json") == {
        "format": "webp",
        "quality": 85,
        "jpeg_background": "#ffffff",
    }

    asset = await queue.resolve_asset_metadata(scope, done.output_asset_ids[0])
    assert asset.mime_type == "image/webp"
    with storage.open(asset.storage_key) as content_handle:
        output_bytes = content_handle.read()
    assert asset.byte_size == len(output_bytes)
    assert asset.checksum == hashlib.sha256(output_bytes).hexdigest()
    assert asset.provenance["image_save_output_byte_size"] == str(len(output_bytes))

    output_version = queue._output_versions[done.output_version_id]
    assert output_version.asset_id == asset.asset_id
    assert output_version.checksum == asset.checksum
    assert output_version.provenance_json["image_save"]["format"] == "webp"
    assert output_version.provenance_json["image_save"]["output_byte_size"] == len(output_bytes)
    reference = await queue.resolve_output_version_reference(
        scope,
        output_version.output_version_id,
        expected_media="image",
    )
    assert reference["mime_type"] == asset.mime_type == "image/webp"
    assert reference["checksum"] == output_version.checksum == asset.checksum
