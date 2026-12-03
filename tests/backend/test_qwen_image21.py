"""Qwen-Image-2.1の入力契約・ローカル境界・RGBA保持の回帰。GPUは別途実測する。"""

import asyncio
import base64
import io
import json

import pytest
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_provider import (
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    ImageInput,
)
from generation_studio.qwen_image21_driver import decode_inputs, pipeline_prompt
from generation_studio.qwen_image21_provider import (
    _SHA256_CACHE,
    QWEN_IMAGE21_ANYANGLE_ADAPTER_FILENAME,
    QWEN_IMAGE21_ANYANGLE_ADAPTER_REPOSITORY,
    QWEN_IMAGE21_ANYANGLE_ADAPTER_REVISION,
    QWEN_IMAGE21_ANYANGLE_ADAPTER_SHA256,
    QWEN_IMAGE21_ANYANGLE_MODEL_ID,
    QWEN_IMAGE21_ANYANGLE_PROMPT,
    QWEN_IMAGE21_ANYANGLE_RECEIPT_NAME,
    QWEN_IMAGE21_ANYANGLE_RECIPE_ID,
    QWEN_IMAGE21_ANYANGLE_SCALE,
    QWEN_IMAGE21_DIFFUSERS_REVISION,
    QWEN_IMAGE21_MODEL_ID,
    QWEN_IMAGE21_PROVIDER_ID,
    QwenImage21Config,
    QwenImage21Provider,
    file_sha256_cached,
    qwen_image21_payload,
)
from PIL import Image


@pytest.fixture
def fake_tree_cleanup(monkeypatch):
    import generation_studio.qwen_image21_provider as module

    async def cleanup(process):
        if process.returncode is None:
            process.kill()
        await process.wait()

    monkeypatch.setattr(module, "_terminate_process_tree", cleanup)

class _FakeStdin:
    def __init__(self, process, captured):
        self.process = process
        self.captured = captured

    def write(self, data):
        self.captured["payload"] = json.loads(data)

    async def drain(self):
        return None

    def close(self):
        self.process.started.set()
        if self.process.complete_on_close:
            self.process.returncode = 0
            self.process.finished.set()

    async def wait_closed(self):
        return None


class _FakeStdout:
    def __init__(self, process, data):
        self.process = process
        self.data = data
        self.sent = False

    async def read(self, _limit):
        await self.process.finished.wait()
        if self.sent:
            return b""
        self.sent = True
        return self.data


class _FakeStderr:
    def __init__(self, process, lines=()):
        self.process = process
        self.lines = list(lines)

    async def readline(self):
        if self.lines:
            return self.lines.pop(0)
        await self.process.finished.wait()
        return b""


class _FakeProcess:
    def __init__(self, captured, *, stdout=b"", stderr_lines=(), complete_on_close=True):
        self.returncode = None
        self.complete_on_close = complete_on_close
        self.started = asyncio.Event()
        self.finished = asyncio.Event()
        self.stdin = _FakeStdin(self, captured)
        self.stdout = _FakeStdout(self, stdout)
        self.stderr = _FakeStderr(self, stderr_lines)

    async def wait(self):
        await self.finished.wait()
        return self.returncode

    def kill(self):
        self.returncode = -9
        self.finished.set()



def png(mode="RGBA"):
    output = io.BytesIO()
    Image.new(mode, (256, 256), (220, 120, 30, 0) if mode == "RGBA" else (220, 120, 30)).save(
        output, "PNG"
    )
    return output.getvalue()


def reference(i=0):
    return ImageInput(
        asset_id=f"ast_reference{i:08d}", checksum="a" * 64, mime_type="image/png", data=png()
    )


# The legacy Qwen-Image-2.1 local model, pinned by its formal selection ID.
# The snapshot order must never decide which Qwen model a test exercises:
# five selections currently share provider_family "qwen" with ten references
# (the legacy model plus the four native Comfy profiles below).
LEGACY_QWEN_IMAGE21_SELECTION_ID = "ims_67aa9c0853a22451139aaaef8ac60449"

# The four native Qwen-Image-2.1 Comfy profiles, pinned by formal selection
# ID. Each entry maps the selection ID to the label prefix that identifies
# the profile; the full label also carries the license facts.
NATIVE_QWEN_COMFY_SELECTION_LABELS = {
    "ims_3d5a25068d346d391f1e830f0fbdee25": "Qwen-Image-2.1 標準（ComfyUI）",
    "ims_0bcba4f45643e8ec7c58e782962ef65d": "Qwen-Image-2.1 Noct V4（ComfyUI）",
    "ims_8d7987dd68769817143e40493696869d": "Qwen-Image-2.1 Noct Anime V1（ComfyUI）",
    "ims_f7708cf8a79c9e5f20a7efc6ca05f831": "Qwen-Image-2.1 + TheseAlpacas LoRA V2（ComfyUI）",
}


def _legacy_qwen_model(items):
    matches = [
        item
        for item in items
        if item.image_model_selection_id == LEGACY_QWEN_IMAGE21_SELECTION_ID
    ]
    assert len(matches) == 1
    return matches[0]


def _assert_legacy_qwen_contract(registry, model):
    assert model.available and model.transport == "local"
    assert model.max_input_assets == model.max_reference_assets == 10
    assert model.structured_capabilities.alpha_output
    assert not model.requires_metered_confirmation
    assert model.fixed_recipe is None
    resolved = registry.resolve(model.image_model_selection_id)
    assert (resolved.provider_id, resolved.provider_model_id) == (
        QWEN_IMAGE21_PROVIDER_ID,
        QWEN_IMAGE21_MODEL_ID,
    )
    public = model.model_dump_json()
    assert "D:" not in public and QWEN_IMAGE21_MODEL_ID not in public


def test_catalog_is_local_exact_pin_and_does_not_widen_other_models():
    registry = ImageCatalogRegistry(qwen_image21_issue=None, novelai_credential_configured=True)
    items = registry.snapshot().selections
    model = _legacy_qwen_model(items)
    _assert_legacy_qwen_contract(registry, model)
    # Base Qwen, the BFL region/reference lane, and local FLUX.3 Klein each
    # expose a deliberate ten-image contract; the four native Qwen Comfy
    # profiles are verified separately by formal ID
    # (test_native_qwen_comfy_profiles_are_pinned_by_formal_ids), so only
    # those four IDs are excluded from the generic ceiling below. All
    # remaining selections stay within the ordinary generic-reference ceiling
    # (AnyAngle is intentionally 2). P-H3 stays in this check as the
    # baseline's one failure; its fate is a main-side decision, not decided
    # here.
    bfl = [item for item in items if item.provider_family == "bfl"]
    assert len(bfl) == 1 and bfl[0].max_reference_assets == 10
    klein = [item for item in items if "FLUX.3 Image Klein" in item.label]
    assert klein and all(item.max_reference_assets == 10 for item in klein)
    assert all(
        item.max_reference_assets <= 3
        for item in items
        if item.image_model_selection_id != model.image_model_selection_id
        and item.image_model_selection_id not in NATIVE_QWEN_COMFY_SELECTION_LABELS
        and item.provider_family != "bfl"
        and item not in klein
    )


def test_legacy_qwen_model_is_pinned_by_formal_id():
    registry = ImageCatalogRegistry(qwen_image21_issue=None, novelai_credential_configured=True)
    model = _legacy_qwen_model(registry.snapshot().selections)
    _assert_legacy_qwen_contract(registry, model)


def test_native_qwen_comfy_profiles_are_pinned_by_formal_ids():
    registry = ImageCatalogRegistry(qwen_image21_issue=None, novelai_credential_configured=True)
    items = registry.snapshot().selections
    native = [
        item
        for item in items
        if item.image_model_selection_id in NATIVE_QWEN_COMFY_SELECTION_LABELS
    ]
    assert len(native) == 4
    assert {item.image_model_selection_id for item in native} == set(
        NATIVE_QWEN_COMFY_SELECTION_LABELS
    )
    # Identity/capacity only: availability depends on live Comfy components,
    # so readiness is deliberately not patched to True here.
    for item in native:
        assert item.provider_family == "qwen"
        assert item.executor_kind == "comfy"
        assert item.transport == "local"
        assert item.max_input_assets == item.max_reference_assets == 10
        assert item.label.startswith(
            NATIVE_QWEN_COMFY_SELECTION_LABELS[item.image_model_selection_id]
        )


def test_missing_runtime_is_not_advertised_as_ready(tmp_path):
    config = QwenImage21Config(tmp_path, tmp_path)
    assert config.readiness() == "model_missing"
    model = next(
        item
        for item in ImageCatalogRegistry().snapshot().selections
        if item.provider_family == "qwen" and item.max_reference_assets == 10
    )
    assert not model.available
    assert model.issues[0].code == "model_missing"


def test_ten_references_preserve_order_and_alpha():
    images = tuple(reference(i) for i in range(10))
    payload = qwen_image21_payload(
        ImageGenerationProviderRequest(
            prompt="抽出", input_images=images, generation_settings={"alpha_output": True}
        )
    )
    assert len(payload["images"]) == 10
    decoded = decode_inputs(payload["images"])
    assert all(image.mode == "RGBA" and image.getextrema()[3] == (0, 0) for image in decoded)
    assert payload["alpha_output"] is True
    assert payload["steps"] == 40 and payload["scale"] == 1.0
    assert "RGBA image with transparency" in pipeline_prompt("素材", True)
    assert pipeline_prompt("通常", False) == "通常"
    numbered = pipeline_prompt("1枚目の形を維持して2枚目の色にする", False, 2)
    assert "Image 1 = condition image 1" in numbered
    assert "Image 2 = condition image 2" in numbered
    assert "Never reorder the reference images" in numbered
    assert numbered.startswith("The condition images above have fixed numbered slots")
    assert numbered.endswith("User instruction: 1枚目の形を維持して2枚目の色にする")


def test_base_two_references_keep_numbered_prefix():
    """base + 2 refs では既存の番号prefixが残る（AnyAngle verbatimとは別経路）。"""
    prompt = "1枚目の構図で2枚目の色にする"
    numbered = pipeline_prompt(prompt, False, 2)
    assert "Image 1 = condition image 1" in numbered
    assert "Image 2 = condition image 2" in numbered
    assert numbered != prompt
    assert "User instruction: " + prompt in numbered
    # alpha文も参照ありで付く
    with_alpha = pipeline_prompt(prompt, True, 2)
    assert with_alpha.startswith("This is an RGBA image with transparency.")
    assert "Image 1 = condition image 1" in with_alpha
    assert with_alpha.endswith(
        "The image has alpha channel and the background is transparent."
    )


def test_eleventh_reference_rejected():
    with pytest.raises(ImageGenerationProviderError, match="reference_limit"):
        qwen_image21_payload(
            ImageGenerationProviderRequest(
                prompt="素材", input_images=tuple(reference(i) for i in range(11))
            )
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"steps": 0},
        {"steps": True},
        {"scale": 0},
        {"alpha_output": "true"},
        {"sampler": "euler"},
        {"output_format": "jpeg"},
    ],
)
def test_invalid_controls_rejected(settings):
    with pytest.raises(ImageGenerationProviderError):
        qwen_image21_payload(
            ImageGenerationProviderRequest(prompt="素材", generation_settings=settings)
        )


def test_invalid_dimensions_and_ignored_negative_rejected():
    with pytest.raises(ImageGenerationProviderError, match="dimensions"):
        qwen_image21_payload(ImageGenerationProviderRequest(prompt="素材", width=513, height=512))
    with pytest.raises(ImageGenerationProviderError, match="negative_requires_guidance"):
        qwen_image21_payload(ImageGenerationProviderRequest(prompt="素材", negative_prompt="文字"))


def test_input_decode_rejects_wrong_mime():
    with pytest.raises(ValueError):
        decode_inputs([{"mime": "image/jpeg", "base64": base64.b64encode(png()).decode()}])


@pytest.mark.asyncio
async def test_subprocess_roundtrip_preserves_rgba_and_excludes_secrets(tmp_path, monkeypatch):
    captured = {}
    payload = b"library stdout noise\nQWEN_IMAGE21_RESULT " + json.dumps({"ok": True, "image": base64.b64encode(png()).decode()}).encode() + b"\n"
    process = _FakeProcess(captured, stdout=payload)

    async def spawn(*args, **kwargs):
        captured.update(kwargs)
        captured["args"] = args
        return process

    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-not-for-child")
    monkeypatch.setenv("GENERATION_STUDIO_DATABASE_URL", "database-secret")
    monkeypatch.setenv("PYTHONPATH", "untrusted-module-path")
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    provider = QwenImage21Provider(QwenImage21Config(tmp_path, tmp_path))
    result = await provider.generate(ImageGenerationProviderRequest(prompt="素材", width=256, height=256, generation_settings={"alpha_output": True}))
    assert Image.open(io.BytesIO(result.image_bytes)).getextrema()[3] == (0, 0)
    assert "-I" in captured["args"]
    assert captured["env"]["HF_HUB_OFFLINE"] == "1"
    assert not {"OPENAI_API_KEY", "GENERATION_STUDIO_DATABASE_URL", "PYTHONPATH"} & set(captured["env"])
    assert "test-secret" not in json.dumps(captured)
    assert provider._process is None


@pytest.mark.asyncio
async def test_progress_lines_are_reported_monotonically(tmp_path, monkeypatch):
    captured = {}
    payload = b"library stdout noise\nQWEN_IMAGE21_RESULT " + json.dumps({"ok": True, "image": base64.b64encode(png()).decode()}).encode() + b"\n"
    process = _FakeProcess(captured, stdout=payload, stderr_lines=[b"QWEN_IMAGE21_PROGRESS 0.020000\n", b"noise\n", b"QWEN_IMAGE21_PROGRESS 0.500000\n", b"QWEN_IMAGE21_PROGRESS 0.940000\n"])
    async def spawn(*args, **kwargs):
        return process
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    seen = []
    provider = QwenImage21Provider(QwenImage21Config(tmp_path, tmp_path))
    await provider.generate_with_progress(ImageGenerationProviderRequest(prompt="素材", width=256, height=256, generation_settings={"alpha_output": True}), lambda value: seen.append(value))
    assert seen == [0.02, 0.5, 0.94]


@pytest.mark.asyncio
async def test_cancellation_is_targeted_and_releases_process(tmp_path, monkeypatch, fake_tree_cleanup):
    captured = {}
    process = _FakeProcess(captured, complete_on_close=False)
    async def spawn(*args, **kwargs):
        return process
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    provider = QwenImage21Provider(QwenImage21Config(tmp_path, tmp_path))
    task = asyncio.create_task(provider.generate(ImageGenerationProviderRequest(prompt="素材", run_id="run_qwen00000001")))
    await process.started.wait()
    await provider.cancel("run_unrelated001")
    assert process.returncode is None
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.returncode == -9 and provider._process is None


@pytest.mark.parametrize("count", [0, 1, 10])
def test_canonical_api_accepts_qwen_references_without_cloud_credentials(count):
    from apps.api.main import _validate_canonical_image_run_semantics

    payload = {
        "executor_kind": "remote_image",
        "provider_id": QWEN_IMAGE21_PROVIDER_ID,
        "model_id": QWEN_IMAGE21_MODEL_ID,
        "prompt": "素材",
        "width": 512,
        "height": 512,
        "input_asset_ids": [f"ast_reference{i:08d}" for i in range(count)],
        "generation_settings": {"alpha_output": True, "steps": 40},
    }
    selection = {"transport": "local", "max_input_assets": 10, "max_reference_assets": 10}
    _validate_canonical_image_run_semantics(payload, selection)
    with pytest.raises(ValueError, match="dimensions"):
        _validate_canonical_image_run_semantics({**payload, "width": 513}, selection)
    with pytest.raises(ValueError, match="revision"):
        _validate_canonical_image_run_semantics(
            {**payload, "model_id": "wrong-revision"}, selection
        )


@pytest.mark.asyncio
async def test_timeout_terminates_child(tmp_path, monkeypatch, fake_tree_cleanup):
    captured = {}
    process = _FakeProcess(captured, complete_on_close=False)
    async def spawn(*args, **kwargs):
        return process
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    provider = QwenImage21Provider(QwenImage21Config(tmp_path, tmp_path, timeout_seconds=0.01))
    with pytest.raises(ImageGenerationProviderError, match="timeout"):
        await provider.generate(ImageGenerationProviderRequest(prompt="素材"))
    assert process.returncode == -9


def test_public_dto_keeps_local_dimensions_in_model_settings():
    from apps.api.image_generation_contracts import ImageGenerationRequest
    from apps.api.main import _validate_canonical_image_run_semantics

    registry = ImageCatalogRegistry(qwen_image21_issue=None)
    model = next(
        item
        for item in registry.snapshot().selections
        if item.provider_family == "qwen" and item.max_reference_assets == 10
    )
    request = ImageGenerationRequest.model_validate(
        {
            "prompt": "透過素材",
            "idempotency_key": "qwen21-public-dto",
            "image_model_selection_id": model.image_model_selection_id,
            "input_asset_ids": [f"ast_reference{i:08d}" for i in range(10)],
            "generation_settings": {"width": 544, "height": 512, "steps": 40, "alpha_output": True},
        }
    )
    assert request.width is None and request.height is None
    canonical = {
        **request.model_dump(mode="json"),
        "executor_kind": "remote_image",
        "provider_id": QWEN_IMAGE21_PROVIDER_ID,
        "model_id": QWEN_IMAGE21_MODEL_ID,
    }
    _validate_canonical_image_run_semantics(
        canonical, {"transport": "local", "max_input_assets": 10, "max_reference_assets": 10}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reference_count", [0, 10])
async def test_http_to_worker_accepts_local_qwen_without_cloud_credentials(
    tmp_path, monkeypatch, reference_count
):
    from fastapi.testclient import TestClient
    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
    from generation_studio.image_provider import (
        ImageGenerationProviderResult,
        ImageProviderRegistry,
    )
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.security import FakeScopeResolver
    from generation_studio.storage import CasStorage

    from apps.api.main import create_app
    from apps.worker.runner import StudioWorker, WorkerConfig

    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    queue, storage = InMemoryRunQueue(), CasStorage(tmp_path)
    app = create_app(
        queue=queue,
        scope=scope,
        storage=storage,
        auth_resolver=FakeScopeResolver(scope),
        image_generation_capabilities=({"enabled": False, "configured": False},),
    )
    client = TestClient(app)
    catalog = client.get("/api/v1/image-generation/catalog").json()
    model = next(
        item
        for item in catalog["selections"]
        if item.get("provider_family") == "qwen" and item.get("max_reference_assets") == 10
    )
    assets = []
    for index in range(reference_count):
        image = Image.open(io.BytesIO(png()))
        image.putpixel((0, 0), (index, 120, 30, 128))
        output = io.BytesIO()
        image.save(output, "PNG")
        response = client.post(
            "/api/v1/assets/upload",
            content=output.getvalue(),
            headers={"Content-Type": "image/png", "X-Asset-Label": f"qwen-reference-{index}.png"},
        )
        assert response.status_code == 201, response.text
        assets.append(response.json()["asset_id"])
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "透明背景の素材",
            "idempotency_key": "qwen-http-worker-01",
            "image_model_selection_id": model["image_model_selection_id"],
            "input_asset_ids": assets,
            "generation_settings": {
                "width": 256,
                "height": 256,
                "steps": 40,
                "scale": 1.0,
                "alpha_output": True,
            },
        },
    )
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    frozen = await queue.get_run(scope, run_id)
    assert frozen.request_json["width"] == frozen.request_json["height"] == 256
    assert frozen.request_json["accept_metered_generation"] is False
    seen = []

    class Provider:
        provider_id = QWEN_IMAGE21_PROVIDER_ID
        model_id = QWEN_IMAGE21_MODEL_ID
        status = True

        async def generate(self, request):
            raise AssertionError("Qwen worker must use the progress-capable provider boundary")

        async def generate_with_progress(self, request, progress_callback):
            seen.append(request)
            for value in (0.2, 0.55, 0.9):
                await progress_callback(value)
            return ImageGenerationProviderResult(
                image_bytes=png(),
                mime_type="image/png",
                width=256,
                height=256,
                provider_generation_id=request.run_id,
            )

        async def cancel(self, generation_id):
            pass

    provider = Provider()
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("qwen-test-worker"),
        image_provider=provider,
        image_provider_registry=ImageProviderRegistry([provider]),
        core_store=app.state.studio.core_store,
    )
    assert await worker.run_once() == run_id
    done = await queue.get_run(scope, run_id)
    assert done.status.value == "succeeded"
    assert len(seen) == 1 and len(seen[0].input_images) == reference_count
    assert [image.asset_id for image in seen[0].input_images] == assets
    assert seen[0].generation_settings["alpha_output"] is True
    assert (seen[0].width, seen[0].height) == (256, 256)
    assert len(done.output_asset_ids) == 1
    progress_events = [
        event["payload"]["progress"]
        for event in await queue.events(scope, run_id)
        if event["event_type"] == "run.progress"
    ]
    assert progress_events == [0.2, 0.55, 0.9]
    assert done.progress == 1.0
    rows = await app.state.studio.core_store.list_gallery(scope)
    assert len(rows) == 1 and rows[0].asset_id == done.output_asset_ids[0]


@pytest.mark.asyncio
async def test_real_windows_cleanup_terminates_owned_descendant():
    import ctypes
    import os
    import sys

    from generation_studio.qwen_image21_provider import _terminate_process_tree

    if os.name != "nt":
        pytest.skip("Windows venv redirector lifecycle test")
    code = "import subprocess,sys,time; child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); print(child.pid,flush=True); time.sleep(60)"
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-u", "-c", code, stdout=asyncio.subprocess.PIPE
    )
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = None
    try:
        child_pid = int(await asyncio.wait_for(process.stdout.readline(), 10))
        handle = kernel.OpenProcess(0x00100000, False, child_pid)
        assert handle
        await asyncio.wait_for(_terminate_process_tree(process), 15)
        assert process.returncode is not None
        assert kernel.WaitForSingleObject(handle, 1000) == 0
    finally:
        if handle:
            kernel.CloseHandle(handle)
        if process.returncode is None:
            await _terminate_process_tree(process)


def test_many_references_use_conservative_offload():
    from generation_studio.qwen_image21_driver import select_offload

    assert select_offload("auto", 30 * 1024**3, 0) == "model"
    assert select_offload("auto", 30 * 1024**3, 3) == "model"
    assert select_offload("auto", 30 * 1024**3, 10) == "sequential"
    assert select_offload("auto", 10 * 1024**3, 1) == "sequential"
    assert select_offload("model", 30 * 1024**3, 10) == "model"


def test_running_status_does_not_invent_a_fake_fifty_percent():
    from apps.api.main import _progress_for_status

    assert _progress_for_status("running") == 0.0
    assert _progress_for_status("claimed") == 0.0
    assert _progress_for_status("output_pending") == 0.95


def _anyangle_config(tmp_path):
    return QwenImage21Config(
        tmp_path / "rt",
        tmp_path / "model",
        adapter_root=tmp_path / "adapter",
    )


def _write_tiny_adapter(
    config: QwenImage21Config,
    monkeypatch,
    *,
    verified=True,
    revision=None,
    filename=None,
    size=None,
    sha256=None,
    write_file=True,
    write_receipt=True,
    peft_flags=True,
):
    import generation_studio.qwen_image21_provider as module

    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    if peft_flags:
        config.runtime_root.mkdir(parents=True, exist_ok=True)
        (config.runtime_root / "runtime-receipt.json").write_text(
            json.dumps(
                {
                    "pipeline": "QwenImage21Pipeline",
                    "cuda": True,
                    "diffusers_revision": QWEN_IMAGE21_DIFFUSERS_REVISION,
                    "peft": "0.21.1",
                    "qwen_image_lora_loader_mixin": True,
                    "load_lora_weights": True,
                    "set_adapters": True,
                }
            ),
            encoding="utf-8",
        )
    adapter_size = 7 if size is None else size
    monkeypatch.setattr(module, "QWEN_IMAGE21_ANYANGLE_ADAPTER_SIZE", adapter_size)
    expected_sha = sha256 or QWEN_IMAGE21_ANYANGLE_ADAPTER_SHA256
    monkeypatch.setattr(module, "file_sha256_cached", lambda path: expected_sha)
    config.adapter_root.mkdir(parents=True, exist_ok=True)
    name = filename or QWEN_IMAGE21_ANYANGLE_ADAPTER_FILENAME
    target = config.adapter_root / name
    if write_file:
        target.write_bytes(b"adapter")
        if size is not None and size != 7:
            with target.open("r+b") as handle:
                handle.truncate(size)
        elif size is None:
            with target.open("r+b") as handle:
                handle.truncate(adapter_size)
    if write_receipt:
        (config.adapter_root / QWEN_IMAGE21_ANYANGLE_RECEIPT_NAME).write_text(
            json.dumps(
                {
                    "kind": "qwen_image21_lora",
                    "repository": QWEN_IMAGE21_ANYANGLE_ADAPTER_REPOSITORY,
                    "revision": revision or QWEN_IMAGE21_ANYANGLE_ADAPTER_REVISION,
                    "filename": name,
                    "size": adapter_size if size is None else size,
                    "sha256": expected_sha,
                    "license": "apache-2.0",
                    "verified": verified,
                }
            ),
            encoding="utf-8",
        )
    return target


def test_base_provider_child_command_has_no_adapter_args(tmp_path):
    provider = QwenImage21Provider(_anyangle_config(tmp_path), profile="base")
    assert provider.model_id == QWEN_IMAGE21_MODEL_ID
    command = provider._child_command()
    assert "--adapter-file" not in command
    assert "--adapter-name" not in command
    assert "--adapter-strength" not in command
    assert "--verbatim-prompt" not in command


def test_anyangle_provider_child_command_includes_verbatim_prompt(tmp_path):
    provider = QwenImage21Provider(_anyangle_config(tmp_path), profile="anyangle")
    command = provider._child_command()
    assert "--adapter-file" in command
    assert "--adapter-name" in command
    assert "--adapter-strength" in command
    assert "--verbatim-prompt" in command
    assert command[command.index("--adapter-name") + 1] == "anyangle"
    assert command[command.index("--adapter-strength") + 1] == "1.0"


def test_anyangle_provider_model_id_and_unknown_profile():
    provider = QwenImage21Provider(profile="anyangle")
    assert provider.model_id == QWEN_IMAGE21_ANYANGLE_MODEL_ID
    assert QwenImage21Provider.model_id == QWEN_IMAGE21_MODEL_ID
    with pytest.raises(ValueError, match="unknown qwen image21 profile"):
        QwenImage21Provider(profile="mystery")  # type: ignore[arg-type]


def test_adapter_missing_is_lora_missing_while_base_stays_ready(tmp_path, monkeypatch):
    config = _anyangle_config(tmp_path)
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    assert config.anyangle_readiness() == "lora_missing"
    assert QwenImage21Provider(config, profile="base").status is True
    assert QwenImage21Provider(config, profile="anyangle").status is False


def test_adapter_receipt_missing_is_lora_missing(tmp_path, monkeypatch):
    config = _anyangle_config(tmp_path)
    _write_tiny_adapter(config, monkeypatch, write_receipt=False)
    assert config.anyangle_readiness() == "lora_missing"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda receipt: receipt.__setitem__("revision", "deadbeef"),
        lambda receipt: receipt.__setitem__("filename", "wrong.safetensors"),
        lambda receipt: receipt.__setitem__("size", 99),
        lambda receipt: receipt.__setitem__("sha256", "0" * 64),
        lambda receipt: receipt.__setitem__("verified", False),
    ],
)
def test_adapter_receipt_mismatches_are_lora_invalid(tmp_path, monkeypatch, mutate):
    config = _anyangle_config(tmp_path)
    _write_tiny_adapter(config, monkeypatch)
    receipt_path = config.adapter_root / QWEN_IMAGE21_ANYANGLE_RECEIPT_NAME
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    mutate(receipt)
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    assert config.anyangle_readiness() == "lora_invalid"


def test_valid_adapter_receipt_makes_anyangle_ready(tmp_path, monkeypatch):
    config = _anyangle_config(tmp_path)
    _write_tiny_adapter(config, monkeypatch)
    assert config.anyangle_readiness() is None
    assert QwenImage21Provider(config, profile="anyangle").status is True


def test_base_issue_takes_priority_over_adapter(tmp_path, monkeypatch):
    config = _anyangle_config(tmp_path)
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: "connection_failed")
    assert config.anyangle_readiness() == "connection_failed"


def test_missing_peft_runtime_flags_are_lora_invalid(tmp_path, monkeypatch):
    config = _anyangle_config(tmp_path)
    _write_tiny_adapter(config, monkeypatch, peft_flags=True)
    runtime = json.loads((config.runtime_root / "runtime-receipt.json").read_text(encoding="utf-8"))
    runtime["load_lora_weights"] = False
    (config.runtime_root / "runtime-receipt.json").write_text(json.dumps(runtime), encoding="utf-8")
    assert config.anyangle_readiness() == "lora_invalid"


@pytest.mark.parametrize("peft_value", [True, False, "", None, 1])
def test_non_string_or_empty_peft_is_lora_invalid(tmp_path, monkeypatch, peft_value):
    config = _anyangle_config(tmp_path)
    _write_tiny_adapter(config, monkeypatch, peft_flags=True)
    runtime = json.loads((config.runtime_root / "runtime-receipt.json").read_text(encoding="utf-8"))
    runtime["peft"] = peft_value
    (config.runtime_root / "runtime-receipt.json").write_text(json.dumps(runtime), encoding="utf-8")
    assert config.anyangle_readiness() == "lora_invalid"


def test_sha256_cache_recomputes_only_when_mtime_or_size_changes(tmp_path, monkeypatch):
    path = tmp_path / "sample.bin"
    path.write_bytes(b"abc")
    _SHA256_CACHE.clear()
    created = {"n": 0}

    class FakeHash:
        def update(self, _data):
            return None

        def hexdigest(self):
            return "c" * 64

    def factory():
        created["n"] += 1
        return FakeHash()

    monkeypatch.setattr("generation_studio.qwen_image21_provider.hashlib.sha256", factory)
    assert file_sha256_cached(path) == "c" * 64
    assert file_sha256_cached(path) == "c" * 64
    assert created["n"] == 1
    import os

    os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 5))
    assert file_sha256_cached(path) == "c" * 64
    assert created["n"] == 2
    path.write_bytes(b"abcd")
    assert file_sha256_cached(path) == "c" * 64
    assert created["n"] == 3


def test_anyangle_validation_rejects_nonexact_contract():
    images = tuple(reference(i) for i in range(2))
    ok = qwen_image21_payload(
        ImageGenerationProviderRequest(
            prompt=QWEN_IMAGE21_ANYANGLE_PROMPT,
            input_images=images,
            generation_settings={"steps": 40, "scale": 3, "alpha_output": False},
        ),
        profile="anyangle",
    )
    assert ok["scale"] == 3.0 and len(ok["images"]) == 2
    assert set(ok) == {
        "prompt",
        "negative_prompt",
        "seed",
        "width",
        "height",
        "steps",
        "scale",
        "alpha_output",
        "images",
    }
    with pytest.raises(ImageGenerationProviderError, match="reference_limit"):
        qwen_image21_payload(
            ImageGenerationProviderRequest(
                prompt=QWEN_IMAGE21_ANYANGLE_PROMPT,
                input_images=images[:1],
                generation_settings={"scale": 3.0},
            ),
            profile="anyangle",
        )
    with pytest.raises(ImageGenerationProviderError, match="unsupported_control"):
        qwen_image21_payload(
            ImageGenerationProviderRequest(
                prompt="Change the camera angle",
                input_images=images,
                generation_settings={"scale": 3.0},
            ),
            profile="anyangle",
        )
    with pytest.raises(ImageGenerationProviderError, match="invalid_guidance"):
        qwen_image21_payload(
            ImageGenerationProviderRequest(
                prompt=QWEN_IMAGE21_ANYANGLE_PROMPT,
                input_images=images,
                generation_settings={"scale": 2.5},
            ),
            profile="anyangle",
        )
    with pytest.raises(ImageGenerationProviderError, match="invalid_steps"):
        qwen_image21_payload(
            ImageGenerationProviderRequest(
                prompt=QWEN_IMAGE21_ANYANGLE_PROMPT,
                input_images=images,
                generation_settings={"scale": 3.0, "steps": 19},
            ),
            profile="anyangle",
        )
    with pytest.raises(ImageGenerationProviderError, match="unsupported_control"):
        qwen_image21_payload(
            ImageGenerationProviderRequest(
                prompt=QWEN_IMAGE21_ANYANGLE_PROMPT,
                input_images=images,
                negative_prompt="blur",
                generation_settings={"scale": 3.0},
            ),
            profile="anyangle",
        )
    with pytest.raises(ImageGenerationProviderError, match="invalid_output"):
        qwen_image21_payload(
            ImageGenerationProviderRequest(
                prompt=QWEN_IMAGE21_ANYANGLE_PROMPT,
                input_images=images,
                generation_settings={"scale": 3.0, "alpha_output": True},
            ),
            profile="anyangle",
        )


@pytest.mark.asyncio
async def test_anyangle_child_command_uses_server_adapter_path(tmp_path, monkeypatch):
    captured = {}
    payload = (
        b"QWEN_IMAGE21_RESULT "
        + json.dumps({"ok": True, "image": base64.b64encode(png("RGB")).decode()}).encode()
        + b"\n"
    )
    process = _FakeProcess(captured, stdout=payload)

    async def spawn(*args, **kwargs):
        captured["args"] = args
        return process

    config = _anyangle_config(tmp_path)
    adapter = _write_tiny_adapter(config, monkeypatch)
    monkeypatch.setattr(QwenImage21Config, "anyangle_readiness", lambda self: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    provider = QwenImage21Provider(config, profile="anyangle")
    await provider.generate(
        ImageGenerationProviderRequest(
            prompt=QWEN_IMAGE21_ANYANGLE_PROMPT,
            width=256,
            height=256,
            input_images=tuple(reference(i) for i in range(2)),
            generation_settings={"steps": 40, "scale": 3.0, "alpha_output": False},
        )
    )
    assert "--adapter-file" in captured["args"]
    assert str(adapter.resolve()) in captured["args"]
    assert captured["args"][captured["args"].index("--adapter-name") + 1] == "anyangle"
    assert captured["args"][captured["args"].index("--adapter-strength") + 1] == "1.0"
    assert "--verbatim-prompt" in captured["args"]
    assert "adapter" not in captured["payload"]
    assert "verbatim" not in json.dumps(captured["payload"]).lower()
    dumped = json.dumps(captured["payload"])
    assert str(adapter) not in dumped
    assert str(config.adapter_root) not in dumped


def _driver_request(*, prompt=QWEN_IMAGE21_ANYANGLE_PROMPT, images=None, alpha=False):
    refs = images if images is not None else []
    return {
        "prompt": prompt,
        "negative_prompt": "",
        "seed": 1,
        "width": 256,
        "height": 256,
        "steps": 1,
        "scale": 1.0,
        "alpha_output": alpha,
        "images": refs,
    }


def _install_fake_qwen_pipeline(monkeypatch, captured):
    """GPU/ネットワーク無しで run() の pipe(prompt=...) を観測する。"""
    import sys
    import types

    import generation_studio.qwen_image21_driver as driver

    class _FakeGenerator:
        def manual_seed(self, _seed):
            return self

    class _FakeCuda:
        @staticmethod
        def is_available():
            return True

        @staticmethod
        def mem_get_info():
            return (30 * 1024**3, 30 * 1024**3)

    class _FakeTorch:
        bfloat16 = "bf16"
        cuda = _FakeCuda()

        @staticmethod
        def Generator(device="cpu"):
            return _FakeGenerator()

    class _FakePipe:
        def __init__(self):
            self.vae = types.SimpleNamespace(enable_tiling=lambda: None)

        def set_progress_bar_config(self, **_kwargs):
            return None

        def load_lora_weights(self, *args, **kwargs):
            captured["lora"] = (args, kwargs)

        def set_adapters(self, *args, **kwargs):
            captured["adapters"] = (args, kwargs)

        def enable_model_cpu_offload(self):
            captured["offload"] = "model"

        def enable_sequential_cpu_offload(self):
            captured["offload"] = "sequential"

        def __call__(self, **kwargs):
            captured["pipe_kwargs"] = kwargs
            return types.SimpleNamespace(images=[Image.new("RGBA", (256, 256), (1, 2, 3, 255))])

        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            return cls()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.QwenImage21Pipeline = _FakePipe
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    return driver


def test_run_verbatim_passes_request_prompt_unchanged(tmp_path, monkeypatch):
    captured = {}
    driver = _install_fake_qwen_pipeline(monkeypatch, captured)
    adapter = tmp_path / "QI2.1_AnyAngle.safetensors"
    adapter.write_bytes(b"x")
    refs = [
        {"mime": "image/png", "base64": base64.b64encode(png()).decode("ascii")}
        for _ in range(2)
    ]
    request = _driver_request(prompt=QWEN_IMAGE21_ANYANGLE_PROMPT, images=refs)
    data = driver.run(
        tmp_path,
        "auto",
        request,
        adapter_file=adapter,
        adapter_name="anyangle",
        adapter_strength=1.0,
        verbatim_prompt=True,
    )
    assert isinstance(data, bytes) and data[:8] == b"\x89PNG\r\n\x1a\n"
    assert captured["pipe_kwargs"]["prompt"] == QWEN_IMAGE21_ANYANGLE_PROMPT
    assert "Image 1 = condition image" not in captured["pipe_kwargs"]["prompt"]
    assert "RGBA image with transparency" not in captured["pipe_kwargs"]["prompt"]
    assert "User instruction:" not in captured["pipe_kwargs"]["prompt"]


def test_run_base_two_references_applies_numbered_prefix(tmp_path, monkeypatch):
    captured = {}
    driver = _install_fake_qwen_pipeline(monkeypatch, captured)
    refs = [
        {"mime": "image/png", "base64": base64.b64encode(png()).decode("ascii")}
        for _ in range(2)
    ]
    user_prompt = "1枚目の形を維持して2枚目の色にする"
    request = _driver_request(prompt=user_prompt, images=refs)
    driver.run(tmp_path, "auto", request, verbatim_prompt=False)
    prompt = captured["pipe_kwargs"]["prompt"]
    assert prompt != user_prompt
    assert "Image 1 = condition image 1" in prompt
    assert "Image 2 = condition image 2" in prompt
    assert "User instruction: " + user_prompt in prompt


@pytest.mark.parametrize(
    "extra",
    [
        ["--verbatim-prompt"],
        ["--adapter-name", "anyangle", "--adapter-strength", "1.0", "--verbatim-prompt"],
        ["--adapter-file"],  # filled below with path; missing name/strength/verbatim
        [
            "--adapter-file",
            "__PATH__",
            "--adapter-name",
            "anyangle",
            "--adapter-strength",
            "1.0",
        ],
        [
            "--adapter-file",
            "__PATH__",
            "--adapter-name",
            "anyangle",
            "--adapter-strength",
            "0.5",
            "--verbatim-prompt",
        ],
        [
            "--adapter-file",
            "__PATH__",
            "--adapter-name",
            "other",
            "--adapter-strength",
            "1.0",
            "--verbatim-prompt",
        ],
    ],
)
def test_driver_rejects_partial_or_invalid_adapter_verbatim_cli(
    tmp_path, monkeypatch, capsys, extra
):
    import sys

    import generation_studio.qwen_image21_driver as driver

    # 不正組合せは stdin 読取前に fail-closed する。
    adapter = tmp_path / "QI2.1_AnyAngle.safetensors"
    adapter.write_bytes(b"x")
    argv_extra = [
        str(adapter.resolve()) if token == "__PATH__" else token for token in extra
    ]
    if extra == ["--adapter-file"]:
        argv_extra = ["--adapter-file", str(adapter.resolve())]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qwen_image21_driver.py",
            "--model-root",
            str(tmp_path),
            *argv_extra,
        ],
    )
    assert driver.main() == 1
    framed = [
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("QWEN_IMAGE21_RESULT ")
    ]
    assert len(framed) == 1
    result = json.loads(framed[0].removeprefix("QWEN_IMAGE21_RESULT "))
    assert result == {"ok": False, "error": "invalid_input"}


def test_optional_anyangle_adapter_key_conversion():
    import os
    import subprocess
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    adapter_root = Path(
        os.environ.get(
            "GENERATION_STUDIO_QWEN_IMAGE21_ANYANGLE_ADAPTER_ROOT",
            str(
                Path("D:/AI/models/Hot/image/Qwen-Image-2.1/adapters/QI_2.1_AnyAngle")
                / QWEN_IMAGE21_ANYANGLE_ADAPTER_REVISION
            ),
        )
    )
    adapter_file = adapter_root / QWEN_IMAGE21_ANYANGLE_ADAPTER_FILENAME
    runtime = Path(
        os.environ.get(
            "GENERATION_STUDIO_QWEN_IMAGE21_RUNTIME",
            str(repo / ".runtime/qwen-image21"),
        )
    )
    venv_python = runtime / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not adapter_file.is_file():
        pytest.skip("AnyAngle adapter file is not installed locally")
    if not venv_python.is_file():
        pytest.skip("Qwen-Image-2.1 dedicated venv is not installed")

    # Keep conversion inside the dedicated Qwen venv.  The pytest interpreter
    # must not import diffusers; the child reports JSON counts only.
    child = r"""
import json
import sys
try:
    from safetensors import safe_open
    from diffusers.loaders.lora_conversion_utils import (
        _convert_non_diffusers_qwen_lora_to_diffusers as convert,
    )
    with safe_open(sys.argv[1], framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        state = {key: handle.get_tensor(key) for key in keys}
    converted = convert(state)
    if isinstance(converted, tuple):
        converted = converted[0]
    out = list(converted)
    print(
        json.dumps(
            {
                "raw": len(keys),
                "raw_prefix_ok": all(key.startswith("diffusion_model.") for key in keys),
                "converted": len(out),
                "transformer_ok": all(key.startswith("transformer.") for key in out),
                "lora_ok": all("lora" in key.lower() for key in out),
            }
        )
    )
except Exception:
    print(json.dumps({"raw": 0, "converted": 0, "ok": False}))
    raise SystemExit(2)
"""
    completed = subprocess.run(
        [str(venv_python), "-I", "-c", child, str(adapter_file)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, "AnyAngle adapter key conversion failed"
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    assert lines, "AnyAngle adapter key conversion produced no summary"
    summary = json.loads(lines[-1])
    assert summary["raw"] == 384
    assert summary["raw_prefix_ok"] is True
    assert summary["converted"] > 0
    assert summary["transformer_ok"] is True
    assert summary["lora_ok"] is True
    # Child stdout must stay path/exception free (counts only).
    joined = completed.stdout
    assert str(adapter_file) not in joined
    assert "Traceback" not in joined
    assert "Error" not in joined
    assert "Exception" not in joined


def _anyangle_selection_fixture():
    registry = ImageCatalogRegistry(
        qwen_image21_issue=None,
        qwen_image21_anyangle_issue=None,
    )
    resolved = registry.resolve(
        next(
            item.image_model_selection_id
            for item in registry.snapshot().selections
            if item.fixed_recipe is not None
            and item.fixed_recipe.recipe_id == QWEN_IMAGE21_ANYANGLE_RECIPE_ID
        )
    )
    return resolved.model_dump(mode="python")


def _anyangle_validate_payload(camera: str, source: str, **overrides):
    selection = _anyangle_selection_fixture()
    roles = overrides.pop("attachment_roles", {camera: "camera_guide", source: "source_image"})
    assets = overrides.pop("input_asset_ids", [camera, source])
    payload = {
        "executor_kind": "remote_image",
        "provider_id": QWEN_IMAGE21_PROVIDER_ID,
        "model_id": QWEN_IMAGE21_ANYANGLE_MODEL_ID,
        "prompt": QWEN_IMAGE21_ANYANGLE_PROMPT,
        "width": 512,
        "height": 512,
        "input_asset_ids": assets,
        "attachment_roles": roles,
        "generation_settings": {"steps": 40, "scale": QWEN_IMAGE21_ANYANGLE_SCALE, "alpha_output": False},
    }
    payload.update(overrides)
    return payload, selection


def test_canonical_api_accepts_anyangle_two_role_contract():
    from apps.api.main import (
        _canonical_fixed_recipe_input_asset_ids,
        _validate_canonical_image_run_semantics,
    )

    camera, source = "ast_camera0000001", "ast_source0000001"
    payload, selection = _anyangle_validate_payload(camera, source)
    _validate_canonical_image_run_semantics(payload, selection)
    ordered = _canonical_fixed_recipe_input_asset_ids(
        fixed_recipe=selection["fixed_recipe"],
        generic_input_asset_ids=payload["input_asset_ids"],
        attachment_roles=payload["attachment_roles"],
    )
    assert ordered == (camera, source)


def test_canonical_api_reorders_anyangle_by_role_not_browser_position():
    from apps.api.main import _canonical_fixed_recipe_input_asset_ids

    camera, source = "ast_camera0000001", "ast_source0000001"
    payload, selection = _anyangle_validate_payload(
        camera,
        source,
        input_asset_ids=[source, camera],
        attachment_roles={source: "source_image", camera: "camera_guide"},
    )
    ordered = _canonical_fixed_recipe_input_asset_ids(
        fixed_recipe=selection["fixed_recipe"],
        generic_input_asset_ids=payload["input_asset_ids"],
        attachment_roles=payload["attachment_roles"],
    )
    assert ordered == (camera, source)
    # Roles reversed relative to browser order still follow role meaning.
    payload2, selection2 = _anyangle_validate_payload(
        camera,
        source,
        input_asset_ids=[camera, source],
        attachment_roles={camera: "source_image", source: "camera_guide"},
    )
    ordered2 = _canonical_fixed_recipe_input_asset_ids(
        fixed_recipe=selection2["fixed_recipe"],
        generic_input_asset_ids=payload2["input_asset_ids"],
        attachment_roles=payload2["attachment_roles"],
    )
    assert ordered2 == (source, camera)


@pytest.mark.parametrize(
    "mutate,match",
    [
        (
            lambda p: p.update(attachment_roles={p["input_asset_ids"][0]: "source_image"}),
            "exactly|attachment_roles|role",
        ),
        (
            lambda p: p.update(
                attachment_roles={
                    p["input_asset_ids"][0]: "camera_guide",
                    p["input_asset_ids"][1]: "camera_guide",
                }
            ),
            "exactly once|role",
        ),
        (
            lambda p: p.update(attachment_roles={}),
            "attachment_roles",
        ),
        (
            lambda p: p.update(
                attachment_roles={
                    p["input_asset_ids"][0]: "camera_guide",
                    p["input_asset_ids"][1]: "mystery_role",
                }
            ),
            "role",
        ),
        (
            lambda p: p.update(
                input_asset_ids=[*p["input_asset_ids"], "ast_third00000001"],
                attachment_roles={
                    **p["attachment_roles"],
                    "ast_third00000001": "camera_guide",
                },
            ),
            "exactly 2|up to 2|role",
        ),
        (
            lambda p: p.update(
                input_asset_ids=[p["input_asset_ids"][0], p["input_asset_ids"][0]],
                attachment_roles={p["input_asset_ids"][0]: "camera_guide"},
            ),
            "exactly 2|distinct|attachment_roles",
        ),
        (
            lambda p: p.update(
                attachment_roles={
                    p["input_asset_ids"][0]: "reference",
                    p["input_asset_ids"][1]: "source_image",
                }
            ),
            "role",
        ),
    ],
)
def test_canonical_api_rejects_anyangle_role_contract_violations(mutate, match):
    from apps.api.main import _validate_canonical_image_run_semantics

    camera, source = "ast_camera0000001", "ast_source0000001"
    payload, selection = _anyangle_validate_payload(camera, source)
    mutate(payload)
    with pytest.raises(ValueError, match=match):
        _validate_canonical_image_run_semantics(payload, selection)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"prompt": "Change the camera angle"}, "unsupported"),
        ({"preset_ids": ["prs_abcdefgh"]}, "unsupported"),
        (
            {
                "prompt_fragments": [
                    {"component_id": "vpc_abcdefgh", "component_revision_id": "vpcr_abcdefgh"}
                ]
            },
            "unsupported",
        ),
        ({"negative_prompt": "blur"}, "unsupported"),
        ({"generation_settings": {"steps": 40, "scale": 2.5, "alpha_output": False}}, "guidance"),
        (
            {
                "image_semantics": {
                    "characters": [{"prompt": "hero"}],
                }
            },
            "semantics|character",
        ),
    ],
)
def test_canonical_api_rejects_anyangle_control_contract_violations(overrides, match):
    from apps.api.main import _validate_canonical_image_run_semantics

    camera, source = "ast_camera0000001", "ast_source0000001"
    payload, selection = _anyangle_validate_payload(camera, source, **overrides)
    with pytest.raises(ValueError, match=match):
        _validate_canonical_image_run_semantics(payload, selection)


@pytest.mark.asyncio
async def test_http_to_worker_anyangle_canonical_order_and_recipe_id(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
    from generation_studio.image_provider import (
        ImageGenerationProviderResult,
        ImageProviderRegistry,
    )
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.security import FakeScopeResolver
    from generation_studio.storage import CasStorage

    from apps.api.main import create_app
    from apps.worker.runner import StudioWorker, WorkerConfig

    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    monkeypatch.setattr(QwenImage21Config, "anyangle_readiness", lambda self: None)
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    queue, storage = InMemoryRunQueue(), CasStorage(tmp_path)
    registry = ImageCatalogRegistry(
        qwen_image21_issue=None,
        qwen_image21_anyangle_issue=None,
    )
    app = create_app(
        queue=queue,
        scope=scope,
        storage=storage,
        auth_resolver=FakeScopeResolver(scope),
        image_catalog=registry,
        image_generation_capabilities=({"enabled": False, "configured": False},),
    )
    client = TestClient(app)
    catalog = client.get("/api/v1/image-generation/catalog").json()
    model = next(
        item
        for item in catalog["selections"]
        if item.get("provider_family") == "qwen" and item.get("max_reference_assets") == 2
    )
    assert model["fixed_recipe"]["recipe_id"] == QWEN_IMAGE21_ANYANGLE_RECIPE_ID

    def upload(label: str, color: int) -> str:
        image = Image.open(io.BytesIO(png()))
        image.putpixel((0, 0), (color, 40, 80, 200))
        output = io.BytesIO()
        image.save(output, "PNG")
        response = client.post(
            "/api/v1/assets/upload",
            content=output.getvalue(),
            headers={"Content-Type": "image/png", "X-Asset-Label": label},
        )
        assert response.status_code == 201, response.text
        return response.json()["asset_id"]

    source = upload("source.png", 10)
    camera = upload("camera.png", 200)
    # Browser sends source first; canonical order must still be camera then source.
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": QWEN_IMAGE21_ANYANGLE_PROMPT,
            "idempotency_key": "qwen-anyangle-http-01",
            "image_model_selection_id": model["image_model_selection_id"],
            "input_asset_ids": [source, camera],
            "attachment_roles": {source: "source_image", camera: "camera_guide"},
            "generation_settings": {"width": 256, "height": 256, "steps": 40},
        },
    )
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    frozen = await queue.get_run(scope, run_id)
    assert frozen.request_json["input_asset_ids"] == [camera, source]
    assert frozen.request_json["attachment_roles"] == {
        source: "source_image",
        camera: "camera_guide",
    }
    assert frozen.request_json["image_selection"]["recipe_id"] == QWEN_IMAGE21_ANYANGLE_RECIPE_ID
    assert "fixed_recipe" not in frozen.request_json["image_selection"]
    assert frozen.request_json["generation_settings"]["scale"] == QWEN_IMAGE21_ANYANGLE_SCALE
    assert frozen.input_asset_ids == (camera, source)

    seen = []

    class Provider:
        provider_id = QWEN_IMAGE21_PROVIDER_ID
        model_id = QWEN_IMAGE21_ANYANGLE_MODEL_ID
        status = True

        async def generate(self, request):
            raise AssertionError("progress boundary required")

        async def generate_with_progress(self, request, progress_callback):
            seen.append(request)
            await progress_callback(0.5)
            return ImageGenerationProviderResult(
                image_bytes=png("RGB"),
                mime_type="image/png",
                width=256,
                height=256,
                provider_generation_id=request.run_id,
            )

        async def cancel(self, generation_id):
            pass

    provider = Provider()
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("qwen-anyangle-worker"),
        image_provider=provider,
        image_provider_registry=ImageProviderRegistry(
            [
                QwenImage21Provider(profile="base"),
                provider,
            ]
        ),
        core_store=app.state.studio.core_store,
    )
    assert await worker.run_once() == run_id
    done = await queue.get_run(scope, run_id)
    assert done.status.value == "succeeded"
    assert [image.asset_id for image in seen[0].input_images] == [camera, source]
    public = json.dumps(done.request_json)
    assert "QI2.1_AnyAngle.safetensors" not in public
    assert "D:/AI/models" not in public
    assert "fixed_recipe" not in done.request_json["image_selection"]
    # Replay must keep the same canonical order.
    assert done.request_json["input_asset_ids"] == [camera, source]


@pytest.mark.asyncio
async def test_http_anyangle_rejects_altered_scale_and_keeps_base_qwen_flexible(
    tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.security import FakeScopeResolver
    from generation_studio.storage import CasStorage

    from apps.api.main import create_app

    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    monkeypatch.setattr(QwenImage21Config, "anyangle_readiness", lambda self: None)
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    registry = ImageCatalogRegistry(
        qwen_image21_issue=None,
        qwen_image21_anyangle_issue=None,
    )
    app = create_app(
        queue=InMemoryRunQueue(),
        scope=scope,
        storage=CasStorage(tmp_path),
        auth_resolver=FakeScopeResolver(scope),
        image_catalog=registry,
        image_generation_capabilities=({"enabled": False, "configured": False},),
    )
    client = TestClient(app)
    catalog = client.get("/api/v1/image-generation/catalog").json()
    anyangle = next(
        item
        for item in catalog["selections"]
        if item.get("provider_family") == "qwen" and item.get("max_reference_assets") == 2
    )
    base = next(
        item
        for item in catalog["selections"]
        if item.get("provider_family") == "qwen" and item.get("max_reference_assets") == 10
    )

    def upload(label: str, color: int) -> str:
        image = Image.open(io.BytesIO(png()))
        image.putpixel((0, 0), (color, 90, 20, 180))
        output = io.BytesIO()
        image.save(output, "PNG")
        response = client.post(
            "/api/v1/assets/upload",
            content=output.getvalue(),
            headers={"Content-Type": "image/png", "X-Asset-Label": label},
        )
        assert response.status_code == 201, response.text
        return response.json()["asset_id"]

    camera, source = upload("cam.png", 11), upload("src.png", 220)
    bad = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": QWEN_IMAGE21_ANYANGLE_PROMPT,
            "idempotency_key": "qwen-anyangle-scale-bad",
            "image_model_selection_id": anyangle["image_model_selection_id"],
            "input_asset_ids": [camera, source],
            "attachment_roles": {camera: "camera_guide", source: "source_image"},
            "generation_settings": {"width": 256, "height": 256, "scale": 2.0, "steps": 40},
        },
    )
    assert bad.status_code == 422, bad.text

    refs = [upload(f"ref-{i}.png", 30 + i) for i in range(3)]
    ok_base = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "自由なプロンプト",
            "idempotency_key": "qwen-base-still-flexible",
            "image_model_selection_id": base["image_model_selection_id"],
            "input_asset_ids": refs,
            "attachment_roles": {asset: "reference" for asset in refs},
            "generation_settings": {
                "width": 256,
                "height": 256,
                "steps": 40,
                "scale": 1.5,
                "alpha_output": True,
            },
        },
    )
    assert ok_base.status_code == 202, ok_base.text
