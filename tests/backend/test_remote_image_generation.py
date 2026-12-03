from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from apps.api.image_generation_contracts import ImageGenerationRequest
from apps.api.main import ImageGenerationCapability, create_app
from apps.worker.runner import StudioWorker, WorkerConfig, _remote_provider_input_asset_ids
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.core import InMemoryCoreStore
from generation_studio.domain import (
    AssetMediaMismatch,
    ExecutionManifest,
    InvalidTransition,
    MembershipRole,
    RunSnapshot,
    ScopeContext,
    ScopeViolation,
    opaque_id,
)
from generation_studio.image_provider import (
    DEFAULT_IMAGE_MODEL_ID,
    DEFAULT_IMAGE_PROVIDER_ID,
    FakeImageGenerationProvider,
    IMAGE_INPUT_MAX_BYTES,
    IMAGE_INPUT_TOTAL_MAX_BYTES,
    VERCEL_IMAGE_INPUT_TOTAL_MAX_BYTES,
    IMAGE_OUTPUT_MAX_BYTES,
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    ImageInput,
    ImageGenerationProviderResult,
    VercelAiGatewayConfig,
    VercelAiGatewayImageProvider,
)
from generation_studio.preset import InMemoryPresetStore
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage


@pytest.fixture(autouse=True)
def _explicit_legacy_vercel_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the legacy adapter tests explicit while production defaults NovelAI."""

    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "vercel_ai_gateway")
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_MODEL_ID", "xai/grok-imagine-image-2.0-preview")
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_DRIVER_PATH", "packages/vercel-image-driver/dist/cli.js")
    monkeypatch.delenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", raising=False)
    monkeypatch.delenv("NOVELAI_PERSISTENT_API_TOKEN", raising=False)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


class _ResolvedPresetProjectionStore:
    """Injected preset seam exposing only the canonical resolved projection."""

    def __init__(self, resolved: object) -> None:
        self.resolved = resolved
        self.resolve_calls: list[tuple[str, ...]] = []
        self.get_calls = 0

    def resolve_stack(self, _scope: ScopeContext, preset_ids: tuple[str, ...]) -> object:
        self.resolve_calls.append(tuple(preset_ids))
        return self.resolved

    def get(self, _scope: ScopeContext, _preset_id: str) -> object:
        self.get_calls += 1
        raise AssertionError("image generation must not re-read preset layers")


class _MissingPresetLayerRevisionProjectionStore:
    """Legacy-shaped projection used to prove the API fails closed."""

    def __init__(self, preset_id: str) -> None:
        self.preset_id = preset_id
        self.get_calls = 0

    def resolve_stack(self, _scope: ScopeContext, preset_ids: tuple[str, ...]) -> object:
        assert tuple(preset_ids) == (self.preset_id,)
        return SimpleNamespace(
            prompt={"positive": "legacy projection"},
            layers=(self.preset_id,),
            checksum="a" * 64,
        )

    def get(self, _scope: ScopeContext, _preset_id: str) -> object:
        self.get_calls += 1
        return SimpleNamespace(
            revision_id="psr_missing_lineage",
            revision=1,
            checksum="b" * 64,
        )


def _remote_request(*, prompt: str = "a room", assets: tuple[str, ...] = ()) -> dict[str, object]:
    return {
        "purpose": "image_generation",
        "output_kind": "image",
        "executor_kind": "remote_image",
        "provider_id": "vercel_ai_gateway",
        "model_id": "xai/grok-imagine-image-2.0-preview",
        "prompt": prompt,
        "input_asset_ids": list(assets),
    }


def test_vercel_adapter_default_driver_path_is_cli_entrypoint() -> None:
    config = VercelAiGatewayConfig()
    assert config.driver_path == "packages/vercel-image-driver/dist/cli.js"


@pytest.mark.asyncio
async def test_built_driver_returns_safe_structured_errors_without_credentials() -> None:
    """Invoke the built CLI directly; no gateway credential is needed for validation/failure paths."""

    driver_path = Path("packages/vercel-image-driver/dist/cli.js").resolve()
    assert driver_path.is_file()
    env = os.environ.copy()
    env.pop("AI_GATEWAY_API_KEY", None)

    async def invoke(payload: dict[str, object]) -> tuple[int | None, dict[str, object]]:
        process = await asyncio.create_subprocess_exec(
            "node",
            str(driver_path),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
        )
        stdout, _ = await asyncio.wait_for(process.communicate((json.dumps(payload) + "\n").encode()), timeout=10)
        return process.returncode, json.loads(stdout.decode())

    invalid_code, invalid = await invoke({"prompt": "missing model", "images": []})
    assert invalid_code != 0
    assert invalid == {"ok": False, "error": {"code": "invalid_request", "message": "model must be an AI Gateway creator/model identifier"}}

    missing_credential_code, missing_credential = await invoke(
        {"model": "xai/grok-imagine-image-2.0-preview", "prompt": "credential-free failure", "images": [], "timeout": 1000}
    )
    assert missing_credential_code != 0
    assert missing_credential == {"ok": False, "error": {"code": "generation_failed", "message": "image generation failed"}}


def test_remote_manifest_requires_provider_model_and_forbids_workflow_refs() -> None:
    scope = _scope()
    with pytest.raises(ValueError, match="provider_id/model_id"):
        ExecutionManifest(
            run_id=opaque_id("run"),
            scope=scope,
            executor_kind="remote_image",
        )
    with pytest.raises(ValueError, match="workflow refs"):
        ExecutionManifest(
            run_id=opaque_id("run"),
            scope=scope,
            executor_kind="remote_image",
            provider_id="vercel_ai_gateway",
            model_id="xai/grok-imagine-image-2.0-preview",
            workflow_definition_id=opaque_id("wfd"),
        )


@pytest.mark.asyncio
async def test_vercel_adapter_wire_defaults_timeout_and_nested_output(tmp_path) -> None:
    """Exercise the Python↔Node JSON-lines boundary without real credentials."""

    captured = tmp_path / "wire.json"
    driver = tmp_path / "fake_driver.py"
    driver.write_text(
        "import base64, json, pathlib, sys\n"
        f"payload = json.load(sys.stdin); pathlib.Path({str(captured)!r}).write_text(json.dumps(payload), encoding='utf-8')\n"
        "print(json.dumps({'ok': True, 'image': {'base64': base64.b64encode(b'node-image').decode('ascii'), 'mime': 'image/webp'}, 'model': payload['model'], 'usage': {'totalTokens': 1}}))\n",
        encoding="utf-8",
    )
    provider = VercelAiGatewayImageProvider(
        VercelAiGatewayConfig(
            driver_path=str(driver),
            node_executable=sys.executable,
            timeout_seconds=12.5,
        )
    )
    request = ImageGenerationProviderRequest(
        prompt="a room",
        input_images=(
            ImageInput(
                asset_id=opaque_id("ast"),
                checksum="a" * 64,
                mime_type="image/png",
                data=b"input-image",
            ),
        ),
        aspect_ratio="1:1",
    )
    result = await provider.generate(request)
    wire = json.loads(captured.read_text(encoding="utf-8"))
    assert provider.provider_id == DEFAULT_IMAGE_PROVIDER_ID
    assert provider.model_id == DEFAULT_IMAGE_MODEL_ID
    assert wire["model"] == DEFAULT_IMAGE_MODEL_ID
    assert wire["timeout"] == 12_500  # config seconds -> Node milliseconds
    assert wire["images"] == [{"base64": base64.b64encode(b"input-image").decode("ascii"), "mime": "image/png"}]
    assert result.image_bytes == b"node-image"
    assert result.mime_type == "image/webp"


@pytest.mark.asyncio
async def test_vercel_adapter_cancellation_terminates_child_process(tmp_path) -> None:
    started = tmp_path / "started"
    finished = tmp_path / "finished"
    driver = tmp_path / "slow_driver.py"
    driver.write_text(
        "import pathlib, time\n"
        f"pathlib.Path({str(started)!r}).write_text('started', encoding='utf-8')\n"
        "time.sleep(30)\n"
        f"pathlib.Path({str(finished)!r}).write_text('finished', encoding='utf-8')\n",
        encoding="utf-8",
    )
    provider = VercelAiGatewayImageProvider(
        VercelAiGatewayConfig(
            driver_path=str(driver),
            node_executable=sys.executable,
            timeout_seconds=30,
        )
    )
    task = asyncio.create_task(provider.generate(ImageGenerationProviderRequest(prompt="cancel child")))
    for _ in range(20):
        if started.exists():
            break
        await asyncio.sleep(0.05)
    assert started.exists()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2)
    await asyncio.sleep(0.1)
    assert not finished.exists()


def test_provider_input_limits_match_node_protocol() -> None:
    with pytest.raises(ValueError):
        ImageInput(
            asset_id=opaque_id("ast"),
            checksum="a" * 64,
            mime_type="image/png",
            data=b"x" * (IMAGE_INPUT_MAX_BYTES + 1),
        )
    # Nine legal per-reference inputs can still exceed the aggregate limit.
    # The aggregate protocol cap is 64 MiB while each individual input is
    # capped at 8 MiB.
    per_ref = IMAGE_INPUT_TOTAL_MAX_BYTES // 9 + 1
    with pytest.raises(ValueError, match="total byte limit"):
        ImageGenerationProviderRequest(
            prompt="a room",
            input_images=tuple(
                ImageInput(
                    asset_id=opaque_id("ast"),
                    checksum="a" * 64,
                    mime_type="image/png",
                    data=b"x" * per_ref,
                )
                for _ in range(9)
            ),
        )
    with pytest.raises(ValueError):
        ImageGenerationProviderResult(image_bytes=b"x" * (IMAGE_OUTPUT_MAX_BYTES + 1), mime_type="image/png")


@pytest.mark.asyncio
async def test_vercel_adapter_keeps_legacy_16mib_reference_aggregate_cap() -> None:
    per_reference = VERCEL_IMAGE_INPUT_TOTAL_MAX_BYTES // 3 + 1
    request = ImageGenerationProviderRequest(
        prompt="legacy aggregate cap",
        input_images=tuple(
            ImageInput(
                asset_id=opaque_id("ast"),
                checksum="a" * 64,
                mime_type="image/png",
                data=b"x" * per_reference,
            )
            for _ in range(3)
        ),
    )
    total = sum(len(image.data) for image in request.input_images)
    assert total <= IMAGE_INPUT_TOTAL_MAX_BYTES
    assert total > VERCEL_IMAGE_INPUT_TOTAL_MAX_BYTES
    provider = VercelAiGatewayImageProvider()
    with pytest.raises(ImageGenerationProviderError, match="total byte limit"):
        await provider.generate(request)


def test_aspect_ratio_rejects_zero_dimensions_across_boundaries() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope)))
    for index, invalid in enumerate(("0:0", "0:1", "1:0")):
        response = client.post(
            "/api/v1/image-generations",
            json={
                "prompt": "aspect boundary",
                "input_asset_ids": [],
                "aspect_ratio": invalid,
                "idempotency_key": f"aspect-boundary-{index}",
            },
        )
        assert response.status_code == 422
        with pytest.raises(ValueError):
            ImageGenerationProviderRequest(prompt="aspect boundary", aspect_ratio=invalid)
        with pytest.raises(ValueError):
            RunSnapshot(
                principal_id=scope.principal_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                idempotency_key=f"aspect-domain-{index}",
                request_digest="a" * 64,
                aspect_ratio=invalid,
            )
        with pytest.raises(ValueError):
            ImageGenerationCapability(
                capability_id="igcap_aspect_boundary",
                label="Aspect boundary",
                enabled=True,
                configured=True,
                verification="configured",
                aspect_ratios=(invalid,),
            )
    assert ImageGenerationProviderRequest(prompt="aspect valid", aspect_ratio="1:1").aspect_ratio == "1:1"
    assert RunSnapshot(
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        idempotency_key="aspect-domain-valid",
        request_digest="b" * 64,
        aspect_ratio="1:1",
    ).aspect_ratio == "1:1"


@pytest.mark.asyncio
async def test_remote_worker_caps_alternate_provider_output(tmp_path) -> None:
    @dataclass
    class OversizedProvider:
        provider_id: str = "vercel_ai_gateway"
        model_id: str = "xai/grok-imagine-image-2.0-preview"

        async def generate(self, request: ImageGenerationProviderRequest):
            del request
            # Deliberately bypass the typed result model to exercise the
            # worker boundary as an untrusted provider implementation.
            return type(
                "UnsafeResult",
                (),
                {
                    "image_bytes": b"x" * (IMAGE_OUTPUT_MAX_BYTES + 1),
                    "mime_type": "image/png",
                    "width": None,
                    "height": None,
                    "provider_generation_id": None,
                },
            )()

        async def cancel(self, generation_id: str | None) -> None:
            del generation_id

    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope, _remote_request(), idempotency_key="remote-output-cap-01")
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("worker-output-cap"),
        image_provider=OversizedProvider(),
    )
    await worker.run_once()
    run = await queue.get_run(scope, created.run.run_id)
    assert run.status.value == "quarantined"


def test_image_generation_api_is_server_owned_and_idempotent() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope)))
    capabilities = client.get("/api/v1/image-generation/capabilities")
    assert capabilities.status_code == 200
    assert capabilities.json()["capabilities"][0]["configured"] is True

    payload = {"prompt": "a room", "input_asset_ids": [], "aspect_ratio": "1:1", "generation_settings": {"auto_mosaic_enabled": True}, "idempotency_key": "remote-image-01"}
    first = client.post("/api/v1/image-generations", json=payload)
    assert first.status_code == 202
    first_body = first.json()
    assert first_body["executor_kind"] == "remote_image"
    assert first_body["purpose"] == "image_generation"
    assert first_body["input_asset_ids"] == []
    legacy_run = queue._runs[first_body["run_id"]]
    assert legacy_run.request_json["auto_mosaic_enabled"] is True
    assert "auto_mosaic_enabled" not in legacy_run.request_json.get("generation_settings", {})
    assert "width" not in legacy_run.request_json
    assert "height" not in legacy_run.request_json
    assert "size_preset_id" not in legacy_run.request_json
    second = client.post("/api/v1/image-generations", json=payload)
    assert second.status_code == 202
    assert second.json()["run_id"] == first_body["run_id"]
    conflict = client.post("/api/v1/image-generations", json={**payload, "prompt": "different"})
    assert conflict.status_code == 409
    # Provider/model are server-owned and rejected even when the value looks safe.
    extra = client.post("/api/v1/image-generations", json={**payload, "provider_id": "vercel_ai_gateway"})
    assert extra.status_code == 422
    too_many = client.post(
        "/api/v1/image-generations",
        json={**payload, "idempotency_key": "remote-image-02", "input_asset_ids": [opaque_id("ast")] * 4},
    )
    assert too_many.status_code == 422
    too_long = client.post(
        "/api/v1/image-generations",
        json={**payload, "idempotency_key": "remote-image-03", "prompt": "x" * 32_001},
    )
    assert too_long.status_code == 422


def test_image_generation_request_prompt_source_contract() -> None:
    manual = ImageGenerationRequest(
        prompt="manual subject",
        idempotency_key="prompt-source-manual",
    )
    assert manual.prompt == "manual subject"
    assert manual.preset_ids == ()
    assert manual.prompt_fragments == ()

    preset_only = ImageGenerationRequest(
        prompt="",
        preset_ids=("pst_abcdefgh",),
        idempotency_key="prompt-source-preset",
    )
    assert preset_only.prompt == ""
    assert preset_only.preset_ids == ("pst_abcdefgh",)

    fragment_only = ImageGenerationRequest(
        prompt="",
        prompt_fragments=(
            {
                "component_id": "vpc_fragment01",
                "component_revision_id": "vpcr_fragment01",
            },
        ),
        idempotency_key="prompt-source-fragment",
    )
    assert fragment_only.prompt == ""
    assert len(fragment_only.prompt_fragments) == 1

    # The legacy/manual contract remains strict: whitespace or empty text
    # without another server-resolved prompt source is invalid.
    for prompt in ("", " "):
        with pytest.raises(
            ValidationError,
            match="image generation requires prompt text",
        ):
            ImageGenerationRequest(
                prompt=prompt,
                idempotency_key="prompt-source-empty",
            )


def test_image_generation_api_merges_preset_positive_before_manual_and_allows_preset_only() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    source_store = InMemoryPresetStore()
    saved = source_store.create(
        scope,
        {
            "name": "Portrait base",
            "prompt": {
                "positive": "preset portrait",
                "negative": "preset negative",
            },
        },
    )
    resolved = source_store.resolve_stack(scope, [saved.preset_id])
    preset_store = _ResolvedPresetProjectionStore(resolved)
    client = TestClient(
        create_app(
            queue=queue,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            preset_store=preset_store,
        )
    )

    layered = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "manual subject",
            "input_asset_ids": [],
            "preset_ids": [saved.preset_id],
            "idempotency_key": "remote-preset-positive-01",
        },
    )
    assert layered.status_code == 202, layered.text
    layered_run = queue._runs[layered.json()["run_id"]]
    assert layered_run.request_json["prompt"] == "preset portrait, manual subject"
    assert layered_run.request_json["preset_ids"] == [saved.preset_id]
    assert layered_run.request_json["preset_lineage"]["preset_ids"] == [saved.preset_id]

    preset_only = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "",
            "input_asset_ids": [],
            "preset_ids": [saved.preset_id],
            "idempotency_key": "remote-preset-positive-02",
        },
    )
    assert preset_only.status_code == 202, preset_only.text
    preset_only_run = queue._runs[preset_only.json()["run_id"]]
    assert preset_only_run.request_json["prompt"] == "preset portrait"
    assert preset_only_run.request_json["preset_ids"] == [saved.preset_id]
    assert preset_only_run.request_json["preset_lineage"]["layer_revisions"] == [
        item.model_dump(mode="json") for item in resolved.layer_revisions
    ]
    assert preset_store.get_calls == 0
    assert preset_store.resolve_calls == [(saved.preset_id,), (saved.preset_id,)]

    no_source = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "",
            "input_asset_ids": [],
            "idempotency_key": "remote-preset-positive-03",
        },
    )
    assert no_source.status_code == 422


def test_external_preset_generation_pins_revision_and_replays_after_preset_update() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    preset_store = InMemoryPresetStore()
    adapter = FakeComfyAdapter(checkpoint_names=("test-model.safetensors",))
    client = TestClient(create_app(
        queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope),
        preset_store=preset_store, adapter=adapter,
    ))
    selection = next(item for item in client.get("/api/v1/image-generation/catalog").json()["selections"]
                     if item["executor_kind"] == "comfy")
    first_revision = preset_store.create(
        scope,
        {
            "name": "Aoi portrait",
            "description": "safe external catalog item",
            "prompt": {"positive": "preset portrait", "negative": "low quality"},
            "model_family": "image",
            "model_id": selection["image_model_selection_id"],
            "generation_settings": {"steps": 2, "width": 512, "height": 512, "seed": 42},
        },
    )

    catalog = client.get("/api/v1/external/presets")
    assert catalog.status_code == 200, catalog.text
    item = catalog.json()["items"][0]
    assert item["preset_id"] == first_revision.preset_id
    assert item["current_revision_id"] == first_revision.revision_id
    assert "prompt" not in item
    assert "generation_settings" not in item
    assert "model_id" not in item

    payload = {
        "preset": {"preset_id": first_revision.preset_id, "revision_policy": "latest_at_submission"},
        "prompt_overlay": {"positive": "silver hair", "negative_additions": "text"},
        "provenance": {
            "origin_system": "aoi_talk",
            "automation_run_id": "auto-run-01",
            "candidate_id": "candidate-01",
            "correlation_id": "trace-01",
        },
        "idempotency_key": "aoi:auto:run-01:candidate-01:image:1",
    }
    submitted = client.post("/api/v1/external/image-generations", json=payload)
    assert submitted.status_code == 202, submitted.text
    receipt = submitted.json()
    assert receipt["preset_revision_id"] == first_revision.revision_id
    run_id = receipt["run_id"]
    run = queue._runs[run_id]
    assert run.request_json["external_provenance"]["origin_system"] == "aoi_talk"
    assert run.request_json["external_submission"]["preset_pin"]["revision_id"] == first_revision.revision_id
    assert run.request_json["prompt"] == "preset portrait, silver hair"
    assert run.executor_kind == "comfy"
    assert run.request_json["image_model_selection_id"] == selection["image_model_selection_id"]
    assert run.request_json["generation_settings"]["negative_prompt"] == "low quality, text"
    assert run.request_json["generation_settings"]["width"] == 512
    assert run.request_json["generation_settings"]["height"] == 512
    assert run.request_json["generation_settings"]["steps"] == 2
    assert run.request_json["seed"] == 42
    status = client.get(f"/api/v1/external/image-generations/{run_id}")
    assert status.status_code == 200, status.text
    status_body = status.json()
    assert status_body["run_id"] == run_id
    assert status_body["preset_revision_id"] == first_revision.revision_id
    assert status_body["output_asset_ids"] == []
    assert status_body["output_version_ids"] == []

    second_revision = preset_store.patch(
        scope, first_revision.preset_id, {"prompt": {"positive": "new preset portrait"}, "generation_settings": {"steps": 3}}, expected_revision=1
    )
    replay = client.post("/api/v1/external/image-generations", json=payload)
    assert replay.status_code == 202, replay.text
    assert replay.json()["run_id"] == run_id
    assert replay.json()["preset_revision_id"] == first_revision.revision_id

    fresh = client.post(
        "/api/v1/external/image-generations",
        json={**payload, "idempotency_key": "aoi:auto:run-02:candidate-01:image:1"},
    )
    assert fresh.status_code == 202, fresh.text
    assert fresh.json()["preset_revision_id"] == second_revision.revision_id
    assert queue._runs[fresh.json()["run_id"]].request_json["generation_settings"]["steps"] == 3

    conflict = client.post(
        "/api/v1/external/image-generations",
        json={**payload, "prompt_overlay": {"positive": "different"}},
    )
    assert conflict.status_code == 409

    pinned = client.post(
        "/api/v1/external/image-generations",
        json={
            **payload,
            "preset": {
                "preset_id": first_revision.preset_id,
                "revision_policy": "pinned",
                "preset_revision_id": first_revision.revision_id,
            },
            "idempotency_key": "aoi:auto:run-03:candidate-01:image:1",
        },
    )
    assert pinned.status_code == 202, pinned.text
    assert pinned.json()["preset_revision_id"] == first_revision.revision_id
    assert queue._runs[pinned.json()["run_id"]].request_json["generation_settings"]["steps"] == 2
    assert len(queue._runs) == 3


def test_image_generation_fails_closed_without_atomic_preset_layer_revisions() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    preset_store = _MissingPresetLayerRevisionProjectionStore("pst_missing_lineage")
    client = TestClient(
        create_app(
            queue=queue,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            preset_store=preset_store,
        )
    )

    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "",
            "input_asset_ids": [],
            "preset_ids": [preset_store.preset_id],
            "idempotency_key": "remote-preset-missing-lineage-01",
        },
    )

    assert response.status_code == 503
    assert preset_store.get_calls == 0
    assert queue._runs == {}


@pytest.mark.asyncio
async def test_remote_worker_ingests_cas_image_with_zero_to_three_refs(tmp_path) -> None:
    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)
    source = storage.ingest(b"input-image", mime_type="image/png")
    await queue.create_asset(
        scope,
        {
            "asset_id": source.asset_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": source.checksum,
            "mime_type": source.mime_type,
            "byte_size": source.byte_size,
            "storage_key": source.storage_key,
            "state": "ready",
        },
    )
    created = await queue.create_run(scope, _remote_request(assets=(source.asset_id,)), idempotency_key="remote-worker-01")

    class SizedProvider(FakeImageGenerationProvider):
        async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
            result = await super().generate(request)
            return result.model_copy(update={"width": 123, "height": 77})

    provider = SizedProvider(output=b"generated-image")
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        worker_scope,
        WorkerConfig("worker-remote"),
        image_provider=provider,
    )
    assert await worker.run_once() == created.run.run_id
    done = await queue.get_run(scope, created.run.run_id)
    assert done.status.value == "succeeded"
    assert len(done.output_asset_ids) == 1
    assert provider.requests[0].input_images[0].data == b"input-image"
    output_asset_id = done.output_asset_ids[0]
    cas_asset = next(asset for asset in queue._assets.values() if asset.asset_id == output_asset_id)
    assert (cas_asset.width, cas_asset.height) == (123, 77)


@pytest.mark.asyncio
async def test_novelai_worker_keeps_lineage_union_but_sends_only_precise_reference_subset(tmp_path) -> None:
    """Creation/Assistant lineage must not become paid Precise References."""

    @dataclass
    class CapturingNovelAIProvider:
        provider_id: str = "novelai"
        model_id: str = "novelai-diffusion-v4.5-full"
        api_model_id: str = "nai-diffusion-4-5-full"

        def __post_init__(self) -> None:
            self.requests: list[ImageGenerationProviderRequest] = []

        async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
            self.requests.append(request)
            return ImageGenerationProviderResult(image_bytes=b"generated-image", mime_type="image/png")

        async def cancel(self, generation_id: str | None) -> None:
            del generation_id

    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)
    generic_ids = (opaque_id("ast"), opaque_id("ast"))
    lineage_id = opaque_id("ast")
    all_ids = (*generic_ids, lineage_id)
    for index, asset_id in enumerate(all_ids):
        source = storage.ingest(f"input-image-{index}".encode(), mime_type="image/png")
        await queue.create_asset(
            scope,
            {
                "asset_id": asset_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "checksum": source.checksum,
                "mime_type": source.mime_type,
                "byte_size": source.byte_size,
                "storage_key": source.storage_key,
                "state": "ready",
            },
        )
    created = await queue.create_run(
        scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "remote_image",
            "provider_id": "novelai",
            "model_id": "novelai-diffusion-v4.5-full",
            "novelai_api_model_id": "nai-diffusion-4-5-full",
            "prompt": "precise references with pinned lineage",
            "input_asset_ids": list(all_ids),
            "_novelai_precise_reference_asset_ids": list(generic_ids),
            "size_preset_id": "normal_square",
            "width": 1024,
            "height": 1024,
            "accept_metered_generation": True,
        },
        idempotency_key="novelai-worker-subset-01",
    )
    provider = CapturingNovelAIProvider()
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        worker_scope,
        WorkerConfig("worker-novelai-subset"),
        image_provider=provider,
    )

    manifest = worker._manifest(created.run)
    assert manifest.input_asset_ids == all_ids
    assert await worker.run_once() == created.run.run_id
    done = await queue.get_run(scope, created.run.run_id)
    assert done.status.value == "succeeded"
    assert done.input_asset_ids == all_ids
    assert [item.asset_id for item in provider.requests[0].input_images] == list(generic_ids)


def test_novelai_worker_typed_semantics_filter_nonsemantic_lineage() -> None:
    typed_id = opaque_id("ast")
    lineage_id = opaque_id("ast")
    run = SimpleNamespace(input_asset_ids=(typed_id, lineage_id))
    manifest = SimpleNamespace(
        provider_id="novelai",
        model_id="novelai-diffusion-v4.5-full",
        novelai_api_model_id="nai-diffusion-4-5-full",
    )
    semantic_request = {
        "image_semantics": {
            "image_to_image": {"asset_id": typed_id},
        },
        "creation_artifact_pin": {},
    }
    assert _remote_provider_input_asset_ids(
        manifest=manifest,
        run=run,
        request_json=semantic_request,
    ) == (typed_id,)
    marked_request = {
        **semantic_request,
        "_novelai_precise_reference_asset_ids": [],
    }
    assert _remote_provider_input_asset_ids(
        manifest=manifest,
        run=run,
        request_json=marked_request,
    ) == (typed_id,)


@pytest.mark.asyncio
async def test_remote_api_worker_binds_shared_gallery_once(tmp_path) -> None:
    """The semantic API, worker output, and Core gallery share one lineage."""

    scope = _scope()
    queue = InMemoryRunQueue()
    app = create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope))
    client = TestClient(app)
    response = client.post(
        "/api/v1/image-generations",
        json={"prompt": "gallery image", "input_asset_ids": [], "generation_settings": {"auto_mosaic_enabled": False}, "idempotency_key": "remote-gallery-01"},
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    assert queue._runs[run_id].request_json["auto_mosaic_enabled"] is False
    provider = FakeImageGenerationProvider(output=b"gallery-image")
    storage = CasStorage(tmp_path)
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        worker_scope,
        WorkerConfig("worker-gallery"),
        image_provider=provider,
        core_store=app.state.studio.core_store,
    )
    assert await worker.run_once() == run_id
    assert "auto_mosaic_enabled" not in provider.requests[0].generation_settings
    done = await queue.get_run(scope, run_id)
    rows = await app.state.studio.core_store.list_gallery(scope)
    assert len(rows) == 1
    assert rows[0].run_id == run_id
    assert rows[0].asset_id == done.output_asset_ids[0]
    assert rows[0].output_version_id == done.output_version_id
    # A second worker tick cannot create a duplicate binding.
    assert await worker.run_once() is None
    assert len(await app.state.studio.core_store.list_gallery(scope)) == 1


@pytest.mark.asyncio
async def test_remote_generation_renews_lease_beyond_lease_duration(tmp_path) -> None:
    """A slow provider remains fenced to its claimant until it completes."""

    @dataclass
    class SlowProvider:
        provider_id: str = "vercel_ai_gateway"
        model_id: str = "xai/grok-imagine-image-2.0-preview"

        def __post_init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
            del request
            self.started.set()
            await self.release.wait()
            return ImageGenerationProviderResult(image_bytes=b"slow-image", mime_type="image/png", provider_generation_id="slow-1")

        async def cancel(self, generation_id: str | None) -> None:
            del generation_id

    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(scope, _remote_request(), idempotency_key="remote-slow-lease-01")
    provider = SlowProvider()
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        worker_scope,
        WorkerConfig("worker-slow-lease"),
        image_provider=provider,
    )
    task = asyncio.create_task(worker.run_once())
    await asyncio.wait_for(provider.started.wait(), timeout=2)
    await asyncio.sleep(1.25)  # longer than the one-second lease
    assert await worker.recover() == []
    provider.release.set()
    assert await asyncio.wait_for(task, timeout=2) == created.run.run_id
    assert (await queue.get_run(scope, created.run.run_id)).status.value == "succeeded"


@pytest.mark.asyncio
async def test_remote_running_recovery_quarantines_without_implicit_requeue() -> None:
    """An expired remote lease must not issue a second external POST."""

    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(
        scope,
        {
            **_remote_request(),
            "provider_id": "novelai",
            "model_id": "novelai-diffusion-v4.5-full",
            "novelai_api_model_id": "nai-diffusion-4-5-full",
            "size_preset_id": "normal_square",
            "width": 1024,
            "height": 1024,
            "accept_metered_generation": False,
        },
        idempotency_key="remote-recovery-uncertain-01",
    )
    lease = await queue.claim_next(worker_scope, "worker-crashed")
    assert lease is not None
    await queue.start(worker_scope, lease)
    queue._runs[created.run.run_id].lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)

    assert await queue.recover_expired() == [created.run.run_id]
    recovered = await queue.get_run(scope, created.run.run_id)
    assert recovered.status.value == "quarantined"
    assert recovered.quarantine_reason == "remote_generation_uncertain"
    assert await queue.claim_next(worker_scope, "worker-restarted") is None
    events = await queue.events(scope, created.run.run_id)
    assert any(event["event_type"] == "run.quarantined" and event["payload"].get("reason") == "remote_generation_uncertain" for event in events)


@pytest.mark.asyncio
async def test_novelai_external_model_pin_mismatch_quarantines_before_provider(tmp_path) -> None:
    @dataclass
    class DriftedNovelAIProvider:
        provider_id: str = "novelai"
        model_id: str = "novelai-diffusion-v4.5-full"
        api_model_id: str = "model-b"

        def __post_init__(self) -> None:
            self.calls = 0

        async def generate(self, request: ImageGenerationProviderRequest):
            del request
            self.calls += 1
            raise AssertionError("provider must not be called after external model drift")

        async def cancel(self, generation_id: str | None) -> None:
            del generation_id

    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        {
            **_remote_request(),
            "provider_id": "novelai",
            "model_id": "novelai-diffusion-v4.5-full",
            "novelai_api_model_id": "model-a",
            "size_preset_id": "normal_square",
            "width": 1024,
            "height": 1024,
            "accept_metered_generation": False,
        },
        idempotency_key="novelai-model-drift-01",
    )
    provider = DriftedNovelAIProvider()
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("worker-model-drift"),
        image_provider=provider,
    )
    await worker.run_once()
    run = await queue.get_run(scope, created.run.run_id)
    assert run.status.value == "quarantined"
    assert run.quarantine_reason == "remote_provider_config_mismatch"
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_metered_novelai_retry_requires_new_explicit_submit() -> None:
    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        {
            **_remote_request(),
            "provider_id": "novelai",
            "model_id": "novelai-diffusion-v4.5-full",
            "novelai_api_model_id": "nai-diffusion-4-5-full",
            "size_preset_id": "custom",
            "width": 960,
            "height": 960,
            "accept_metered_generation": True,
        },
        idempotency_key="novelai-metered-retry-01",
    )
    lease = await queue.claim_next(worker_scope, "worker-metered")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.fail(worker_scope, lease, "remote_generation_uncertain", quarantine=True)
    with pytest.raises(InvalidTransition, match="explicit new submit"):
        await queue.retry(scope, created.run.run_id)
    assert (await queue.get_run(scope, created.run.run_id)).status.value == "quarantined"


@pytest.mark.asyncio
async def test_remote_generation_cancellation_during_await_cleans_provider_task(tmp_path) -> None:
    @dataclass
    class CancellableProvider:
        provider_id: str = "vercel_ai_gateway"
        model_id: str = "xai/grok-imagine-image-2.0-preview"

        def __post_init__(self) -> None:
            self.started = asyncio.Event()
            self.cancelled: list[str | None] = []

        async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
            del request
            self.started.set()
            await asyncio.Event().wait()
            raise AssertionError("unreachable")

        async def cancel(self, generation_id: str | None) -> None:
            self.cancelled.append(generation_id)

    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(scope, _remote_request(), idempotency_key="remote-cancel-await-01")
    provider = CancellableProvider()
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        worker_scope,
        WorkerConfig("worker-cancel-await"),
        image_provider=provider,
    )
    task = asyncio.create_task(worker.run_once())
    await asyncio.wait_for(provider.started.wait(), timeout=2)
    await queue.cancel(scope, created.run.run_id)
    assert await asyncio.wait_for(task, timeout=2) == created.run.run_id
    assert (await queue.get_run(scope, created.run.run_id)).status.value == "cancelled"
    assert provider.cancelled == [None]


@pytest.mark.asyncio
async def test_api_multiline_prompt_reaches_fake_remote_worker(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    client = TestClient(create_app(queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope)))
    prompt = "A quiet room\nwith a second paragraph\tand a tab."
    response = client.post(
        "/api/v1/image-generations",
        json={"prompt": prompt, "input_asset_ids": [], "idempotency_key": "remote-multiline-01"},
    )
    assert response.status_code == 202
    run_id = response.json()["run_id"]
    provider = FakeImageGenerationProvider(output=b"multiline-image")
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("worker-multiline"),
        image_provider=provider,
    )
    assert await worker.run_once() == run_id
    done = await queue.get_run(scope, run_id)
    assert done.status.value == "succeeded"
    assert provider.requests[0].prompt == prompt


@pytest.mark.asyncio
async def test_remote_worker_failure_and_cancel_use_common_lifecycle(tmp_path) -> None:
    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)

    class FailingProvider(FakeImageGenerationProvider):
        async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
            del request
            raise ImageGenerationProviderError("provider unavailable")

    failed = await queue.create_run(scope, _remote_request(), idempotency_key="remote-failure-01")
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        worker_scope,
        WorkerConfig("worker-failure"),
        image_provider=FailingProvider(),
    )
    await worker.run_once()
    assert (await queue.get_run(scope, failed.run.run_id)).status.value == "failed"

    @dataclass
    class BlockingProvider:
        provider_id: str = "vercel_ai_gateway"
        model_id: str = "xai/grok-imagine-image-2.0-preview"

        def __post_init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()
            self.cancelled: list[str | None] = []

        async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
            del request
            self.started.set()
            await self.release.wait()
            return ImageGenerationProviderResult(image_bytes=b"late-image", mime_type="image/png", provider_generation_id="gen-1")

        async def cancel(self, generation_id: str | None) -> None:
            self.cancelled.append(generation_id)

    blocking = BlockingProvider()
    cancelled = await queue.create_run(scope, _remote_request(), idempotency_key="remote-cancel-01")
    cancel_worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        worker_scope,
        WorkerConfig("worker-cancel"),
        image_provider=blocking,
    )
    task = asyncio.create_task(cancel_worker.run_once())
    await asyncio.wait_for(blocking.started.wait(), timeout=2)
    await queue.cancel(scope, cancelled.run.run_id)
    blocking.release.set()
    await asyncio.wait_for(task, timeout=2)
    final = await queue.get_run(scope, cancelled.run.run_id)
    assert final.status.value == "cancelled"
    assert blocking.cancelled == ["gen-1"]


@pytest.mark.asyncio
async def test_remote_input_scope_and_mime_checks_are_fail_closed(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    other = scope.model_copy(update={"project_id": opaque_id("prj")})
    asset_id = opaque_id("ast")
    import hashlib

    metadata = {
        "asset_id": asset_id,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": hashlib.sha256(b"not-an-image").hexdigest(),
        "mime_type": "text/plain",
        "byte_size": 12,
        "storage_key": "sha256/not-an-image",
        "state": "ready",
    }
    await queue.create_asset(scope, metadata)
    with pytest.raises(AssetMediaMismatch, match="ready image"):
        await queue.resolve_asset_metadata(scope, asset_id)
    with pytest.raises(ScopeViolation):
        await queue.resolve_asset_metadata(other, asset_id)



@pytest.mark.parametrize("revision_policy", ["latest_at_submission", "pinned"])
@pytest.mark.parametrize(
    "model_kind,settings,expected_status",
    [
        ("missing", {}, 409),
        ("malformed", {}, 422),
        ("unknown", {}, 422),
        ("local", {"steps": 0}, 422),
        ("local", {"steps": True}, 422),
        ("local", {"steps": "2"}, 422),
        ("local", {"width": 513}, 422),
        ("local", {"height": 8192}, 422),
        ("local", {"cfg": -1}, 422),
        ("local", {"cfg": 10**400}, 422),
        ("local", {"sampler_id": "sampler_unknown"}, 422),
        ("local", {"unknown_control": 1}, 422),
        ("local", {"accept_metered_generation": True}, 422),
        ("local", {"size_preset_id": "custom"}, 422),
    ],
)
def test_external_preset_invalid_execution_never_enqueues(
    monkeypatch, revision_policy, model_kind, settings, expected_status,
) -> None:
    # 有効な有料既定値があっても、外部Presetはそこへfallbackしない。
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "test-only-not-a-real-token")
    scope = _scope()
    queue = InMemoryRunQueue()
    store = InMemoryPresetStore()
    client = TestClient(create_app(
        queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope), preset_store=store,
        adapter=FakeComfyAdapter(checkpoint_names=("test-model.safetensors",)),
    ))
    local = next(item for item in client.get("/api/v1/image-generation/catalog").json()["selections"]
                 if item["executor_kind"] == "comfy")
    model = {"missing": None, "malformed": "not-an-opaque-model", "unknown": "ims_does_not_exist",
             "local": local["image_model_selection_id"]}[model_kind]
    revision = store.create(scope, {
        "name": "Invalid external execution", "prompt": "test portrait",
        "model_id": model, "generation_settings": settings,
    })
    reference = {"preset_id": revision.preset_id, "revision_policy": revision_policy}
    if revision_policy == "pinned":
        reference["preset_revision_id"] = revision.revision_id
    result = client.post("/api/v1/external/image-generations", json={
        "preset": reference, "provenance": {"origin_system": "aoi_talk"},
        "idempotency_key": "external-invalid-execution-01",
    })
    assert result.status_code == expected_status, result.text
    assert not queue._runs


@pytest.mark.parametrize("revision_policy", ["latest_at_submission", "pinned"])
@pytest.mark.parametrize("identity_field", ["image_model_selection_id", "model_id"])
def test_external_local_preset_does_not_use_configured_cloud_default(
    monkeypatch, revision_policy, identity_field,
) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "test-only-not-a-real-token")
    scope = _scope()
    queue = InMemoryRunQueue()
    store = InMemoryPresetStore()
    app = create_app(
        queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope), preset_store=store,
        adapter=FakeComfyAdapter(checkpoint_names=("test-model.safetensors",)),
    )
    client = TestClient(app)
    local = next(item for item in client.get("/api/v1/image-generation/catalog").json()["selections"]
                 if item["executor_kind"] == "comfy")
    settings = {"width": 512, "height": 512, "steps": 2, "cfg": 1.5, "seed": 9}
    revision = store.create(scope, {
        "name": "Pinned local model", "prompt": "test portrait",
        "model_id": local[identity_field], "generation_settings": settings,
    })
    reference = {"preset_id": revision.preset_id, "revision_policy": revision_policy}
    if revision_policy == "pinned":
        reference["preset_revision_id"] = revision.revision_id
    payload = {"preset": reference, "provenance": {"origin_system": "aoi_talk"},
               "idempotency_key": "external-local-execution-01"}
    result = client.post("/api/v1/external/image-generations", json=payload)
    assert result.status_code == 202, result.text
    run = queue._runs[result.json()["run_id"]]
    assert run.executor_kind == "comfy"
    assert run.request_json["image_model_selection_id"] == local["image_model_selection_id"]
    assert not run.request_json.get("provider_id")
    for name, value in settings.items():
        assert run.request_json["generation_settings"][name] == value
    assert run.request_json["seed"] == 9
    assert run.request_json["external_submission"]["preset_pin"]["revision_id"] == revision.revision_id
    # 成功済みのキーは後続Presetが無効でも元のreceiptを返す。
    store.patch(scope, revision.preset_id, {"model_id": "ims_does_not_exist"}, expected_revision=1)
    replay = client.post("/api/v1/external/image-generations", json=payload)
    assert replay.status_code == 202, replay.text
    assert replay.json()["run_id"] == result.json()["run_id"]
    assert len(queue._runs) == 1
    assert os.environ["GENERATION_STUDIO_IMAGE_PROVIDER_ID"] == "novelai"


@pytest.mark.parametrize("dimensions", [{"width": 512, "height": 512}, {"width": 2048, "height": 2048}])
def test_external_novelai_preset_dimensions_fail_closed_without_size_consent(monkeypatch, dimensions) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "test-only-not-a-real-token")
    scope = _scope()
    queue = InMemoryRunQueue()
    store = InMemoryPresetStore()
    client = TestClient(create_app(
        queue=queue, scope=scope, auth_resolver=FakeScopeResolver(scope), preset_store=store,
    ))
    catalog = client.get("/api/v1/image-generation/catalog").json()
    novelai = next(item for item in catalog["selections"]
                   if item.get("provider_family") == "novelai")
    revision = store.create(scope, {
        "name": "Explicit remote dimensions", "prompt": "test portrait",
        "model_id": novelai["image_model_selection_id"], "generation_settings": dimensions,
    })
    result = client.post("/api/v1/external/image-generations", json={
        "preset": {"preset_id": revision.preset_id},
        "provenance": {"origin_system": "aoi_talk"}, "idempotency_key": "external-remote-size-01",
    })
    assert result.status_code == 422, result.text
    assert not queue._runs
