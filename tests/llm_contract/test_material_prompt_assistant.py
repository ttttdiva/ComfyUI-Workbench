from __future__ import annotations

import asyncio
import base64
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    FakeLLMProvider,
    InMemoryPromptStore,
    MaterialBinding,
    OpenAICompatibleProvider,
    PromptAssetLoader,
    PromptCompiler,
    PromptOutput,
    PromptRequest,
    ProviderRegistry,
)
from generation_studio.openai_provider import OpenAIResponsesProvider
from generation_studio.storage import CasStorage
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore
from pydantic import ValidationError

from apps.api.main import create_app

SCOPE = ScopeContext(
    principal_id="prn_material_prompt",
    session_id="ses_material_prompt",
    workspace_id="wsp_material_prompt",
    project_id="prj_material_prompt",
    role=MembershipRole.EDITOR,
)


def _binding(handle: str = "Alice") -> MaterialBinding:
    return MaterialBinding(
        handle=handle,
        component_id="vpc_material_prompt",
        component_revision_id="vpcr_material_prompt",
        checksum="a" * 64,
        image_role="primary",
    )


def _request(**updates: object) -> PromptRequest:
    values: dict[str, object] = {
        "media": "image",
        "purpose": "image_prompt",
        "request": "@Alice in a quiet garden; @絵師は本文の artist mention として残す",
        "provider_id": "fake",
        "model_id": "fake-v1",
        "idempotency_key": "material-prompt-contract-01",
    }
    values.update(updates)
    return PromptRequest.model_validate(values)


def test_material_binding_is_typed_scope_pinned_and_bounded() -> None:
    request = _request(
        material_bindings=[_binding(), _binding("AliceLong")],
        active_reference_modes=["anima_ref_adapter_v2", "nai_precise_reference"],
    )
    assert [item.handle for item in request.material_bindings] == ["Alice", "AliceLong"]
    assert request.material_bindings[0].component_id == "vpc_material_prompt"
    assert request.active_reference_modes == ("anima_ref_adapter_v2", "nai_precise_reference")

    with pytest.raises(ValidationError):
        _request(material_bindings=[_binding(str(index)) for index in range(9)])
    with pytest.raises(ValidationError):
        _request(material_bindings=[_binding()], active_reference_modes=["bad mode with spaces"])
    with pytest.raises(ValidationError):
        _request(
            material_bindings=[
                MaterialBinding.model_validate(
                    {**_binding().model_dump(mode="json"), "component_id": "component-from-client"}
                )
            ]
        )


def test_prompt_output_reference_plan_is_typed_and_defaults_to_empty() -> None:
    empty = PromptOutput(positive="a safe typed prompt")
    assert empty.reference_plan == []

    output = PromptOutput.model_validate(
        {
            "positive": "a safe typed prompt",
            "negative": "watermark",
            "notes": [],
            "suggestions": [],
            "reference_plan": [
                {
                    "handle": "Alice",
                    "component_id": "vpc_material_prompt",
                    "component_revision_id": "vpcr_material_prompt",
                    "asset_id": "ast_material_prompt",
                    "mode": "anima_ref_adapter_v2",
                    "strength": 0.75,
                }
            ],
        }
    )
    assert output.reference_plan[0].model_dump(mode="json") == {
        "handle": "Alice",
        "component_id": "vpc_material_prompt",
        "component_revision_id": "vpcr_material_prompt",
        "asset_id": "ast_material_prompt",
        "mode": "anima_ref_adapter_v2",
        "strength": 0.75,
    }
    with pytest.raises(ValidationError):
        PromptOutput.model_validate(
            {
                "positive": "typed",
                "reference_plan": [
                    {
                        "handle": "Alice",
                        "component_id": "vpc_material_prompt",
                        "component_revision_id": "vpcr_material_prompt",
                        "asset_id": "ast_material_prompt",
                        "mode": "anima_ref_adapter_v2",
                        "strength": 2.0,
                    }
                ],
            }
        )


def _component_payload(*, handle: str = "AliceLong") -> dict[str, object]:
    return {
        "component_kind": "fragment",
        "namespace_path": f"materials/{handle.casefold()}",
        "label": "Alice Long",
        "material_category": "character",
        "handle": handle,
        "natural_text": "brave traveler in a blue coat",
        "positive_segments": [
            {
                "segment_key": "hair",
                "category": "character",
                "template_source": "long silver hair",
            },
            {
                "segment_key": "eyes",
                "category": "character",
                "template_source": "green eyes",
            },
        ],
    }


class _ResponsesTransport:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def post_json(self, _url: str, payload: dict[str, object], **_kwargs: object) -> tuple[int, object]:
        self.calls.append(payload)
        return 200, {
            "output_text": json.dumps(
                {
                    "positive": "typed material prompt",
                    "negative": "",
                    "notes": [],
                    "suggestions": [],
                    "reference_plan": [],
                },
                ensure_ascii=False,
            )
        }


class _TitleFakeProvider(FakeLLMProvider):
    def __init__(self) -> None:
        self.requests: list[PromptRequest] = []

    async def generate(self, request: PromptRequest, assets: object, cancel: object = None) -> PromptOutput:
        self.requests.append(request)
        assert request.purpose == "material_title"
        return PromptOutput(
            positive="typed title candidates",
            structured_content={
                "candidates": [
                    {"title": "青い猫", "handle": "Alice", "reason": "character tag"},
                    {"title": "白い猫", "handle": "白 猫", "reason": "copyright tag"},
                    {"title": "これは二十文字を超えないように整形されます", "handle": "@長い 名前"},
                    {"title": "", "handle": "empty"},
                    {"title": "保管猫", "handle": "ArchivedAlice"},
                    {"title": "赤い猫", "handle": "red_cat"},
                    {"title": "六件目は切り捨て", "handle": "sixth"},
                ]
            },
        )


def _openai_assistant_app(
    program_store: InMemoryPromptProgramStore,
    transport: _ResponsesTransport,
) -> tuple[object, InMemoryPromptStore]:
    provider = OpenAIResponsesProvider(
        api_key_resolver=lambda: "synthetic-contract-key",
        transport=transport,
    )
    registry = ProviderRegistry(include_fake=True, openai=provider)
    prompt_store = InMemoryPromptStore(providers=registry)
    # The material resolver is server-owned and is intentionally attached to
    # the prompt store by the application composition layer. Setting both
    # additive names keeps this fixture compatible with the in-memory and
    # PostgreSQL composition paths while keeping the request itself opaque.
    prompt_store.material_store = program_store
    prompt_store.variation_program_store = program_store
    app = create_app(
        scope=SCOPE,
        llm_store=prompt_store,
        variation_program_store=program_store,
    )
    return app, prompt_store


def _assistant_body(
    *,
    intent: str,
    binding: MaterialBinding | None = None,
    bindings: list[MaterialBinding] | None = None,
    key: str,
) -> dict[str, object]:
    selected_bindings = bindings if bindings is not None else ([binding] if binding is not None else [])
    return {
        "workspace_id": SCOPE.workspace_id,
        "project_id": SCOPE.project_id,
        "provider_id": "llp_openai_cloud",
        "model_id": "lmd_openai_gpt_56_sol",
        "media": "image",
        "purpose": "image_prompt",
        "intent": intent,
        "context_refs": [],
        "material_bindings": [item.model_dump(mode="json") for item in selected_bindings],
        "active_reference_modes": ["anima_ref_adapter_v2"],
        "consent": {"approved": True, "external_egress": True},
        "required_capabilities": ["structured_output", "image_prompt"],
        "idempotency_key": key,
    }


def test_material_binding_resolves_revision_into_text_block_and_preserves_artist_mentions() -> None:
    program_store = InMemoryPromptProgramStore()
    component = asyncio.run(
        program_store.create_component(
            SCOPE,
            _component_payload(),
            idempotency_key="material-message-component-01",
        )
    )
    binding = MaterialBinding(
        handle=component["handle"],
        component_id=component["component_id"],
        component_revision_id=component["latest_revision_id"],
        checksum=component["latest_revision"]["checksum"],
    )
    transport = _ResponsesTransport()
    app, prompt_store = _openai_assistant_app(program_store, transport)
    body = _assistant_body(
        intent="@AliceLong in a garden; keep @絵師 as an artist mention",
        binding=binding,
        key="material-message-job-01",
    )
    with TestClient(app) as client:
        queued = client.post("/api/v1/prompt-generation-jobs", json=body)
        assert queued.status_code == 202, queued.text
        completed = asyncio.run(prompt_store.process_job(SCOPE, queued.json()["prompt_generation_job_id"]))
    assert completed.status == "succeeded"
    assert transport.calls
    serialized = json.dumps(transport.calls[-1]["input"], ensure_ascii=False)
    assert "[素材 @AliceLong]" in serialized
    assert "名前: Alice Long" in serialized
    assert "カテゴリ: character" in serialized
    assert "long silver hair" in serialized and "green eyes" in serialized
    assert "brave traveler in a blue coat" in serialized
    assert "@絵師" in serialized
    assert "anima_ref_adapter_v2" in serialized
    # No reference asset was selected, so the text block explicitly records
    # the absence and the provider receives no image content part.
    assert "参照画像" in serialized and "添付" in serialized
    assert '"input_image"' not in serialized


def test_material_binding_checksum_mismatch_is_a_typed_conflict_before_queueing() -> None:
    program_store = InMemoryPromptProgramStore()
    component = asyncio.run(
        program_store.create_component(
            SCOPE,
            _component_payload(handle="ChecksumAlice"),
            idempotency_key="material-checksum-component-01",
        )
    )
    binding = MaterialBinding(
        handle=component["handle"],
        component_id=component["component_id"],
        component_revision_id=component["latest_revision_id"],
        checksum="b" * 64,
    )
    transport = _ResponsesTransport()
    app, prompt_store = _openai_assistant_app(program_store, transport)
    body = _assistant_body(
        intent="@ChecksumAlice in a room",
        binding=binding,
        key="material-checksum-job-01",
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/prompt-generation-jobs", json=body)
    assert response.status_code == 409, response.text
    assert not prompt_store.jobs
    assert not transport.calls


def test_suggest_title_uses_typed_fake_output_and_normalizes_colliding_handles() -> None:
    program_store = InMemoryPromptProgramStore()
    asyncio.run(
        program_store.create_component(
            SCOPE,
            {
                **_component_payload(handle="Alice"),
                "namespace_path": "materials/existing-alice",
            },
            idempotency_key="material-title-existing-01",
        )
    )
    archived = asyncio.run(
        program_store.create_component(
            SCOPE,
            {
                **_component_payload(handle="ArchivedAlice"),
                "namespace_path": "materials/archived-alice",
            },
            idempotency_key="material-title-archived-01",
        )
    )
    asyncio.run(
        program_store.archive_component(
            SCOPE,
            archived["component_id"],
            expected_latest_revision_id=archived["latest_revision_id"],
        )
    )
    title_provider = _TitleFakeProvider()
    registry = ProviderRegistry(include_fake=True)
    registry._providers[("fake", "fake-v1")] = title_provider
    prompt_store = InMemoryPromptStore(providers=registry, material_store=program_store)
    app = create_app(
        scope=SCOPE,
        llm_store=prompt_store,
        variation_program_store=program_store,
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/materials/suggest-title",
            json={
                "material_category": "character",
                "tags": ["Alice", "character", "copyright"],
                "caption": "A blue cat in a coat",
                "hints": "短く、呼びやすく",
                "provider_id": "llp_fake_local",
                "model_id": "lmd_fake_local",
                "idempotency_key": "material-title-contract-01",
            },
        )
    assert response.status_code == 200, response.text
    candidates = response.json()["candidates"]
    assert 1 <= len(candidates) <= 5
    assert candidates[0]["handle"] == "Alice-2"
    assert candidates[1]["handle"] == "白猫"
    archived_candidate = next(item for item in candidates if item["title"] == "保管猫")
    assert archived_candidate["handle"] == "ArchivedAlice-2"
    assert all(" " not in item["handle"] and "@" not in item["handle"] for item in candidates)
    assert all(1 <= len(item["title"]) <= 20 for item in candidates)
    assert candidates[0]["reason"] == "character tag"
    assert len(title_provider.requests) == 1
    request = title_provider.requests[0]
    assert request.material_bindings == ()
    assert request.context_asset_ids == ()
    assert "character / copyright groupを優先" in request.request
    assert "A blue cat in a coat" in request.request
    assert "画像は入力しません" in request.request


class _ScopedAssetStore:
    def __init__(self, scope: ScopeContext, rows: list[dict[str, object]], payloads: dict[str, bytes] | None = None) -> None:
        self.scope = scope
        self.rows = {str(row["asset_id"]): dict(row) for row in rows}
        self.payloads = dict(payloads or {})

    async def get_asset(self, scope: ScopeContext, asset_id: str) -> dict[str, object] | None:
        if (scope.workspace_id, scope.project_id) != (self.scope.workspace_id, self.scope.project_id):
            return None
        return self.rows.get(asset_id)

    async def resolve_reference_asset(
        self,
        scope: ScopeContext,
        asset_id: str,
        checksum: str,
        *,
        include_bytes: bool = False,
    ) -> dict[str, object] | None:
        row = await self.get_asset(scope, asset_id)
        if row is None or row.get("checksum") != checksum:
            return None
        if include_bytes:
            return {**row, "image_bytes": self.payloads.get(asset_id)}
        return row


def _image_part_count(value: object) -> int:
    if isinstance(value, dict):
        count = 1 if value.get("type") == "input_image" else 0
        return count + sum(_image_part_count(child) for child in value.values())
    if isinstance(value, list):
        return sum(_image_part_count(child) for child in value)
    return 0


@pytest.fixture
def _material_cas() -> CasStorage:
    # Keep the synthetic CAS under the task-owned repository temporary area;
    # no provider or service is started by this test.
    cas_root = Path(".runtime/char-ref-design/tmp/material-prompt-cas")
    shutil.rmtree(cas_root, ignore_errors=True)
    storage = CasStorage(cas_root)
    try:
        yield storage
    finally:
        shutil.rmtree(cas_root, ignore_errors=True)


def test_openai_vision_attachment_requires_consent_and_is_capped_at_four_bindings(_material_cas: CasStorage) -> None:
    storage = _material_cas
    raw = b"synthetic-png-reference"
    cas = storage.ingest(raw, mime_type="image/png", asset_id="ast_material_prompt")
    core = _ScopedAssetStore(
        SCOPE,
        [
            {
                "asset_id": cas.asset_id,
                "checksum": cas.checksum,
                "storage_key": cas.storage_key,
                "mime_type": cas.mime_type,
                "workspace_id": SCOPE.workspace_id,
                "project_id": SCOPE.project_id,
            }
        ],
        {"ast_material_prompt": raw},
    )
    program_store = InMemoryPromptProgramStore(core_store=core)
    components: list[MaterialBinding] = []
    for index in range(5):
        handle = f"VisionAlice{index}"
        component = asyncio.run(
            program_store.create_component(
                SCOPE,
                {
                    **_component_payload(handle=handle),
                    "namespace_path": f"materials/{handle.casefold()}",
                    "reference_assets": [
                        {
                            "asset_id": cas.asset_id,
                            "checksum": cas.checksum,
                            "role": "primary",
                            "label": "primary portrait",
                        }
                    ],
                },
                idempotency_key=f"material-vision-component-{index:02d}",
            )
        )
        components.append(
            MaterialBinding(
                handle=component["handle"],
                component_id=component["component_id"],
                component_revision_id=component["latest_revision_id"],
                checksum=component["latest_revision"]["checksum"],
            )
        )
    transport = _ResponsesTransport()
    app, prompt_store = _openai_assistant_app(program_store, transport)
    # The test composition supplies both the scoped component asset resolver
    # and the CAS reader used by the Prompt Assistant worker.
    prompt_store.material_asset_resolver = core.resolve_reference_asset
    body = _assistant_body(
        intent=" ".join(f"@{item.handle}" for item in components),
        bindings=components,
        key="material-vision-job-01",
    )
    with TestClient(app) as client:
        queued = client.post("/api/v1/prompt-generation-jobs", json=body)
        if queued.status_code == 202:
            completed = asyncio.run(prompt_store.process_job(SCOPE, queued.json()["prompt_generation_job_id"]))
            assert completed.status == "succeeded"
            assert transport.calls
            payload = transport.calls[-1]
            assert _image_part_count(payload.get("input")) == 4
            serialized = json.dumps(payload["input"], ensure_ascii=False)
            encoded = base64.b64encode(raw).decode("ascii")
            assert "data:image/png;base64," + encoded in serialized
            durable_job = asyncio.run(prompt_store.get_job(SCOPE, completed.job_id))
            durable_draft = asyncio.run(prompt_store.get_draft(SCOPE, completed.draft_id))
            durable = json.dumps(
                {
                    "job": durable_job.model_dump(mode="json"),
                    "draft": durable_draft.model_dump(mode="json"),
                },
                ensure_ascii=False,
            )
            assert "image_bytes" not in durable
            assert "data:image" not in durable
            assert encoded not in durable
        else:
            # Rejecting an over-cap request is also a valid typed enforcement
            # of the four-image boundary, and must happen before provider I/O.
            assert queued.status_code in {400, 409, 422}
            assert not transport.calls


def test_vision_part_rejects_oversized_and_unsupported_reference_bytes() -> None:
    request = _request(material_bindings=[_binding()], external_egress_approved=True)
    assets = PromptAssetLoader().load("image", purpose="image_prompt")
    compiled = PromptCompiler.compile(request, assets, supports_image_input=True).model_copy(
        update={
            "vision_enabled": True,
            "material_contexts": (
                {
                    "handle": "Alice",
                    "label": "Alice",
                    "category": "character",
                    "image_bytes": b"x" * (8 * 1024 * 1024 + 1),
                    "image_mime_type": "image/png",
                    "selected_asset": {"role": "primary", "label": "portrait"},
                    "image_error": "参照Assetが8MiB上限を超えています",
                },
                {
                    "handle": "Alice",
                    "label": "Alice",
                    "category": "character",
                    "image_bytes": b"valid-but-unsupported",
                    "image_mime_type": "image/gif",
                    "selected_asset": {"role": "primary", "label": "portrait"},
                    "image_error": "参照Assetの形式はPNG/JPEG/WebPのみ対応です",
                },
            ),
        }
    )
    blocks, image_parts = OpenAICompatibleProvider._material_prompt_parts(compiled)
    assert image_parts == []
    assert "8MiB" in blocks[0]
    assert "PNG/JPEG/WebP" in blocks[1]


@pytest.mark.parametrize("category_key", ["category", "material_category"])
@pytest.mark.parametrize("category", ["style", "character"])
def test_kaloscope_reference_plan_requires_style_material(category_key: str, category: str) -> None:
    request = _request(material_bindings=[_binding()])
    object.__setattr__(request, "_material_contexts", ({
        "handle": "Alice",
        "component_id": "vpc_material_prompt",
        "component_revision_id": "vpcr_material_prompt",
        category_key: category,
        "reference_assets": [{"asset_id": "ast_material_prompt"}],
    },))
    candidate = {
        "positive": "a scene",
        "negative": "",
        "notes": [],
        "suggestions": [],
        "reference_plan": [{
            "handle": "Alice",
            "component_id": "vpc_material_prompt",
            "component_revision_id": "vpcr_material_prompt",
            "asset_id": "ast_material_prompt",
            "mode": "kaloscope_style",
            "strength": 0.7,
        }],
    }
    body = {"choices": [{"message": {"content": json.dumps(candidate)}}]}
    if category == "style":
        assert OpenAICompatibleProvider._typed_output(request, body).reference_plan[0].mode == "kaloscope_style"
    else:
        with pytest.raises(ValueError, match="reference_plan kaloscope_style requires a style material"):
            OpenAICompatibleProvider._typed_output(request, body)


def test_kaloscope_style_instruction_describes_style_only() -> None:
    request = _request(material_bindings=[_binding()], active_reference_modes=["kaloscope_style"])
    assets = PromptAssetLoader().load("image", purpose="image_prompt")
    compiled = PromptCompiler.compile(request, assets)
    messages = OpenAICompatibleProvider._messages(compiled)
    system = str(messages[0]["content"])
    assert "Kaloscope 画風条件" in system
    assert "material_category が style" in system
    assert "style_strength（0〜1、既定 1.0）" in system
    assert "キャラの外見はテキストで記述" in system


@pytest.mark.parametrize(
    ("active_modes", "returned_mode", "expected_mode"),
    [
        (("anima_ref_adapter_v2",), "identity", "anima_ref_adapter_v2"),
        (("anima_ref_adapter_v2",), "anima_ref_adapter_v2", "anima_ref_adapter_v2"),
        (("anima_ref_adapter_v2", "kaloscope_style"), "character", "anima_ref_adapter_v2"),
        (("anima_ref_adapter_v2", "anima_snapref_char"), "identity", "identity"),
    ],
)
def test_reference_plan_generic_mode_normalizes_to_single_active_mode(active_modes, returned_mode, expected_mode) -> None:
    """LLM が汎用 mode を返しても、有効な参照方式が 1 つならそれへ正規化する（実環境 2026-11-04）。"""
    request = _request(material_bindings=[_binding()], active_reference_modes=active_modes)
    object.__setattr__(request, "_material_contexts", ({
        "handle": "Alice",
        "component_id": "vpc_material_prompt",
        "component_revision_id": "vpcr_material_prompt",
        "category": "character",
        "reference_assets": [{"asset_id": "ast_material_prompt"}],
    },))
    candidate = {
        "positive": "a scene",
        "negative": "",
        "notes": [],
        "suggestions": [],
        "reference_plan": [{
            "handle": "Alice",
            "component_id": "vpc_material_prompt",
            "component_revision_id": "vpcr_material_prompt",
            "asset_id": "ast_material_prompt",
            "mode": returned_mode,
            "strength": 0.8,
        }],
    }
    body = {"choices": [{"message": {"content": json.dumps(candidate)}}]}
    assert OpenAICompatibleProvider._typed_output(request, body).reference_plan[0].mode == expected_mode


def test_reference_plan_repairs_loose_provider_output() -> None:
    """DeepSeek 等の緩い出力（@付き handle、壊れた asset_id、範囲外 strength）を補正し、未束縛は捨てる。"""
    request = _request(material_bindings=[_binding()], active_reference_modes=("anima_ref_adapter_v2",))
    object.__setattr__(request, "_material_contexts", ({
        "handle": "Alice",
        "component_id": "vpc_material_prompt",
        "component_revision_id": "vpcr_material_prompt",
        "category": "character",
        "reference_assets": [{"asset_id": "ast_material_prompt", "role": "primary"}],
    },))
    candidate = {
        "positive": "a scene",
        "negative": "",
        "notes": [],
        "suggestions": [],
        "reference_plan": [
            {"handle": "@Alice", "component_id": "vpc_material_prompt", "component_revision_id": "vpcr_material_prompt", "asset_id": ":null,", "mode": "anima_ref_adapter_v2", "strength": 1.4},
            {"handle": "@Unknown", "component_id": "vpc_x", "component_revision_id": "vpcr_x", "asset_id": "ast_x", "mode": "anima_ref_adapter_v2", "strength": 0.5},
        ],
    }
    body = {"choices": [{"message": {"content": json.dumps(candidate)}}]}
    plan = OpenAICompatibleProvider._typed_output(request, body).reference_plan
    assert len(plan) == 1
    assert plan[0].handle == "Alice"
    assert plan[0].asset_id == "ast_material_prompt"
    assert plan[0].strength == 1.0
