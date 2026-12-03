"""Qwen-Image-2.1 native Comfy API connection (apps/api/main.py wiring).

Fake Store/CAS/catalog/workflow-registry only: no real ComfyUI, GPU,
database, or network.  The formal core modules (profiles, workflows,
readiness) are exercised for real; the durable workflow registry is a
fixture whose records mark the eight builtin definitions active and
runtime verified, mirroring the Klein readiness test harness.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import json
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import (
    AssetMetadata,
    AssetState,
    MembershipRole,
    ScopeContext,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_CLIP_TYPE,
    QWEN_IMAGE21_COMFY_PROFILES,
    QwenImage21ComfyProfile,
    qwen_image21_comfy_expected_edit_dimensions,
    resolve_qwen_image21_comfy_profile,
)
from generation_studio.qwen_image21_comfy_readiness import (
    expectation_for_profile,
)
from generation_studio.scenario import StoryScene, build_scene_run_request
from generation_studio.security import FakeScopeResolver
from generation_studio.sequence_postgres import PostgresSequenceService
from generation_studio.storage import CasStorage
from PIL import Image

from apps.api.image_generation_contracts import ImageGenerationSemanticRequest
from apps.api.main import (
    _ensure_image_workflow_refs,
    _image_generation_response,
    _prepare_image_generation_payload,
    _resolve_image_selection,
    _validate_canonical_image_run_semantics,
    create_app,
    prepare_canonical_image_run,
)

WORKSPACE_ID = "wsp_0000000000000001"
PROJECT_ID = "prj_0000000000000001"
PROFILES = list(QWEN_IMAGE21_COMFY_PROFILES.values())
NORMAL = next(p for p in PROFILES if p.key == "qwen21-comfy-normal")
NOCT = next(p for p in PROFILES if p.key == "qwen21-comfy-noct-v4")
LORA = next(p for p in PROFILES if p.has_lora)


def _asset_id(index: int) -> str:
    return f"ast_{index:016d}"


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_0000000000000001",
        session_id="ses_0000000000000001",
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.EDITOR,
    )


def _image_bytes(
    *,
    width: int = 640,
    height: int = 480,
    format: str = "PNG",
    orientation: int | None = None,
) -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", (width, height), "red")
    save_kwargs: dict[str, object] = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        save_kwargs["exif"] = exif
    image.save(buffer, format, **save_kwargs)
    return buffer.getvalue()


class FakeRunStore:
    """Scoped in-memory RunStore mirroring the real resolver contract."""

    def __init__(self, assets: dict[str, Any]) -> None:
        self._assets = dict(assets)
        self.resolve_calls: list[str] = []

    async def resolve_asset_metadata(self, scope: Any, asset_id: str) -> Any:
        self.resolve_calls.append(asset_id)
        asset = self._assets.get(asset_id)
        if asset is None:
            raise ValueError("asset not found")
        if asset.workspace_id != scope.workspace_id or asset.project_id != scope.project_id:
            raise ValueError("asset not found")
        return asset


class FakeStorage:
    """In-memory CAS: ``open`` reads, ``object_key`` derives the key."""

    def __init__(self, blobs: dict[str, bytes]) -> None:
        self._blobs = dict(blobs)
        self.open_calls: list[str] = []

    @staticmethod
    def object_key(checksum: str) -> str:
        return f"objects/sha256/{checksum[:2]}/{checksum[2:4]}/{checksum}"

    def open(self, storage_key: str) -> io.BytesIO:
        self.open_calls.append(storage_key)
        return io.BytesIO(self._blobs[storage_key])


def _build_store(
    entries: list[tuple[str, bytes, str]],
) -> tuple[FakeRunStore, FakeStorage, dict[str, str]]:
    assets: dict[str, Any] = {}
    blobs: dict[str, bytes] = {}
    pins: dict[str, str] = {}
    for asset_id, data, mime_type in entries:
        digest = hashlib.sha256(data).hexdigest()
        key = FakeStorage.object_key(digest)
        assets[asset_id] = AssetMetadata(
            asset_id=asset_id,
            workspace_id=WORKSPACE_ID,
            project_id=PROJECT_ID,
            checksum=digest,
            mime_type=mime_type,
            byte_size=len(data),
            storage_key=key,
            state=AssetState.READY,
        )
        blobs[key] = data
        pins[asset_id] = digest
    return FakeRunStore(assets), FakeStorage(blobs), pins


def _record(
    profile: QwenImage21ComfyProfile, operation: str, *, ready: bool = True
) -> dict[str, Any]:
    expectation = expectation_for_profile(profile, operation)
    return {
        "workflow_definition_id": expectation.definition_id,
        "workflow_version_id": f"wfv_{profile.key}_{operation}",
        "definition_hash": expectation.definition_hash,
        "compiled_graph_hash": expectation.compiled_graph_hash,
        "compiler_version": "studio-compiler/1",
        "immutable": True,
        "active": ready,
        "verification": "verified" if ready else "unverified",
    }


def _all_records(*, ready: bool = True) -> list[dict[str, Any]]:
    return [
        _record(profile, operation, ready=ready)
        for profile in PROFILES
        for operation in ("t2i", "image_edit")
    ]


class FakeDurableWorkflowRegistry:
    """Scoped durable-reader registry fixture (Klein harness shape)."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = {str(row["workflow_version_id"]): row for row in records}
        self.is_fake = False

    async def list_definitions(self, _scope: ScopeContext) -> list[dict[str, Any]]:
        return [
            {
                "versions": [
                    {
                        "workflow_version_id": row["workflow_version_id"],
                        "definition_hash": row["definition_hash"],
                    }
                    for row in self.records.values()
                ]
            }
        ]

    async def get_version(self, _scope: ScopeContext, version_id: str) -> dict[str, Any]:
        return dict(self.records[version_id])


def _catalog_defaults(profile: QwenImage21ComfyProfile) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "width": profile.default_width,
        "height": profile.default_height,
        "steps": profile.default_steps,
        "cfg": profile.default_cfg,
        "sampler_name": profile.sampler_name,
        "scheduler": profile.scheduler,
        "denoise": profile.denoise,
    }
    if profile.has_lora:
        defaults["lora_strength"] = profile.lora_strength_default
    return defaults


def _selection(
    profile: QwenImage21ComfyProfile,
    *,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A resolved catalog selection, shaped like ResolvedImageSelection."""

    return {
        "image_model_selection_id": profile.image_model_selection_id,
        "engine_id": profile.engine_id,
        "family_id": profile.family_id,
        "model_id": profile.model_id,
        "provider_model_id": profile.provider_model_id,
        "provider_family": "qwen",
        "executor_kind": "comfy",
        "transport": "local",
        "workflow_binding": {"workflow": profile.workflow},
        "settings": dict(settings or {}),
    }


class FakeImageCatalog:
    """Injected catalog fixture for the narrow-selection re-resolution.

    Resolve requests are recorded on the class: the API layer deep-copies
    the built catalog projection (including the injected registry), so
    the instance handed in here is not the instance that gets called.
    """

    resolve_requests: ClassVar[list[dict[str, Any]]] = []

    def __init__(self) -> None:
        self._profiles = {p.image_model_selection_id: p for p in PROFILES}

    def snapshot(self) -> dict[str, Any]:
        return {
            "selections": [
                {
                    "image_model_selection_id": profile.image_model_selection_id,
                    "available": True,
                    "defaults": _catalog_defaults(profile),
                    "issues": [],
                }
                for profile in PROFILES
            ],
            "defaults": {},
        }

    def resolve(self, request: dict[str, Any]) -> dict[str, Any]:
        type(self).resolve_requests.append(dict(request))
        profile = self._profiles[request["image_model_selection_id"]]
        settings = {
            **{k: v for k, v in _catalog_defaults(profile).items() if k != "cfg"},
            **dict(request.get("generation_settings") or {}),
        }
        # The real catalog carries the qwen capacity contract
        # (max_input_assets=10, max_reference_assets=10); without it the
        # manual entry's capacity check fails the selection closed.
        return {
            **_selection(profile),
            "settings": settings,
            "max_input_assets": 10,
            "max_reference_assets": 10,
            "_max_input_assets": 10,
            "_max_reference_assets": 10,
        }


def _app_state(
    run_store: Any = None,
    storage: Any = None,
    registry: Any = None,
    catalog: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        run_store=run_store,
        storage=storage,
        workflow_registry=registry
        if registry is not None
        else FakeDurableWorkflowRegistry(_all_records()),
        image_catalog=catalog,
        adapter=None,
    )


def _payload(
    profile: QwenImage21ComfyProfile,
    *,
    refs: tuple[str, ...] = (),
    settings: dict[str, Any] | None = None,
    selection_settings: dict[str, Any] | None = None,
    roles: dict[str, str] | None = None,
    semantics: dict[str, Any] | None = None,
    pins: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "executor_kind": "comfy",
        "prompt": "a lighthouse at dawn",
        "input_asset_ids": list(refs),
        "attachment_roles": roles
        if roles is not None
        else {asset_id: "reference" for asset_id in refs},
        "image_semantics": semantics if semantics is not None else {},
        "generation_settings": dict(settings or {}),
        "image_selection": _selection(profile, settings=selection_settings),
    }
    if pins:
        payload["input_asset_checksums"] = dict(pins)
    if extra:
        payload.update(extra)
    return payload


def _expected_t2i_settings(profile: QwenImage21ComfyProfile) -> dict[str, Any]:
    expected: dict[str, Any] = {
        "positive_prompt": "a lighthouse at dawn",
        "negative_prompt": "",
        "width": profile.default_width,
        "height": profile.default_height,
        "seed": 0,
        "steps": profile.default_steps,
        "cfg": profile.default_cfg,
        "sampler_name": profile.sampler_name,
        "scheduler": profile.scheduler,
        "denoise": profile.denoise,
    }
    if profile.has_lora:
        expected["lora_strength"] = profile.lora_strength_default
    return expected


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", PROFILES, ids=[p.key for p in PROFILES])
async def test_prepare_t2i_pins_canonical_request_for_each_profile(
    profile: QwenImage21ComfyProfile,
) -> None:
    run_store, storage, _pins = _build_store([])
    prepared = await prepare_canonical_image_run(
        _app_state(run_store, storage),
        _scope(),
        _payload(profile, settings={"seed": 0}),
        generic_input_asset_ids=[],
    )
    expected = _expected_t2i_settings(profile)
    assert prepared["generation_settings"] == expected
    assert prepared["image_selection"]["settings"] == expected
    assert prepared["workflow_key"] == profile.workflow
    assert prepared["workflow_version_id"] == f"wfv_{profile.key}_t2i"
    assert prepared["provider_model_id"] == profile.provider_model_id
    assert prepared["qwen_image21_comfy_reference_facts"] == []
    assert prepared["width"] == expected["width"]
    assert prepared["height"] == expected["height"]
    assert prepared["seed"] == expected["seed"]
    assert run_store.resolve_calls == []
    assert storage.open_calls == []


@pytest.mark.asyncio
async def test_prepare_edit_derives_dimensions_from_first_reference() -> None:
    first_data = _image_bytes(width=1536, height=1024)
    second_data = _image_bytes(width=512, height=512)
    first, second = _asset_id(1), _asset_id(2)
    run_store, storage, pins = _build_store(
        [(first, first_data, "image/png"), (second, second_data, "image/png")]
    )
    payload = _payload(
        NORMAL,
        refs=(first, second),
        settings={"width": 768, "height": 768},
        pins=pins,
        extra={"width": 768, "height": 768},
    )
    prepared = await prepare_canonical_image_run(
        _app_state(run_store, storage),
        _scope(),
        payload,
        generic_input_asset_ids=[first, second],
    )
    expected_width, expected_height = qwen_image21_comfy_expected_edit_dimensions(1536, 1024)
    settings = prepared["generation_settings"]
    assert settings["width"] == expected_width
    assert settings["height"] == expected_height
    assert prepared["width"] == expected_width
    assert prepared["height"] == expected_height
    assert prepared["image_selection"]["settings"]["width"] == expected_width
    assert prepared["workflow_key"] == NORMAL.workflow_edit
    assert prepared["workflow_version_id"] == f"wfv_{NORMAL.key}_image_edit"
    facts = prepared["qwen_image21_comfy_reference_facts"]
    assert [fact["asset_id"] for fact in facts] == [first, second]
    assert facts[0] == {
        "asset_id": first,
        "checksum": pins[first],
        "width": 1536,
        "height": 1024,
        "mime_type": "image/png",
    }
    assert set(facts[1]) == {"asset_id", "checksum", "width", "height", "mime_type"}


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [2, 10])
async def test_prepare_edit_accepts_up_to_ten_ordered_references(count: int) -> None:
    entries = []
    refs = []
    for index in range(1, count + 1):
        data = _image_bytes(width=320 + index, height=240)
        refs.append(_asset_id(index))
        entries.append((_asset_id(index), data, "image/png"))
    run_store, storage, pins = _build_store(entries)
    prepared = await prepare_canonical_image_run(
        _app_state(run_store, storage),
        _scope(),
        _payload(NORMAL, refs=tuple(refs), pins=pins),
        generic_input_asset_ids=refs,
    )
    facts = prepared["qwen_image21_comfy_reference_facts"]
    assert [fact["asset_id"] for fact in facts] == refs
    expected_width, expected_height = qwen_image21_comfy_expected_edit_dimensions(321, 240)
    assert prepared["generation_settings"]["width"] == expected_width
    assert prepared["generation_settings"]["height"] == expected_height


@pytest.mark.asyncio
async def test_prepare_edit_uses_post_exif_dimensions() -> None:
    data = _image_bytes(width=640, height=480, format="JPEG", orientation=6)
    asset_id = _asset_id(1)
    run_store, storage, pins = _build_store([(asset_id, data, "image/jpeg")])
    prepared = await prepare_canonical_image_run(
        _app_state(run_store, storage),
        _scope(),
        _payload(NORMAL, refs=(asset_id,), pins=pins),
        generic_input_asset_ids=[asset_id],
    )
    facts = prepared["qwen_image21_comfy_reference_facts"]
    assert facts[0]["width"] == 480
    assert facts[0]["height"] == 640
    expected_width, expected_height = qwen_image21_comfy_expected_edit_dimensions(480, 640)
    assert prepared["generation_settings"]["width"] == expected_width
    assert prepared["generation_settings"]["height"] == expected_height


@pytest.mark.asyncio
async def test_lora_strength_default_and_override() -> None:
    run_store, storage, _pins = _build_store([])
    prepared = await prepare_canonical_image_run(
        _app_state(run_store, storage),
        _scope(),
        _payload(LORA),
        generic_input_asset_ids=[],
    )
    assert prepared["generation_settings"]["lora_strength"] == LORA.lora_strength_default

    prepared = await prepare_canonical_image_run(
        _app_state(run_store, storage),
        _scope(),
        _payload(LORA, settings={"lora_strength": 1.5}),
        generic_input_asset_ids=[],
    )
    assert prepared["generation_settings"]["lora_strength"] == 1.5


@pytest.mark.asyncio
async def test_lora_strength_survives_narrow_selection_re_resolution() -> None:
    FakeImageCatalog.resolve_requests = []
    catalog = FakeImageCatalog()
    run_store, storage, _pins = _build_store([])
    payload = _payload(LORA)
    payload["image_selection"] = {
        "image_model_selection_id": LORA.image_model_selection_id,
        "settings": {"lora_strength": 1.25},
    }
    prepared = await prepare_canonical_image_run(
        _app_state(run_store, storage, catalog=catalog),
        _scope(),
        payload,
        generic_input_asset_ids=[],
    )
    assert prepared["generation_settings"]["lora_strength"] == 1.25
    assert FakeImageCatalog.resolve_requests
    assert FakeImageCatalog.resolve_requests[0]["generation_settings"].get("lora_strength") == 1.25


@pytest.mark.asyncio
async def test_t2i_edit_t2i_sequence_keeps_operation_pins() -> None:
    data = _image_bytes(width=1024, height=1024)
    asset_id = _asset_id(1)
    run_store, storage, pins = _build_store([(asset_id, data, "image/png")])
    app_state = _app_state(run_store, storage)

    t2i = await prepare_canonical_image_run(
        app_state, _scope(), _payload(NORMAL, settings={"seed": 0}), generic_input_asset_ids=[]
    )
    assert t2i["workflow_key"] == NORMAL.workflow
    assert t2i["qwen_image21_comfy_reference_facts"] == []

    edit = await prepare_canonical_image_run(
        app_state,
        _scope(),
        _payload(NORMAL, refs=(asset_id,), pins=pins),
        generic_input_asset_ids=[asset_id],
    )
    assert edit["workflow_key"] == NORMAL.workflow_edit
    assert edit["workflow_version_id"] == f"wfv_{NORMAL.key}_image_edit"
    assert len(edit["qwen_image21_comfy_reference_facts"]) == 1

    t2i_again = await prepare_canonical_image_run(
        app_state, _scope(), _payload(NORMAL, settings={"seed": 0}), generic_input_asset_ids=[]
    )
    assert t2i_again["workflow_key"] == NORMAL.workflow
    assert t2i_again["workflow_version_id"] == f"wfv_{NORMAL.key}_t2i"
    assert t2i_again["generation_settings"] == _expected_t2i_settings(NORMAL)
    assert t2i_again["qwen_image21_comfy_reference_facts"] == []


@pytest.mark.asyncio
async def test_scenario_boundary_matches_manual_boundary() -> None:
    data = _image_bytes(width=1200, height=900)
    asset_id = _asset_id(1)
    run_store, storage, pins = _build_store([(asset_id, data, "image/png")])
    app_state = _app_state(run_store, storage)

    manual = await prepare_canonical_image_run(
        app_state,
        _scope(),
        _payload(NORMAL, refs=(asset_id,), pins=pins),
        generic_input_asset_ids=[asset_id],
    )
    scenario = await prepare_canonical_image_run(
        app_state,
        _scope(),
        _payload(NORMAL, refs=(asset_id,), pins=pins, settings={"seed": manual["seed"]}),
    )
    for key in (
        "generation_settings",
        "qwen_image21_comfy_reference_facts",
        "workflow_key",
        "workflow_version_id",
        "width",
        "height",
    ):
        assert scenario[key] == manual[key]


@pytest.mark.asyncio
async def test_auto_mosaic_flag_stays_out_of_native_settings() -> None:
    run_store, storage, _pins = _build_store([])
    prepared = await prepare_canonical_image_run(
        _app_state(run_store, storage),
        _scope(),
        _payload(NORMAL, settings={"auto_mosaic_enabled": True}),
        generic_input_asset_ids=[],
    )
    assert prepared["auto_mosaic_enabled"] is True
    assert "auto_mosaic_enabled" not in prepared["generation_settings"]


@pytest.mark.asyncio
async def test_client_supplied_facts_are_never_trusted() -> None:
    data = _image_bytes(width=800, height=600)
    asset_id = _asset_id(1)
    run_store, storage, pins = _build_store([(asset_id, data, "image/png")])
    fake_facts = [
        {
            "asset_id": "ast_9999999999999999",
            "checksum": "0" * 64,
            "width": 1,
            "height": 1,
            "mime_type": "image/png",
        }
    ]
    prepared = await prepare_canonical_image_run(
        _app_state(run_store, storage),
        _scope(),
        _payload(NORMAL, extra={"qwen_image21_comfy_reference_facts": fake_facts}),
        generic_input_asset_ids=[],
    )
    assert prepared["qwen_image21_comfy_reference_facts"] == []

    prepared = await prepare_canonical_image_run(
        _app_state(run_store, storage),
        _scope(),
        _payload(
            NORMAL,
            refs=(asset_id,),
            pins=pins,
            extra={"qwen_image21_comfy_reference_facts": fake_facts},
        ),
        generic_input_asset_ids=[asset_id],
    )
    facts = prepared["qwen_image21_comfy_reference_facts"]
    assert len(facts) == 1
    assert facts[0]["asset_id"] == asset_id
    assert facts[0]["checksum"] == pins[asset_id]


@pytest.mark.asyncio
async def test_prepare_rejects_eleven_references() -> None:
    refs = tuple(_asset_id(index) for index in range(1, 12))
    run_store, storage, _pins = _build_store([])
    with pytest.raises(ValueError):
        await prepare_canonical_image_run(
            _app_state(run_store, storage),
            _scope(),
            _payload(NORMAL, refs=refs),
            generic_input_asset_ids=list(refs),
        )
    assert run_store.resolve_calls == []


@pytest.mark.asyncio
async def test_prepare_rejects_duplicate_references() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage, pins = _build_store([(asset_id, data, "image/png")])
    with pytest.raises(ValueError):
        await prepare_canonical_image_run(
            _app_state(run_store, storage),
            _scope(),
            _payload(NORMAL, refs=(asset_id, asset_id), pins=pins),
            generic_input_asset_ids=[asset_id, asset_id],
        )


@pytest.mark.asyncio
async def test_prepare_rejects_non_reference_role() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage, pins = _build_store([(asset_id, data, "image/png")])
    with pytest.raises(ValueError):
        await prepare_canonical_image_run(
            _app_state(run_store, storage),
            _scope(),
            _payload(NORMAL, refs=(asset_id,), roles={asset_id: "mask"}, pins=pins),
            generic_input_asset_ids=[asset_id],
        )


@pytest.mark.asyncio
async def test_prepare_rejects_non_empty_semantics() -> None:
    run_store, storage, _pins = _build_store([])
    with pytest.raises(ValueError):
        await prepare_canonical_image_run(
            _app_state(run_store, storage),
            _scope(),
            _payload(NORMAL, semantics={"characters": [{"prompt": "a knight"}]}),
            generic_input_asset_ids=[],
        )


@pytest.mark.asyncio
async def test_prepare_rejects_checksum_pin_mismatch() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage, _pins = _build_store([(asset_id, data, "image/png")])
    with pytest.raises(ValueError):
        await prepare_canonical_image_run(
            _app_state(run_store, storage),
            _scope(),
            _payload(NORMAL, refs=(asset_id,), pins={asset_id: "0" * 64}),
            generic_input_asset_ids=[asset_id],
        )


@pytest.mark.asyncio
async def test_prepare_rejects_out_of_scope_asset() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    digest = hashlib.sha256(data).hexdigest()
    key = FakeStorage.object_key(digest)
    foreign = AssetMetadata(
        asset_id=asset_id,
        workspace_id=WORKSPACE_ID,
        project_id="prj_0000000000000999",
        checksum=digest,
        mime_type="image/png",
        byte_size=len(data),
        storage_key=key,
        state=AssetState.READY,
    )
    run_store = FakeRunStore({asset_id: foreign})
    storage = FakeStorage({key: data})
    with pytest.raises(ValueError):
        await prepare_canonical_image_run(
            _app_state(run_store, storage),
            _scope(),
            _payload(NORMAL, refs=(asset_id,), pins={asset_id: digest}),
            generic_input_asset_ids=[asset_id],
        )


@pytest.mark.asyncio
async def test_prepare_rejects_tampered_selection_identity() -> None:
    run_store, storage, _pins = _build_store([])
    payload = _payload(NORMAL)
    payload["image_selection"] = {**_selection(NORMAL), "model_id": "imd_0000000000000000"}
    with pytest.raises(ValueError):
        await prepare_canonical_image_run(
            _app_state(run_store, storage),
            _scope(),
            payload,
            generic_input_asset_ids=[],
        )


@pytest.mark.asyncio
async def test_prepare_rejects_negative_prompt_without_guidance() -> None:
    run_store, storage, _pins = _build_store([])
    with pytest.raises(ValueError):
        await prepare_canonical_image_run(
            _app_state(run_store, storage),
            _scope(),
            _payload(NORMAL, settings={"negative_prompt": "blurry"}),
            generic_input_asset_ids=[],
        )


@pytest.mark.asyncio
async def test_prepare_rejects_unknown_setting() -> None:
    run_store, storage, _pins = _build_store([])
    with pytest.raises(ValueError):
        await prepare_canonical_image_run(
            _app_state(run_store, storage),
            _scope(),
            _payload(NORMAL, settings={"cfg_scale": 7}),
            generic_input_asset_ids=[],
        )


@pytest.mark.asyncio
async def test_prepare_rejects_lora_strength_for_non_lora_profile() -> None:
    run_store, storage, _pins = _build_store([])
    with pytest.raises(ValueError):
        await prepare_canonical_image_run(
            _app_state(run_store, storage),
            _scope(),
            _payload(NORMAL, settings={"lora_strength": 1.0}),
            generic_input_asset_ids=[],
        )


@pytest.mark.asyncio
async def test_prepare_stops_unavailable_when_workflow_unverified() -> None:
    run_store, storage, _pins = _build_store([])
    registry = FakeDurableWorkflowRegistry(_all_records(ready=False))
    with pytest.raises(HTTPException) as caught:
        await prepare_canonical_image_run(
            _app_state(run_store, storage, registry=registry),
            _scope(),
            _payload(NORMAL),
            generic_input_asset_ids=[],
        )
    assert caught.value.status_code == 503
    assert caught.value.detail["code"] == "workflow_unavailable"


@pytest.mark.asyncio
async def test_prepare_stops_unavailable_when_workflow_not_registered() -> None:
    run_store, storage, _pins = _build_store([])
    registry = FakeDurableWorkflowRegistry([])
    with pytest.raises(HTTPException) as caught:
        await prepare_canonical_image_run(
            _app_state(run_store, storage, registry=registry),
            _scope(),
            _payload(NORMAL),
            generic_input_asset_ids=[],
        )
    assert caught.value.status_code == 503
    assert caught.value.detail["code"] == "workflow_unavailable"


@pytest.mark.asyncio
async def test_ensure_validates_existing_refs_and_rejects_hash_mismatch() -> None:
    record = _record(NORMAL, "t2i")
    registry = FakeDurableWorkflowRegistry([record])
    selection = {
        **_selection(NORMAL),
        "workflow_definition_id": record["workflow_definition_id"],
        "workflow_version_id": record["workflow_version_id"],
        "workflow_definition_hash": record["definition_hash"],
        "compiled_graph_hash": record["compiled_graph_hash"],
    }
    refs = await _ensure_image_workflow_refs(
        SimpleNamespace(workflow_registry=registry),
        selection,
        scope=_scope(),
        operation="t2i",
    )
    assert refs["workflow_version_id"] == record["workflow_version_id"]
    assert refs["workflow_key"] == NORMAL.workflow

    tampered = {**selection, "compiled_graph_hash": "0" * 64}
    with pytest.raises(HTTPException) as caught:
        await _ensure_image_workflow_refs(
            SimpleNamespace(workflow_registry=registry),
            tampered,
            scope=_scope(),
            operation="t2i",
        )
    assert caught.value.status_code == 503
    assert caught.value.detail["code"] == "workflow_unavailable"


def test_validate_boundary_accepts_native_t2i_and_edit() -> None:
    data_id = _asset_id(1)
    _validate_canonical_image_run_semantics(_payload(NORMAL), _selection(NORMAL))
    _validate_canonical_image_run_semantics(
        _payload(NORMAL, refs=(data_id,)),
        _selection(NORMAL),
    )


def test_validate_boundary_rejects_qwen_workflow_key_on_foreign_selection() -> None:
    foreign = {
        "image_model_selection_id": "ims_0000000000000000",
        "engine_id": "ien_0000000000000000",
        "family_id": "ifm_0000000000000000",
        "model_id": "imd_0000000000000000",
        "workflow_binding": {"workflow": NORMAL.workflow},
    }
    payload = {
        "executor_kind": "comfy",
        "input_asset_ids": [],
        "generation_settings": {},
        "image_selection": foreign,
    }
    with pytest.raises(ValueError):
        _validate_canonical_image_run_semantics(payload, foreign)


# ---------------------------------------------------------------------------
# Real-entry contract: manual _prepare_image_generation_payload and the
# Scenario/Sequence-shaped entry through to a saved Run.
# ---------------------------------------------------------------------------


class FakeRunStoreWithCreate(FakeRunStore):
    """FakeRunStore plus a real in-memory queue for the enqueue step."""

    def __init__(self, assets: dict[str, Any]) -> None:
        super().__init__(assets)
        self._queue = InMemoryRunQueue()
        self.created_requests: list[dict[str, Any]] = []

    async def create_run(
        self, scope: Any, request: Any, *, idempotency_key: str, enqueue: bool = True
    ) -> Any:
        self.created_requests.append(dict(request))
        return await self._queue.create_run(
            scope, request, idempotency_key=idempotency_key, enqueue=enqueue
        )

    async def get_run(self, scope: Any, run_id: str) -> Any:
        return await self._queue.get_run(scope, run_id)


def _manual_app_state(
    run_store: Any = None,
    storage: Any = None,
    registry: Any = None,
    catalog: Any = None,
) -> SimpleNamespace:
    state = _app_state(run_store, storage, registry=registry, catalog=catalog)
    state.image_generation_capabilities = [
        {"enabled": True, "max_input_assets": 10, "max_reference_assets": 10}
    ]
    return state


def _semantic_request(
    profile: QwenImage21ComfyProfile,
    *,
    refs: tuple[str, ...] = (),
    settings: dict[str, Any] | None = None,
    width: int | None = None,
    height: int | None = None,
    narrow: bool = False,
) -> ImageGenerationSemanticRequest:
    """A typed manual/Scenario semantic request for one Qwen selection.

    Narrow requests carry only the selection id plus inherited settings,
    as Scenario/Sequence do; full requests carry the resolved selection.
    """

    kwargs: dict[str, Any] = {
        "prompt": "a lighthouse at dawn",
        "input_asset_ids": refs,
        "attachment_roles": {asset_id: "reference" for asset_id in refs},
        "image_model_selection_id": profile.image_model_selection_id,
        "generation_settings": dict(settings or {}),
    }
    if width is not None:
        kwargs["width"] = width
        kwargs["size_preset_id"] = "custom"
    if height is not None:
        kwargs["height"] = height
        kwargs["size_preset_id"] = "custom"
    return ImageGenerationSemanticRequest(**kwargs)


_QWEN_KEYS = (
    "generation_settings",
    "workflow_key",
    "workflow_version_id",
    "workflow_definition_id",
    "workflow_definition_hash",
    "compiled_graph_hash",
    "compiler_version",
    "input_asset_ids",
    "input_asset_checksums",
    "qwen_image21_comfy_reference_facts",
    "width",
    "height",
)


def _assert_qwen_request_agrees(prepared: dict[str, Any], canonical: dict[str, Any]) -> None:
    for key in _QWEN_KEYS:
        assert prepared.get(key) == canonical.get(key), key
    # The manual entry rebuilds the persisted selection snapshot (capacity
    # keys included, provider labels omitted); the direct boundary keeps
    # the caller's selection.  Compare the qwen-relevant content instead
    # of the whole dict.
    prepared_selection = prepared.get("image_selection") or {}
    canonical_selection = canonical.get("image_selection") or {}
    for field in ("image_model_selection_id", "engine_id", "family_id", "model_id"):
        assert prepared_selection.get(field) == canonical_selection.get(field), field
    assert prepared_selection.get("settings") == canonical_selection.get("settings")
    assert prepared["generation_settings"]["width"] == canonical["generation_settings"]["width"]
    assert prepared["generation_settings"]["height"] == canonical["generation_settings"]["height"]
    assert prepared["image_selection"]["settings"]["width"] == canonical["generation_settings"]["width"]
    assert prepared["image_selection"]["settings"]["height"] == canonical["generation_settings"]["height"]


@pytest.mark.asyncio
async def test_manual_entry_matches_canonical_boundary_edit() -> None:
    first_data = _image_bytes(width=1536, height=1024)
    second_data = _image_bytes(width=512, height=512)
    first, second = _asset_id(1), _asset_id(2)
    run_store, storage, pins = _build_store(
        [(first, first_data, "image/png"), (second, second_data, "image/png")]
    )
    catalog = FakeImageCatalog()
    app_state = _manual_app_state(run_store, storage, catalog=catalog)
    semantic = _semantic_request(NORMAL, refs=(first, second))
    prepared = await _prepare_image_generation_payload(
        semantic, app_state, _scope(), manual_image_request=True
    )
    canonical = await prepare_canonical_image_run(
        _app_state(run_store, storage, catalog=catalog),
        _scope(),
        _payload(NORMAL, refs=(first, second), pins=pins, settings={"seed": prepared["seed"]}),
        generic_input_asset_ids=[first, second],
    )
    _assert_qwen_request_agrees(prepared, canonical)
    assert [fact["asset_id"] for fact in prepared["qwen_image21_comfy_reference_facts"]] == [
        first,
        second,
    ]
    assert prepared["input_asset_checksums"] == pins


@pytest.mark.asyncio
async def test_manual_entry_real_catalog_fails_closed_without_live_comfy() -> None:
    # Real catalog (no fake injected) and no live Comfy adapter: the real
    # registry cannot resolve a native Comfy selection and must fail closed
    # with 503 comfy_unavailable, never silently fall back to another model.
    first_data = _image_bytes(width=640, height=480, format="JPEG", orientation=6)
    second_data = _image_bytes(width=1536, height=1024)
    first, second = _asset_id(1), _asset_id(2)
    run_store, storage, _pins = _build_store(
        [(first, first_data, "image/jpeg"), (second, second_data, "image/png")]
    )
    app_state = _manual_app_state(run_store, storage, catalog=None)
    semantic = _semantic_request(NOCT, refs=(first, second))
    with pytest.raises(HTTPException) as caught:
        await _prepare_image_generation_payload(
            semantic, app_state, _scope(), manual_image_request=True
        )
    assert caught.value.status_code == 503
    assert caught.value.detail["code"] == "comfy_unavailable"


@pytest.mark.asyncio
async def test_manual_entry_portrait_noct_exif6_firstref() -> None:
    # Portrait Noct, first reference is a wide JPEG with EXIF orientation 6,
    # second reference is a wide PNG.
    first_data = _image_bytes(width=640, height=480, format="JPEG", orientation=6)
    second_data = _image_bytes(width=1536, height=1024)
    first, second = _asset_id(1), _asset_id(2)
    run_store, storage, _pins = _build_store(
        [(first, first_data, "image/jpeg"), (second, second_data, "image/png")]
    )
    app_state = _manual_app_state(run_store, storage, catalog=FakeImageCatalog())
    semantic = _semantic_request(NOCT, refs=(first, second))
    prepared = await _prepare_image_generation_payload(
        semantic, app_state, _scope(), manual_image_request=True
    )
    facts = prepared["qwen_image21_comfy_reference_facts"]
    assert [fact["asset_id"] for fact in facts] == [first, second]
    # The first reference is stored 640x480 but post-EXIF 480x640 (portrait).
    assert facts[0]["width"] == 480
    assert facts[0]["height"] == 640
    assert facts[1]["width"] == 1536
    assert facts[1]["height"] == 1024
    expected_width, expected_height = qwen_image21_comfy_expected_edit_dimensions(480, 640)
    assert prepared["generation_settings"]["width"] == expected_width
    assert prepared["generation_settings"]["height"] == expected_height
    assert prepared["width"] == expected_width
    assert prepared["height"] == expected_height
    assert prepared["workflow_key"] == NOCT.workflow_edit
    assert prepared["workflow_version_id"] == f"wfv_{NOCT.key}_image_edit"


@pytest.mark.asyncio
async def test_manual_entry_t2i_draft_dimensions_carried_into_edit() -> None:
    # A t2i draft's 768x768 dimensions are carried into the edit request
    # and must be ignored: edit dimensions derive from the first fact.
    data = _image_bytes(width=1200, height=900)
    asset_id = _asset_id(1)
    run_store, storage, _pins = _build_store([(asset_id, data, "image/png")])
    app_state = _manual_app_state(run_store, storage, catalog=FakeImageCatalog())
    semantic = _semantic_request(
        NORMAL,
        refs=(asset_id,),
        settings={"width": 768, "height": 768},
        width=768,
        height=768,
    )
    prepared = await _prepare_image_generation_payload(
        semantic, app_state, _scope(), manual_image_request=True
    )
    expected_width, expected_height = qwen_image21_comfy_expected_edit_dimensions(1200, 900)
    assert prepared["generation_settings"]["width"] == expected_width
    assert prepared["generation_settings"]["height"] == expected_height
    assert prepared["width"] == expected_width
    assert prepared["height"] == expected_height
    assert prepared["image_selection"]["settings"]["width"] == expected_width


@pytest.mark.asyncio
async def test_manual_entry_narrow_selection_re_resolution_lora() -> None:
    FakeImageCatalog.resolve_requests = []
    catalog = FakeImageCatalog()
    run_store, storage, _pins = _build_store([])
    app_state = _manual_app_state(run_store, storage, catalog=catalog)
    semantic = _semantic_request(
        LORA, settings={"lora_strength": 1.25}, narrow=True
    )
    prepared = await _prepare_image_generation_payload(
        semantic, app_state, _scope(), manual_image_request=True
    )
    assert prepared["generation_settings"]["lora_strength"] == 1.25
    assert prepared["image_selection"]["settings"]["lora_strength"] == 1.25
    assert prepared["workflow_key"] == LORA.workflow
    assert FakeImageCatalog.resolve_requests
    assert FakeImageCatalog.resolve_requests[0]["generation_settings"].get("lora_strength") == 1.25


@pytest.mark.asyncio
async def test_manual_entry_same_name_fake_facts_rejected() -> None:
    # Same asset id, but the stored metadata checksum disagrees with the
    # CAS bytes: the manual entry must reject instead of trusting either.
    data = _image_bytes(width=800, height=600)
    asset_id = _asset_id(1)
    run_store, storage, _pins = _build_store([(asset_id, data, "image/png")])
    run_store._assets[asset_id] = run_store._assets[asset_id].model_copy(
        update={"checksum": "0" * 64}
    )
    app_state = _manual_app_state(run_store, storage, catalog=FakeImageCatalog())
    semantic = _semantic_request(NORMAL, refs=(asset_id,))
    with pytest.raises((ValueError, HTTPException)):
        await _prepare_image_generation_payload(
            semantic, app_state, _scope(), manual_image_request=True
        )


@pytest.mark.asyncio
async def test_manual_entry_rejection_saves_no_run() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage, pins = _build_store([(asset_id, data, "image/png")])
    run_store = FakeRunStoreWithCreate(run_store._assets)
    storage = FakeStorage({FakeStorage.object_key(pins[asset_id]): data})
    app_state = _manual_app_state(run_store, storage, catalog=FakeImageCatalog())
    semantic = _semantic_request(NORMAL, refs=(asset_id,))
    semantic = semantic.model_copy(
        update={"attachment_roles": {asset_id: "mask"}}
    )
    with pytest.raises((ValueError, HTTPException)):
        await _prepare_image_generation_payload(
            semantic, app_state, _scope(), manual_image_request=True
        )
    assert run_store.created_requests == []


@pytest.mark.asyncio
async def test_scenario_entry_saves_run_with_canonical_qwen_request() -> None:
    # Scenario-shaped narrow request through prepare + enqueue to a saved Run.
    data = _image_bytes(width=1200, height=900)
    asset_id = _asset_id(1)
    base_store, storage, pins = _build_store([(asset_id, data, "image/png")])
    run_store = FakeRunStoreWithCreate(base_store._assets)
    catalog = FakeImageCatalog()
    app_state = _manual_app_state(run_store, storage, catalog=catalog)
    semantic = _semantic_request(NOCT, refs=(asset_id,), narrow=True)
    prepared = await _prepare_image_generation_payload(
        semantic, app_state, _scope()
    )
    # _enqueue_prepared_image_generation is a closure inside the app factory
    # and not importable; exercise its exact effects here (JSON round-trip,
    # create_run, response) so the saved Run is the real enqueue contract.
    saved_payload = json.loads(json.dumps(dict(prepared), ensure_ascii=False, default=str))
    created = await run_store.create_run(
        _scope(), saved_payload, idempotency_key="qwen-scenario-test-0001", enqueue=True
    )
    created_run = created.run if hasattr(created, "run") else created
    response = _image_generation_response(created_run)
    assert len(run_store.created_requests) == 1
    saved = run_store.created_requests[0]
    assert saved["input_asset_ids"] == [asset_id]
    assert saved["input_asset_checksums"] == pins
    canonical = await prepare_canonical_image_run(
        _app_state(base_store, storage, catalog=catalog),
        _scope(),
        _payload(NOCT, refs=(asset_id,), pins=pins, settings={"seed": saved["seed"]}),
        generic_input_asset_ids=[asset_id],
    )
    _assert_qwen_request_agrees(saved, canonical)
    assert response.run_id
    fetched = await run_store.get_run(_scope(), response.run_id)
    assert fetched.request_json["input_asset_ids"] == [asset_id]
    assert fetched.request_json["qwen_image21_comfy_reference_facts"] == canonical[
        "qwen_image21_comfy_reference_facts"
    ]

# ---------------------------------------------------------------------------
# Formal-entry contract: manual HTTP, Scenario HTTP, and Sequence through
# the real app factory / real Scenario+Sequence entry to a saved Run.
# ---------------------------------------------------------------------------


def _formal_app(
    *,
    run_store: Any = None,
    storage: Any = None,
    registry: Any = None,
    catalog: Any = None,
    sequence_store: Any = None,
) -> Any:
    """A TestClient-ready app with the fake scoped Store/CAS/Registry."""

    return create_app(
        auth_resolver=FakeScopeResolver(_scope()),
        run_store=run_store,
        storage=storage,
        workflow_registry=registry
        if registry is not None
        else FakeDurableWorkflowRegistry(_all_records()),
        image_catalog=catalog if catalog is not None else FakeImageCatalog(),
        image_generation_capabilities=[
            {"enabled": True, "max_input_assets": 10, "max_reference_assets": 10}
        ],
        sequence_store=sequence_store,
    )


def _http_body(
    profile: QwenImage21ComfyProfile,
    *,
    refs: tuple[str, ...] = (),
    key: str,
    roles: dict[str, str] | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "prompt": "a lighthouse at dawn",
        "idempotency_key": key,
        "image_model_selection_id": profile.image_model_selection_id,
        "input_asset_ids": list(refs),
        "attachment_roles": roles
        if roles is not None
        else {asset_id: "reference" for asset_id in refs},
        "generation_settings": dict(settings or {}),
    }


def _formal_refs(count: int) -> tuple[str, ...]:
    return tuple(_asset_id(index + 1) for index in range(count))


def _formal_entries(count: int) -> list[tuple[str, bytes, str]]:
    # Distinct sizes per reference so the first-reference dimensions are
    # identifiable in the canonical request.
    return [
        (
            _asset_id(index + 1),
            _image_bytes(width=640 + 37 * index, height=480 + 19 * index),
            "image/png",
        )
        for index in range(count)
    ]


def _formal_story() -> dict[str, Any]:
    return {
        "title": "Qwen lighthouse",
        "summary": "A lighthouse at dawn.",
        "scenes": [
            {
                "ordinal": 1,
                "title": "Dawn",
                "description": "A lighthouse at dawn.",
                "visual_prompt": "a lighthouse at dawn",
                "negative_prompt": "",
                "speaker": "",
                "dialogue": "Dawn breaks.",
                "placement": "bottom",
            }
        ],
    }


async def _formal_canonical(
    base_store: Any,
    storage: Any,
    profile: QwenImage21ComfyProfile,
    refs: tuple[str, ...],
    pins: dict[str, str],
    seed: int,
) -> dict[str, Any]:
    return await prepare_canonical_image_run(
        _app_state(base_store, storage, catalog=FakeImageCatalog()),
        _scope(),
        _payload(profile, refs=refs, pins=pins, settings={"seed": seed}),
        generic_input_asset_ids=list(refs),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", PROFILES, ids=[p.key for p in PROFILES])
@pytest.mark.parametrize("count", [0, 1, 2, 10])
async def test_formal_http_manual_entry_saves_run_with_canonical_qwen_request(
    profile: QwenImage21ComfyProfile, count: int
) -> None:
    # Manual formal HTTP/enqueue through create_app/ASGI to a saved Run.
    refs = _formal_refs(count)
    base_store, storage, pins = _build_store(_formal_entries(count))
    run_store = FakeRunStoreWithCreate(base_store._assets)
    client = TestClient(_formal_app(run_store=run_store, storage=storage))
    response = client.post(
        "/api/v1/image-generations",
        json=_http_body(
            profile, refs=refs, key=f"qwen-formal-http-{profile.key}-{count}"
        ),
    )
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    assert len(run_store.created_requests) == 1
    saved = run_store.created_requests[0]
    canonical = await _formal_canonical(base_store, storage, profile, refs, pins, saved["seed"])
    _assert_qwen_request_agrees(saved, canonical)
    fetched = await run_store.get_run(_scope(), run_id)
    assert fetched.request_json["input_asset_ids"] == list(refs)
    assert fetched.request_json["qwen_image21_comfy_reference_facts"] == canonical[
        "qwen_image21_comfy_reference_facts"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "eleven",
        "duplicate",
        "non_reference_role",
        "tampered_checksum",
        "out_of_scope",
        "unverified",
    ],
)
async def test_formal_http_manual_entry_rejects_without_saving_run(case: str) -> None:
    asset_id = _asset_id(1)
    base_store, storage, _pins = _build_store(
        [(asset_id, _image_bytes(width=640, height=480), "image/png")]
    )
    refs: tuple[str, ...] = (asset_id,)
    roles: dict[str, str] | None = None
    registry: Any = None
    if case == "eleven":
        refs = _formal_refs(11)
        base_store, storage, _pins = _build_store(_formal_entries(11))
    elif case == "duplicate":
        refs = (asset_id, asset_id)
    elif case == "non_reference_role":
        roles = {asset_id: "mask"}
    elif case == "tampered_checksum":
        # The stored bytes no longer match the metadata checksum/size, so
        # the server-side CAS fact resolution must reject the reference.
        key = next(iter(storage._blobs))
        storage._blobs[key] = _image_bytes(width=800, height=600)
    elif case == "out_of_scope":
        base_store._assets[asset_id] = base_store._assets[asset_id].model_copy(
            update={"workspace_id": "wsp_0000000000000002"}
        )
    elif case == "unverified":
        registry = FakeDurableWorkflowRegistry(_all_records(ready=False))
    run_store = FakeRunStoreWithCreate(base_store._assets)
    client = TestClient(
        _formal_app(run_store=run_store, storage=storage, registry=registry)
    )
    response = client.post(
        "/api/v1/image-generations",
        json=_http_body(
            NORMAL, refs=refs, key=f"qwen-formal-reject-{case}", roles=roles
        ),
    )
    assert response.status_code == (503 if case == "unverified" else 422), response.text
    assert run_store.created_requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", PROFILES, ids=[p.key for p in PROFILES])
@pytest.mark.parametrize("count", [0, 1, 2, 10])
async def test_formal_http_scenario_entry_saves_run_with_canonical_qwen_request(
    profile: QwenImage21ComfyProfile, count: int
) -> None:
    # Real Scenario HTTP draft + generate through _queue_scenario_runs.
    refs = _formal_refs(count)
    base_store, storage, pins = _build_store(_formal_entries(count))
    run_store = FakeRunStoreWithCreate(base_store._assets)
    client = TestClient(_formal_app(run_store=run_store, storage=storage))
    draft = client.post(
        "/api/v1/scenarios",
        json={
            "character": {"name": "Test Character"},
            "scene_count": 1,
            "image_model_selection_id": profile.image_model_selection_id,
            "mode": "preset",
            "story": _formal_story(),
        },
    )
    assert draft.status_code == 201, draft.text
    scenario_id = draft.json()["id"]
    generated = client.post(
        f"/api/v1/scenarios/{scenario_id}/generate",
        json={"input_asset_ids": list(refs), "generation_settings": {}},
    )
    assert generated.status_code == 202, generated.text
    runs = generated.json()["runs"]
    assert len(runs) == 1
    run_id = runs[0]["run_id"]
    assert len(run_store.created_requests) == 1
    saved = run_store.created_requests[0]
    canonical = await _formal_canonical(base_store, storage, profile, refs, pins, saved["seed"])
    _assert_qwen_request_agrees(saved, canonical)
    fetched = await run_store.get_run(_scope(), run_id)
    assert fetched.request_json["input_asset_ids"] == list(refs)
    assert fetched.request_json["qwen_image21_comfy_reference_facts"] == canonical[
        "qwen_image21_comfy_reference_facts"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", PROFILES, ids=[p.key for p in PROFILES])
@pytest.mark.parametrize("count", [0, 1, 2, 10])
async def test_formal_sequence_entry_saves_run_with_canonical_qwen_request(
    profile: QwenImage21ComfyProfile, count: int
) -> None:
    # Real Sequence entry: create_app installs the real enricher
    # (build_sequence_run_enricher(_prepare_sequence_semantic)) on the
    # injected PostgresSequenceService; _queue_existing_run then saves a Run.
    refs = _formal_refs(count)
    base_store, storage, pins = _build_store(_formal_entries(count))
    run_store = FakeRunStoreWithCreate(base_store._assets)
    sequence_store = PostgresSequenceService(lambda: None, run_store=run_store)
    app = _formal_app(
        run_store=run_store, storage=storage, sequence_store=sequence_store
    )
    assert app is not None
    assert sequence_store.run_request_enricher is not None
    scene = StoryScene(
        ordinal=1,
        title="Dawn",
        description="A lighthouse at dawn.",
        visual_prompt="a lighthouse at dawn",
        negative_prompt="",
        speaker="",
        dialogue="Dawn breaks.",
        placement="bottom",
    )
    request = build_scene_run_request(
        scenario_id="scn_0000000000000001",
        scene_id="scene_0000000000000001",
        scene=scene,
        image_model_selection_id=profile.image_model_selection_id,
        # The real catalog resolves qwen selections with capacity 10; the
        # hand-built selection must carry the same capacity, else the
        # snapshot defaults max_reference_assets to 3 and SceneRunRequest
        # rejects more than 3 references.
        resolved_selection={**_selection(profile), "max_input_assets": 10, "max_reference_assets": 10},
        generation_settings={},
        input_asset_ids=list(refs),
    )
    queued = await sequence_store.for_scope(_scope())._queue_existing_run(request)
    run_id = queued["run_id"] if isinstance(queued, Mapping) else queued.run.run_id
    assert len(run_store.created_requests) == 1
    saved = run_store.created_requests[0]
    canonical = await _formal_canonical(base_store, storage, profile, refs, pins, saved["seed"])
    _assert_qwen_request_agrees(saved, canonical)
    fetched = await run_store.get_run(_scope(), run_id)
    assert fetched.request_json["input_asset_ids"] == list(refs)
    assert fetched.request_json["qwen_image21_comfy_reference_facts"] == canonical[
        "qwen_image21_comfy_reference_facts"
    ]


def _native_qwen_comfy_adapter() -> FakeComfyAdapter:
    """Fake adapter carrying the native Qwen Comfy live enum/capabilities.

    The enum values come from the product profiles (the source of truth):
    every profile UNET/CLIP/VAE/LoRA filename, the CLIP type, and the
    euler/simple sampler/scheduler.  The adapter only stands in for live
    ComfyUI; the real builtin catalog stays in place.
    """
    unets = sorted({p.unet_filename for p in PROFILES})
    loras = sorted({p.lora_filename for p in PROFILES if p.has_lora and p.lora_filename})
    clips = sorted({p.clip_filename for p in PROFILES})
    vaes = sorted({p.vae_filename for p in PROFILES})
    samplers = sorted({p.sampler_name for p in PROFILES})
    schedulers = sorted({p.scheduler for p in PROFILES})
    return FakeComfyAdapter(
        unet_names=tuple(unets),
        lora_names=tuple(loras),
        sampler_names=tuple(samplers),
        scheduler_names=tuple(schedulers),
        extra_node_classes=(
            "CLIPLoader",
            "VAELoader",
            "TextEncodeQwenImage21",
            "EmptyLatentImage",
            "LoadImage",
            "VAEDecode",
            "SaveImage",
        ),
        extra_node_input_enums={
            "CLIPLoader": {
                "clip_name": tuple(clips),
                "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": tuple(vaes)},
        },
    )


@pytest.mark.asyncio
async def test_formal_http_manual_entry_resolves_real_catalog_qwen_selection(
    tmp_path: Any,
) -> None:
    # One normal case through the real builtin catalog, proven native.
    # The selection is the NORMAL profile's formal native opaque ID (strict
    # equality, not a loose provider/max-ref filter that also matches the
    # existing Diffusers Qwen remote entry); it resolves to the NORMAL
    # profile, and executor_kind=comfy / transport=local are asserted.
    # The catalog itself stays the real builtin one.  Only the live Comfy
    # inventory is faked: the adapter carries the native enum/capabilities
    # derived from the product profiles, and the workflow registry is the
    # scoped verified record fixture.  No readiness patch is used: native
    # Comfy availability comes from the injected capabilities, and the
    # model-weights readiness gate does not apply to the comfy entry.
    # The saved Run is asserted field by field against concrete expected
    # values (no None==None equivalence): the reference facts really exist
    # with the real asset id/checksum/dimensions/MIME, the pins equal the
    # real-bytes pins, and the image_edit workflow refs plus the all-layer
    # dimensions match the canonical prepare.
    scope = _scope()
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)
    app = create_app(
        queue=queue,
        scope=scope,
        storage=storage,
        auth_resolver=FakeScopeResolver(scope),
        adapter=_native_qwen_comfy_adapter(),
        workflow_registry=FakeDurableWorkflowRegistry(_all_records()),
        image_generation_capabilities=[{"enabled": True, "max_input_assets": 10, "max_reference_assets": 10}],
    )
    client = TestClient(app)
    catalog = client.get("/api/v1/image-generation/catalog").json()
    # Strict match to the NORMAL profile's formal native opaque ID.
    model = next(
        item
        for item in catalog["selections"]
        if item.get("image_model_selection_id") == NORMAL.image_model_selection_id
    )
    assert model["provider_family"] == "qwen"
    assert model["executor_kind"] == "comfy"
    assert model["transport"] == "local"
    assert model["max_reference_assets"] == 10
    assert model["available"] is True
    assert model["issues"] == []
    profile = resolve_qwen_image21_comfy_profile(model)
    assert profile is not None
    assert profile.key == "qwen21-comfy-normal"
    data = _image_bytes(width=640, height=480)
    upload = client.post(
        "/api/v1/assets/upload",
        content=data,
        headers={
            "Content-Type": "image/png",
            "X-Asset-Label": "qwen-reference-0.png",
        },
    )
    assert upload.status_code == 201, upload.text
    asset_id = upload.json()["asset_id"]
    pins = {asset_id: hashlib.sha256(data).hexdigest()}
    response = client.post(
        "/api/v1/image-generations",
        json={
            "prompt": "a lighthouse at dawn",
            "idempotency_key": "qwen-formal-real-catalog-01",
            "image_model_selection_id": model["image_model_selection_id"],
            "input_asset_ids": [asset_id],
            "attachment_roles": {asset_id: "reference"},
            "generation_settings": {},
        },
    )
    assert response.status_code == 202, response.text
    run_id = response.json()["run_id"]
    saved = (await queue.get_run(scope, run_id)).request_json
    resolved = _resolve_image_selection(
        app.state.studio, model["image_model_selection_id"], {}
    )
    if inspect.isawaitable(resolved):
        resolved = await resolved
    # _resolve_image_selection returns (selection, catalog).
    selection = resolved[0] if isinstance(resolved, tuple) else resolved
    assert isinstance(selection, dict)
    assert selection["executor_kind"] == "comfy"
    assert selection["transport"] == "local"
    resolved_profile = resolve_qwen_image21_comfy_profile(selection)
    assert resolved_profile is not None
    assert resolved_profile.key == "qwen21-comfy-normal"
    canonical = await prepare_canonical_image_run(
        app.state.studio,
        scope,
        {
            "executor_kind": "comfy",
            "prompt": "a lighthouse at dawn",
            "input_asset_ids": [asset_id],
            "attachment_roles": {asset_id: "reference"},
            "image_semantics": {},
            "generation_settings": {"seed": saved["seed"]},
            "image_selection": selection,
            "input_asset_checksums": pins,
        },
        generic_input_asset_ids=[asset_id],
    )
    # Explicit presence + concrete-value asserts (no None==None).
    facts = saved.get("qwen_image21_comfy_reference_facts")
    assert isinstance(facts, list) and len(facts) == 1
    fact = facts[0]
    assert fact["asset_id"] == asset_id
    assert fact["checksum"] == hashlib.sha256(data).hexdigest()
    assert fact["width"] == 640
    assert fact["height"] == 480
    assert fact["mime_type"] == "image/png"
    assert saved.get("input_asset_checksums") == pins
    expected_w, expected_h = qwen_image21_comfy_expected_edit_dimensions(640, 480)
    assert saved["generation_settings"]["width"] == expected_w
    assert saved["generation_settings"]["height"] == expected_h
    assert saved["image_selection"]["settings"]["width"] == expected_w
    assert saved["image_selection"]["settings"]["height"] == expected_h
    assert saved["generation_settings"] == saved["image_selection"]["settings"]
    assert saved["generation_settings"] == canonical["generation_settings"]
    assert saved["image_selection"]["settings"] == canonical["image_selection"]["settings"]
    assert saved["workflow_definition_id"] == "wfd_qwen21-comfy-normal_image_edit"
    assert saved["workflow_version_id"] == "wfv_qwen21-comfy-normal_image_edit"
    assert saved["workflow_hash"] == canonical["workflow_hash"]
    assert len(saved["workflow_hash"]) == 64
    assert saved["compiler_version"] == "studio-compiler/1"
    assert saved["workflow_definition_id"] == canonical["workflow_definition_id"]
    assert saved["workflow_version_id"] == canonical["workflow_version_id"]
    assert saved["compiler_version"] == canonical["compiler_version"]
    _assert_qwen_request_agrees(saved, canonical)


@pytest.mark.asyncio
async def test_omitted_seed_derives_from_scoped_idempotency_key_and_zero_is_explicit(monkeypatch) -> None:
    run_store, storage, _ = _build_store([])
    app_state = _app_state(run_store, storage)
    key = "qwen-seed-contract-0001"
    async def prepare(request, selected_key):
        return await prepare_canonical_image_run(app_state, _scope(), request, idempotency_key=selected_key)
    first = await prepare(_payload(NOCT), key)
    replay = await prepare(_payload(NOCT), key)
    different = await prepare(_payload(NOCT), "qwen-seed-contract-0002")
    expected = int.from_bytes(hashlib.sha256(f"qwen-image21-comfy-seed:{WORKSPACE_ID}:{PROJECT_ID}:{key}".encode()).digest()[:8], "big") & (2**63 - 1)
    assert first["seed"] == replay["seed"] == expected
    assert first["generation_settings"] == replay["generation_settings"]
    assert different["seed"] != expected
    explicit = await prepare(_payload(NOCT, settings={"seed": 0}), key)
    assert explicit["seed"] == explicit["generation_settings"]["seed"] == 0
    import apps.api.main as api_main
    seen = []
    monkeypatch.setattr(api_main.secrets, "randbelow", lambda bound: seen.append(bound) or 12345)
    no_key = await prepare(_payload(NOCT), None)
    assert no_key["seed"] == 12345
    assert seen == [2**63]


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", PROFILES, ids=[p.key for p in PROFILES])
async def test_omitted_and_explicit_cfg_follow_operation(profile) -> None:
    asset_id = _asset_id(1)
    run_store, storage, pins = _build_store([(asset_id, _image_bytes(), "image/png")])
    app_state = _app_state(run_store, storage)
    t2i = await prepare_canonical_image_run(app_state, _scope(), _payload(profile), idempotency_key="qwen-cfg-t2i-0001")
    edit = await prepare_canonical_image_run(app_state, _scope(), _payload(profile, refs=(asset_id,), pins=pins), idempotency_key="qwen-cfg-edit-001")
    explicit = await prepare_canonical_image_run(app_state, _scope(), _payload(profile, refs=(asset_id,), pins=pins, settings={"cfg": 2.0}), idempotency_key="qwen-cfg-edit-002")
    assert t2i["generation_settings"]["cfg"] == profile.default_cfg
    assert edit["generation_settings"]["cfg"] == 1.0
    assert explicit["generation_settings"]["cfg"] == 2.0


def test_http_replay_without_seed_returns_same_run() -> None:
    base_store, storage, _ = _build_store([])
    run_store = FakeRunStoreWithCreate(base_store._assets)
    client = TestClient(_formal_app(run_store=run_store, storage=storage))
    body = _http_body(NOCT, key="qwen-http-seed-replay-0001")
    first = client.post("/api/v1/image-generations", json=body)
    second = client.post("/api/v1/image-generations", json=body)
    assert first.status_code == second.status_code == 202
    assert first.json()["run_id"] == second.json()["run_id"]
    expected = int.from_bytes(hashlib.sha256(f"qwen-image21-comfy-seed:{WORKSPACE_ID}:{PROJECT_ID}:{body['idempotency_key']}".encode()).digest()[:8], "big") & (2**63 - 1)
    assert run_store.created_requests[0]["seed"] == expected
