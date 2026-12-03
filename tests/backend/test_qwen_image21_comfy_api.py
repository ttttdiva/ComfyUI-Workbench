"""Qwen-Image-2.1 Comfy reference facts resolved from CAS (API side).

Fake scoped RunStore/CAS only: in-memory fixtures, no real images,
models, GPU, database, or network.
"""

from __future__ import annotations

import copy
import hashlib
import io
import os
from typing import Any

import pytest
from generation_studio.domain import (
    AssetMetadata,
    AssetState,
    MembershipRole,
    ScopeContext,
)
from generation_studio.image_provider import IMAGE_INPUT_MAX_BYTES
from generation_studio.qwen_image21_comfy_api import (
    QwenImage21ComfyApiError,
    resolve_qwen_image21_comfy_reference_facts,
)
from PIL import Image

WORKSPACE_ID = "wsp_0000000000000001"
PROJECT_ID = "prj_0000000000000001"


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
    description: str | None = None,
    frames: int = 1,
) -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", (width, height), "red")
    save_kwargs: dict[str, object] = {}
    if orientation is not None or description is not None:
        exif = Image.Exif()
        if orientation is not None:
            exif[274] = orientation
        if description is not None:
            exif[270] = description
        save_kwargs["exif"] = exif
    if frames > 1:
        extra = Image.new("RGB", (width, height), "blue")
        save_kwargs["save_all"] = True
        save_kwargs["append_images"] = [extra]
        save_kwargs["duration"] = 100
        save_kwargs["loop"] = 0
    image.save(buffer, format, **save_kwargs)
    return buffer.getvalue()


def _noise_png_bytes(width: int = 2048, height: int = 2048) -> bytes:
    raw = os.urandom(width * height * 3)
    image = Image.frombytes("RGB", (width, height), raw)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def _metadata_field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


class FakeRunStore:
    """Scoped in-memory RunStore mirroring the real resolver contract."""

    def __init__(
        self,
        assets: dict[str, Any],
        *,
        enforce_scope: bool = True,
        missing: str = "raise",
    ) -> None:
        self._assets = dict(assets)
        self.enforce_scope = enforce_scope
        self.missing = missing
        self.resolve_calls: list[str] = []

    def _lookup(self, scope: Any, asset_id: str) -> Any | None:
        self.resolve_calls.append(asset_id)
        if scope is None or getattr(scope, "project_id", None) is None:
            raise ValueError("project scope is required")
        asset = self._assets.get(asset_id)
        if asset is None:
            if self.missing == "none":
                return None
            raise ValueError("asset not found")
        if self.enforce_scope:
            workspace_id = _metadata_field(asset, "workspace_id")
            project_id = _metadata_field(asset, "project_id")
            if workspace_id != scope.workspace_id or project_id != scope.project_id:
                raise ValueError("asset not found")
        return asset

    async def resolve_asset_metadata(self, scope: Any, asset_id: str) -> Any | None:
        return self._lookup(scope, asset_id)


class SyncFakeRunStore(FakeRunStore):
    """Same contract, but with a synchronous resolver."""

    def resolve_asset_metadata(self, scope: Any, asset_id: str) -> Any | None:
        return self._lookup(scope, asset_id)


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


class FailingStorage(FakeStorage):
    """CAS whose reads always fail."""

    def open(self, storage_key: str) -> io.BytesIO:
        self.open_calls.append(storage_key)
        raise OSError("disk unavailable")


def _make_asset(
    asset_id: str,
    data: bytes,
    mime_type: str,
    *,
    state: AssetState = AssetState.READY,
    workspace_id: str = WORKSPACE_ID,
    project_id: str = PROJECT_ID,
    storage_key: str | None = None,
    byte_size: int | None = None,
    width: int | None = None,
    height: int | None = None,
    checksum: str | None = None,
) -> AssetMetadata:
    digest = hashlib.sha256(data).hexdigest()
    return AssetMetadata(
        asset_id=asset_id,
        workspace_id=workspace_id,
        project_id=project_id,
        checksum=digest if checksum is None else checksum,
        mime_type=mime_type,
        byte_size=len(data) if byte_size is None else byte_size,
        width=width,
        height=height,
        storage_key=FakeStorage.object_key(digest) if storage_key is None else storage_key,
        state=state,
    )


def _build(
    entries: list[tuple[str, bytes, str, dict[str, Any]]],
    *,
    enforce_scope: bool = True,
    missing: str = "raise",
) -> tuple[FakeRunStore, FakeStorage]:
    assets: dict[str, Any] = {}
    blobs: dict[str, bytes] = {}
    for asset_id, data, mime_type, kwargs in entries:
        metadata = _make_asset(asset_id, data, mime_type, **kwargs)
        assets[asset_id] = metadata
        blobs[metadata.storage_key] = data
    return (
        FakeRunStore(assets, enforce_scope=enforce_scope, missing=missing),
        FakeStorage(blobs),
    )


def _pins(entries: list[tuple[str, bytes, str, dict[str, Any]]]) -> dict[str, str]:
    return {asset_id: hashlib.sha256(data).hexdigest() for asset_id, data, _, _ in entries}


def _fact(asset_id: str, data: bytes, mime_type: str, width: int, height: int) -> dict[str, Any]:
    return {
        "asset_id": asset_id,
        "checksum": hashlib.sha256(data).hexdigest(),
        "width": width,
        "height": height,
        "mime_type": mime_type,
    }


async def test_empty_input_returns_empty_list_without_touching_stores() -> None:
    run_store, storage = _build([])
    assert (
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [], run_store=run_store, storage=storage
        )
        == []
    )
    assert run_store.resolve_calls == []
    assert storage.open_calls == []


async def test_empty_input_needs_no_stores() -> None:
    assert (
        await resolve_qwen_image21_comfy_reference_facts(None, [], run_store=None, storage=None)
        == []
    )


async def test_single_png_fact() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {})])
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(), [asset_id], run_store=run_store, storage=storage
    )
    assert facts == [_fact(asset_id, data, "image/png", 640, 480)]
    assert set(facts[0]) == {"asset_id", "checksum", "width", "height", "mime_type"}


async def test_two_references_keep_request_order() -> None:
    jpeg = _image_bytes(format="JPEG", width=320, height=240)
    png = _image_bytes(width=640, height=480)
    first, second = _asset_id(1), _asset_id(2)
    run_store, storage = _build(
        [
            (first, jpeg, "image/jpeg", {}),
            (second, png, "image/png", {}),
        ]
    )
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(), [second, first], run_store=run_store, storage=storage
    )
    assert facts == [
        _fact(second, png, "image/png", 640, 480),
        _fact(first, jpeg, "image/jpeg", 320, 240),
    ]


async def test_ten_references() -> None:
    entries: list[tuple[str, bytes, str, dict[str, Any]]] = []
    ids: list[str] = []
    for index in range(10):
        asset_id = _asset_id(index + 1)
        ids.append(asset_id)
        entries.append(
            (
                asset_id,
                _image_bytes(width=64 + index * 16, height=48 + index * 8),
                "image/png",
                {},
            )
        )
    run_store, storage = _build(entries)
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(), ids, run_store=run_store, storage=storage
    )
    assert [fact["asset_id"] for fact in facts] == ids
    assert facts[9]["width"] == 64 + 9 * 16
    assert facts[9]["height"] == 48 + 9 * 8


async def test_webp_fact() -> None:
    data = _image_bytes(format="WEBP", width=100, height=80)
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/webp", {})])
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(), [asset_id], run_store=run_store, storage=storage
    )
    assert facts == [_fact(asset_id, data, "image/webp", 100, 80)]


@pytest.mark.parametrize("orientation", [5, 6, 7, 8])
async def test_exif_orientation_swaps_dimensions(orientation: int) -> None:
    data = _image_bytes(format="JPEG", orientation=orientation)
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/jpeg", {})])
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(), [asset_id], run_store=run_store, storage=storage
    )
    assert (facts[0]["width"], facts[0]["height"]) == (480, 640)


async def test_jpeg_mime_with_parameters_is_normalized() -> None:
    data = _image_bytes(format="JPEG")
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "Image/JPEG; charset=binary", {})])
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(), [asset_id], run_store=run_store, storage=storage
    )
    assert facts[0]["mime_type"] == "image/jpeg"


async def test_matching_pins_are_accepted() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    entries = [(asset_id, data, "image/png", {})]
    run_store, storage = _build(entries)
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(),
        [asset_id],
        run_store=run_store,
        storage=storage,
        expected_checksums=_pins(entries),
    )
    assert facts == [_fact(asset_id, data, "image/png", 640, 480)]


async def test_matching_metadata_dimensions_and_size_are_accepted() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {"width": 640, "height": 480})])
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(), [asset_id], run_store=run_store, storage=storage
    )
    assert facts == [_fact(asset_id, data, "image/png", 640, 480)]


async def test_metadata_is_not_mutated_and_only_reads_happen() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {})])
    metadata = run_store._assets[asset_id]
    before = copy.deepcopy(metadata.model_dump(mode="json"))
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(), [asset_id], run_store=run_store, storage=storage
    )
    assert len(facts) == 1
    assert metadata.model_dump(mode="json") == before
    assert run_store.resolve_calls == [asset_id]
    assert storage.open_calls == [metadata.storage_key]


async def test_dict_metadata_is_accepted() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    digest = hashlib.sha256(data).hexdigest()
    metadata = {
        "asset_id": asset_id,
        "workspace_id": WORKSPACE_ID,
        "project_id": PROJECT_ID,
        "checksum": digest,
        "mime_type": "image/png",
        "byte_size": len(data),
        "width": 640,
        "height": 480,
        "storage_key": FakeStorage.object_key(digest),
        "state": "ready",
    }
    run_store = FakeRunStore({asset_id: metadata})
    storage = FakeStorage({metadata["storage_key"]: data})
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(), [asset_id], run_store=run_store, storage=storage
    )
    assert facts == [_fact(asset_id, data, "image/png", 640, 480)]


async def test_synchronous_resolver_is_accepted() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    metadata = _make_asset(asset_id, data, "image/png")
    run_store = SyncFakeRunStore({asset_id: metadata})
    storage = FakeStorage({metadata.storage_key: data})
    facts = await resolve_qwen_image21_comfy_reference_facts(
        _scope(), [asset_id], run_store=run_store, storage=storage
    )
    assert facts == [_fact(asset_id, data, "image/png", 640, 480)]


async def test_eleven_references_are_rejected() -> None:
    ids = [_asset_id(index + 1) for index in range(11)]
    run_store, storage = _build([])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), ids, run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "reference_limit"


async def test_duplicate_asset_ids_are_rejected() -> None:
    asset_id = _asset_id(1)
    run_store, storage = _build([])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id, asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "duplicate_asset_id"


@pytest.mark.parametrize(
    "bad_id", ["not-an-id", "ast_short", "", "AST_0000000000000001", 123, [], {}]
)
async def test_invalid_asset_ids_are_rejected(bad_id: Any) -> None:
    run_store, storage = _build([])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [bad_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "invalid_asset_id"


async def test_bare_string_asset_ids_are_rejected() -> None:
    run_store, storage = _build([])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), _asset_id(1), run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "invalid_asset_ids"


async def test_missing_asset_is_rejected_when_resolver_raises() -> None:
    asset_id = _asset_id(1)
    run_store, storage = _build([])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "asset_unavailable"


async def test_missing_asset_is_rejected_when_resolver_returns_none() -> None:
    asset_id = _asset_id(1)
    run_store, storage = _build([], missing="none")
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "asset_unavailable"


async def test_out_of_scope_metadata_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build(
        [(asset_id, data, "image/png", {"workspace_id": "wsp_0000000000000002"})],
        enforce_scope=False,
    )
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "asset_out_of_scope"


@pytest.mark.parametrize(
    "state", [AssetState.UPLOADING, AssetState.QUARANTINED, AssetState.TRASHED]
)
async def test_non_ready_asset_is_rejected(state: AssetState) -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {"state": state})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "asset_not_ready"


@pytest.mark.parametrize("mime_type", ["text/plain", "application/pdf", "image/gif"])
async def test_non_image_mime_is_rejected(mime_type: str) -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, mime_type, {})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "unsupported_mime_type"


async def test_mime_spoof_is_rejected_without_exif_text() -> None:
    marker = "marker-exif-text-82330925"
    data = _image_bytes(format="JPEG", description=marker)
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "mime_mismatch"
    assert marker not in str(excinfo.value)


async def test_animated_webp_is_rejected() -> None:
    data = _image_bytes(format="WEBP", frames=2)
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/webp", {})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "multi_frame"


async def test_corrupt_bytes_are_rejected() -> None:
    data = _image_bytes()[:100]
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "invalid_image"


async def test_empty_cas_bytes_are_rejected() -> None:
    data = b""
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "empty_input"


async def test_oversized_bytes_are_rejected_at_the_read_cap() -> None:
    data = _image_bytes()
    assert len(data) > 64
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {"byte_size": 10})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage, max_bytes=64
        )
    assert excinfo.value.code == "asset_too_large"
    assert storage.open_calls == [run_store._assets[asset_id].storage_key]


async def test_oversized_metadata_byte_size_is_rejected_before_reading() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {"byte_size": 100})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage, max_bytes=64
        )
    assert excinfo.value.code == "asset_too_large"
    assert storage.open_calls == []


async def test_default_limit_rejects_large_image() -> None:
    data = _noise_png_bytes()
    assert len(data) > IMAGE_INPUT_MAX_BYTES
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "asset_too_large"
    assert storage.open_calls == []


async def test_metadata_checksum_mismatch_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build(
        [
            (
                asset_id,
                data,
                "image/png",
                {
                    "checksum": "0" * 64,
                    "storage_key": FakeStorage.object_key("0" * 64),
                },
            )
        ]
    )
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "checksum_mismatch"


async def test_storage_key_mismatch_is_rejected_without_leaking_the_key() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    wrong_key = FakeStorage.object_key("f" * 64)
    run_store, storage = _build([(asset_id, data, "image/png", {"storage_key": wrong_key})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "storage_key_mismatch"
    assert wrong_key not in str(excinfo.value)
    assert "objects/sha256" not in str(excinfo.value)
    assert storage.open_calls == []


async def test_missing_storage_key_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    metadata = _make_asset(asset_id, data, "image/png")
    metadata_dict = metadata.model_dump(mode="json")
    metadata_dict["storage_key"] = ""
    run_store = FakeRunStore({asset_id: metadata_dict})
    storage = FakeStorage({metadata.storage_key: data})
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "storage_key_unavailable"


async def test_missing_cas_object_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    metadata = _make_asset(asset_id, data, "image/png")
    run_store = FakeRunStore({asset_id: metadata})
    storage = FakeStorage({})
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "asset_bytes_unavailable"


async def test_storage_open_failure_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    metadata = _make_asset(asset_id, data, "image/png")
    run_store = FakeRunStore({asset_id: metadata})
    storage = FailingStorage({metadata.storage_key: data})
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "asset_bytes_unavailable"


@pytest.mark.parametrize(
    "pins",
    [
        {"wrong": "pin"},
        {},
    ],
)
async def test_pin_set_mismatch_is_rejected(pins: dict[str, str]) -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    entries = [(asset_id, data, "image/png", {})]
    run_store, storage = _build(entries)
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(),
            [asset_id],
            run_store=run_store,
            storage=storage,
            expected_checksums=pins,
        )
    assert excinfo.value.code == "pin_mismatch"


async def test_pin_value_mismatch_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    entries = [(asset_id, data, "image/png", {})]
    run_store, storage = _build(entries)
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(),
            [asset_id],
            run_store=run_store,
            storage=storage,
            expected_checksums={asset_id: "0" * 64},
        )
    assert excinfo.value.code == "pin_mismatch"


async def test_metadata_dimension_mismatch_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {"width": 320, "height": 240})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "metadata_mismatch"


async def test_metadata_byte_size_mismatch_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {"byte_size": len(data) + 1})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "metadata_mismatch"


async def test_missing_resolver_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    _, storage = _build([(asset_id, data, "image/png", {})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=object(), storage=storage
        )
    assert excinfo.value.code == "resolver_unavailable"


async def test_missing_storage_open_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, _ = _build([(asset_id, data, "image/png", {})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=object()
        )
    assert excinfo.value.code == "storage_unavailable"


@pytest.mark.parametrize(
    "max_bytes", [0, -1, True, IMAGE_INPUT_MAX_BYTES + 1, IMAGE_INPUT_MAX_BYTES * 3]
)
async def test_invalid_max_bytes_is_rejected(max_bytes: Any) -> None:
    run_store, storage = _build([])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [], run_store=run_store, storage=storage, max_bytes=max_bytes
        )
    assert excinfo.value.code == "invalid_byte_limit"


async def test_zero_metadata_byte_size_is_rejected() -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {"byte_size": 0})])
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "metadata_mismatch"


@pytest.mark.parametrize(
    "storage_key",
    [
        "/synthetic.png",
        "C:/synthetic.png",
        "../synthetic.png",
        "objects//synthetic.png",
        "objects/./synthetic.png",
        "objects\\synthetic.png",
        "objects/synthetic\n.png",
    ],
)
async def test_unsafe_storage_key_without_deriver_is_rejected(storage_key: str) -> None:
    data = _image_bytes()
    asset_id = _asset_id(1)
    run_store, storage = _build([(asset_id, data, "image/png", {})])
    row = run_store._assets[asset_id].model_dump(mode="python")
    row["storage_key"] = storage_key
    run_store._assets[asset_id] = row
    storage.object_key = None
    with pytest.raises(QwenImage21ComfyApiError) as excinfo:
        await resolve_qwen_image21_comfy_reference_facts(
            _scope(), [asset_id], run_store=run_store, storage=storage
        )
    assert excinfo.value.code == "storage_key_mismatch"
    assert storage.open_calls == []
