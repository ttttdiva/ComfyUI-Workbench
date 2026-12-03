"""Qwen-Image-2.1 ComfyUI reference facts resolved from CAS (API side).

Minimal helper: given an ordered list of opaque
reference Asset IDs, verify each one against the existing scoped
RunStore/CAS and return the frozen facts the worker-side envelope
expects.

Signature (the only public entry point)::

    async def resolve_qwen_image21_comfy_reference_facts(
        scope,
        asset_ids,
        *,
        run_store,
        storage,
        expected_checksums=None,
        max_bytes=IMAGE_INPUT_MAX_BYTES,
    ) -> list[dict[str, Any]]

``scope`` is the caller's existing ``ScopeContext`` (workspace/project).
``run_store`` must expose the existing
``resolve_asset_metadata(scope, asset_id)`` read (sync or async) and
``storage`` the existing CAS ``open(storage_key)`` context manager plus
the optional ``object_key(checksum)`` derivation.  The helper performs
read-only verification only: it never writes metadata, never touches
the database beyond the resolver read, never touches models, profiles,
workflows, the catalog, readiness, execution, the runner, or the UI.
``apps/api/main.py`` calls it from ``prepare_canonical_image_run`` to
pin the server-private reference facts on the canonical request.

Per asset, in request order:

* the ID is an opaque ``ast_`` ID and the list holds at most
  ``QWEN_IMAGE21_COMFY_MAX_REFERENCES`` (10) unique IDs;
* the resolved metadata must belong to the scope, be ``ready``, carry
  an allowed image MIME type, a lowercase SHA-256 checksum, and a
  relative storage key that matches ``storage.object_key(checksum)``
  when the storage exposes it;
* at most ``max_bytes`` (default the existing ``IMAGE_INPUT_MAX_BYTES``)
  are read through ``storage.open`` inside ``asyncio.to_thread``, and
  the real SHA-256 of those exact bytes must match the metadata
  checksum and, when given, the existing ``input_asset_checksums`` pin;
* the accepted ``inspect_qwen_image21_reference`` checks the real
  MIME type, single-frame shape, and EXIF Orientation of the same
  bytes; metadata width/height/byte size must agree with what was read.

The return is one fact dict per asset, in request order::

    {"asset_id": ..., "checksum": ..., "width": ..., "height": ..., "mime_type": ...}

An empty input returns ``[]`` without touching either store.  Every
failure raises ``QwenImage21ComfyApiError`` with a stable ``.code``;
messages never contain image bytes, EXIF text, prompts, secrets, or a
storage key or absolute CAS path.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import re
from collections.abc import Mapping, Sequence
from typing import Any

from generation_studio.image_provider import IMAGE_INPUT_MAX_BYTES
from generation_studio.qwen_image21_comfy_inputs import (
    QwenImage21ComfyInputError,
    inspect_qwen_image21_reference,
)
from generation_studio.qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_MAX_REFERENCES,
)
from generation_studio.storage import StorageError

__all__ = [
    "QWEN_IMAGE21_COMFY_REFERENCE_FACT_FIELDS",
    "QWEN_IMAGE21_COMFY_REFERENCE_MIME_TYPES",
    "QwenImage21ComfyApiError",
    "resolve_qwen_image21_comfy_reference_facts",
]

QWEN_IMAGE21_COMFY_REFERENCE_FACT_FIELDS = (
    "asset_id",
    "checksum",
    "width",
    "height",
    "mime_type",
)

QWEN_IMAGE21_COMFY_REFERENCE_MIME_TYPES = (
    "image/png",
    "image/jpeg",
    "image/webp",
)

_ASSET_ID_RE = re.compile(r"^ast_[A-Za-z0-9_-]{8,160}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class QwenImage21ComfyApiError(ValueError):
    """Typed fail-closed error for an unusable Qwen reference asset."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def _fail(message: str, *, code: str) -> None:
    raise QwenImage21ComfyApiError(message, code=code)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _normalize_mime_type(mime_type: Any) -> str:
    if not isinstance(mime_type, str):
        return ""
    return mime_type.split(";", 1)[0].strip().lower()


def _state_value(state: Any) -> str:
    return str(getattr(state, "value", state) or "").strip().lower()


async def _call(method: Any, *args: Any) -> Any:
    if not callable(method):
        _fail(
            "Qwen-Image-2.1 Comfy reference resolver is unavailable",
            code="resolver_unavailable",
        )
    value = method(*args)
    return await value if inspect.isawaitable(value) else value


def _read_and_hash(storage: Any, storage_key: str, max_bytes: int) -> tuple[bytes, str]:
    opener = getattr(storage, "open", None)
    if not callable(opener):
        _fail(
            "Qwen-Image-2.1 Comfy reference storage is unavailable",
            code="storage_unavailable",
        )
    try:
        with opener(storage_key) as handle:
            data = handle.read(max_bytes + 1)
    except (OSError, StorageError, KeyError, LookupError) as exc:
        raise QwenImage21ComfyApiError(
            "Qwen-Image-2.1 Comfy reference image bytes are unavailable",
            code="asset_bytes_unavailable",
        ) from exc
    if not isinstance(data, (bytes, bytearray)):
        _fail(
            "Qwen-Image-2.1 Comfy reference image bytes are unavailable",
            code="asset_bytes_unavailable",
        )
    data = bytes(data)
    if len(data) > max_bytes:
        _fail(
            "Qwen-Image-2.1 Comfy reference image exceeds the byte limit",
            code="asset_too_large",
        )
    return data, hashlib.sha256(data).hexdigest()


async def _resolve_one(
    scope: Any,
    asset_id: str,
    *,
    run_store: Any,
    storage: Any,
    expected_checksums: Mapping[str, str] | None,
    max_bytes: int,
) -> dict[str, Any]:
    resolver = getattr(run_store, "resolve_asset_metadata", None)
    try:
        resolved = await _call(resolver, scope, asset_id)
    except QwenImage21ComfyApiError:
        raise
    except Exception as exc:
        raise QwenImage21ComfyApiError(
            "Qwen-Image-2.1 Comfy reference asset is unavailable",
            code="asset_unavailable",
        ) from exc
    if resolved is None:
        _fail(
            "Qwen-Image-2.1 Comfy reference asset is unavailable",
            code="asset_unavailable",
        )
    if _field(resolved, "asset_id") != asset_id:
        _fail(
            "Qwen-Image-2.1 Comfy reference asset is unavailable",
            code="asset_unavailable",
        )
    for name in ("workspace_id", "project_id"):
        actual = _field(resolved, name)
        expected = _field(scope, name)
        if actual is not None and expected is not None and str(actual) != str(expected):
            _fail(
                "Qwen-Image-2.1 Comfy reference asset is outside the current scope",
                code="asset_out_of_scope",
            )
    if _state_value(_field(resolved, "state")) != "ready":
        _fail(
            "Qwen-Image-2.1 Comfy reference asset is not ready",
            code="asset_not_ready",
        )
    mime_type = _normalize_mime_type(_field(resolved, "mime_type"))
    if mime_type not in QWEN_IMAGE21_COMFY_REFERENCE_MIME_TYPES:
        _fail(
            "Qwen-Image-2.1 Comfy reference MIME type is unsupported",
            code="unsupported_mime_type",
        )
    checksum = _field(resolved, "checksum") or _field(resolved, "source_checksum")
    if not isinstance(checksum, str) or not _SHA256_RE.fullmatch(checksum):
        _fail(
            "Qwen-Image-2.1 Comfy reference checksum is unavailable",
            code="checksum_mismatch",
        )
    storage_key = _field(resolved, "storage_key")
    if not isinstance(storage_key, str) or not storage_key:
        _fail(
            "Qwen-Image-2.1 Comfy reference storage is unavailable",
            code="storage_key_unavailable",
        )
    if (
        ":" in storage_key
        or "\\" in storage_key
        or storage_key.startswith("/")
        or any(part in {"", ".", ".."} for part in storage_key.split("/"))
        or any(ord(char) < 0x20 or ord(char) == 0x7F for char in storage_key)
    ):
        _fail(
            "Qwen-Image-2.1 Comfy reference storage key is invalid",
            code="storage_key_mismatch",
        )
    key_builder = getattr(storage, "object_key", None)
    if callable(key_builder):
        try:
            expected_key = key_builder(checksum)
        except Exception as exc:
            raise QwenImage21ComfyApiError(
                "Qwen-Image-2.1 Comfy reference storage key is invalid",
                code="storage_key_mismatch",
            ) from exc
        if expected_key != storage_key:
            _fail(
                "Qwen-Image-2.1 Comfy reference storage key is invalid",
                code="storage_key_mismatch",
            )
    byte_size = _field(resolved, "byte_size")
    if byte_size is not None and (
        isinstance(byte_size, bool) or not isinstance(byte_size, int) or byte_size < 0
    ):
        _fail(
            "Qwen-Image-2.1 Comfy reference metadata does not match the CAS image",
            code="metadata_mismatch",
        )
    if isinstance(byte_size, int) and byte_size > max_bytes:
        _fail(
            "Qwen-Image-2.1 Comfy reference image exceeds the byte limit",
            code="asset_too_large",
        )
    data, digest = await asyncio.to_thread(_read_and_hash, storage, storage_key, max_bytes)
    if isinstance(byte_size, int) and byte_size != len(data):
        _fail(
            "Qwen-Image-2.1 Comfy reference metadata does not match the CAS image",
            code="metadata_mismatch",
        )
    if digest != checksum:
        _fail(
            "Qwen-Image-2.1 Comfy reference checksum verification failed",
            code="checksum_mismatch",
        )
    if expected_checksums is not None and expected_checksums.get(asset_id) != digest:
        _fail(
            "Qwen-Image-2.1 Comfy reference checksum does not match the input asset checksum",
            code="pin_mismatch",
        )
    try:
        reference = await asyncio.to_thread(
            inspect_qwen_image21_reference, data, mime_type=mime_type
        )
    except QwenImage21ComfyInputError as exc:
        raise QwenImage21ComfyApiError(str(exc), code=exc.code) from exc
    for name, actual in (("width", reference.width), ("height", reference.height)):
        recorded = _field(resolved, name)
        if recorded is not None and (
            isinstance(recorded, bool) or not isinstance(recorded, int) or recorded != actual
        ):
            _fail(
                "Qwen-Image-2.1 Comfy reference metadata does not match the CAS image",
                code="metadata_mismatch",
            )
    return {
        "asset_id": asset_id,
        "checksum": digest,
        "width": reference.width,
        "height": reference.height,
        "mime_type": reference.mime_type,
    }


async def resolve_qwen_image21_comfy_reference_facts(
    scope: Any,
    asset_ids: Sequence[str],
    *,
    run_store: Any,
    storage: Any,
    expected_checksums: Mapping[str, str] | None = None,
    max_bytes: int = IMAGE_INPUT_MAX_BYTES,
) -> list[dict[str, Any]]:
    """Resolve ordered Qwen-Image-2.1 reference facts from the scoped CAS.

    ``scope`` is the caller's existing scope (workspace/project);
    ``asset_ids`` is the ordered, duplicate-free list of at most
    ``QWEN_IMAGE21_COMFY_MAX_REFERENCES`` opaque Asset IDs (``[]``
    returns ``[]`` without touching either store); ``run_store`` and
    ``storage`` are the existing scoped RunStore and CAS, injected by
    the caller.  ``expected_checksums``, when given, is the existing
    ``input_asset_checksums`` pin mapping, which must cover exactly
    ``asset_ids`` and match the real SHA-256 of each CAS object.
    ``max_bytes`` defaults to the existing ``IMAGE_INPUT_MAX_BYTES``
    upload limit and may not exceed ``IMAGE_INPUT_MAX_BYTES``.

    Returns one ``{"asset_id", "checksum", "width", "height",
    "mime_type"}`` dict per asset, in request order.  This helper is
    read-only; it adds no
    client facts field and no ``ImageExecutionSelection`` extra field.
    """

    if isinstance(asset_ids, (str, bytes, bytearray)) or not isinstance(asset_ids, Sequence):
        _fail(
            "Qwen-Image-2.1 Comfy input asset ids are invalid",
            code="invalid_asset_ids",
        )
    ids = tuple(asset_ids)
    if len(ids) > QWEN_IMAGE21_COMFY_MAX_REFERENCES:
        _fail(
            "Qwen-Image-2.1 Comfy reference limit exceeded",
            code="reference_limit",
        )
    for asset_id in ids:
        if not isinstance(asset_id, str) or not _ASSET_ID_RE.fullmatch(asset_id):
            _fail(
                "Qwen-Image-2.1 Comfy input asset id is invalid",
                code="invalid_asset_id",
            )
    if len(set(ids)) != len(ids):
        _fail(
            "Qwen-Image-2.1 Comfy input asset ids must be unique",
            code="duplicate_asset_id",
        )
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or not 0 < max_bytes <= IMAGE_INPUT_MAX_BYTES
    ):
        _fail(
            "Qwen-Image-2.1 Comfy reference byte limit is invalid",
            code="invalid_byte_limit",
        )
    if expected_checksums is not None:
        if not isinstance(expected_checksums, Mapping):
            _fail(
                "Qwen-Image-2.1 Comfy input asset checksums are invalid",
                code="pin_mismatch",
            )
        if set(expected_checksums) != set(ids):
            _fail(
                "Qwen-Image-2.1 Comfy input asset checksums do not match the input assets",
                code="pin_mismatch",
            )
        for pin in expected_checksums.values():
            if not isinstance(pin, str) or not _SHA256_RE.fullmatch(pin):
                _fail(
                    "Qwen-Image-2.1 Comfy input asset checksum is invalid",
                    code="pin_mismatch",
                )
    if not ids:
        return []
    workspace_id = _field(scope, "workspace_id")
    if not isinstance(workspace_id, str) or not workspace_id:
        _fail(
            "Qwen-Image-2.1 Comfy reference scope is invalid",
            code="invalid_scope",
        )
    facts: list[dict[str, Any]] = []
    for asset_id in ids:
        facts.append(
            await _resolve_one(
                scope,
                asset_id,
                run_store=run_store,
                storage=storage,
                expected_checksums=expected_checksums,
                max_bytes=max_bytes,
            )
        )
    return facts
