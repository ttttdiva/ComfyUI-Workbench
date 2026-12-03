"""公式 Comfy Router に限定した Seedance 2.0 の非同期実行 adapter。

Depth は reference_video、キャラクター画像は reference_image と明示対応する。
専用Depth制御ではない。stock Partner Node の内部proxyや別providerへfallbackしない。
公式契約: https://api.comfy.org/v2/models/byteplus/dreamina-seedance-2-0-260128/openapi.json
"""
from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, Decimal
from typing import Any
from urllib.parse import urlsplit

import httpx

from .fal_previs_provider import (
    PrevisProviderError,
    ProviderCancellation,
    ProviderEstimate,
    ProviderQueueHandle,
    ProviderReadiness,
    ProviderResult,
    ProviderStatus,
    ProviderSubmission,
    _check_client,
    _handle,
    _http_error,
    _https_url,
    _json_bytes,
    _number,
    _ProviderTransport,
    _require,
    _retry_after,
)

COMFY_SEEDANCE_PROVIDER_ID = "comfy"
COMFY_SEEDANCE_MODEL_ID = "byteplus/dreamina-seedance-2-0-260128"
COMFY_SEEDANCE_MODEL_URL = f"https://api.comfy.org/v2/models/{COMFY_SEEDANCE_MODEL_ID}"
COMFY_SEEDANCE_SUBMIT_URL = COMFY_SEEDANCE_MODEL_URL + "/requests"
COMFY_STORAGE_URL = "https://api.comfy.org/customers/storage"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_FILE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\.(?:mp4|png|jpg|jpeg|webp)$")
_MONEY = re.compile(r"^(?:0|[1-9][0-9]{0,9})(?:\.[0-9]{1,8})?$")
_IDEMPOTENCY = re.compile(r"^[\x21-\x7e]{1,255}$")
_IMAGE_MIMES = {"image/png", "image/jpeg", "image/webp"}
_UPLOAD_MAX = 256 * 1024 * 1024  # Studio側の上限。providerの公開上限とは主張しない。
_IMAGE_MAX = 20 * 1024 * 1024


def _expiry(value: Any) -> datetime:
    _require(isinstance(value, str) and len(value) <= 64, "invalid_upload_expiry")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise PrevisProviderError("invalid_upload_expiry") from None
    _require(parsed.tzinfo is not None, "invalid_upload_expiry")
    return parsed


@dataclass(frozen=True, slots=True)
class UploadedReference:
    """Worker内の短命な参照。署名URLを manifest/DB/UI へserializeしない。"""

    asset_id: str
    checksum: str
    mime_type: str
    byte_size: int
    download_url: str = field(repr=False)
    expires_at: str
    width: int | None = None
    height: int | None = None
    duration: float | None = None
    expiry_source: str = "provider"

    def __post_init__(self) -> None:
        _require(isinstance(self.asset_id, str) and bool(self.asset_id)
                 and len(self.asset_id) <= 160 and self.asset_id.isascii()
                 and re.fullmatch(r"[A-Za-z0-9_-]+", self.asset_id) is not None, "invalid_asset_id")
        _require(isinstance(self.checksum, str) and bool(_SHA256.fullmatch(self.checksum)), "invalid_checksum")
        _require(isinstance(self.mime_type, str) and self.mime_type in _IMAGE_MIMES | {"video/mp4"},
                 "unsupported_upload_mime")
        _require(isinstance(self.byte_size, int) and not isinstance(self.byte_size, bool)
                 and 0 < self.byte_size <= _UPLOAD_MAX, "invalid_upload_size")
        _https_url(self.download_url)
        _expiry(self.expires_at)
        _require(self.expiry_source in {"provider", "local_reuse_limit"}, "invalid_expiry_source")
        if self.width is not None or self.height is not None:
            _require(isinstance(self.width, int) and not isinstance(self.width, bool)
                     and isinstance(self.height, int) and not isinstance(self.height, bool)
                     and 0 < self.width <= 16384 and 0 < self.height <= 16384,
                     "invalid_reference_dimensions")
        if self.duration is not None:
            _require(_number(self.duration, 0.001, 86400), "invalid_reference_duration")

    def durable_projection(self) -> dict[str, Any]:
        return {"asset_id": self.asset_id, "checksum": self.checksum, "mime_type": self.mime_type,
                "byte_size": self.byte_size, "width": self.width, "height": self.height,
                "duration": self.duration}


@dataclass(frozen=True, slots=True)
class ComfySeedanceRequest:
    prompt: str = field(repr=False)
    depth_reference: UploadedReference = field(repr=False)
    character_references: tuple[UploadedReference, ...] = field(repr=False)
    duration: int = 5
    resolution: str = "720p"
    aspect_ratio: str = "16:9"
    seed: int | None = None
    generate_audio: bool = False

    def __post_init__(self) -> None:
        _require(isinstance(self.prompt, str) and bool(self.prompt.strip())
                 and len(self.prompt) <= 100000, "invalid_prompt")
        _require(isinstance(self.duration, int) and not isinstance(self.duration, bool)
                 and 4 <= self.duration <= 15, "invalid_duration")
        # 現行のRouterモデル個別仕様は2.0の1080pを明示的に非対応としている。
        _require(isinstance(self.resolution, str) and self.resolution in {"480p", "720p"},
                 "invalid_resolution")
        _require(isinstance(self.aspect_ratio, str) and self.aspect_ratio in
                 {"16:9", "4:3", "1:1", "3:4", "9:16", "21:9", "adaptive"}, "invalid_aspect_ratio")
        _require(self.seed is None or (isinstance(self.seed, int) and not isinstance(self.seed, bool)
                                      and -1 <= self.seed <= 4294967295), "invalid_seed")
        _require(isinstance(self.generate_audio, bool), "invalid_generate_audio")
        _require(isinstance(self.depth_reference, UploadedReference)
                 and self.depth_reference.mime_type == "video/mp4", "depth_video_required")
        self.depth_reference.__post_init__()
        _require(self.depth_reference.duration is not None
                 and _number(self.depth_reference.duration, 1.8, 15.1), "invalid_reference_duration")
        _require(self.depth_reference.width is not None and self.depth_reference.height is not None
                 and 409600 <= self.depth_reference.width * self.depth_reference.height <= 927408,
                 "invalid_depth_reference_dimensions")
        _require(isinstance(self.character_references, tuple) and 1 <= len(self.character_references) <= 9,
                 "character_images_required")
        for image in self.character_references:
            _require(isinstance(image, UploadedReference) and image.mime_type in _IMAGE_MIMES,
                     "character_image_required")
            image.__post_init__()
            _require(image.width is not None and image.height is not None
                     and 300 <= image.width <= 6000 and 300 <= image.height <= 6000
                     and 0.4 <= image.width / image.height <= 2.5, "invalid_character_dimensions")
        ids = [item.asset_id for item in self.character_references]
        _require(len(ids) == len(set(ids)) and self.depth_reference.asset_id not in ids,
                 "duplicate_reference_asset")

    def to_payload(self) -> dict[str, Any]:
        self.__post_init__()
        content: list[dict[str, Any]] = [{"type": "text", "text": self.prompt}]
        # UI の depth_map role を native reference_video へ変換。first_frame代用は禁止。
        content.append({"type": "video_url", "video_url": {"url": self.depth_reference.download_url},
                        "role": "reference_video"})
        content.extend({"type": "image_url", "image_url": {"url": image.download_url},
                        "role": "reference_image"} for image in self.character_references)
        body = {"content": content, "duration": self.duration, "resolution": self.resolution,
                "ratio": self.aspect_ratio, "generate_audio": self.generate_audio, "watermark": False}
        if self.seed is not None:
            body["seed"] = self.seed
        # Router はURLのmodel IDを注入する。model/provider/fallback/callbackは一切送らない。
        return body

    @property
    def request_checksum(self) -> str:
        return hashlib.sha256(_json_bytes(self.to_payload())).hexdigest()

    def validate_unexpired(self, now: datetime) -> None:
        for item in (self.depth_reference, *self.character_references):
            _require(_expiry(item.expires_at) > now, "reference_upload_expired")


def _money(value: Any) -> int:
    _require(isinstance(value, str) and bool(_MONEY.fullmatch(value)), "invalid_cost_estimate")
    return int((Decimal(value) * 1000000).to_integral_value(rounding=ROUND_CEILING))


def _estimate(body: dict[str, Any]) -> ProviderEstimate:
    _require(body.get("currency") == "USD" and body.get("provider") == "byteplus"
             and body.get("model") == COMFY_SEEDANCE_MODEL_ID, "cost_estimate_identity_mismatch")
    date = body.get("pricing_as_of")
    _expiry(date)
    source = body.get("source")
    if source == "exact":
        amount = _money(body.get("amount"))
        return ProviderEstimate("exact", min_cost_micros=amount, max_cost_micros=amount, pricing_as_of=date)
    if source == "estimated":
        minimum, maximum = _money(body.get("min_amount")), _money(body.get("max_amount"))
        _require(minimum <= maximum, "invalid_cost_estimate")
        return ProviderEstimate("estimated", min_cost_micros=minimum, max_cost_micros=maximum,
                                pricing_as_of=date)
    reason = body.get("reason")
    return ProviderEstimate("unknown", pricing_as_of=date,
        reason=reason if isinstance(reason, str) and reason in {"not_quotable", "unpriced_model", "byok", "pricing_unavailable"}
        else "not_quotable")


class ComfySeedanceProvider(_ProviderTransport):
    __slots__ = ("_now", "_upload_client")
    provider_id = COMFY_SEEDANCE_PROVIDER_ID
    model_id = COMFY_SEEDANCE_MODEL_ID

    def __init__(self, token_resolver: Callable[[], str | None], *, client: httpx.AsyncClient | None = None,
                 upload_client: httpx.AsyncClient | None = None, timeout_seconds: float = 60,
                 now: Callable[[], datetime] | None = None) -> None:
        super().__init__(token_resolver, client=client, timeout_seconds=timeout_seconds)
        if upload_client is not None:
            _check_client(upload_client)
        self._upload_client = upload_client
        self._now = now or (lambda: datetime.now(UTC))

    def _check_handle(self, handle: ProviderQueueHandle) -> None:
        _require(isinstance(handle, ProviderQueueHandle) and handle.provider_id == self.provider_id
                 and handle.model_id == self.model_id, "provider_handle_mismatch")
        handle.__post_init__()

    async def submit(self, request: ComfySeedanceRequest, *, idempotency_key: str,
                     expected_request_checksum: str | None = None) -> ProviderSubmission:
        _require(isinstance(request, ComfySeedanceRequest), "invalid_seedance_request")
        _require(isinstance(idempotency_key, str) and bool(_IDEMPOTENCY.fullmatch(idempotency_key)),
                 "persisted_idempotency_key_required")
        payload = _json_bytes(request.to_payload())
        checksum = hashlib.sha256(payload).hexdigest()
        _require(expected_request_checksum is None or expected_request_checksum == checksum,
                 "immutable_request_changed")
        request.validate_unexpired(self._now())
        status, body, headers = await self._request("POST", COMFY_SEEDANCE_SUBMIT_URL, body=payload,
            extra_headers={"Idempotency-Key": idempotency_key}, billable_submit=True)
        if status != 201:
            raise _http_error(status, body, headers, submitting=True)
        try:
            handle = _handle(body, self.provider_id, self.model_id)
            _require(isinstance(body.get("status"), str) and body.get("status") in {"IN_QUEUE", "IN_PROGRESS", "COMPLETED"}, "invalid_queue_status")
            # estimate欠落は無料ではない。元のquoteは呼出元の承認snapshotに保持する。
            estimate = None
            if isinstance(body.get("estimate"), dict):
                try:
                    estimate = _estimate(body["estimate"])
                except PrevisProviderError:
                    # admissionは済んでいる。補助quoteの不備で既知handleを捨てない。
                    estimate = ProviderEstimate("unknown", reason="invalid_admission_estimate")
            return ProviderSubmission(handle, body["status"], checksum,
                                      headers.get("idempotent-replayed") == "true", estimate)
        except Exception as exc:  # noqa: BLE001 -- 201受理後の応答不備は新規再送せず受理不明にする
            code = exc.code if isinstance(exc, PrevisProviderError) else "invalid_submit_response"
            raise PrevisProviderError(code, acceptance_unknown=True,
                                      request_id=body.get("request_id"), status_code=status) from None

    def _status(self, body: dict[str, Any], handle: ProviderQueueHandle,
                headers: httpx.Headers) -> ProviderStatus:
        _require(body.get("request_id") == handle.request_id, "provider_handle_mismatch")
        raw = body.get("status")
        _require(isinstance(raw, str) and raw in {"IN_QUEUE", "IN_PROGRESS", "COMPLETED"}, "invalid_queue_status")
        for key in ("status_url", "response_url", "cancel_url"):
            if key in body:
                _require(body[key] == getattr(handle, key), "provider_handle_mismatch")
        error = body.get("error_type")
        _require(error is None or raw == "COMPLETED", "invalid_queue_status")
        state = {"IN_QUEUE": "queued", "IN_PROGRESS": "running", "COMPLETED": "completed"}[raw]
        if error is not None:
            error = _http_error(500, body, headers).code
            state = "cancelled" if error == "cancelled" else "failed"
        position = body.get("queue_position")
        if position is not None:
            _require(isinstance(position, int) and not isinstance(position, bool) and position >= 0,
                     "invalid_queue_position")
        return ProviderStatus(handle, state, raw, error, _retry_after(headers), position)

    async def query(self, handle: ProviderQueueHandle) -> ProviderStatus:
        self._check_handle(handle)
        status, body, headers = await self._request("GET", handle.status_url)
        if status != 200:
            raise _http_error(status, body, headers)
        return self._status(body, handle, headers)

    async def result(self, handle: ProviderQueueHandle) -> ProviderResult:
        self._check_handle(handle)
        status, body, headers = await self._request("GET", handle.response_url)
        if status == 202:
            observed = self._status(body, handle, headers)
            _require(not observed.terminal, "invalid_queue_status")
            return ProviderResult(handle, "pending", retry_after_seconds=observed.retry_after_seconds)
        if status != 200:
            error = _http_error(status, body, headers)
            if error.code == "cancelled":
                return ProviderResult(handle, "cancelled", error_code="cancelled")
            raise error
        # native成功bodyを検証。queue COMPLETEDだけを生成成功と解釈しない。
        raw = body.get("status")
        if isinstance(raw, str) and raw in {"failed", "cancelled", "expired"}:
            return ProviderResult(handle, "cancelled" if raw == "cancelled" else "failed",
                                  error_code="cancelled" if raw == "cancelled" else "provider_generation_failed")
        _require(raw == "succeeded" and body.get("error") is None, "provider_result_not_success")
        _require(body.get("model") == "dreamina-seedance-2-0-260128", "provider_model_mismatch")
        content = body.get("content")
        _require(isinstance(content, dict), "provider_video_missing")
        url = _https_url(content.get("video_url"))
        output_format = body.get("output_format", content.get("output_format", "mp4"))
        _require(output_format == "mp4", "unsupported_output_mime")
        # usageのtoken数は通貨額ではない。結果が示さない実額はNoneのまま。
        return ProviderResult(handle, "succeeded", video_url=url)

    async def cancel(self, handle: ProviderQueueHandle) -> ProviderCancellation:
        self._check_handle(handle)
        status, body, headers = await self._request("PUT", handle.cancel_url)
        _require(body.get("request_id", handle.request_id) == handle.request_id, "provider_handle_mismatch")
        if status == 202 and body.get("status") == "CANCELLATION_REQUESTED":
            return ProviderCancellation(handle.request_id, "requested")
        if status == 409 and body.get("status") == "ALREADY_COMPLETED":
            return ProviderCancellation(handle.request_id, "already_completed")
        if status == 404:
            return ProviderCancellation(handle.request_id, "not_found")
        raise _http_error(status, body, headers)

    async def estimate(self, request: ComfySeedanceRequest) -> ProviderEstimate:
        _require(isinstance(request, ComfySeedanceRequest), "invalid_seedance_request")
        request.validate_unexpired(self._now())
        status, body, headers = await self._request("POST", COMFY_SEEDANCE_MODEL_URL + "/estimate",
                                                   body=_json_bytes(request.to_payload()))
        if status != 200:
            raise _http_error(status, body, headers)
        return _estimate(body)

    async def readiness(self) -> ProviderReadiness:
        if not self.configured:
            return ProviderReadiness(False, "credential_unavailable", False)
        try:
            status, body, headers = await self._request("GET", COMFY_SEEDANCE_MODEL_URL)
            if status != 200:
                raise _http_error(status, body, headers)
            _require(body.get("id") == self.model_id and body.get("provider") == "byteplus"
                     and body.get("model") == "dreamina-seedance-2-0-260128", "provider_model_mismatch")
            status, schema, headers = await self._request("GET", COMFY_SEEDANCE_MODEL_URL + "/openapi.json")
            if status != 200:
                raise _http_error(status, schema, headers)
            modalities = schema.get("x-comfy-router-input-modalities")
            _require(schema.get("x-comfy-router-model-id") == self.model_id
                     and isinstance(modalities, list) and all(isinstance(item, str) for item in modalities)
                     and {"text", "video", "image"} <= set(modalities),
                     "reference_capability_unverified")
            return ProviderReadiness(True, "catalog_ready_generation_unverified", True, True, True)
        except PrevisProviderError as exc:
            return ProviderReadiness(False, exc.code, True)

    async def upload(self, data: bytes, *, file_name: str, mime_type: str, checksum: str,
                     asset_id: str, width: int | None = None, height: int | None = None,
                     duration: float | None = None) -> UploadedReference:
        _require(isinstance(data, bytes) and 0 < len(data) <= _UPLOAD_MAX, "invalid_upload_size")
        _require(isinstance(checksum, str) and bool(_SHA256.fullmatch(checksum))
                 and hashlib.sha256(data).hexdigest() == checksum, "upload_checksum_mismatch")
        _require(isinstance(file_name, str) and bool(_FILE_NAME.fullmatch(file_name))
                 and ".." not in file_name, "invalid_upload_filename")
        _require(isinstance(mime_type, str) and mime_type in _IMAGE_MIMES | {"video/mp4"},
                 "unsupported_upload_mime")
        extension = file_name.rsplit(".", 1)[1]
        _require(extension in {"video/mp4": {"mp4"}, "image/png": {"png"},
                               "image/jpeg": {"jpg", "jpeg"}, "image/webp": {"webp"}}[mime_type],
                 "upload_extension_mismatch")
        if mime_type == "video/mp4":
            _require(len(data) >= 16 and data[4:8] == b"ftyp", "upload_magic_mismatch")
        else:
            _require(len(data) <= _IMAGE_MAX, "invalid_upload_size")
            matches = {"image/png": data.startswith(b"\x89PNG\r\n\x1a\n"),
                       "image/jpeg": data.startswith(b"\xff\xd8\xff"),
                       "image/webp": data.startswith(b"RIFF") and data[8:12] == b"WEBP"}
            _require(matches[mime_type], "upload_magic_mismatch")
        # metadata不正を外部uploadより前に拒否する。
        UploadedReference(asset_id, checksum, mime_type, len(data), "https://example.com/pending",
                          "2099-01-01T00:00:00Z", width, height, duration)
        status, body, headers = await self._request("POST", COMFY_STORAGE_URL,
            body=_json_bytes({"file_name": file_name, "content_type": mime_type}))
        if status != 200:
            raise _http_error(status, body, headers)
        download = _https_url(body.get("download_url"))
        expires = body.get("expires_at")
        expiry_source = "provider"
        if expires is None:
            # 公式helperの2-URL応答にはexpiryがない。provider期限と偽らず、
            # 24時間resource契約より短い30分のStudio再利用期限を付ける。
            expires = (self._now() + timedelta(minutes=30)).isoformat()
            expiry_source = "local_reuse_limit"
        _require(_expiry(expires) > self._now(), "reference_upload_expired")
        existing = body.get("existing_file", False)
        _require(isinstance(existing, bool), "invalid_upload_response")
        if not existing:
            upload = _https_url(body.get("upload_url"))
            await self._upload_bytes(upload, data, mime_type)
        return UploadedReference(asset_id, checksum, mime_type, len(data), download, expires,
                                 width, height, duration, expiry_source)

    async def _upload_bytes(self, url: str, data: bytes, mime_type: str) -> None:
        # URLは認証済みComfy storage応答だけから来る。固定bucket名を創作しない。
        # 本番ではDNSの全解決先を公開IPへ限定し、そのsnapshotへ接続をpinする。
        client = self._upload_client
        own_client = client is None
        if own_client:
            from .remote_video import _pinned_async_http_transport, _resolve_public_addresses
            host = urlsplit(url).hostname
            try:
                addresses = _resolve_public_addresses(host)
                transport = _pinned_async_http_transport(host, addresses)
                client = httpx.AsyncClient(transport=transport, trust_env=False, follow_redirects=False)
            except Exception:  # noqa: BLE001 -- DNS/transport構築例外から送信先情報を漏らさない
                raise PrevisProviderError("upload_destination_unavailable") from None
        assert client is not None
        try:
            _check_client(client)
            async def once() -> None:
                async with client.stream("PUT", url, content=data,
                    headers={"Content-Type": mime_type, "Accept-Encoding": "identity"},
                    auth=None, follow_redirects=False, timeout=self._timeout_seconds) as response:
                    client.cookies.clear()
                    _require(not response.is_redirect and not response.history, "upload_redirect_rejected")
                    _require(200 <= response.status_code < 300, "upload_http_failed")
            await asyncio.wait_for(once(), self._timeout_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 -- 署名URLを含むupload例外を安全な固定codeへ変換
            raise PrevisProviderError(exc.code if isinstance(exc, PrevisProviderError)
                                      else "upload_transport_failed") from None
        finally:
            if own_client:
                await client.aclose()
