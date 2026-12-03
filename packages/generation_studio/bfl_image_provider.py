"""FLUX 3 Image専用のpayload変換と、再submitしない非同期HTTP境界。

BFLのbbox記法をこのadapterだけに閉じ込める。submit receiptはサーバー内部
専用であり、URLを含まないsafe_metadataだけをprovenanceへ渡す。
仕様確認: https://api.bfl.ai/openapi.json (2026-10-04)
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import io
import json
import logging
import math
import os
import re
import warnings
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import parse_qsl, urlsplit

import httpx
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .image_provider import (
    IMAGE_PROMPT_MAX_LENGTH,
    IMAGE_TIMEOUT_MAX_MS,
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    ImageGenerationProviderResult,
)
from .image_region_prompt import build_region_prompt
from .image_semantics import ImageNormalizedBox, normalized_box_coordinates

# 動画adapterで既に検証済みのDNS固定接続を共有する。動画DTO/設定は使用しない。
from .remote_video import _pinned_async_http_transport, _resolve_public_addresses

BFL_PROVIDER_ID = "bfl"
BFL_MODEL_ID = "flux-3-image"
BFL_IMAGE_URL = "https://api.bfl.ai/v1/flux-3-image"
BFL_ADAPTER_VERSION = "flux-3-image-v1"
BFL_IMAGE_OUTPUT_MAX_BYTES = 96 * 1024 * 1024
BFL_IMAGE_JSON_MAX_BYTES = 512 * 1024
BFL_IMAGE_MAX_INPUTS = 10
BFL_IMAGE_MAX_DIMENSION = 8192
BFL_IMAGE_SOURCE_MIN_DIMENSION = 256
BFL_IMAGE_SOURCE_MAX_PIXELS = 16_777_216
# 4kは面積tier。比率に伴う丸めを許容するStudio上限であり、公式上限ではない。
BFL_IMAGE_OUTPUT_MAX_PIXELS = 18_000_000
BFL_IMAGE_RESOLUTIONS = frozenset({"768sq", "1k", "1.5k", "2k", "4k"})
# 公式enumに存在する1.5kは価格未確認のため実行可能catalogと同じく拒否する。
BFL_IMAGE_ENABLED_RESOLUTIONS = BFL_IMAGE_RESOLUTIONS - {"1.5k"}
BFL_IMAGE_ASPECT_RATIOS = frozenset({
    "21:9", "2:1", "16:9", "3:2", "7:5", "4:3", "5:4", "1:1",
    "4:5", "3:4", "5:7", "2:3", "9:16", "1:2", "9:21",
})
_MIME_BY_FORMAT = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
_TASK_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,160}")
_API_HOST_RE = re.compile(r"api(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)?\.bfl\.ai")
_DELIVERY_HOST_RE = re.compile(r"delivery\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.bfl\.ai")
_PENDING_STATUSES = frozenset({"Pending", "Reasoning", "Generating"})
KeyResolver = Callable[[], str | None | Awaitable[str | None]]
HostResolver = Callable[[str], Iterable[str]]


_TRANSPORT_LOG_PRIVATE: ContextVar[bool] = ContextVar("bfl_image_transport_private", default=False)


class _PrivateTransportLogFilter(logging.Filter):
    def filter(self, _record: logging.LogRecord) -> bool:
        return not _TRANSPORT_LOG_PRIVATE.get()


def _install_private_transport_log_filter() -> None:
    # httpx INFOはsigned URL、httpcore DEBUGはresponse headersを記録する。
    # このtaskのtransport区間だけ抑止し、並行する他providerのlogは変更しない。
    for name in ("httpx", "httpcore.connection", "httpcore.http11", "httpcore.http2", "httpcore.proxy", "httpcore.socks"):
        logger = logging.getLogger(name)
        if not any(isinstance(item, _PrivateTransportLogFilter) for item in logger.filters):
            logger.addFilter(_PrivateTransportLogFilter())


class BflImageProviderError(ImageGenerationProviderError):
    """本文、URL、credentialを含まない分類済みエラー。自動POST再送は禁止。"""

    def __init__(
        self, code: str, *, retryable: bool = False, submission_uncertain: bool = False,
    ) -> None:
        self.code = code
        self.retryable = retryable
        self.submission_uncertain = submission_uncertain
        super().__init__(f"bfl image {code}")


def _task_id(value: Any) -> str:
    if not isinstance(value, str) or not _TASK_ID_RE.fullmatch(value):
        raise ValueError("BFL task ID is invalid")
    return value


def _https_url(value: Any, *, delivery: bool) -> str:
    if (
        not isinstance(value, str) or not value or len(value) > 16_384
        or any(ord(char) < 33 or ord(char) > 126 for char in value)
        or "\\" in value
    ):
        raise ValueError("BFL URL is invalid")
    try:
        parts = urlsplit(value)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise ValueError("BFL URL is invalid") from None
    host_pattern = _DELIVERY_HOST_RE if delivery else _API_HOST_RE
    if (
        parts.scheme != "https" or not host or not host_pattern.fullmatch(host)
        or parts.username is not None or parts.password is not None
        or port not in {None, 443} or parts.fragment or "#" in value
        or parts.netloc.lower() not in {host, f"{host}:443"}
        or not parts.path.startswith("/")
    ):
        raise ValueError("BFL URL is not permitted")
    return value


def validate_bfl_polling_url(value: Any, generation_id: str) -> str:
    """返されたURLだけを受理する。IDから別hostのpoll URLを推測しない。"""

    _task_id(generation_id)
    url = _https_url(value, delivery=False)
    parts = urlsplit(url)
    # 未知query/tokenや重複id、percent-encodingをserver-only receiptへ持ち込まない。
    if (
        parts.path != "/v1/get_result"
        or parts.query != f"id={generation_id}"
        or parse_qsl(parts.query, strict_parsing=True) != [("id", generation_id)]
    ):
        raise ValueError("BFL polling locator does not match task ID")
    return url


class BflImageSubmitReceipt(BaseModel):
    """fencedなworker stateだけに保存するtyped receipt。公開JSONには使用しない。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal[1] = 1
    provider_id: Literal["bfl"] = BFL_PROVIDER_ID
    model_id: Literal["flux-3-image"] = BFL_MODEL_ID
    adapter_version: Literal["flux-3-image-v1"] = BFL_ADAPTER_VERSION
    requested_version: Literal["latest"] = "latest"
    provider_generation_id: str
    polling_url: str = Field(repr=False)
    submitted_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    cost: float | None = None
    input_mp: float | None = None
    output_mp: float | None = None
    compiled_prompt_digest: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    semantic_plan_digest: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @field_validator("schema_version", mode="before")
    @classmethod
    def schema_safe(cls, value: Any) -> int:
        if type(value) is not int or value != 1:
            raise ValueError("BFL receipt schema version must be integer 1")
        return value

    @field_validator("provider_generation_id", mode="before")
    @classmethod
    def task_safe(cls, value: Any) -> str:
        return _task_id(value)

    @field_validator("submitted_at_utc")
    @classmethod
    def submitted_at_safe(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("BFL submit time must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("cost", "input_mp", "output_mp", mode="before")
    @classmethod
    def number_safe(cls, value: Any) -> float | None:
        if value is None:
            return None
        if type(value) not in {int, float}:
            raise ValueError("BFL receipt numeric field is invalid")
        try:
            number = float(value)
        except (ValueError, OverflowError):
            raise ValueError("BFL receipt numeric field is invalid") from None
        if not math.isfinite(number) or number < 0:
            raise ValueError("BFL receipt numeric field is invalid")
        return number

    @model_validator(mode="after")
    def locator_safe(self) -> BflImageSubmitReceipt:
        validate_bfl_polling_url(self.polling_url, self.provider_generation_id)
        return self

    def safe_metadata(self) -> dict[str, str | int | float]:
        """sample/poll URL、raw response、入力bytesを公開metadataへ出さない。"""
        return self.model_dump(mode="json", exclude={"polling_url"}, exclude_none=True)


class BflImageGenerationProviderResult(ImageGenerationProviderResult):
    """BFLだけの96MiB出力枠。他providerの既存16MiB制約は変更しない。"""

    image_bytes: bytes = Field(min_length=1, max_length=BFL_IMAGE_OUTPUT_MAX_BYTES, repr=False)
    provider_generation_id: str
    # 内部receiptはserializeしない。公開時はsafe_metadataの明示項目だけを使う。
    provider_receipt: BflImageSubmitReceipt = Field(exclude=True, repr=False)

    @model_validator(mode="after")
    def receipt_matches(self) -> BflImageGenerationProviderResult:
        if self.provider_generation_id != self.provider_receipt.provider_generation_id:
            raise ValueError("BFL result and receipt task IDs must match")
        return self

    def safe_metadata(self) -> dict[str, str | int | float]:
        return self.provider_receipt.safe_metadata()


class BflImagePollResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    status: Literal["pending", "ready"]
    provider_status: Literal["Pending", "Reasoning", "Generating", "Ready"]
    result: BflImageGenerationProviderResult | None = None

    @model_validator(mode="after")
    def state_safe(self) -> BflImagePollResult:
        if self.status == "ready":
            if self.provider_status != "Ready" or self.result is None:
                raise ValueError("BFL ready state requires a downloaded image")
        elif self.provider_status == "Ready" or self.result is not None:
            raise ValueError("BFL pending state cannot contain an image")
        return self


def to_bfl_bbox(box: Any) -> list[int]:
    """正規化boxを[top,left,bottom,right]へhalf-upで量子化する純粋関数。"""

    try:
        validated = ImageNormalizedBox.model_validate({
            name: getattr(box, name) for name in ("x", "y", "width", "height")
        })
        return list(normalized_box_coordinates(validated))
    except (AttributeError, ArithmeticError, TypeError, ValueError):
        raise ValueError("BFL region box is invalid or collapses on the 1000-unit grid") from None


def _decode_image(data: bytes, declared_mime: str, *, source: bool) -> tuple[str, int, int]:
    """拡張子に頼らず実decodeする。大きいrasterはload前に拒否する。"""

    limit = BFL_IMAGE_SOURCE_MAX_PIXELS if source else BFL_IMAGE_OUTPUT_MAX_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                actual_mime = _MIME_BY_FORMAT.get(image.format or "")
                if (
                    actual_mime is None or declared_mime != actual_mime
                    or width < 1 or height < 1
                    # 公式256×256の最小参照を縦横とも満たす保守的なStudio方針。
                    or (source and min(width, height) < BFL_IMAGE_SOURCE_MIN_DIMENSION)
                    or max(width, height) > BFL_IMAGE_MAX_DIMENSION
                    or width * height > limit
                    or getattr(image, "n_frames", 1) != 1
                ):
                    raise ValueError
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if image.size != (width, height):
                    raise ValueError
                return actual_mime, width, height
    except Exception:  # noqa: BLE001 - 画像decoder由来の本文を外部へ出さない
        raise BflImageProviderError("invalid_input_image" if source else "invalid_output_image") from None


def _region_prompt(request: ImageGenerationProviderRequest) -> str:
    try:
        return build_region_prompt(request)
    except ValueError as exc:
        # Preserve the established BFL adapter diagnostics while keeping the
        # serialization implementation provider-neutral.
        messages = {
            "region source is not in the ordered input assets": "BFL region source is not in the ordered input assets",
            "region description has unsafe control characters": "BFL region description has unsafe control characters",
            "region box is invalid or collapses on the 1000-unit grid": "BFL region box is invalid or collapses on the 1000-unit grid",
        }
        mapped = messages.get(str(exc))
        if mapped is not None:
            raise ValueError(mapped) from None
        raise


def build_bfl_image_payload(request: ImageGenerationProviderRequest) -> dict[str, Any]:
    """固定schemaだけを生成する。未対応の意味や設定はHTTP前に拒否する。"""

    if not isinstance(request, ImageGenerationProviderRequest):
        raise TypeError("BFL requires an ImageGenerationProviderRequest")
    # model_copy/model_constructでvalidatorを迂回した内部callerもfail closedにする。
    request = ImageGenerationProviderRequest.model_validate(request.model_dump())
    if not request.metered:
        raise ValueError("BFL image generation requires metered confirmation")
    if request.negative_prompt or request.seed is not None:
        raise ValueError("BFL image does not support negative_prompt or seed")
    if request.width is not None or request.height is not None:
        raise ValueError("BFL image uses resolution and aspect ratio, not width/height")
    semantics = request.image_semantics
    if semantics.characters or semantics.vibes or semantics.inpaint or semantics.image_to_image:
        raise ValueError("BFL image does not support character, vibe, mask or diffusion semantics")
    if not request.prompt.strip():
        raise ValueError("BFL image prompt must not be empty")
    if len(request.input_images) > BFL_IMAGE_MAX_INPUTS:
        raise ValueError("BFL image supports at most ten input images")
    ids = [image.asset_id for image in request.input_images]
    if len(ids) != len(set(ids)):
        raise ValueError("BFL image input asset IDs must be unique")
    settings = request.generation_settings
    if set(settings) - {"aspect_ratio", "resolution", "safety_tolerance", "grounding", "version"}:
        raise ValueError("BFL image contains unsupported generation settings")
    resolution = settings.get("resolution", "1k")
    if resolution not in BFL_IMAGE_ENABLED_RESOLUTIONS:
        raise ValueError("BFL image resolution is invalid")
    if settings.get("version", "latest") != "latest":
        raise ValueError("BFL image only supports version latest")
    safety = settings.get("safety_tolerance", 4)
    if type(safety) is not int or not 0 <= safety <= 4:
        raise ValueError("BFL image safety_tolerance is invalid")
    grounding = settings.get("grounding", False)
    if type(grounding) is not bool:
        raise ValueError("BFL image grounding must be a boolean")
    ratio = settings.get("aspect_ratio", request.aspect_ratio or "auto")
    if request.aspect_ratio is not None and ratio != request.aspect_ratio:
        raise ValueError("BFL image aspect ratio settings conflict")
    plan = getattr(semantics, "region_plan", None)
    if plan is not None:
        if ratio != "auto" and ratio != plan.target_aspect_ratio:
            raise ValueError("BFL region plan aspect ratio conflicts with the output frame")
        # autoでprompt/入力画像によって領域frameが変わることを防ぐ。
        if settings.get("aspect_ratio") == "auto":
            raise ValueError("BFL region plan requires an explicit aspect ratio")
        ratio = plan.target_aspect_ratio
    if ratio != "auto" and ratio not in BFL_IMAGE_ASPECT_RATIOS:
        raise ValueError("BFL image aspect ratio is invalid")
    prompt = _region_prompt(request)
    if len(prompt) > IMAGE_PROMPT_MAX_LENGTH:
        raise ValueError("BFL compiled prompt exceeds the length limit")
    payload: dict[str, Any] = {
        "prompt": prompt, "aspect_ratio": ratio, "resolution": resolution,
        "safety_tolerance": safety, "grounding": grounding, "version": "latest",
    }
    if request.input_images:
        images = []
        for image in request.input_images:
            if hashlib.sha256(image.data).hexdigest() != image.checksum:
                raise ValueError("BFL input image checksum does not match")
            _decode_image(image.data, image.mime_type, source=True)
            images.append(base64.b64encode(image.data).decode("ascii"))
        payload["images"] = images
    return payload


class BflImageProvider:
    """固定pairのworker専用adapter。submit/pollを永続化境界の前後で分ける。"""

    provider_id = BFL_PROVIDER_ID
    model_id = BFL_MODEL_ID

    def __init__(
        self, token_resolver: KeyResolver | None = None, *,
        transport: httpx.AsyncBaseTransport | None = None,
        resolve_host: HostResolver | None = None,
        timeout_seconds: float = 120.0,
        poll_interval_seconds: float = 1.5,
        generation_timeout_seconds: float = IMAGE_TIMEOUT_MAX_MS / 1000,
    ) -> None:
        for value in (timeout_seconds, poll_interval_seconds, generation_timeout_seconds):
            if type(value) not in {int, float} or not math.isfinite(value) or value <= 0:
                raise ValueError("BFL timeout and polling intervals must be positive finite numbers")
        if generation_timeout_seconds > IMAGE_TIMEOUT_MAX_MS / 1000:
            raise ValueError("BFL generation timeout exceeds the worker limit")
        self._token_resolver = token_resolver
        self._transport = transport
        self._resolve_host = resolve_host
        self._timeout_seconds = timeout_seconds
        self._poll_interval_seconds = poll_interval_seconds
        self._generation_timeout_seconds = generation_timeout_seconds

    @property
    def configured(self) -> bool:
        return self._token_resolver is not None or bool(os.environ.get("BFL_API_KEY", "").strip())

    @property
    def status(self) -> bool:
        """worker起動時に秘密値を返さず同期credentialの存在・形式だけ確認する。"""
        try:
            value = self._token_resolver() if self._token_resolver else os.environ.get("BFL_API_KEY", "").strip()
            if inspect.isawaitable(value):
                if inspect.iscoroutine(value):
                    value.close()
                return False
            return (
                isinstance(value, str) and 1 <= len(value) <= 4096
                and all(33 <= ord(char) <= 126 for char in value)
            )
        except Exception:
            return False

    async def _key(self) -> str:
        try:
            value = self._token_resolver() if self._token_resolver else os.environ.get("BFL_API_KEY", "").strip()
            if inspect.isawaitable(value):
                value = await value
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - credential/URLを含む例外を除去する
            raise BflImageProviderError("credential_unavailable") from None
        if (
            not isinstance(value, str) or not 1 <= len(value) <= 4096
            or any(ord(char) < 33 or ord(char) > 126 for char in value)
        ):
            raise BflImageProviderError("credential_unavailable")
        return value

    async def _transport_for_url(self, url: str) -> httpx.AsyncBaseTransport:
        host = urlsplit(url).hostname
        assert host is not None
        # HTTP mockではDNSを不要にする。resolverを注入したsecurity testは同じ検証を通す。
        addresses: tuple[str, ...] = ()
        if self._transport is None or self._resolve_host is not None:
            try:
                addresses = await asyncio.wait_for(asyncio.to_thread(
                    _resolve_public_addresses, host, resolve_host=self._resolve_host,
                ), timeout=self._timeout_seconds)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - credential/URLを含む例外を除去する
                raise BflImageProviderError("unsafe_or_unresolved_host", retryable=True) from None
        return self._transport or _pinned_async_http_transport(host, addresses)

    @staticmethod
    def _http_status(status: int, *, submit: bool, download: bool) -> None:
        if 200 <= status < 300:
            return
        if 300 <= status < 400:
            raise BflImageProviderError("redirect_rejected", submission_uncertain=submit)
        if status in {401, 403}:
            code = "output_expired_or_denied" if download else "authentication_failed"
        elif status == 402:
            code = "insufficient_credits"
        elif status == 404:
            code = "output_expired_or_missing" if download else "task_not_found"
        elif status == 429:
            code = "rate_limited"
        elif status >= 500:
            code = "service_unavailable"
        else:
            code = "request_rejected"
        raise BflImageProviderError(
            code, retryable=not submit and (status == 429 or status >= 500),
            submission_uncertain=submit and status >= 500,
        )

    async def _request(
        self, method: str, url: str, *, key: str | None = None,
        payload: Mapping[str, Any] | None = None, download: bool = False,
    ) -> tuple[bytes, str]:
        transport = await self._transport_for_url(url)
        submit = method == "POST"
        limit = BFL_IMAGE_OUTPUT_MAX_BYTES if download else BFL_IMAGE_JSON_MAX_BYTES
        # Clientごとのheader/cookieを共有しない。downloadにx-keyを混入させない。
        headers = {"Accept": "image/png, image/jpeg, image/webp" if download else "application/json", "Accept-Encoding": "identity"}
        if key is not None:
            if download:
                raise BflImageProviderError("credential_scope_violation")
            headers["x-key"] = key
        _install_private_transport_log_filter()
        log_token = _TRANSPORT_LOG_PRIVATE.set(True)
        try:
            async with (
                asyncio.timeout(self._timeout_seconds),
                httpx.AsyncClient(
                    transport=transport, timeout=self._timeout_seconds,
                    follow_redirects=False, trust_env=False,
                ) as client,
                client.stream(method, url, headers=headers, json=payload) as response,
            ):
                self._http_status(response.status_code, submit=submit, download=download)
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise BflImageProviderError("encoded_response_rejected", submission_uncertain=submit)
                mime = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                allowed = set(_MIME_BY_FORMAT.values()) if download else {"application/json"}
                if mime not in allowed:
                    raise BflImageProviderError("invalid_response_mime", submission_uncertain=submit)
                raw_length = response.headers.get("content-length")
                length = None
                if raw_length is not None:
                    if not re.fullmatch(r"[0-9]{1,12}", raw_length):
                        raise BflImageProviderError("invalid_content_length", submission_uncertain=submit)
                    length = int(raw_length)
                    if length > limit:
                        raise BflImageProviderError("response_too_large", submission_uncertain=submit)
                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    total += len(chunk)
                    if total > limit:
                        raise BflImageProviderError("response_too_large", submission_uncertain=submit)
                    chunks.append(chunk)
                if length is not None and total != length:
                    raise BflImageProviderError("content_length_mismatch", submission_uncertain=submit)
                return b"".join(chunks), mime
        except asyncio.CancelledError:
            raise
        except BflImageProviderError:
            raise
        except (TimeoutError, httpx.TimeoutException):
            raise BflImageProviderError("transport_timeout", retryable=not submit, submission_uncertain=submit) from None
        except Exception:  # noqa: BLE001 - credential/URLを含む例外を除去する
            raise BflImageProviderError("transport_failed", retryable=not submit, submission_uncertain=submit) from None
        finally:
            _TRANSPORT_LOG_PRIVATE.reset(log_token)

    @staticmethod
    def _json(data: bytes, *, submit: bool = False) -> dict[str, Any]:
        def unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError
                result[key] = value
            return result
        try:
            parsed = json.loads(data, object_pairs_hook=unique_pairs)
            if not isinstance(parsed, dict):
                raise TypeError
            return parsed
        except (UnicodeError, TypeError, ValueError, RecursionError):
            raise BflImageProviderError("invalid_json_response", submission_uncertain=submit) from None

    async def submit(self, request: ImageGenerationProviderRequest) -> BflImageSubmitReceipt:
        try:
            if not isinstance(request, ImageGenerationProviderRequest):
                raise TypeError
            request = ImageGenerationProviderRequest.model_validate(request.model_dump())
            body = build_bfl_image_payload(request)
            plan = getattr(request.image_semantics, "region_plan", None)
            plan_digest = None if plan is None else hashlib.sha256(json.dumps(
                plan.model_dump(mode="json"), sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False,
            ).encode()).hexdigest()
        except (TypeError, ValueError):
            raise BflImageProviderError("invalid_request") from None
        key = await self._key()
        submitted_at = datetime.now(UTC)
        raw, _ = await self._request("POST", BFL_IMAGE_URL, key=key, payload=body)
        data = self._json(raw, submit=True)
        try:
            return BflImageSubmitReceipt(
                provider_generation_id=data["id"], polling_url=data["polling_url"],
                submitted_at_utc=submitted_at,
                cost=data.get("cost"), input_mp=data.get("input_mp"), output_mp=data.get("output_mp"),
                compiled_prompt_digest=hashlib.sha256(body["prompt"].encode()).hexdigest(),
                semantic_plan_digest=plan_digest,
            )
        except (KeyError, TypeError, ValueError):
            # 2xx後にreceiptが不正でも、新規POSTを自動再試行してはいけない。
            raise BflImageProviderError("invalid_submit_receipt", submission_uncertain=True) from None

    async def poll(self, receipt: BflImageSubmitReceipt) -> BflImagePollResult:
        try:
            if not isinstance(receipt, BflImageSubmitReceipt):
                raise TypeError
            receipt = BflImageSubmitReceipt.model_validate(receipt.model_dump())
        except (TypeError, ValueError):
            raise BflImageProviderError("invalid_poll_receipt") from None
        key = await self._key()
        raw, _ = await self._request("GET", receipt.polling_url, key=key)
        data = self._json(raw)
        if data.get("id") != receipt.provider_generation_id:
            raise BflImageProviderError("task_id_mismatch")
        status = data.get("status")
        if not isinstance(status, str):
            raise BflImageProviderError("unknown_status")
        if status in _PENDING_STATUSES:
            return BflImagePollResult(status="pending", provider_status=status)
        # 現行APIのstatus enumを明示的に網羅する。`No Card Generated`も
        # terminalなprovider結果でありunknownな一時状態ではないため、既定の
        # 非retry分類により課金済みtaskを再POSTしない。
        errors = {
            "Request Moderated": "request_moderated",
            "Content Moderated": "content_moderated",
            "No Card Generated": "no_card_generated",
            "Error": "generation_failed",
            "Task not found": "task_not_found",
        }
        if status in errors:
            raise BflImageProviderError(errors[status])
        if status != "Ready":
            raise BflImageProviderError("unknown_status")
        result = data.get("result")
        try:
            if not isinstance(result, dict):
                raise TypeError
            url = _https_url(result.get("sample"), delivery=True)
            if data.get("cost") is not None:
                receipt = BflImageSubmitReceipt.model_validate({**receipt.model_dump(), "cost": data["cost"]})
        except (TypeError, ValueError):
            raise BflImageProviderError("invalid_ready_result") from None
        image_bytes, declared_mime = await self._request("GET", url, download=True)
        mime_type, width, height = _decode_image(image_bytes, declared_mime, source=False)
        return BflImagePollResult(status="ready", provider_status="Ready", result=BflImageGenerationProviderResult(
            image_bytes=image_bytes, mime_type=mime_type, width=width, height=height,
            provider_generation_id=receipt.provider_generation_id, provider_receipt=receipt,
        ))

    async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
        """単発互換用。production workerはsubmit receiptを保存してpollを使う。"""
        receipt = await self.submit(request)
        try:
            async with asyncio.timeout(self._generation_timeout_seconds):
                while True:
                    response = await self.poll(receipt)
                    if response.result is not None:
                        return response.result
                    await asyncio.sleep(self._poll_interval_seconds)
        except TimeoutError:
            raise BflImageProviderError("generation_timeout") from None

    async def cancel(self, generation_id: str | None) -> None:
        # BFLにはcancel APIがない。停止しても課金済みtaskが外部に残る可能性がある。
        del generation_id


BFLImageProvider = BflImageProvider
