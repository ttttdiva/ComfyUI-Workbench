"""BFL課金/認証を使わないpayload・lifecycle・transport境界の回帰検証。"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import generation_studio.bfl_image_provider as bfl
import httpx
import pytest
from generation_studio.bfl_image_provider import (
    BFL_IMAGE_OUTPUT_MAX_BYTES,
    BFL_IMAGE_URL,
    BflImageGenerationProviderResult,
    BflImagePollResult,
    BflImageProvider,
    BflImageProviderError,
    BflImageSubmitReceipt,
    build_bfl_image_payload,
    to_bfl_bbox,
    validate_bfl_polling_url,
)
from generation_studio.image_provider import (
    IMAGE_OUTPUT_MAX_BYTES,
    ImageGenerationProviderRequest,
    ImageGenerationProviderResult,
    ImageInput,
    ImageProviderRegistry,
)
from generation_studio.image_semantics import (
    ImageGenerationSemantics,
    ImageNormalizedBox,
    ImageRegionPlan,
)
from PIL import Image
from pydantic import ValidationError

TASK = "task_bfl_123"
POLL_URL = f"https://api.eu1.bfl.ai/v1/get_result?id={TASK}"
SAMPLE_URL = "https://delivery.eu1.bfl.ai/results/test.png?signature=test-private-signature"
KEY = "bfl-test-private-key"


def _png(size: tuple[int, int] = (32, 24), *, compress_level: int = 6) -> bytes:
    output = io.BytesIO()
    Image.new("RGBA", size, (32, 64, 96, 255)).save(output, format="PNG", compress_level=compress_level)
    return output.getvalue()


def _input(index: int = 0, data: bytes | None = None, mime: str = "image/png") -> ImageInput:
    data = _png((256, 256)) if data is None else data
    return ImageInput(asset_id=f"ast_source_{index:03d}", checksum=hashlib.sha256(data).hexdigest(), mime_type=mime, data=data)


def _request(**values: Any) -> ImageGenerationProviderRequest:
    return ImageGenerationProviderRequest(**{"prompt": "領域テスト", "metered": True, **values})


def _receipt(**values: Any) -> BflImageSubmitReceipt:
    return BflImageSubmitReceipt(**{"provider_generation_id": TASK, "polling_url": POLL_URL, **values})


def _provider(handler: Any, **values: Any) -> BflImageProvider:
    return BflImageProvider(lambda: KEY, transport=httpx.MockTransport(handler), **values)


def _box(x: float = 0.1, y: float = 0.2, width: float = 0.3, height: float = 0.4) -> ImageNormalizedBox:
    return ImageNormalizedBox(x=x, y=y, width=width, height=height)


def _plan(kind: str = "layout", regions: list[dict[str, Any]] | None = None, **values: Any) -> ImageRegionPlan:
    return ImageRegionPlan(**{
        "kind": kind, "target_aspect_ratio": "16:9",
        "regions": regions or [{"region_id": "tree", "operation": "create", "description": "緑の樹木", "target_box": _box()}],
        **values,
    })


def _ready_response(**values: Any) -> httpx.Response:
    return httpx.Response(200, json={"id": TASK, "status": "Ready", "result": {"sample": SAMPLE_URL}, **values})


def _image_handler(request: httpx.Request) -> httpx.Response:
    if request.url.host.startswith("delivery."):
        return httpx.Response(200, headers={"content-type": "image/png"}, content=_png())
    return _ready_response()


def test_payload_matches_official_flux3_field_subset_and_safe_defaults() -> None:
    payload = build_bfl_image_payload(_request())
    assert payload == {
        "prompt": "領域テスト", "aspect_ratio": "auto", "resolution": "1k",
        "safety_tolerance": 4, "grounding": False, "version": "latest",
    }
    assert set(payload) <= {"prompt", "images", "aspect_ratio", "resolution", "safety_tolerance", "grounding", "version"}


@pytest.mark.parametrize("resolution", ["768sq", "1k", "2k", "4k"])
def test_payload_accepts_official_resolution_enum(resolution: str) -> None:
    # 現Workbenchで価格確認済みの公式enumだけを実行する。
    assert build_bfl_image_payload(_request(generation_settings={"resolution": resolution}))["resolution"] == resolution


@pytest.mark.parametrize("ratio", sorted(bfl.BFL_IMAGE_ASPECT_RATIOS))
def test_payload_accepts_all_fifteen_fixed_ratios(ratio: str) -> None:
    assert build_bfl_image_payload(_request(aspect_ratio=ratio))["aspect_ratio"] == ratio


@pytest.mark.parametrize("values", [
    {"metered": False}, {"negative_prompt": "omit trees"}, {"seed": 0},
    {"width": 1024, "height": 1024}, {"prompt": "   "}, {"aspect_ratio": "11:7"},
    {"generation_settings": {"steps": 20}}, {"generation_settings": {"mask": "mask"}},
    {"generation_settings": {"negative_prompt": "bad"}}, {"generation_settings": {"seed": 42}},
    {"generation_settings": {"output_format": "png"}}, {"generation_settings": {"cfg": 7}},
    {"generation_settings": {"width": 1024}}, {"generation_settings": {"height": 1024}},
    {"generation_settings": {"resolution": "1.5k"}},
    {"generation_settings": {"resolution": "8k"}}, {"generation_settings": {"resolution": True}},
    {"generation_settings": {"grounding": "false"}}, {"generation_settings": {"grounding": 1}},
    {"generation_settings": {"safety_tolerance": True}}, {"generation_settings": {"safety_tolerance": 5}},
    {"generation_settings": {"safety_tolerance": 2.0}}, {"generation_settings": {"safety_tolerance": -1}},
    {"generation_settings": {"version": "2026-10-01"}},
    {"aspect_ratio": "1:1", "generation_settings": {"aspect_ratio": "16:9"}},
])
def test_payload_rejects_unrepresentable_controls(values: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        build_bfl_image_payload(_request(**values))


def test_grounding_true_requires_explicit_boolean_setting() -> None:
    assert build_bfl_image_payload(_request(generation_settings={"grounding": True}))["grounding"] is True


@pytest.mark.parametrize("semantics", [
    {"image_to_image": {"asset_id": "ast_source_000"}},
    {"inpaint": {"asset_id": "ast_source_000", "mask_asset_id": "ast_source_001"}},
    {"vibes": [{"asset_id": "ast_source_000"}]},
    {"characters": [{"prompt": "character"}]},
])
def test_payload_rejects_other_structured_lanes(semantics: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        build_bfl_image_payload(_request(image_semantics=semantics))


def test_input_order_is_stable_base64_only_and_at_most_ten() -> None:
    images = tuple(_input(index, _png((index + 256, 256))) for index in range(10))
    payload = build_bfl_image_payload(_request(input_images=images))
    assert payload["images"] == [base64.b64encode(image.data).decode() for image in images]
    with pytest.raises(ValueError, match="ten"):
        build_bfl_image_payload(_request(input_images=(*images, _input(10))))
    with pytest.raises(ValueError, match="unique"):
        build_bfl_image_payload(_request(input_images=(images[0], images[0])))


@pytest.mark.parametrize("mutation", ["checksum", "mime", "invalid_image", "large_raster"])
def test_input_bytes_mime_checksum_and_raster_are_verified(mutation: str) -> None:
    if mutation == "checksum":
        source = _input().model_copy(update={"checksum": "0" * 64})
    elif mutation == "mime":
        source = _input(mime="image/jpeg")
    elif mutation == "large_raster":
        source = _input(data=_png((8193, 1)))
    else:
        source = _input(data=b"\x89PNG\r\n\x1a\nmalformed")
    with pytest.raises((ValueError, BflImageProviderError)):
        build_bfl_image_payload(_request(input_images=(source,)))


def test_layout_prompt_rows_and_half_up_coordinates_are_deterministic() -> None:
    box = _box(x=0.2005, y=0.1005, width=0.599, height=0.799)
    semantics = ImageGenerationSemantics(region_plan=_plan(regions=[{
        "region_id": "tree", "operation": "create", "description": '緑の樹木 "夏"', "target_box": box,
    }]))
    payload = build_bfl_image_payload(_request(image_semantics=semantics))
    assert payload["aspect_ratio"] == "16:9"
    assert "<tree>" in payload["prompt"]
    rows = json.loads(payload["prompt"].splitlines()[-1])
    assert rows == [{"id": "tree", "desc": '緑の樹木 "夏"', "bbox": [101, 201, 900, 800]}]
    assert build_bfl_image_payload(_request(image_semantics=semantics)) == payload
    assert semantics.region_plan.regions[0].source_asset_id is None


def test_edit_rows_map_every_operation_and_ordered_source_index() -> None:
    sources = (_input(3), _input(1))
    regions = []
    for operation in ("create", "keep", "move", "replace", "remove"):
        row: dict[str, Any] = {"region_id": operation, "operation": operation, "description": operation}
        if operation != "create":
            row.update(source_asset_id=sources[1].asset_id, source_box=_box())
        if operation != "remove":
            row["target_box"] = _box() if operation == "keep" else _box(0.5, 0.1, 0.2, 0.3)
        regions.append(row)
    plan = _plan(kind="edit", regions=regions)
    payload = build_bfl_image_payload(_request(input_images=sources, image_semantics=ImageGenerationSemantics(region_plan=plan)))
    rows = json.loads(payload["prompt"].splitlines()[-1])
    assert [row["id"] for row in rows] == ["create", "keep", "move", "replace", "remove"]
    assert all("operation" not in row and "bbox" not in row for row in rows)
    assert rows[0]["from"] is rows[0]["src_bbox"] is None
    assert rows[1]["from"] == "ref_image_1"
    assert rows[1]["src_bbox"] == rows[1]["tgt_bbox"] == [200, 100, 600, 400]
    assert rows[2]["from"] == "ref_image_1" and rows[2]["tgt_bbox"] == [100, 500, 400, 700]
    assert rows[3]["from"] is rows[3]["src_bbox"] is None
    assert rows[4]["from"] == "ref_image_1" and rows[4]["tgt_bbox"] is None
    assert "Remove <remove>" in payload["prompt"] and "Add <create>" in payload["prompt"]
    assert "Replace <replace>" in payload["prompt"]
    assert plan.regions[3].source_asset_id == sources[1].asset_id


def test_missing_source_and_aspect_conflict_fail_before_http() -> None:
    plan = _plan(kind="edit", regions=[{
        "region_id": "keep", "operation": "keep", "description": "stay",
        "source_asset_id": "ast_source_001", "source_box": _box(), "target_box": _box(),
    }])
    semantics = ImageGenerationSemantics(region_plan=plan)
    with pytest.raises(ValueError, match="ordered"):
        build_bfl_image_payload(_request(image_semantics=semantics))
    for values in ({"aspect_ratio": "1:1"}, {"generation_settings": {"aspect_ratio": "auto"}}):
        with pytest.raises(ValueError, match="aspect ratio"):
            build_bfl_image_payload(_request(input_images=(_input(1),), image_semantics=semantics, **values))


def test_compiled_prompt_length_is_bounded_after_adding_region_rows() -> None:
    with pytest.raises(ValueError, match="length"):
        build_bfl_image_payload(_request(prompt="a" * 32_000, image_semantics=ImageGenerationSemantics(region_plan=_plan())))


@pytest.mark.parametrize("values", [
    (0.1, 0.2, 0.00001, 0.4), (-0.1, 0.2, 0.3, 0.4),
    (0.9, 0.2, 0.3, 0.4), (0.1, 0.2, 0.3, float("nan")),
    (True, 0.2, 0.3, 0.4),
])
def test_bbox_rejects_nonfinite_outside_and_quantized_zero_area(values: tuple[Any, ...]) -> None:
    with pytest.raises(ValueError):
        to_bfl_bbox(SimpleNamespace(**dict(zip(("x", "y", "width", "height"), values, strict=True))))


def test_receipt_is_strict_server_only_and_has_safe_metadata() -> None:
    stamp = datetime(2026, 10, 4, tzinfo=UTC)
    receipt = _receipt(submitted_at_utc=stamp, cost=2.5, input_mp=1, output_mp=16.7)
    assert BflImageSubmitReceipt.model_validate_json(receipt.model_dump_json()) == receipt
    assert receipt.submitted_at_utc == stamp
    assert "polling_url" not in receipt.safe_metadata()
    assert "https://" not in json.dumps(receipt.safe_metadata())
    assert POLL_URL not in repr(receipt)
    assert receipt.safe_metadata()["submitted_at_utc"] == "2026-10-04T00:00:00Z"
    for values in ({"cost": 10 ** 1000}, {"cost": -1}, {"cost": float("nan")}, {"input_mp": True}, {"output_mp": "3"}, {"submitted_at_utc": stamp.replace(tzinfo=None)}, {"model_id": "flux-2-pro"}, {"api_key": KEY}):
        with pytest.raises(ValidationError):
            _receipt(**values)


@pytest.mark.parametrize("url", [
    f"http://api.bfl.ai/v1/get_result?id={TASK}",
    f"https://api.bfl.ai.evil.test/v1/get_result?id={TASK}",
    f"https://api.evil-bfl.ai/v1/get_result?id={TASK}",
    f"https://delivery.eu1.bfl.ai/v1/get_result?id={TASK}",
    f"https://api.bfl.ai:8443/v1/get_result?id={TASK}",
    f"https://user:pass@api.bfl.ai/v1/get_result?id={TASK}",
    f"https://api.bfl.ai/v1/get_result?id={TASK}#secret",
    f"https://api.bfl.ai/v1/get_result?id={TASK}&token=secret",
    f"https://api.bfl.ai/v1/get_result?id={TASK}&id={TASK}",
    "https://api.bfl.ai/v1/get_result?id=other",
    f"https://api.bfl.ai/v1/flux-3-image?id={TASK}",
    f"https://api.bfl.ai./v1/get_result?id={TASK}",
    f"https://127.0.0.1/v1/get_result?id={TASK}",
    f"https://[::1]/v1/get_result?id={TASK}",
    f"https://localhost/v1/get_result?id={TASK}",
    f"https://api.bfl.ai/v1/get_result?%69d={TASK}",
    f"https://api.bfl.ai/v1/get_result?id={TASK}\n",
])
def test_polling_locator_rejects_urls_not_bound_to_a_trusted_task(url: str) -> None:
    with pytest.raises(ValueError):
        validate_bfl_polling_url(url, TASK)


async def test_submit_and_poll_use_returned_url_without_resubmitting_and_download_without_key(caplog: pytest.LogCaptureFixture) -> None:
    seen = []
    statuses = iter(["Pending", "Reasoning", "Generating", "Ready"])

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST":
            assert str(request.url) == BFL_IMAGE_URL
            assert request.headers["x-key"] == KEY
            return httpx.Response(200, json={"id": TASK, "polling_url": POLL_URL, "cost": 4, "input_mp": 0, "output_mp": 1}, headers={"set-cookie": "bad=cookie"})
        if request.url.host.startswith("delivery."):
            assert "x-key" not in request.headers and "authorization" not in request.headers
            assert "cookie" not in request.headers
            assert str(request.url) == SAMPLE_URL
            return httpx.Response(200, headers={"content-type": "image/png"}, content=_png())
        assert str(request.url) == POLL_URL and request.headers["x-key"] == KEY
        status = next(statuses)
        return _ready_response(cost=3) if status == "Ready" else httpx.Response(200, json={"id": TASK, "status": status})

    caplog.set_level(logging.DEBUG)
    provider = _provider(handler)
    receipt = await provider.submit(_request())
    assert receipt.cost == 4 and receipt.compiled_prompt_digest == hashlib.sha256("領域テスト".encode()).hexdigest()
    for status in ("Pending", "Reasoning", "Generating"):
        polled = await provider.poll(BflImageSubmitReceipt.model_validate_json(receipt.model_dump_json()))
        assert polled.status == "pending" and polled.provider_status == status and polled.result is None
    result = (await provider.poll(receipt)).result
    assert result is not None and result.width == 32 and result.height == 24
    assert result.mime_type == "image/png" and result.provider_generation_id == TASK
    assert result.safe_metadata()["cost"] == 3
    assert "polling_url" not in result.model_dump() and "provider_receipt" not in result.model_dump()
    assert [item.method for item in seen].count("POST") == 1
    assert KEY not in caplog.text and "test-private-signature" not in caplog.text and "領域テスト" not in caplog.text
    logging.getLogger("httpx").info("別taskのtransport logを維持")
    assert "別taskのtransport logを維持" in caplog.text


async def test_submit_region_receipt_has_semantic_and_compiled_digests() -> None:
    provider = _provider(lambda _: httpx.Response(200, json={"id": TASK, "polling_url": POLL_URL}))
    receipt = await provider.submit(_request(image_semantics=ImageGenerationSemantics(region_plan=_plan())))
    assert len(receipt.semantic_plan_digest or "") == len(receipt.compiled_prompt_digest or "") == 64


@pytest.mark.parametrize(("status", "code"), [
    ("Request Moderated", "request_moderated"), ("Content Moderated", "content_moderated"),
    ("No Card Generated", "no_card_generated"),
    ("Error", "generation_failed"), ("Task not found", "task_not_found"),
    ("Completed", "unknown_status"), ({"unsafe": "value"}, "unknown_status"),
])
async def test_poll_terminal_failures_and_unknown_status_are_sanitized(status: Any, code: str) -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": TASK, "status": status, "details": KEY, "result": {"sample": SAMPLE_URL}})

    with pytest.raises(BflImageProviderError) as caught:
        await _provider(handler).poll(_receipt())
    assert caught.value.code == code and not caught.value.retryable
    assert KEY not in str(caught.value) and SAMPLE_URL not in str(caught.value)
    assert len(seen) == 1 and seen[0].method == "GET"


@pytest.mark.parametrize(("status", "code", "uncertain"), [
    (302, "redirect_rejected", True), (401, "authentication_failed", False),
    (402, "insufficient_credits", False), (422, "request_rejected", False),
    (429, "rate_limited", False), (500, "service_unavailable", True),
])
async def test_submit_http_errors_never_retry(status: int, code: str, uncertain: bool) -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, headers={"location": "https://evil.test", "retry-after": "0"}, text=KEY)

    with pytest.raises(BflImageProviderError) as caught:
        await _provider(handler).submit(_request())
    assert caught.value.code == code and caught.value.submission_uncertain is uncertain
    assert not caught.value.retryable and len(seen) == 1
    assert KEY not in str(caught.value)


@pytest.mark.parametrize("response", [
    {"id": TASK}, {"id": TASK, "polling_url": POLL_URL, "cost": -1},
    {"id": TASK, "polling_url": "https://evil.test/get"},
    {"id": "different", "polling_url": POLL_URL},
])
async def test_invalid_submit_receipt_is_uncertain_not_resubmitted(response: dict[str, Any]) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=response)

    with pytest.raises(BflImageProviderError) as caught:
        await _provider(handler).submit(_request())
    assert caught.value.code == "invalid_submit_receipt"
    assert caught.value.submission_uncertain and calls == 1


@pytest.mark.parametrize("method", ["submit", "poll"])
async def test_timeout_has_safe_retry_classification_without_internal_retry(method: str) -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout(f"secret {KEY} {SAMPLE_URL}")

    with pytest.raises(BflImageProviderError) as caught:
        if method == "submit":
            await _provider(handler).submit(_request())
        else:
            await _provider(handler).poll(_receipt())
    assert calls == 1
    assert caught.value.submission_uncertain is (method == "submit")
    assert caught.value.retryable is (method == "poll")
    assert KEY not in str(caught.value) and SAMPLE_URL not in str(caught.value)


async def test_poll_transient_error_can_be_reconciled_using_same_receipt() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(503, text=KEY) if len(seen) == 1 else _image_handler(request)

    provider = _provider(handler)
    receipt = _receipt()
    with pytest.raises(BflImageProviderError) as caught:
        await provider.poll(receipt)
    assert caught.value.retryable and not caught.value.submission_uncertain
    assert (await provider.poll(receipt)).status == "ready"
    assert all(request.method == "GET" for request in seen)


@pytest.mark.parametrize("url", [
    "http://delivery.eu1.bfl.ai/test.png", "https://delivery.eu1.bfl.ai.evil.test/test.png",
    "https://delivery.bfl.ai/test.png", "https://api.bfl.ai/test.png",
    "https://delivery.eu1.bfl.ai:444/test.png", "https://delivery.eu1.bfl.ai/test.png#token",
    "https://user@delivery.eu1.bfl.ai/test.png", "https://127.0.0.1/test.png",
    "https://[::1]/test.png", "https://localhost/test.png",
    "https://delivery.eu1.bfl.ai\\@evil.test/test.png",
])
async def test_sample_url_ssrf_is_rejected_before_download(url: str) -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ready_response(result={"sample": url})

    with pytest.raises(BflImageProviderError, match="invalid_ready_result"):
        await _provider(handler).poll(_receipt())
    assert len(seen) == 1


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.2", "169.254.169.254", "::1", "fc00::1", "192.0.2.1"])
async def test_allowed_host_resolving_private_or_reserved_is_rejected(ip: str) -> None:
    seen = []
    provider = _provider(lambda request: seen.append(request), resolve_host=lambda _: [ip])
    with pytest.raises(BflImageProviderError, match="unsafe_or_unresolved_host"):
        await provider.poll(_receipt())
    assert not seen


async def test_dns_snapshot_is_resolved_once_and_pinned_for_api_and_download(monkeypatch: pytest.MonkeyPatch) -> None:
    resolutions = []
    pins = []

    def resolver(host: str) -> list[str]:
        resolutions.append(host)
        return ["8.8.8.8"]

    def transport(host: str, addresses: tuple[str, ...]) -> httpx.AsyncBaseTransport:
        pins.append((host, addresses))
        return httpx.MockTransport(_image_handler)

    monkeypatch.setattr(bfl, "_pinned_async_http_transport", transport)
    provider = BflImageProvider(lambda: KEY, resolve_host=resolver)
    assert (await provider.poll(_receipt())).status == "ready"
    assert resolutions == ["api.eu1.bfl.ai", "delivery.eu1.bfl.ai"]
    assert pins == [(host, ("8.8.8.8",)) for host in resolutions]


@pytest.mark.parametrize("mode", ["redirect", "expired", "mime", "malformed", "length", "encoded", "too_large"])
async def test_download_error_does_not_resubmit_or_follow_redirect(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []
    if mode == "too_large":
        monkeypatch.setattr(bfl, "BFL_IMAGE_OUTPUT_MAX_BYTES", 10)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if not request.url.host.startswith("delivery."):
            return _ready_response()
        if mode == "redirect":
            return httpx.Response(302, headers={"location": "https://127.0.0.1/test"})
        if mode == "expired":
            return httpx.Response(403, text=KEY)
        content = b"invalid image" if mode == "malformed" else _png()
        headers = {"content-type": "image/jpeg" if mode == "mime" else "image/png"}
        if mode == "length":
            headers["content-length"] = "-1"
        if mode == "encoded":
            headers["content-encoding"] = "custom-encoding"
        return httpx.Response(200, content=content, headers=headers)

    with pytest.raises(BflImageProviderError) as caught:
        await _provider(handler).poll(_receipt())
    assert len(seen) == 2 and all(request.method == "GET" for request in seen)
    assert KEY not in str(caught.value) and "signature" not in str(caught.value)
    assert not caught.value.retryable


async def test_output_larger_than_shared_limit_is_bfl_only() -> None:
    image = _png((2100, 2100), compress_level=0)
    assert IMAGE_OUTPUT_MAX_BYTES < len(image) < BFL_IMAGE_OUTPUT_MAX_BYTES

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host.startswith("delivery."):
            return httpx.Response(200, content=image, headers={"content-type": "image/png"})
        return _ready_response()

    result = (await _provider(handler).poll(_receipt())).result
    assert isinstance(result, BflImageGenerationProviderResult)
    assert result.width == result.height == 2100 and result.image_bytes == image
    with pytest.raises(ValidationError):
        ImageGenerationProviderResult(image_bytes=image, mime_type="image/png")


@pytest.mark.parametrize("data", [b'not json', b'{"id":"one","id":"two"}', b'[]'])
async def test_invalid_submit_json_is_sanitized_and_uncertain(data: bytes) -> None:
    provider = _provider(lambda _: httpx.Response(200, content=data, headers={"content-type": "application/json"}))
    with pytest.raises(BflImageProviderError) as caught:
        await provider.submit(_request())
    assert caught.value.code == "invalid_json_response" and caught.value.submission_uncertain


async def test_invalid_request_never_resolves_key_or_calls_http() -> None:
    calls = []
    provider = BflImageProvider(lambda: calls.append("key"), transport=httpx.MockTransport(lambda _: calls.append("http")))
    with pytest.raises(BflImageProviderError, match="invalid_request"):
        await provider.submit(_request(seed=1))
    assert calls == []


async def test_tampered_receipt_never_resolves_key_or_calls_http() -> None:
    calls = []
    provider = BflImageProvider(lambda: calls.append("key"), transport=httpx.MockTransport(lambda _: calls.append("http")))
    receipt = _receipt().model_copy(update={"polling_url": "https://evil.test/"})
    with pytest.raises(BflImageProviderError, match="invalid_poll_receipt"):
        await provider.poll(receipt)
    assert calls == []


async def test_generate_compatibility_is_submit_then_poll_once_no_extra_output() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.method)
        if request.method == "POST":
            return httpx.Response(200, json={"id": TASK, "polling_url": POLL_URL})
        return _image_handler(request)

    result = await _provider(handler).generate(_request())
    assert result.provider_generation_id == TASK and calls == ["POST", "GET", "GET"]


async def test_cancel_has_no_invented_remote_endpoint() -> None:
    calls = []
    await _provider(lambda request: calls.append(request)).cancel(TASK)
    assert not calls


async def test_cancellation_propagates_without_retry() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _provider(handler).submit(_request())
    assert len(calls) == 1


def test_registry_uses_exact_pair_and_poll_result_rejects_incoherent_state() -> None:
    provider = _provider(_image_handler)
    registry = ImageProviderRegistry([provider])
    assert registry.resolve("bfl", "flux-3-image") is provider
    with pytest.raises(KeyError):
        registry.resolve("bfl", "flux-3-action")
    with pytest.raises(ValidationError):
        BflImagePollResult(status="ready", provider_status="Ready")


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


@pytest.mark.parametrize("mode", ["overflow", "mismatch", "bad_length"])
async def test_streaming_download_bounds_do_not_depend_on_content_length(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bfl, "BFL_IMAGE_OUTPUT_MAX_BYTES", 64)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if not request.url.host.startswith("delivery."):
            return _ready_response()
        headers = {"content-type": "image/png"}
        if mode == "mismatch":
            headers["content-length"] = "63"
        if mode == "bad_length":
            headers["content-length"] = "64, 64"
        chunks = [b"a" * 40, b"b" * 40] if mode == "overflow" else [b"a" * 32]
        return httpx.Response(200, headers=headers, stream=_Chunks(chunks))

    with pytest.raises(BflImageProviderError) as caught:
        await _provider(handler).poll(_receipt())
    assert caught.value.code == {"overflow": "response_too_large", "mismatch": "content_length_mismatch", "bad_length": "invalid_content_length"}[mode]
    assert len(seen) == 2


async def test_json_body_stream_is_bounded_and_uncertain_after_submit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bfl, "BFL_IMAGE_JSON_MAX_BYTES", 16)
    provider = _provider(lambda _: httpx.Response(200, headers={"content-type": "application/json"}, stream=_Chunks([b"a" * 32])))
    with pytest.raises(BflImageProviderError) as caught:
        await provider.submit(_request())
    assert caught.value.code == "response_too_large" and caught.value.submission_uncertain


async def test_poll_rejects_mismatching_task_id_before_download() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _ready_response(id="other-task")

    with pytest.raises(BflImageProviderError, match="task_id_mismatch"):
        await _provider(handler).poll(_receipt())
    assert len(seen) == 1


async def test_output_raster_is_rejected_before_allocating_full_image(monkeypatch: pytest.MonkeyPatch) -> None:
    image = _png((16, 16))
    monkeypatch.setattr(bfl, "BFL_IMAGE_OUTPUT_MAX_PIXELS", 100)
    decoded = []
    original_load = Image.Image.load

    def load(self, *args, **kwargs):
        decoded.append(True)
        return original_load(self, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "load", load)
    with pytest.raises(BflImageProviderError, match="invalid_output_image"):
        bfl._decode_image(image, "image/png", source=False)
    assert decoded == []


async def test_animated_output_is_rejected() -> None:
    data = io.BytesIO()
    image = Image.new("RGB", (16, 16), "red")
    image.save(data, format="PNG", save_all=True, append_images=[Image.new("RGB", (16, 16), "blue")])
    with pytest.raises(BflImageProviderError, match="invalid_output_image"):
        bfl._decode_image(data.getvalue(), "image/png", source=False)


@pytest.mark.parametrize("value", [None, "", "\r\nx-key:evil", "with space", "秘密"])
async def test_invalid_credentials_do_not_open_http(value: str | None) -> None:
    calls = []
    provider = BflImageProvider(lambda: value, transport=httpx.MockTransport(lambda request: calls.append(request)))
    with pytest.raises(BflImageProviderError, match="credential_unavailable"):
        await provider.submit(_request())
    assert not calls


async def test_async_key_resolver_and_failure_are_sanitized() -> None:
    async def good():
        return KEY

    async def bad():
        raise RuntimeError(f"do not log {KEY}")

    provider = BflImageProvider(good, transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"id": TASK, "polling_url": POLL_URL})))
    assert (await provider.submit(_request())).provider_generation_id == TASK
    with pytest.raises(BflImageProviderError) as caught:
        await BflImageProvider(bad).submit(_request())
    assert KEY not in str(caught.value)


async def test_wall_clock_timeout_bounds_slow_stream() -> None:
    async def handler(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)
        return _ready_response()

    with pytest.raises(BflImageProviderError) as caught:
        await _provider(handler, timeout_seconds=0.01).poll(_receipt())
    assert caught.value.code == "transport_timeout" and caught.value.retryable


async def test_generate_deadline_does_not_resubmit_pending_task() -> None:
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(request)
            return httpx.Response(200, json={"id": TASK, "polling_url": POLL_URL})
        return httpx.Response(200, json={"id": TASK, "status": "Pending"})

    with pytest.raises(BflImageProviderError, match="generation_timeout"):
        await _provider(handler, generation_timeout_seconds=0.01, poll_interval_seconds=0.1).generate(_request())
    assert len(posts) == 1


def test_receipt_boolean_schema_and_mismatching_result_ids_are_rejected() -> None:
    with pytest.raises(ValidationError):
        _receipt(schema_version=True)
    with pytest.raises(ValidationError):
        BflImageGenerationProviderResult(image_bytes=_png(), mime_type="image/png", provider_generation_id="other", provider_receipt=_receipt())


@pytest.mark.parametrize("size", [(1, 1), (255, 256), (256, 255)])
async def test_tiny_source_image_is_rejected_before_post(size: tuple[int, int]) -> None:
    calls = []
    provider = _provider(lambda request: calls.append(request))
    with pytest.raises(BflImageProviderError, match="invalid_input_image"):
        await provider.submit(_request(input_images=(_input(data=_png(size)),)))
    assert calls == []


def test_256_square_source_boundary_is_accepted_without_resizing() -> None:
    source = _input(data=_png((256, 256)))
    payload = build_bfl_image_payload(_request(input_images=(source,)))
    assert base64.b64decode(payload["images"][0]) == source.data
    assert bfl._decode_image(_png((1, 1)), "image/png", source=False) == ("image/png", 1, 1)
