"""実API/課金/credential不要の公開schema・単発送信・秘密境界テスト。"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import unittest
from datetime import UTC, datetime

import httpx
from generation_studio.comfy_seedance_provider import (
    COMFY_SEEDANCE_MODEL_ID,
    COMFY_SEEDANCE_MODEL_URL,
    COMFY_SEEDANCE_SUBMIT_URL,
    COMFY_STORAGE_URL,
    ComfySeedanceProvider,
    ComfySeedanceRequest,
    UploadedReference,
)
from generation_studio.fal_previs_provider import (
    FAL_PREVIS_MODEL_ID,
    FAL_PREVIS_SUBMIT_URL,
    FalPrevisProvider,
    FalPrevisRequest,
    PrevisProviderError,
    ProviderQueueHandle,
)

NOW = datetime(2026, 10, 12, tzinfo=UTC)
EXPIRY = "2026-10-13T00:00:00Z"
SECRET = "test-only-key-never-persist"
MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isomiso2" + b"payload"
PNG = b"\x89PNG\r\n\x1a\n" + b"test"


def handle_body(provider="fal", request_id="task-123", status="IN_QUEUE", full_fal=False):
    if provider == "fal":
        base = "https://queue.fal.run/" + (
            FAL_PREVIS_MODEL_ID if full_fal else "minimax/h3-max-turbo")
    else:
        base = COMFY_SEEDANCE_MODEL_URL
    response = f"{base}/requests/{request_id}"
    return {"request_id": request_id, "status": status, "status_url": response + "/status",
            "response_url": response, "cancel_url": response + "/cancel"}


def handle(provider="fal"):
    body = handle_body(provider)
    body.pop("status")
    return ProviderQueueHandle(provider, FAL_PREVIS_MODEL_ID if provider == "fal"
                               else COMFY_SEEDANCE_MODEL_ID, **body)


def reference(asset_id="depth", mime="video/mp4", url=None):
    payload = MP4 if mime == "video/mp4" else PNG
    return UploadedReference(asset_id, hashlib.sha256(payload).hexdigest(), mime, len(payload),
        url or f"https://storage.example.com/{asset_id}?signature=temporary-secret", EXPIRY,
        1280 if mime == "video/mp4" else 512, 720 if mime == "video/mp4" else 512,
        5 if mime == "video/mp4" else None)


def final_request(**kw):
    return ComfySeedanceRequest("Video 1 supplies motion; Image 1 supplies appearance.",
                               reference(), (reference("character", "image/png"),), **kw)


def client(fn):
    return httpx.AsyncClient(transport=httpx.MockTransport(fn), trust_env=False)


class ProviderDtoTests(unittest.TestCase):
    def test_fal_exact_schema_no_local_h3_settings(self):
        req = FalPrevisRequest("A faceless live-action actor", duration=0.92, seed=-7)
        payload = req.to_payload()
        self.assertEqual(payload["resolution"], "480P")
        self.assertEqual(payload["prompt_expansion_mode"], "disabled")
        self.assertNotIn("fps", payload)
        self.assertNotIn("model", payload)
        self.assertNotIn("reference_image", payload)
        self.assertTrue(payload["enable_safety_checker"])
        self.assertFalse(payload["sync_mode"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            req.duration = 5
        self.assertNotIn(req.prompt, repr(req))

    def test_fal_validation(self):
        for kwargs in ({"duration": float("nan")}, {"duration": True}, {"duration": 0.5},
                       {"resolution": "720p"}, {"seed": True}, {"prompt_expansion_mode": "auto"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(PrevisProviderError):
                FalPrevisRequest("test", **kwargs)

    def test_url_boundaries_and_both_official_fal_handle_paths(self):
        for full in (False, True):
            body = handle_body(full_fal=full)
            body.pop("status")
            self.assertEqual(ProviderQueueHandle("fal", FAL_PREVIS_MODEL_ID, **body).request_id,
                             "task-123")
        h = handle()
        for bad in ("https://evil.example/task", h.status_url + "?api_key=secret",
                    h.status_url + "#secret", h.status_url.replace("task-123", "another"),
                    h.status_url.replace("https://", "http://"),
                    h.status_url.replace("queue.fal.run", "queue.fal.run.evil.example"),
                    h.status_url.replace("queue.fal.run", "secret@queue.fal.run"),
                    h.status_url.replace("queue.fal.run", "127.0.0.1")):
            with self.subTest(bad=bad), self.assertRaises(PrevisProviderError):
                dataclasses.replace(h, status_url=bad)

    def test_seedance_simultaneous_roles_and_real_schema(self):
        req = final_request(seed=4294967295)
        body = req.to_payload()
        self.assertEqual([item["type"] for item in body["content"]],
                         ["text", "video_url", "image_url"])
        self.assertEqual([item.get("role") for item in body["content"]][1:],
                         ["reference_video", "reference_image"])
        self.assertNotIn("model", body)
        self.assertNotIn("reference_video", body)
        self.assertNotIn("fallback_provider", body)
        for key in ("model_provider", "callback_url", "first_frame"):
            self.assertNotIn(key, body)
        with self.assertRaises(PrevisProviderError):
            final_request(resolution="1080p")
        self.assertNotIn("temporary-secret", repr(req))
        self.assertNotIn("temporary-secret", json.dumps(req.depth_reference.durable_projection()))

    def test_reference_validation(self):
        req = final_request()
        for change in ({"character_references": []}, {"character_references": ()},
                       {"depth_reference": reference("wrong", "image/png")},
                       {"depth_reference": dataclasses.replace(reference(), duration=1)},
                       {"character_references": (dataclasses.replace(reference("img", "image/png"), width=20),)}):
            with self.subTest(change=change), self.assertRaises(PrevisProviderError):
                dataclasses.replace(req, **change)

    def test_fal_estimate_is_not_actual_or_price_lock(self):
        quote = FalPrevisProvider.estimate(FalPrevisRequest("test", duration=5, resolution="480P"))
        self.assertEqual(quote.min_cost_micros, 125000)
        self.assertEqual(quote.max_cost_micros, 142500)
        self.assertFalse(quote.price_locked)


class FalProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_submit_exact_auth_and_handles(self):
        seen = []
        def wire(req):
            seen.append(req)
            self.assertEqual(str(req.url), FAL_PREVIS_SUBMIT_URL)
            self.assertEqual(req.headers["authorization"], f"Key {SECRET}")
            self.assertNotIn("x-api-key", req.headers)
            self.assertEqual(json.loads(req.content), FalPrevisRequest("hello").to_payload())
            return httpx.Response(200, json=handle_body())
        async with client(wire) as c:
            provider = FalPrevisProvider(lambda: SECRET, client=c)
            result = await provider.submit(FalPrevisRequest("hello"))
        self.assertEqual(len(seen), 1)
        self.assertEqual(result.request_id, "task-123")
        self.assertNotIn(SECRET, repr(result))
        self.assertNotIn(SECRET, json.dumps(result.handle.durable_projection()))

    async def test_timeout_never_resubmits_and_redacts(self):
        seen = []
        def wire(req):
            seen.append(req)
            raise httpx.ReadTimeout("server echoed " + SECRET, request=req)
        async with client(wire) as c:
            provider = FalPrevisProvider(lambda: SECRET, client=c)
            with self.assertRaises(PrevisProviderError) as caught:
                await provider.submit(FalPrevisRequest("hello"))
        self.assertTrue(caught.exception.acceptance_unknown)
        self.assertNotIn(SECRET, str(caught.exception))
        self.assertEqual(len(seen), 1)

    async def test_malformed_accepted_submit_retains_known_id(self):
        body = handle_body()
        body["cancel_url"] = "https://evil.example/steal"
        async with client(lambda req: httpx.Response(200, json=body)) as c:
            with self.assertRaises(PrevisProviderError) as caught:
                await FalPrevisProvider(lambda: SECRET, client=c).submit(FalPrevisRequest("hello"))
        self.assertTrue(caught.exception.acceptance_unknown)
        self.assertEqual(caught.exception.request_id, "task-123")

    async def test_http_errors_ambiguous_5xx_definite_4xx(self):
        for status, unknown in ((503, True), (408, True), (401, False), (422, False), (429, False)):
            with self.subTest(status=status):
                async with client(lambda req, status=status: httpx.Response(status, text=SECRET)) as c:
                    with self.assertRaises(PrevisProviderError) as caught:
                        await FalPrevisProvider(lambda: SECRET, client=c).submit(FalPrevisRequest("hi"))
                self.assertEqual(caught.exception.acceptance_unknown, unknown)
                self.assertNotIn(SECRET, str(caught.exception))

    async def test_redirect_not_followed_or_credential_leaked(self):
        seen = []
        def wire(req):
            seen.append(str(req.url))
            return httpx.Response(307, headers={"location": "https://evil.example"})
        async with client(wire) as c:
            with self.assertRaises(PrevisProviderError) as caught:
                await FalPrevisProvider(lambda: SECRET, client=c).submit(FalPrevisRequest("hi"))
        self.assertTrue(caught.exception.acceptance_unknown)
        self.assertEqual(seen, [FAL_PREVIS_SUBMIT_URL])

    async def test_completed_is_not_success_until_result_read(self):
        calls = []
        def wire(req):
            calls.append(req)
            if req.url.path.endswith("/status"):
                return httpx.Response(200, json={"status": "COMPLETED"})
            return httpx.Response(200, json={"video": {"url": "https://v3b.fal.media/output.mp4?token=ephemeral",
                                                        "content_type": "video/mp4"},
                                             "expanded_prompt": "expanded"})
        async with client(wire) as c:
            p = FalPrevisProvider(lambda: SECRET, client=c)
            state = await p.query(handle())
            self.assertEqual(state.state, "completed")
            result = await p.result(handle())
        self.assertEqual(result.expanded_prompt, "expanded")
        self.assertEqual(result.state, "succeeded")
        self.assertIsNone(result.actual_cost_micros)
        self.assertNotIn("ephemeral", repr(result))
        self.assertNotIn("ephemeral", json.dumps(result.durable_projection()))
        self.assertEqual([r.method for r in calls], ["GET", "GET"])

    async def test_cancel_is_only_request(self):
        async with client(lambda r: httpx.Response(202, json={"status": "CANCELLATION_REQUESTED"})) as c:
            result = await FalPrevisProvider(lambda: SECRET, client=c).cancel(handle())
        self.assertFalse(result.remote_stopped)
        self.assertTrue(result.charge_may_apply)

    async def test_accepted_broken_body_header_id_is_diagnostic_only(self):
        async with client(lambda r: httpx.Response(200, content=b'{broken', headers={
                "content-type": "application/json", "x-fal-request-id": "accepted-task"})) as c:
            with self.assertRaises(PrevisProviderError) as caught:
                await FalPrevisProvider(lambda: SECRET, client=c).submit(FalPrevisRequest("hi"))
        self.assertTrue(caught.exception.acceptance_unknown)
        self.assertIsNone(caught.exception.request_id)
        self.assertEqual(caught.exception.diagnostic_id, "accepted-task")

    async def test_malformed_submit_status_is_still_unknown(self):
        body = {**handle_body(), "status": ["IN_QUEUE"]}
        async with client(lambda r: httpx.Response(200, json=body)) as c:
            with self.assertRaises(PrevisProviderError) as caught:
                await FalPrevisProvider(lambda: SECRET, client=c).submit(FalPrevisRequest("hi"))
        self.assertTrue(caught.exception.acceptance_unknown)
        self.assertEqual(caught.exception.request_id, "task-123")

    async def test_cookie_response_cannot_leak_to_next_call(self):
        calls = []
        def wire(req):
            calls.append(req)
            self.assertNotIn("cookie", req.headers)
            return httpx.Response(200, json={"status": "COMPLETED"},
                                  headers={"set-cookie": "private=secret; Path=/; Secure"})
        async with client(wire) as c:
            p = FalPrevisProvider(lambda: SECRET, client=c)
            await p.query(handle())
            await p.query(handle())
        self.assertEqual(len(calls), 2)

    async def test_forbidden_client_defaults(self):
        for kwargs in ({"headers": {"Authorization": SECRET}}, {"cookies": {"session": "secret"}},
                       {"params": {"key": SECRET}}, {"auth": ("user", SECRET)},
                       {"event_hooks": {"request": [lambda req: None]}}):
            async with httpx.AsyncClient(trust_env=False, **kwargs) as c:
                with self.subTest(kwargs=list(kwargs)), self.assertRaises(PrevisProviderError):
                    FalPrevisProvider(lambda: SECRET, client=c)

    async def test_duplicate_json_and_large_length(self):
        responses = [httpx.Response(200, content=b'{"status":"IN_QUEUE","status":"COMPLETED"}',
                                   headers={"content-type": "application/json"}),
                     httpx.Response(200, content=b'{}', headers={"content-type": "application/json",
                                                               "content-length": "9999999999"})]
        for response in responses:
            async with client(lambda r, response=response: response) as c:
                with self.assertRaises(PrevisProviderError) as caught:
                    await FalPrevisProvider(lambda: SECRET, client=c).submit(FalPrevisRequest("hi"))
                self.assertTrue(caught.exception.acceptance_unknown)


class ComfyProviderTests(unittest.IsolatedAsyncioTestCase):
    def provider(self, c, **kwargs):
        return ComfySeedanceProvider(lambda: SECRET, client=c, now=lambda: NOW, **kwargs)

    async def test_queue_idempotency_exact_body_and_no_fallback(self):
        seen = []
        def wire(req):
            seen.append(req)
            self.assertEqual(str(req.url), COMFY_SEEDANCE_SUBMIT_URL)
            self.assertEqual(req.headers["x-api-key"], SECRET)
            self.assertNotIn("authorization", req.headers)
            self.assertEqual(req.headers["idempotency-key"], "persisted-intent-123")
            self.assertEqual(json.loads(req.content), final_request().to_payload())
            return httpx.Response(201, json=handle_body("comfy"), headers={"Idempotent-Replayed": "true"})
        async with client(wire) as c:
            result = await self.provider(c).submit(final_request(), idempotency_key="persisted-intent-123")
        self.assertTrue(result.replayed)
        self.assertEqual(len(seen), 1)

    async def test_bad_optional_admission_estimate_keeps_known_handle(self):
        body = {**handle_body("comfy"), "estimate": {"source": "exact", "amount": "garbage"}}
        async with client(lambda r: httpx.Response(201, json=body)) as c:
            submitted = await self.provider(c).submit(final_request(), idempotency_key="persisted-key")
        self.assertEqual(submitted.request_id, "task-123")
        self.assertEqual(submitted.estimate.source, "unknown")
        self.assertIsNone(submitted.estimate.max_cost_micros)

    async def test_changed_body_or_expired_reference_never_sends(self):
        seen = []
        async with client(lambda r: seen.append(r)) as c:
            p = self.provider(c)
            for kwargs in ({"idempotency_key": ""}, {"idempotency_key": "key", "expected_request_checksum": "0" * 64}):
                with self.subTest(kwargs=kwargs), self.assertRaises(PrevisProviderError):
                    await p.submit(final_request(), **kwargs)
            expired = dataclasses.replace(reference(), expires_at="2026-10-11T00:00:00Z")
            with self.assertRaises(PrevisProviderError):
                await p.submit(dataclasses.replace(final_request(), depth_reference=expired), idempotency_key="key")
        self.assertEqual(seen, [])

    async def test_comfy_timeout_and_inflight_are_not_auto_retried(self):
        for kind in ("timeout", "inflight"):
            seen = []
            def wire(req, *, seen=seen, kind=kind):
                seen.append(req)
                if kind == "timeout":
                    raise httpx.ReadTimeout("uncertain " + SECRET)
                return httpx.Response(409, json={"error_type": "concurrency_limit_exceeded"},
                                      headers={"Retry-After": "5"})
            async with client(wire) as c:
                with self.assertRaises(PrevisProviderError) as caught:
                    await self.provider(c).submit(final_request(), idempotency_key="persisted-key")
            self.assertTrue(caught.exception.acceptance_unknown)
            self.assertEqual(len(seen), 1)

    async def test_legacy_not_enabled_is_terminal_readiness(self):
        seen = []
        def wire(req):
            seen.append(req)
            return httpx.Response(403, json={"error_type": "not_enabled", "detail": SECRET})
        async with client(wire) as c:
            result = await self.provider(c).readiness()
        self.assertFalse(result.ready)
        self.assertEqual(result.code, "not_enabled")
        self.assertEqual(len(seen), 1)
        self.assertNotIn(SECRET, repr(result))

    async def test_readiness_requires_exact_model_and_both_media(self):
        def wire(req):
            if req.url.path.endswith("openapi.json"):
                return httpx.Response(200, json={"x-comfy-router-model-id": COMFY_SEEDANCE_MODEL_ID,
                    "x-comfy-router-input-modalities": ["text", "video", "image"]})
            return httpx.Response(200, json={"id": COMFY_SEEDANCE_MODEL_ID, "provider": "byteplus",
                                             "model": "dreamina-seedance-2-0-260128"})
        async with client(wire) as c:
            ready = await self.provider(c).readiness()
        self.assertTrue(ready.ready)
        self.assertTrue(ready.simultaneous_image_video)
        self.assertFalse(ready.live_generation_verified)

    async def test_cancel_status_and_late_result_preserve_billable_race(self):
        responses = [httpx.Response(202, json={"request_id": "task-123", "status": "CANCELLATION_REQUESTED"}),
                     httpx.Response(200, json={**handle_body("comfy", status="COMPLETED"), "error_type": "cancelled"}),
                     httpx.Response(200, json={"model": "dreamina-seedance-2-0-260128", "status": "succeeded",
                        "content": {"video_url": "https://storage.example.com/out.mp4?signature=secret"}})]
        calls = []
        def wire(req):
            calls.append(req.method)
            return responses.pop(0)
        async with client(wire) as c:
            p = self.provider(c)
            cancel = await p.cancel(handle("comfy"))
            state = await p.query(handle("comfy"))
            result = await p.result(handle("comfy"))
        self.assertFalse(cancel.remote_stopped)
        self.assertEqual(state.state, "cancelled")
        self.assertEqual(result.state, "succeeded")
        self.assertEqual(calls, ["PUT", "GET", "GET"])

    async def test_unknown_error_bucket_is_failed_not_success(self):
        body = {**handle_body("comfy", status="COMPLETED"), "error_type": "future_error"}
        async with client(lambda r: httpx.Response(200, json=body)) as c:
            state = await self.provider(c).query(handle("comfy"))
        self.assertEqual(state.state, "failed")
        self.assertEqual(state.error_code, "internal_error")

    async def test_query_wrong_identity_and_result_wrong_model_rejected(self):
        for response in (httpx.Response(200, json=handle_body("comfy", request_id="other")),
                         httpx.Response(200, json={"status": "succeeded", "model": "another-model",
                            "content": {"video_url": "https://storage.example.com/out.mp4"}})):
            async with client(lambda r, response=response: response) as c:
                p = self.provider(c)
                with self.assertRaises(PrevisProviderError):
                    if "request_id" in response.json():
                        await p.query(handle("comfy"))
                    else:
                        await p.result(handle("comfy"))

    async def test_cost_wrong_model_and_bad_numbers_rejected(self):
        for fields in ({"model": "another/model"}, {"amount": "NaN"}, {"amount": "1e6"},
                       {"amount": "-1"}, {"currency": "credits"}):
            body = {"source": "exact", "amount": "0.2", "provider": "byteplus",
                    "model": COMFY_SEEDANCE_MODEL_ID, "currency": "USD",
                    "pricing_as_of": "2026-10-12T00:00:00Z", **fields}
            async with client(lambda r, body=body: httpx.Response(200, json=body)) as c:
                with self.assertRaises(PrevisProviderError):
                    await self.provider(c).estimate(final_request())

    async def test_pending_result_and_retry_after(self):
        async with client(lambda r: httpx.Response(202, json=handle_body("comfy", status="IN_PROGRESS"),
                                                  headers={"Retry-After": "9"})) as c:
            result = await self.provider(c).result(handle("comfy"))
        self.assertEqual(result.state, "pending")
        self.assertEqual(result.retry_after_seconds, 9)

    async def test_cost_exact_estimated_unknown_never_assumes_free(self):
        for fields, expected in (({"source": "exact", "amount": "0.00000001"}, 1),
                                 ({"source": "estimated", "min_amount": "0.1", "max_amount": "0.25"}, 250000),
                                 ({"source": "unknown", "reason": "not_quotable"}, None)):
            def wire(req, *, fields=fields):
                self.assertEqual(str(req.url), COMFY_SEEDANCE_MODEL_URL + "/estimate")
                return httpx.Response(200, json={"provider": "byteplus", "model": COMFY_SEEDANCE_MODEL_ID,
                    "currency": "USD", "pricing_as_of": "2026-10-12T00:00:00Z", **fields})
            async with client(wire) as c:
                quote = await self.provider(c).estimate(final_request())
            self.assertEqual(quote.max_cost_micros, expected)
            self.assertFalse(quote.price_locked)

    async def test_upload_exact_contract_separate_credentialless_put(self):
        calls = []
        def wire(req):
            calls.append(req)
            if req.method == "POST":
                self.assertEqual(str(req.url), COMFY_STORAGE_URL)
                self.assertEqual(req.headers["x-api-key"], SECRET)
                self.assertEqual(json.loads(req.content), {"file_name": "depth-123.mp4",
                    "content_type": "video/mp4"})
                return httpx.Response(200, json={"upload_url": "https://storage.example.com/in?signature=put",
                    "download_url": "https://storage.example.com/in?signature=get", "expires_at": EXPIRY,
                    "existing_file": False})
            self.assertEqual(req.method, "PUT")
            self.assertNotIn("authorization", req.headers)
            self.assertNotIn("x-api-key", req.headers)
            self.assertEqual(req.headers["content-type"], "video/mp4")
            self.assertEqual(req.content, MP4)
            return httpx.Response(200)
        async with client(wire) as c, client(wire) as u:
            ref = await self.provider(c, upload_client=u).upload(MP4, file_name="depth-123.mp4",
                mime_type="video/mp4", checksum=hashlib.sha256(MP4).hexdigest(), asset_id="depth",
                width=1280, height=720, duration=5)
        self.assertEqual([r.method for r in calls], ["POST", "PUT"])
        self.assertNotIn("signature", repr(ref))
        self.assertNotIn("signature", json.dumps(ref.durable_projection()))

    async def test_official_upload_two_url_response_needs_no_optional_fields(self):
        seen = []
        def wire(req):
            seen.append(req)
            if req.method == "POST":
                return httpx.Response(200, json={"upload_url": "https://storage.example.com/upload",
                                                 "download_url": "https://storage.example.com/get"})
            return httpx.Response(200)
        async with client(wire) as c, client(wire) as u:
            ref = await self.provider(c, upload_client=u).upload(PNG, file_name="character.png",
                mime_type="image/png", checksum=hashlib.sha256(PNG).hexdigest(), asset_id="character")
        self.assertEqual([r.method for r in seen], ["POST", "PUT"])
        self.assertNotIn("file_hash", json.loads(seen[0].content))
        self.assertEqual(ref.expiry_source, "local_reuse_limit")
        self.assertEqual(ref.expires_at, "2026-10-12T00:30:00+00:00")

    async def test_upload_existing_skips_put(self):
        calls = []
        def wire(req):
            calls.append(req)
            return httpx.Response(200, json={"download_url": "https://storage.example.com/same?signature=get",
                                             "existing_file": True, "expires_at": EXPIRY})
        async with client(wire) as c:
            await self.provider(c).upload(PNG, file_name="character.png", mime_type="image/png",
                checksum=hashlib.sha256(PNG).hexdigest(), asset_id="character", width=512, height=512)
        self.assertEqual([r.method for r in calls], ["POST"])

    async def test_upload_redirect_and_private_destination_rejected(self):
        for upload_url in ("https://127.0.0.1/upload", "https://storage.example.com/upload"):
            calls = []
            def wire(req, *, calls=calls, upload_url=upload_url):
                calls.append(req)
                if req.method == "POST":
                    return httpx.Response(200, json={"upload_url": upload_url,
                        "download_url": "https://storage.example.com/get", "expires_at": EXPIRY,
                        "existing_file": False})
                return httpx.Response(307, headers={"location": "https://evil.example/steal"})
            async with client(wire) as c, client(wire) as u:
                with self.assertRaises(PrevisProviderError):
                    await self.provider(c, upload_client=u).upload(MP4, file_name="depth.mp4",
                        mime_type="video/mp4", checksum=hashlib.sha256(MP4).hexdigest(), asset_id="depth")
            self.assertFalse(any(r.url.host == "evil.example" for r in calls))
            self.assertEqual(len(calls), 1 if "127.0.0.1" in upload_url else 2)

    async def test_upload_invalid_bytes_never_disclosed(self):
        calls = []
        async with client(lambda req: calls.append(req)) as c:
            p = self.provider(c)
            for kwargs in ({"checksum": "0" * 64}, {"file_name": "../depth.mp4"},
                           {"mime_type": "image/png"}):
                inputs = {"file_name": "depth.mp4", "mime_type": "video/mp4",
                          "checksum": hashlib.sha256(MP4).hexdigest(), "asset_id": "depth", **kwargs}
                with self.assertRaises(PrevisProviderError):
                    await p.upload(MP4, **inputs)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
