from __future__ import annotations

import importlib.util
import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "benchmark-generation-studio.py"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("generation_studio_real_performance_benchmark", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_real_benchmark_requires_explicit_access_token_without_fallback() -> None:
    module = _load_benchmark_module()
    receipt = module.run_real_benchmark(
        {
            "GENERATION_STUDIO_PERF_REAL": "1",
            "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://redacted@127.0.0.1/studio",
            "GENERATION_STUDIO_API_BASE_URL": "http://127.0.0.1:8000",
        }
    )
    assert receipt["result"] == "BLOCKED"
    assert "GENERATION_STUDIO_PERF_ACCESS_TOKEN" in receipt["required_environment_missing"]
    serialized = json.dumps(receipt, ensure_ascii=False)
    assert "redacted" not in serialized
    assert "postgresql://" not in serialized


def test_real_benchmark_rejects_non_loopback_url_without_explicit_opt_in() -> None:
    module = _load_benchmark_module()
    receipt = module.run_real_benchmark(
        {
            "GENERATION_STUDIO_PERF_REAL": "1",
            "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://user:password@example.invalid/studio",
            "GENERATION_STUDIO_API_BASE_URL": "https://example.invalid",
            "GENERATION_STUDIO_PERF_ACCESS_TOKEN": "sta_test_secret",
        }
    )
    assert receipt["result"] == "BLOCKED"
    assert "non-loopback" in " ".join(receipt["blockers"])
    serialized = json.dumps(receipt, ensure_ascii=False)
    assert "example.invalid" not in serialized
    assert "password" not in serialized
    assert "sta_test_secret" not in serialized


def test_real_benchmark_read_only_runtime_probe_and_security_probes() -> None:
    module = _load_benchmark_module()
    requests: list[tuple[str, str, Mapping[str, str], bytes | None]] = []

    def fake_request(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        _timeout: float,
    ) -> Any:
        requests.append((method, url, headers, body))
        parsed = urlsplit(url)
        path = parsed.path
        query = parse_qs(parsed.query)
        bearer = headers.get("Authorization", "")
        if path == "/api/v1/session":
            if not bearer:
                return module._HttpResult(401)
            if bearer.endswith("sta_other"):
                scope = {"workspace_id": "wsp_other_00000001", "project_id": "prj_other_00000001"}
                principal = "prn_other_00000001"
            else:
                scope = {"workspace_id": "wsp_owner_00000001", "project_id": "prj_owner_00000001"}
                principal = "prn_owner_00000001"
            return module._HttpResult(200, body=json.dumps({"principal_id": principal, "scope": scope}).encode())
        if path == "/api/v1/health":
            return module._HttpResult(200, body=b'{"status":"ok","password":"should-not-be-recorded"}')
        if path in {"/api/v1/assets", "/api/v1/gallery", "/api/v1/jobs"}:
            if query.get("workspace_id") == ["wsp_other_00000001"]:
                return module._HttpResult(403)
            if path.endswith("/assets"):
                # The first row intentionally has no CAS object.  The real
                # probe must continue to a later ready candidate rather than
                # treating one stale metadata row as a fixture-wide failure.
                items = [{"asset_id": "ast_00000002", "kind": "image", "state": "ready"}, {"asset_id": "ast_00000001", "kind": "image", "state": "ready"}]
            elif path.endswith("/gallery"):
                items = [{"gallery_id": "gal_00000001"}, {"gallery_id": "gal_00000002"}]
            else:
                items = [{"job_id": "run_00000001"}, {"job_id": "run_00000002"}]
            return module._HttpResult(200, body=json.dumps({"items": items, "next_cursor": None}).encode())
        if path == "/api/v1/assets/ast_00000002/content":
            return module._HttpResult(404)
        if path == "/api/v1/assets/ast_00000001/content":
            return module._HttpResult(200, {"content-type": "image/png", "x-content-checksum": hashlib.sha256(b"png").hexdigest()}, b"png")
        if path == "/api/v1/events":
            body_value = b"id: evt_00000001\nevent: run.status\ndata: {}\n\n"
            if query.get("after"):
                body_value = b""
            return module._HttpResult(200, {"content-type": "text/event-stream"}, body_value)
        if path == "/api/v1/image-generation/capabilities":
            return module._HttpResult(200, body=b'{"capabilities":[{"enabled":false}]}')
        if path == "/api/v1/image-generation/catalog":
            return module._HttpResult(200, body=b'{"items":[{"image_model_selection_id":"ims_probe_00000001","available":false}]}')
        raise AssertionError(f"unexpected benchmark path: {path}")

    def fake_pg(_dsn: str, workspace_id: str, project_id: str, _timeout: float) -> Mapping[str, Any]:
        assert workspace_id == "wsp_owner_00000001"
        assert project_id == "prj_owner_00000001"
        return {"status": "PASS", "counts": {"assets": 2, "runs": 2, "run_events": 1}, "read_only": True}

    receipt = module.run_real_benchmark(
        {
            "GENERATION_STUDIO_PERF_REAL": "1",
            "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://user:password@127.0.0.1/studio",
            "GENERATION_STUDIO_API_BASE_URL": "http://127.0.0.1:8000",
            "GENERATION_STUDIO_PERF_ACCESS_TOKEN": "sta_test_secret",
            "GENERATION_STUDIO_PERF_SECOND_ACCESS_TOKEN": "sta_other",
        },
        request_fn=fake_request,
        postgres_probe=fake_pg,
        asset_target=2,
        job_target=2,
    )

    # The API/PG read probe itself succeeds, while browser-only DOM/full-res
    # evidence remains explicitly blocked.  This is the intended no-fallback
    # result for a CLI runtime probe.
    assert receipt["result"] == "BLOCKED"
    assert receipt["results"]["postgresql"]["status"] == "PASS"
    assert receipt["results"]["provider_readiness"]["read_only"] is True
    assert receipt["results"]["existing_failed_receipt"]["failed_or_quarantined_rows"] == 0
    assert receipt["results"]["content_integrity"]["candidates_checked"] == 2
    assert receipt["results"]["content_integrity"]["body_checksum_match"] is True
    assert receipt["results"]["cross_principal"]["second_scope_distinct"] is True
    statuses = {check["id"]: check["status"] for check in receipt["checks"]}
    assert statuses["security_unauthenticated_session"] == "PASS"
    assert statuses["security_cross_principal_scope"] == "PASS"
    assert statuses["provider_readiness_read_only"] == "PASS"
    assert statuses["provider_catalog_secret_free"] == "PASS"
    assert statuses["gallery_dom_nodes_peak"] == "BLOCKED"
    assert statuses["provider_failure_receipt_read_only"] == "BLOCKED"
    assert all(method != "POST" for method, _url, _headers, _body in requests)

    # The unauthenticated request must not carry the bearer token, and no
    # serialized receipt field may contain secrets, URLs, or response bodies.
    unauth = next(item for item in requests if item[1].endswith("/api/v1/session") and "Authorization" not in item[2])
    assert "Authorization" not in unauth[2]
    serialized = json.dumps(receipt, ensure_ascii=False)
    assert "sta_test_secret" not in serialized
    assert "password" not in serialized
    assert "postgresql://" not in serialized
    assert "should-not-be-recorded" not in serialized

    # A reconnect that drops the second event is a hard failure, not a
    # best-effort warning.  The stream still contains opaque IDs only.
    def gap_request(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout: float,
    ) -> Any:
        parsed = urlsplit(url)
        if parsed.path == "/api/v1/events":
            query = parse_qs(parsed.query)
            if query.get("after"):
                return module._HttpResult(200, {"content-type": "text/event-stream"}, b"")
            return module._HttpResult(200, {"content-type": "text/event-stream"}, b"id: evt_00000001\nid: evt_00000002\n")
        return fake_request(method, url, headers, body, timeout)

    gap_receipt = module.run_real_benchmark(
        {
            "GENERATION_STUDIO_PERF_REAL": "1",
            "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://user:password@127.0.0.1/studio",
            "GENERATION_STUDIO_API_BASE_URL": "http://127.0.0.1:8000",
            "GENERATION_STUDIO_PERF_ACCESS_TOKEN": "sta_test_secret",
            "GENERATION_STUDIO_PERF_SECOND_ACCESS_TOKEN": "sta_other",
        },
        request_fn=gap_request,
        postgres_probe=fake_pg,
        asset_target=2,
        job_target=2,
    )
    gap_statuses = {check["id"]: check["status"] for check in gap_receipt["checks"]}
    assert gap_receipt["result"] == "FAIL"
    assert gap_receipt["results"]["sse_replay"]["missing_events"] == 1
    assert gap_receipt["results"]["sse_replay"]["reconnect_gap"] == 1
    assert gap_statuses["sse_replay_missing_events"] == "FAIL"
    assert gap_statuses["sse_reconnect_gap"] == "FAIL"


def test_real_pagination_rejects_invalid_ids_and_cursor_cycles() -> None:
    module = _load_benchmark_module()

    class Client:
        def __init__(self, payloads: list[Mapping[str, Any]]) -> None:
            self.payloads = iter(payloads)

        def request(self, method: str, path: str, *, query: Mapping[str, Any] | None = None):
            del method, path, query
            return module._HttpResult(200), next(self.payloads)

    invalid = module._paginate_real_api(
        Client([{"items": [{"asset_id": "not-an-asset"}], "next_cursor": None}]),
        "/api/v1/assets",
        target=1,
        id_field="asset_id",
        limit=1,
    )
    assert invalid["errors"] == [{"class": "invalid_item_id"}]
    assert invalid["cursor_monotonic"] is True

    cycle = module._paginate_real_api(
        Client(
            [
                {"items": [{"asset_id": "ast_00000001"}], "next_cursor": "cursor-a"},
                {"items": [{"asset_id": "ast_00000002"}], "next_cursor": "cursor-b"},
                {"items": [{"asset_id": "ast_00000003"}], "next_cursor": "cursor-a"},
            ]
        ),
        "/api/v1/assets",
        target=4,
        id_field="asset_id",
        limit=1,
    )
    assert {error["class"] for error in cycle["errors"]} == {"cursor_cycle"}
    assert cycle["cursor_monotonic"] is False


def test_real_sse_parser_accepts_canonical_event_cursors() -> None:
    module = _load_benchmark_module()
    ids, duplicates = module._parse_sse_ids(b"id: cur_00000000000000000001\ndata: {}\n\n")
    assert ids == ["cur_00000000000000000001"]
    assert duplicates == 0
