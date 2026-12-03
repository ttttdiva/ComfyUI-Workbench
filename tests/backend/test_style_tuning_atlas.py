"""Atlasの人工fixtureだけを使う契約・取得取消・認証scope検証。実datasetは同梱しない。"""

from __future__ import annotations

import asyncio
import json
import struct
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from generation_studio.style_tuning_atlas import (
    ACTIVE,
    AXES,
    FILES,
    SOURCE_URL,
    AtlasContract,
    AtlasFile,
    AtlasImportError,
    AtlasImportService,
    adapt_atlas,
)

from apps.api.style_tuning_atlas_routes import BASE, create_style_tuning_atlas_router

CONTRACT = AtlasContract(artist_count=12, dims=4, tag_count=3, region_count=2, subregion_count=2)
SCOPE = SimpleNamespace(
    workspace_id="wsp_work0001", project_id="prj_project01", principal_id="prn_user0001"
)


def fixture() -> dict[str, Any]:
    n = CONTRACT.artist_count
    style = {
        "cl": [i % 2 for i in range(n)],
        "cls": [i % 2 for i in range(n)],
        "subs": [{"id": i, "name": f"Sub {i}", "parent": i} for i in range(2)],
        "regions": [
            {
                "id": i,
                "name": f"Region {i}",
                "n": 6,
                "ex": list(range(i, n, 2)),
                "axes": dict.fromkeys(AXES, 50),
            }
            for i in range(2)
        ],
    }
    return {
        "data.json": {
            "p": [{"a": f"example_{i}", "n": 200 + i} for i in range(n)],
            "ax": [[50] * 6 for _ in range(n)],
            "axNames": list(AXES),
            "axLabels": {k: ["low", "high"] for k in AXES},
        },
        "detail.json": [
            {k: [(i + 1) % n, (i + 2) % n] for k in ("nbs", "nb", "nbb")} for i in range(n)
        ],
        "map.json": {
            "n": n,
            "pct": [50] * n,
            "th": [0] * n,
            **deepcopy(style),
            "rg": {k: deepcopy(style) for k in ("style", "subject", "blend")},
            "lx": {k: [[0.1, 0.2] for _ in range(n)] for k in ("style", "subject", "blend")},
        },
        "search.json": {
            "nArtists": n,
            "dims": CONTRACT.dims,
            "tags": ["red", "blue", "green"],
            "auc": [-1, 0.5, 0.99],
        },
        "search.bin": struct.pack("<" + "e" * 60, *([0.25] * 60)),
    }


def encode(value: dict[str, Any]) -> dict[str, bytes]:
    return {k: v if isinstance(v, bytes) else json.dumps(v).encode() for k, v in value.items()}


def service(tmp_path: Path, handler=None, *, payloads=None, files=None) -> AtlasImportService:
    payloads = payloads or encode(fixture())

    def serve(request):
        assert request.url.host == "booruatlas.b-cdn.net"
        assert request.headers["Accept-Encoding"] == "identity"
        return httpx.Response(200, content=payloads[request.url.path[1:]])

    return AtlasImportService(
        tmp_path,
        contract=CONTRACT,
        transport=httpx.MockTransport(handler or serve),
        files=files
        or tuple(
            AtlasFile(
                f.name, len(payloads[f.name]), f.max_bytes, sha256(payloads[f.name]).hexdigest()
            )
            for f in FILES
        ),
    )


async def finish(manager, started):
    task = manager.tasks.get(started["import_id"])
    if task:
        await task
    return await manager.get(SCOPE, started["import_id"])


def test_adapter_synthetic_catalog_and_style_neighbors():
    catalog, summary = adapt_atlas(encode(fixture()), contract=CONTRACT)
    assert len(catalog.candidates) == 12
    assert catalog.candidates[0].artist_id == "atlas_0"
    assert catalog.candidates[0].tag == "artist:example_0"
    assert catalog.candidates[0].neighbors == ("atlas_1", "atlas_2")
    assert summary["region_count"] == 2
    assert summary["excluded_artist_count"] == 0
    assert summary["semantic_vectors_used_for_ranking"] is False


def test_verified_synthetic_atlas_exposes_replayable_feature_bundle():
    from generation_studio.style_tuning import digest
    from generation_studio.style_tuning_model import validate_features

    payloads = encode(fixture())
    catalog, summary = adapt_atlas(payloads, contract=CONTRACT, include_model_features=True)
    features = summary["_model_features"]
    assert validate_features(catalog, features).shape == (12, 32)
    assert features["manifest"]["feature_definition"]["basis"] == "atlas-axes-pca-region"
    assert features["manifest"]["dataset_sha256"] == digest(
        [[f.name, sha256(payloads[f.name]).hexdigest()] for f in FILES]
    )
    assert features["manifest"]["catalog_sha256"] == digest(catalog)
    assert summary["semantic_vectors_available_for_bayes"]


def test_raw_validation_and_input_screening_are_separate_and_accounted():
    value = fixture()
    value["data.json"]["p"][0]["a"] = "unsafe,artist"
    value["data.json"]["p"][1]["a"] = "EXAMPLE 2"
    catalog, summary = adapt_atlas(encode(value), contract=CONTRACT)
    assert summary["source_artist_count"] == 12
    assert summary["artist_count"] == 10
    assert summary["excluded_reasons"] == {"unsafe_artist_tag": 1, "duplicate_normalized_tag": 1}
    assert {c.artist_id for c in catalog.candidates}.isdisjoint({"atlas_0", "atlas_2"})
    assert not any("atlas_0" in c.neighbors or "atlas_2" in c.neighbors for c in catalog.candidates)
    assert summary["neighbor_count"] < summary["source_neighbor_count"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda v: v["data.json"]["p"].pop(),
        lambda v: v["data.json"]["ax"].pop(),
        lambda v: v["data.json"]["ax"][0].__setitem__(0, 101),
        lambda v: v["data.json"]["ax"][0].__setitem__(0, True),
        lambda v: v["data.json"]["p"][0].__setitem__("n", "200"),
        lambda v: v["data.json"]["p"][0].__setitem__("a", "example_1"),
        lambda v: v["data.json"].__setitem__("extra", float("nan")),
        lambda v: v["detail.json"].pop(),
        lambda v: v["detail.json"][0].__setitem__("nbs", [12]),
        lambda v: v["detail.json"][0].__setitem__("nb", [0]),
        lambda v: v["detail.json"][0].__setitem__("nbb", [1, 1]),
        lambda v: v["detail.json"][0].__setitem__("nbs", [True]),
        lambda v: v["map.json"]["rg"]["style"]["cl"].__setitem__(0, -1),
        lambda v: v["map.json"]["rg"]["style"]["regions"][0].__setitem__("n", -1),
        lambda v: v["map.json"]["rg"]["style"]["regions"][0].__setitem__("ex", [1] * 6),
        lambda v: v["map.json"]["rg"]["style"]["regions"][1].__setitem__("id", 0),
        lambda v: v["map.json"]["rg"]["style"]["subs"][0].__setitem__("parent", 1),
        lambda v: v["map.json"]["lx"]["style"][0].__setitem__(0, float("inf")),
        lambda v: v["map.json"].__setitem__("n", 13),
        lambda v: v["map.json"]["cl"].__setitem__(0, 1),
        lambda v: v["search.json"].__setitem__("nArtists", 13),
        lambda v: v["search.json"].__setitem__("dims", True),
        lambda v: v["search.json"]["tags"].__setitem__(0, "blue"),
        lambda v: v["search.json"]["auc"].__setitem__(0, -2),
        lambda v: v.__setitem__("search.bin", v["search.bin"][:-2]),
        lambda v: v.__setitem__("search.bin", b"\x00\x7c" + v["search.bin"][2:]),
        lambda v: v.__setitem__("search.bin", b"\x00\x40" + v["search.bin"][2:]),
    ],
)
def test_strict_source_contract_rejects_corrupt_data(mutation):
    value = fixture()
    mutation(value)
    with pytest.raises(AtlasImportError):
        adapt_atlas(encode(value), contract=CONTRACT)


def test_duplicate_json_keys_and_missing_files_rejected():
    value = encode(fixture())
    value["search.json"] = b'{"nArtists":12,"nArtists":12}'
    with pytest.raises(AtlasImportError, match="公開"):
        adapt_atlas(value, contract=CONTRACT)
    value.pop("search.bin")
    with pytest.raises(AtlasImportError):
        adapt_atlas(value, contract=CONTRACT)


def test_adapter_top_level_style_compatibility_and_cancel():
    value = fixture()
    value["map.json"].pop("rg")
    assert len(adapt_atlas(encode(value), contract=CONTRACT)[0].candidates) == 12

    def cancel():
        raise AtlasImportError("atlas_cancelled", "取消")

    with pytest.raises(AtlasImportError) as error:
        adapt_atlas(encode(value), contract=CONTRACT, check_cancelled=cancel)
    assert error.value.code == "atlas_cancelled"


async def test_explicit_import_complete_provenance_idempotency_and_restart(tmp_path):
    manager = service(tmp_path)
    started = await manager.start(SCOPE, "request-0001")
    final = await finish(manager, started)
    assert final["status"] == "completed"
    assert final["received_bytes"] == final["total_bytes"]
    assert final["summary"]["artist_count"] == 12
    assert all(f["status"] == "verified" for f in final["files"])
    proof = final["provenance"]
    assert proof["license_status"] == "unconfirmed"
    assert proof["redistribution_permitted"] is False
    assert len(proof["dataset_sha256"]) == 64
    for f in proof["files"]:
        assert f["url"] == SOURCE_URL + f["name"]
        assert f["sha256"] == sha256(encode(fixture())[f["name"]]).hexdigest()
        assert f["retrieved_at"]
    assert (await manager.start(SCOPE, "request-0001"))["import_id"] == started["import_id"]

    def no_network(_):
        raise AssertionError("readは取得禁止")

    restarted = service(tmp_path, no_network)
    assert (await restarted.get(SCOPE, started["import_id"]))["status"] == "completed"
    result = await restarted.catalog(SCOPE, started["import_id"])
    assert result["catalog"]["schema"] == "nai-artist-catalog.v1"
    assert result["summary"]["artist_count"] == 12
    assert not restarted.tasks


async def test_project_workspace_and_principal_isolation(tmp_path):
    manager = service(tmp_path)
    started = await manager.start(SCOPE, "request-0002")
    await finish(manager, started)
    for key in ("workspace_id", "project_id", "principal_id"):
        other = SimpleNamespace(**{**vars(SCOPE), key: "other"})
        for method in (manager.get, manager.catalog, manager.cancel):
            with pytest.raises(AtlasImportError) as error:
                await method(other, started["import_id"])
            assert error.value.status == 404
    with pytest.raises(AtlasImportError) as error:
        await manager.get(SCOPE, "../escape")
    assert error.value.status == 404


class Blocked(httpx.AsyncByteStream):
    def __init__(self):
        self.entered, self.release = asyncio.Event(), asyncio.Event()
        self.closed = False

    async def __aiter__(self):
        self.entered.set()
        yield b"x" * 65536
        await self.release.wait()
        yield b"x"

    async def aclose(self):
        self.closed = True


async def test_cancel_during_download_is_idempotent_closes_stream_and_removes_partial(tmp_path):
    stream = Blocked()
    manager = service(tmp_path, lambda _: httpx.Response(200, stream=stream))
    started = await manager.start(SCOPE, "request-cancel")
    await stream.entered.wait()
    running = await manager.get(SCOPE, started["import_id"])
    assert running["status"] == "downloading"
    assert running["current_file"] == "data.json"
    assert running["received_bytes"] == 65536
    cancelled = await manager.cancel(SCOPE, started["import_id"])
    assert cancelled["status"] == "cancelled"
    assert stream.closed
    assert not list(tmp_path.rglob("*.part"))
    assert not list(tmp_path.rglob("raw"))
    assert (await manager.cancel(SCOPE, started["import_id"]))["status"] == "cancelled"
    assert (await manager.start(SCOPE, "request-cancel"))["status"] == "cancelled"
    assert not manager.tasks


async def test_cancel_immediately_and_shutdown_release_locks(tmp_path):
    stream = Blocked()
    manager = service(tmp_path, lambda _: httpx.Response(200, stream=stream))
    started = await manager.start(SCOPE, "request-immediate")
    await manager.cancel(SCOPE, started["import_id"])
    assert (await manager.get(SCOPE, started["import_id"]))["status"] == "cancelled"
    started = await manager.start(SCOPE, "request-shutdown")
    await manager.close()
    assert (await manager.get(SCOPE, started["import_id"]))["status"] == "cancelled"


async def test_restart_interrupted_status_read_is_nonmutating_and_requires_new_key(tmp_path):
    manager = service(tmp_path)
    started = await manager.start(SCOPE, "request-restart")
    await finish(manager, started)
    path = next(tmp_path.rglob("status.json"))
    state = json.loads(path.read_text(encoding="utf-8"))
    state["status"] = "downloading"
    path.write_text(json.dumps(state), encoding="utf-8")
    original = path.read_bytes()
    restarted = service(tmp_path)
    final = await restarted.get(SCOPE, started["import_id"])
    assert final["status"] == "interrupted"
    assert path.read_bytes() == original
    assert (await restarted.start(SCOPE, "request-restart"))["status"] == "interrupted"
    assert not restarted.tasks
    retry = await restarted.start(SCOPE, "request-restart-new")
    assert retry["import_id"] != started["import_id"]
    assert (await finish(restarted, retry))["status"] == "completed"


@pytest.mark.parametrize(
    "response,code",
    [
        (
            lambda: httpx.Response(302, headers={"Location": "http://127.0.0.1/secret"}),
            "atlas_http_failed",
        ),
        (
            lambda: httpx.Response(200, headers={"Content-Length": "500000000"}, content=b""),
            "atlas_file_too_large",
        ),
        (
            lambda: httpx.Response(200, headers={"Content-Length": "-1"}, content=b""),
            "atlas_file_too_large",
        ),
        (
            lambda: httpx.Response(200, headers={"Content-Length": "100"}, content=b"{}"),
            "atlas_download_truncated",
        ),
        (
            lambda: httpx.Response(503, content=b"password=secret /private/path"),
            "atlas_http_failed",
        ),
    ],
)
async def test_network_errors_sanitized_no_redirect_no_implicit_retry(tmp_path, response, code):
    requests = []

    def handler(request):
        requests.append(str(request.url))
        return response()

    manager = service(tmp_path, handler)
    started = await manager.start(SCOPE, "request-network")
    final = await finish(manager, started)
    assert final["status"] == "failed"
    assert final["error"]["code"] == code
    assert len(requests) == 1
    assert requests[0] == SOURCE_URL + "data.json"
    assert "secret" not in json.dumps(final)
    assert not list(tmp_path.rglob("raw"))
    await manager.get(SCOPE, started["import_id"])
    await manager.start(SCOPE, "request-network")
    assert len(requests) == 1


async def test_received_byte_limit_without_content_length(tmp_path):
    class TooBig(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"x" * 11

    files = tuple(AtlasFile(f.name, 10, 10, "0" * 64) for f in FILES)
    manager = service(tmp_path, lambda _: httpx.Response(200, stream=TooBig()), files=files)
    final = await finish(manager, await manager.start(SCOPE, "request-limit"))
    assert final["error"]["code"] == "atlas_file_too_large"
    assert not list(tmp_path.rglob("*.part"))


async def test_same_key_concurrent_starts_one_import_and_cross_manager_lease(tmp_path):
    stream = Blocked()
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, stream=stream)

    first, second = service(tmp_path, handler), service(tmp_path, handler)
    left, right = await asyncio.gather(
        first.start(SCOPE, "request-race"), second.start(SCOPE, "request-race")
    )
    assert left["import_id"] == right["import_id"]
    assert len(calls) == 1
    assert (await second.get(SCOPE, left["import_id"]))["status"] in ACTIVE
    await first.close()
    await second.close()


async def test_catalog_tamper_is_not_returned(tmp_path):
    manager = service(tmp_path)
    started = await manager.start(SCOPE, "request-tamper")
    await finish(manager, started)
    path = next(tmp_path.rglob("catalog.json"))
    data = json.loads(path.read_text())
    data["candidates"][0]["tag"] = "artist:changed"
    path.write_text(json.dumps(data))
    with pytest.raises(AtlasImportError) as error:
        await manager.catalog(SCOPE, started["import_id"])
    assert error.value.code == "atlas_cache_invalid"


async def test_http_auth_readonly_scope_and_reject_arbitrary_url_or_filename(tmp_path):
    manager = service(tmp_path)

    def auth(request):
        if request.headers.get("Authorization") != "Bearer test":
            raise HTTPException(401)
        return {
            **vars(SCOPE),
            "session_id": "ses_test0001",
            "role": request.headers.get("X-Role", "editor"),
        }

    app = FastAPI()
    app.include_router(create_style_tuning_atlas_router(auth_dependency=auth, service=manager))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        assert (await client.post(BASE, json={"idempotency_key": "request-api"})).status_code == 401
        client.headers["Authorization"] = "Bearer test"
        for extra in (
            {"url": "http://localhost/secret"},
            {"filename": "../../data.json"},
            {"expected_sha256": "0" * 64},
        ):
            assert (
                await client.post(BASE, json={"idempotency_key": "request-api", **extra})
            ).status_code == 422
        client.headers["X-Role"] = "viewer"
        assert (await client.post(BASE, json={"idempotency_key": "request-api"})).status_code == 403
        client.headers["X-Role"] = "editor"
        result = await client.post(BASE, json={"idempotency_key": "request-api"})
        assert result.status_code == 202
        started = result.json()
        await finish(manager, started)
        path = f"{BASE}/{started['import_id']}"
        client.headers["X-Role"] = "viewer"
        assert (await client.get(path)).status_code == 200
        assert (await client.get(path + "/catalog")).status_code == 200
        assert (await client.post(path + "/cancel")).status_code == 403
    await manager.close()


def test_upstream_advisory_region_counts_are_reported_and_assignments_are_authoritative():
    value = fixture()
    for style in (value["map.json"], value["map.json"]["rg"]["style"]):
        style["regions"][0]["n"] = 8
    catalog, summary = adapt_atlas(encode(value), contract=CONTRACT)
    assert len(catalog.candidates) == 12
    assert summary["source_region_count_mismatches"] == [
        {"region_id": 0, "declared_count": 8, "assigned_count": 6}
    ]


async def test_no_network_or_directory_on_service_construction_and_unknown_read(tmp_path):
    root = tmp_path / "unused"
    manager = service(root)
    assert not root.exists()
    with pytest.raises(AtlasImportError):
        await manager.get(SCOPE, "atlas_" + "0" * 40)
    assert not root.exists()


async def test_another_key_cannot_start_parallel_download_in_same_scope(tmp_path):
    stream = Blocked()
    manager = service(tmp_path, lambda _: httpx.Response(200, stream=stream))
    started = await manager.start(SCOPE, "request-active-1")
    with pytest.raises(AtlasImportError) as error:
        await manager.start(SCOPE, "request-active-2")
    assert error.value.code == "atlas_import_active"
    await manager.cancel(SCOPE, started["import_id"])


async def test_cancel_during_validation_waits_for_thread_cleanup(tmp_path, monkeypatch):
    import threading
    import time

    from generation_studio import style_tuning_atlas as module

    entered, exited = threading.Event(), threading.Event()

    def slow_validation(*args, check_cancelled, **kwargs):
        entered.set()
        try:
            while True:
                check_cancelled()
                time.sleep(0.005)
        finally:
            exited.set()

    monkeypatch.setattr(module, "adapt_atlas", slow_validation)
    manager = service(tmp_path)
    started = await manager.start(SCOPE, "request-validate-cancel")
    await asyncio.to_thread(entered.wait, 5)
    assert entered.is_set()
    final = await manager.cancel(SCOPE, started["import_id"])
    assert final["status"] == "cancelled"
    assert exited.is_set()
    assert not list(tmp_path.rglob("raw"))


async def test_compressed_response_rejected_before_stream_decompression(tmp_path):
    manager = service(
        tmp_path,
        lambda _: httpx.Response(200, headers={"Content-Encoding": "gzip"}, stream=Blocked()),
    )
    final = await finish(manager, await manager.start(SCOPE, "request-gzip"))
    assert final["error"]["code"] == "atlas_encoding_invalid"


async def test_server_exception_details_are_not_reflected(tmp_path):
    def broken(_):
        raise httpx.ConnectError("Authorization Bearer secret /local/private")

    manager = service(tmp_path, broken)
    final = await finish(manager, await manager.start(SCOPE, "request-secret"))
    assert final["error"]["code"] == "atlas_network_failed"
    assert "secret" not in json.dumps(final)
    assert "private" not in json.dumps(final)


async def test_same_shape_different_snapshot_is_rejected_before_adapting(tmp_path):
    original = encode(fixture())
    drifted = fixture()
    drifted["data.json"]["p"][0]["a"] = "changed_0"
    changed = encode(drifted)
    files = tuple(
        AtlasFile(f.name, len(original[f.name]), f.max_bytes, sha256(original[f.name]).hexdigest())
        for f in FILES
    )
    manager = service(tmp_path, payloads=changed, files=files)
    final = await finish(manager, await manager.start(SCOPE, "request-edition"))
    assert final["status"] == "failed"
    assert final["error"]["code"] == "atlas_snapshot_changed"
    assert final["error"]["retryable"] is False
    assert not list(tmp_path.rglob("raw"))
    assert not list(tmp_path.rglob("catalog.json"))


def test_default_source_snapshot_hashes_are_complete_and_not_request_supplied():
    assert len(FILES) == 5
    assert all(len(f.expected_sha256) == 64 for f in FILES)
    assert sum(f.expected_bytes for f in FILES) == 50_453_044


def test_region_punctuation_has_explicit_safe_mapping():
    value = fixture()
    for style in (value["map.json"], value["map.json"]["rg"]["style"]):
        style["regions"][0]["name"] = "Clean, soft & flat"
    catalog, summary = adapt_atlas(encode(value), contract=CONTRACT)
    assert catalog.candidates[0].region == "Clean soft and flat"
    assert "ampersand-to-and" in summary["region_label_normalization"]


async def test_explicit_cancel_after_restart_cleans_stale_partial_without_refetch(tmp_path):
    manager = service(tmp_path)
    started = await manager.start(SCOPE, "request-stale")
    await finish(manager, started)
    path = next(tmp_path.rglob("status.json"))
    state = json.loads(path.read_text(encoding="utf-8"))
    state["status"] = "validating"
    path.write_text(json.dumps(state), encoding="utf-8")
    assert list(tmp_path.rglob("raw"))
    restarted = service(tmp_path)
    cancelled = await restarted.cancel(SCOPE, started["import_id"])
    assert cancelled["status"] == "cancelled"
    assert not list(tmp_path.rglob("raw"))
    assert not list(tmp_path.rglob("catalog.json"))
    assert not restarted.tasks


async def test_other_process_cancel_is_durable_and_worker_cleans_up(tmp_path):
    stream = Blocked()
    first = service(tmp_path, lambda _: httpx.Response(200, stream=stream))
    second = service(tmp_path)
    started = await first.start(SCOPE, "request-remote-cancel")
    await stream.entered.wait()
    requested = await second.cancel(SCOPE, started["import_id"])
    assert requested["cancel_requested"] is True
    stream.release.set()
    final = await finish(first, started)
    assert final["status"] == "cancelled"
    assert not list(tmp_path.rglob("raw"))
    assert stream.closed


async def test_authenticated_missing_project_cannot_start_import(tmp_path):
    manager = service(tmp_path / "unused")

    def auth():
        return {**vars(SCOPE), "project_id": None, "session_id": "ses_test0001", "role": "editor"}

    app = FastAPI()
    app.include_router(create_style_tuning_atlas_router(auth_dependency=auth, service=manager))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(BASE, json={"idempotency_key": "request-no-project"})
        assert response.status_code == 403
        assert response.json()["detail"]["code"] == "tuning_scope"
    assert not (tmp_path / "unused").exists()
