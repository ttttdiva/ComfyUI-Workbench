from __future__ import annotations

import copy
import hashlib
import json

import httpx
import pytest
from generation_studio.comfy import ComfyAdapterError, HttpComfyAdapter, OutputReference
from generation_studio.video_media import (
    FAKE_VIDEO_BYTES,
    FAKE_VIDEO_POSTER_BYTES,
    VideoOutputReference,
    VideoReferenceError,
    video_history_entry,
    video_metadata_declaration,
    video_poster_entry,
)

PROMPT_ID = "48e3a08f-2d6a-4d48-b8a1-9cabdbe3d628"
WINDOWS_SUBFOLDER = r"codex_validation\73-h3-eros-mystic"
POSIX_SUBFOLDER = "codex_validation/73-h3-eros-mystic"


def _history(subfolder=WINDOWS_SUBFOLDER):
    graph = {"1": {"class_type": "SaveVideo", "inputs": {"subfolder": r"graph\unchanged"}}}
    entry = {
        "filename": "qa-h3-eros-512-56f-8steps-20261003_00001-audio.mp4",
        "subfolder": subfolder,
        "type": "output",
        "format": "video/mp4",
        "metadata": {"description": r"metadata\unchanged"},
        "poster": {"filename": "first-frame.png", "subfolder": subfolder, "type": "output"},
    }
    return {PROMPT_ID: {"prompt": graph, "status": {"status_str": "success", "completed": True}, "outputs": {"1": {"gifs": [entry]}}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("subfolder,expected", [
    ("", ""), (None, ""), ("plain", "plain"),
    (POSIX_SUBFOLDER, POSIX_SUBFOLDER),
    (WINDOWS_SUBFOLDER, POSIX_SUBFOLDER),
    (r"codex_validation\mixed/日本語", "codex_validation/mixed/日本語"),
])
@pytest.mark.parametrize("wrapped", [False, True])
async def test_http_history_normalises_only_provider_media_subfolders(subfolder, expected, wrapped):
    raw = _history(subfolder)
    unchanged = copy.deepcopy(raw)
    requests = []

    def respond(request):
        requests.append(request)
        # adapter は ComfyUI の /api 配下の読取経路を使う（cf3d20e6）。
        if request.url.path == f"/api/history/{PROMPT_ID}":
            return httpx.Response(200, json=raw if wrapped else raw[PROMPT_ID])
        assert request.url.path == "/api/view"
        assert request.url.params["subfolder"] == expected
        is_poster = request.url.params["filename"] == "first-frame.png"
        return httpx.Response(200, content=FAKE_VIDEO_POSTER_BYTES if is_poster else FAKE_VIDEO_BYTES)

    async with httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(respond)) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        history = await adapter.history(PROMPT_ID)
        reference, = VideoOutputReference.from_history(PROMPT_ID, history)
        assert reference.subfolder == expected
        assert video_history_entry(PROMPT_ID, history, reference)["subfolder"] == expected
        assert video_metadata_declaration(PROMPT_ID, history, reference)["description"] == r"metadata\unchanged"
        poster = video_poster_entry(PROMPT_ID, history, reference)
        assert poster["subfolder"] == expected
        assert await adapter.fetch_video_output(reference) == FAKE_VIDEO_BYTES
        assert await adapter.fetch_output(OutputReference(PROMPT_ID, "1", poster["filename"], poster["subfolder"])) == FAKE_VIDEO_POSTER_BYTES
        assert len([request for request in requests if request.url.path == "/api/view"]) == 2
    assert raw == unchanged
    assert history["prompt"] == unchanged[PROMPT_ID]["prompt"]
    graph_hash = hashlib.sha256(json.dumps(history["prompt"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert history["provider_graph_hash"] == graph_hash


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [
    "../outside", r"..\outside", r"safe\..\outside", "safe/../outside", r"safe\../outside",
    "/absolute", r"\absolute", "C:/absolute", r"C:\absolute", "C:relative",
    r"\\server\share", "//server/share", r"\\?\C:\absolute", r"\\.\device",
    "safe//empty", "safe/./dot", "safe/", "safe\\", "safe\x00bad", "safe\nline", "safe\x7fdel",
    "%2e%2e/outside", r"safe\%2E%2E\outside", "safe/%252e%252e/outside", "safe%2f..%2foutside",
    "safe%5c..%5coutside", "%00", "safe/.. /outside", "safe/../", "safe/C:drive", "safe/file:stream",
    3, False, [], {},
])
@pytest.mark.parametrize("location", ["video", "nested_poster", "sibling_poster"])
async def test_http_history_rejects_unsafe_subfolders_before_view(bad, location):
    raw = _history("")
    node = raw[PROMPT_ID]["outputs"]["1"]
    if location == "video":
        node["gifs"][0]["subfolder"] = bad
    elif location == "nested_poster":
        node["gifs"][0]["poster"]["subfolder"] = bad
    else:
        node["images"] = [{"filename": "first-frame.png", "subfolder": bad}]
    requests = []

    def respond(request):
        requests.append(request)
        assert request.url.path == f"/api/history/{PROMPT_ID}"
        return httpx.Response(200, json=raw)

    async with httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(respond)) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        with pytest.raises(ComfyAdapterError, match="history subfolder"):
            await adapter.history(PROMPT_ID)
    assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["images", "gifs", "videos", "video", "poster", "posters"])
@pytest.mark.parametrize("as_list", [False, True])
async def test_history_normalises_all_supported_media_entry_shapes(field, as_list):
    raw = _history()
    entry = raw[PROMPT_ID]["outputs"]["1"]["gifs"][0]
    entry["posters"] = [entry.pop("poster")]
    raw[PROMPT_ID]["outputs"]["1"] = {field: [entry] if as_list else entry, "unrelated": {"subfolder": r"unrelated\unchanged"}}
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(lambda _: httpx.Response(200, json=raw))) as client:
        history = await HttpComfyAdapter("http://127.0.0.1:8188", client=client).history(PROMPT_ID)
    node = history["outputs"]["1"]
    normalised = node[field][0] if as_list else node[field]
    assert normalised["subfolder"] == POSIX_SUBFOLDER
    assert normalised["posters"][0]["subfolder"] == POSIX_SUBFOLDER
    assert node["unrelated"]["subfolder"] == r"unrelated\unchanged"


def test_internal_video_reference_remains_posix_only():
    with pytest.raises(VideoReferenceError, match="POSIX"):
        VideoOutputReference(PROMPT_ID, "1", "clip.mp4", WINDOWS_SUBFOLDER)
    with pytest.raises(VideoReferenceError, match="POSIX"):
        VideoOutputReference.from_history(PROMPT_ID, _history())


@pytest.mark.asyncio
async def test_history_boundary_does_not_rewrite_filenames():
    raw = _history()
    raw[PROMPT_ID]["outputs"]["1"]["gifs"][0]["filename"] = r"folder\clip.mp4"
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(lambda _: httpx.Response(200, json=raw))) as client:
        history = await HttpComfyAdapter("http://127.0.0.1:8188", client=client).history(PROMPT_ID)
    with pytest.raises(VideoReferenceError, match="POSIX"):
        VideoOutputReference.from_history(PROMPT_ID, history)


@pytest.mark.asyncio
async def test_changed_history_cannot_rebind_an_existing_video_reference():
    raw = _history()
    requests = []

    def respond(request):
        requests.append(request)
        assert request.url.path == f"/api/history/{PROMPT_ID}"
        return httpx.Response(200, json=raw)

    async with httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(respond)) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        reference, = VideoOutputReference.from_history(PROMPT_ID, await adapter.history(PROMPT_ID))
        raw[PROMPT_ID]["outputs"]["1"]["gifs"][0]["subfolder"] = r"another\run"
        with pytest.raises(ComfyAdapterError, match="not bound"):
            await adapter.fetch_video_output(reference)
    assert len(requests) == 2
