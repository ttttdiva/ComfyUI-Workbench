import copy
import json
from types import SimpleNamespace

import httpx
import pytest
from generation_studio.comfy import HttpComfyAdapter, _history_provider_graph_hash
from generation_studio.h3_native_fl2va_proof import canonicalize_native_provider_fps
from generation_studio.h3_video_vae import native_graph_hash

from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph


@pytest.mark.asyncio
async def test_reserved_graph_survives_comfy_float_validation_and_rejects_tampering():
    graph = h3_native_t2va_graph()
    output = next(node for node in graph.values() if node["class_type"] == "DaSiWa_EnhancedVideoCombine")
    output["inputs"]["frame_rate"] = 24
    canonicalize_native_provider_fps(graph)
    reserved_hash = native_graph_hash(graph)
    prompt_id = "91ecfff6-f5c7-471e-a1eb-6e9023aa6ff1"
    captured = {}

    def respond(request):
        if request.method == "POST":
            posted = json.loads(request.content)
            assert posted["prompt_id"] == prompt_id
            captured["graph"] = posted["prompt"]
            return httpx.Response(200, json={"prompt_id": prompt_id})
        # Real Comfy validation coerces the FLOAT widget before saving history.
        history_graph = copy.deepcopy(captured["graph"])
        node = next(n for n in history_graph.values() if n["class_type"] == "DaSiWa_EnhancedVideoCombine")
        node["inputs"]["frame_rate"] = float(node["inputs"]["frame_rate"])
        if captured.get("tamper"):
            node["inputs"]["frame_rate"] = 25.0
        return httpx.Response(200, json={prompt_id: {"prompt": [0, prompt_id, history_graph],
            "status": {"status_str": "success", "completed": True}, "outputs": {}}})

    async with httpx.AsyncClient(base_url="http://127.0.0.1:8188", transport=httpx.MockTransport(respond)) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        manifest = SimpleNamespace(run_id="run_test", scope=SimpleNamespace(principal_id="worker"))
        await adapter.submit_reserved(graph, manifest, prompt_id=prompt_id)
        assert native_graph_hash(captured["graph"]) == reserved_hash
        history = await adapter.history(prompt_id)
        assert _history_provider_graph_hash(history) == reserved_hash == history["provider_graph_hash"]
        captured["tamper"] = True
        history = await adapter.history(prompt_id)
        assert _history_provider_graph_hash(history) != reserved_hash
