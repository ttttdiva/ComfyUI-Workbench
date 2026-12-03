from __future__ import annotations

import hashlib
import binascii
import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path
from typing import Any


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "verify-kaloscope-runtime.py"
SPEC = importlib.util.spec_from_file_location("verify_kaloscope_runtime", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def _graph(variant: str = "artist", *, seed: int = 42, strength: float = 1.0) -> dict[str, Any]:
    style_class = {
        "artist": "KaloscopeStyleArtist",
        "mix": "KaloscopeStyleArtistMix",
        "reference": "KaloscopeStyleEncodeReference",
    }[variant]
    style_inputs = {"bank": "artist-v1", "artist_name": "sample_artist"}
    if variant == "mix":
        style_inputs = {"bank": "artist-v1", "artist_tags": "sample_a, sample_b:0.5"}
    if variant == "reference":
        style_inputs = {"model": ["4", 0], "resize_mode": "center_crop", "reference_images": ["3", 0]}
    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "moss_image_base_bf16.safetensors"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3.5_9b_bf16.safetensors", "type": "moss_image"}},
        "3": {"class_type": "KaloscopeStyleAdapterLoader", "inputs": {"checkpoint": "Kaloscope-MOSS.safetensors"}},
        "4": {"class_type": "KaloscopeStyleEncoderLoader", "inputs": {"model_folder": "artist-v1", "device": "cuda"}},
        "5": {"class_type": style_class, "inputs": style_inputs},
        "6": {"class_type": "KaloscopeStyleApply", "inputs": {
            "style_guidance": 6.0, "adapter_strength": strength,
            "model": ["1", 0], "adapter": ["3", 0], "style_features": ["5", 0],
        }},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "a private prompt phrase"}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": "low quality"}},
        "9": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "10": {"class_type": "KaloscopeMOSSSigmas", "inputs": {"shift": 5.0, "steps": 50}},
        "11": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "12": {"class_type": "SamplerCustom", "inputs": {
            "noise_seed": seed, "cfg": 3.0, "add_noise": True,
            "model": ["6", 0], "sigmas": ["10", 0], "sampler": ["11", 0],
            "positive": ["7", 0], "negative": ["8", 0], "latent_image": ["9", 0],
        }},
        "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["2", 2]}},
        "14": {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": "codex_validation/old"}},
    }
    if variant == "reference":
        graph["5"]["inputs"] = {"model": ["4", 0], "resize_mode": "center_crop", "reference_images": ["15", 0]}
        graph["15"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_kaloscope_reference_image__"}}
    if variant == "artist":
        graph.pop("4")
        graph["5"]["inputs"] = {"bank": "artist-v1", "artist_name": "sample_artist"}
    if variant == "mix":
        graph.pop("4")
    return graph


def _workflow(graph: dict[str, Any], variant: str) -> dict[str, Any]:
    digest = runner.sha256_bytes(runner.canonical_json(graph))
    return {
        "workflow_definition_id": "wfd_kaloscope_fixture",
        "workflow_version_id": f"wfv_{variant}_fixture",
        "workflow_hash": digest,
        "verification": "unverified",
        "active": False,
        "graph": graph,
    }


def _source_hash(graph: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(graph, ensure_ascii=False, indent=2).encode("utf-8")).hexdigest()


class FakeComfy:
    def __init__(self, history: dict[str, Any], *, busy: bool = False) -> None:
        self.history_value = history
        self.busy = busy
        self.submit_count = 0
        self.stats_count = 0
        self.submitted_graph = None

    def queue(self, *, timeout: float | None = None) -> dict[str, Any]:
        return {"queue_running": ["other"] if self.busy else [], "queue_pending": []}

    def system_stats(self, *, timeout: float | None = None) -> dict[str, Any]:
        self.stats_count += 1
        used = 10_000 * 1024 * 1024 if self.stats_count == 1 else 28_285 * 1024 * 1024
        return {"devices": [{"name": "Fixture GPU", "vram_total": 32_000 * 1024 * 1024, "vram_free": 32_000 * 1024 * 1024 - used}]}

    def submit(self, graph: dict[str, Any], *, timeout: float | None = None) -> str:
        self.submit_count += 1
        self.submitted_graph = graph
        return "prompt-finite-001"

    def history(self, prompt_id: str, *, timeout: float | None = None) -> dict[str, Any]:
        assert prompt_id == "prompt-finite-001"
        return {prompt_id: self.history_value}


def _history(*, status: str = "success", error: str | None = None) -> dict[str, Any]:
    messages = [
        ["execution_start", {"timestamp": 1000}],
        ["execution_error" if error else "execution_success", {
            "timestamp": 3_500,
            **({"node_id": "12", "node_type": "SamplerCustom", "exception_type": "RuntimeError", "exception_message": error} if error else {}),
        }],
    ]
    outputs = {} if error else {"14": {"images": [{"filename": "candidate.png", "subfolder": "codex_validation", "type": "output"}]}}
    return {
        "status": {"status_str": "error" if error else status, "completed": not bool(error), "messages": messages},
        "outputs": outputs,
    }


def _png_fixture(width: int = 2, height: int = 2) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", binascii.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    row = b"\x00" + b"\x7f\x55\x33\xff" * width
    pixels = row * height
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")


def _execute(client: FakeComfy, graph: dict[str, Any], workflow: dict[str, Any], output_root: Path, **kwargs: Any) -> dict[str, Any]:
    return runner.execute_one(
        client,
        graph=graph,
        workflow=workflow,
        settings=runner.comparable_settings(graph),
        variant="artist",
        source_hash="a" * 64,
        source_prompt_id="prior-prompt-001",
        matched_prompt_id="prior-prompt-001",
        output_root=output_root,
        compiler_disabled=True,
        timeout_seconds=30,
        poll_seconds=0,
        **kwargs,
    )


def test_load_source_receipt_extracts_graph_prompt_id_and_only_hashes_source(tmp_path: Path) -> None:
    graph = _graph()
    source = tmp_path / "history.json"
    source.write_text(json.dumps({
        "prompt_id": "prior-prompt-001",
        "history": {"prompt": [1, "client", graph, {}]},
    }), encoding="utf-8")

    loaded, prompt_id, file_hash = runner.load_source_graph(source)

    assert loaded == graph
    assert prompt_id == "prior-prompt-001"
    assert file_hash == hashlib.sha256(source.read_bytes()).hexdigest()


def test_tracked_api_workflow_sources_match_runner_pins() -> None:
    for variant, (relative_path, expected_hash) in runner.EXPECTED_API_WORKFLOW_SOURCES.items():
        graph, prompt_id, source_hash = runner.load_source_graph(runner.ROOT / relative_path)
        assert prompt_id is None
        assert source_hash == expected_hash
        assert runner.VARIANT_NODE[variant] in runner._node_types(graph)
        for node in graph.values():
            if node["class_type"] in {"UNETLoader", "CLIPLoader", "VAELoader", "KaloscopeStyleAdapterLoader", "KaloscopeStyleEncoderLoader"}:
                assert all(not (isinstance(value, str) and value.startswith("__studio_")) for value in node["inputs"].values())


def test_workflow_record_requires_valid_canonical_hash_and_selected_flow(tmp_path: Path, monkeypatch: Any) -> None:
    graph = _graph("mix")
    payload = {
        "workflow_definition_id": "wfd_mix",
        "workflow_version_id": "wfv_mix",
        "compiled_graph": graph,
        "compiled_graph_hash": runner.sha256_bytes(runner.canonical_json(graph)),
        "verification": "unverified",
        "active": False,
    }
    expected = (payload["workflow_version_id"], payload["compiled_graph_hash"])
    monkeypatch.setitem(runner.EXPECTED_WORKFLOW_RECORDS, "mix", expected)
    path = tmp_path / "workflow.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    workflow = runner.load_workflow_record(path, "mix")
    assert workflow["workflow_hash"] == payload["compiled_graph_hash"]
    assert workflow["verification"] == "unverified"
    assert workflow["active"] is False

    payload["compiled_graph_hash"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")
    try:
        runner.load_workflow_record(path, "mix")
    except runner.RunnerError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("tampered workflow hash should be rejected")

    payload["compiled_graph"]["1"]["inputs"]["unet_name"] = "tampered.safetensors"
    payload["compiled_graph_hash"] = runner.sha256_bytes(runner.canonical_json(payload["compiled_graph"]))
    path.write_text(json.dumps(payload), encoding="utf-8")
    try:
        runner.load_workflow_record(path, "mix")
    except runner.RunnerError as exc:
        assert "pinned Kaloscope" in str(exc)
    else:
        raise AssertionError("rehashed but unpinned workflow should be rejected")


def test_prepare_graph_matches_prompt_seed_settings_and_separates_output_prefix(monkeypatch: Any) -> None:
    baseline = _graph("artist", seed=42)
    candidate = _graph("mix", seed=0)
    candidate["7"]["inputs"]["text"] = "candidate's stale prompt"
    workflow_graph = json.loads(json.dumps(candidate))
    workflow = _workflow(workflow_graph, "mix")
    source_hash = _source_hash(candidate)
    monkeypatch.setitem(runner.EXPECTED_API_WORKFLOW_SOURCES, "mix", ("fixture", source_hash))

    prepared, settings = runner.prepare_graph(
        candidate, source_hash, workflow, "mix", matched_graph=baseline,
        output_prefix="codex_validation/kaloscope_runtime/mix",
    )

    assert settings["seed"] == 42
    assert prepared["7"]["inputs"]["text"] == "a private prompt phrase"
    assert prepared["5"]["inputs"]["artist_tags"] == "sample_a, sample_b:0.5"
    assert prepared["12"]["inputs"]["cfg"] == 3.0
    assert prepared["9"]["inputs"]["width"] == 512
    assert prepared["14"]["inputs"]["filename_prefix"] == "codex_validation/kaloscope_runtime/mix"
    assert runner._settings_hash(settings) == runner._settings_hash(runner.comparable_settings(baseline))


def test_prepare_graph_uses_pinned_api_source_and_matches_artist_alias(monkeypatch: Any) -> None:
    source = _graph("artist")
    source_hash = _source_hash(source)
    monkeypatch.setitem(runner.EXPECTED_API_WORKFLOW_SOURCES, "artist", ("fixture", source_hash))
    workflow_graph = _graph("artist")
    workflow_graph["1"]["inputs"]["unet_name"] = "__studio_moss_kaloscope_unet__"
    workflow = _workflow(workflow_graph, "artist")
    baseline = _graph("artist")
    baseline["5"]["inputs"]["artist_name"] = "fkey"

    prepared, _ = runner.prepare_graph(
        source, source_hash, workflow, "artist", matched_graph=baseline,
    )

    assert prepared["1"]["inputs"]["unet_name"] == source["1"]["inputs"]["unet_name"]
    assert prepared["5"]["inputs"]["artist_name"] == "fkey"
    tampered = _graph("artist")
    tampered["1"]["inputs"]["unet_name"] = "attacker-selected-model.safetensors"
    try:
        runner.prepare_graph(tampered, _source_hash(tampered), workflow, "artist", matched_graph=baseline)
    except runner.RunnerError as exc:
        assert "pinned canonical API workflow" in str(exc)
    else:
        raise AssertionError("same-node tampered source graph must be rejected")


def test_reference_graph_uses_only_a_named_existing_input(monkeypatch: Any) -> None:
    graph = _graph("reference")
    workflow = _workflow(graph, "reference")
    source_hash = _source_hash(graph)
    monkeypatch.setitem(runner.EXPECTED_API_WORKFLOW_SOURCES, "reference", ("fixture", source_hash))
    prepared, _ = runner.prepare_graph(graph, source_hash, workflow, "reference", reference_image="already-staged.png")
    assert prepared["15"]["inputs"]["image"] == "already-staged.png"
    try:
        runner.prepare_graph(graph, source_hash, workflow, "reference", reference_image="..\\private.png")
    except runner.RunnerError as exc:
        assert "basename" in str(exc) or "filename" in str(exc)
    else:
        raise AssertionError("path traversal reference must be rejected")


def test_comfy_endpoint_requires_literal_loopback_ip_and_bypasses_proxies(monkeypatch: Any) -> None:
    assert runner.ComfyHttpClient("http://127.0.0.1:8188").base == "http://127.0.0.1:8188"
    for endpoint in ("http://localhost:8188", "http://192.0.2.5:8188", "https://127.0.0.1:8188"):
        try:
            runner.ComfyHttpClient(endpoint)
        except runner.RunnerError:
            pass
        else:
            raise AssertionError(f"unsafe endpoint should be rejected: {endpoint}")
    try:
        runner._NoRedirect().redirect_request(None, None, 302, "Found", {}, "http://example.invalid/")
    except runner.RunnerError:
        pass
    else:
        raise AssertionError("HTTP redirects should be rejected")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.invalid:8080")
    opener = runner._loopback_opener()
    assert not any(isinstance(handler, runner.urllib.request.ProxyHandler) for handler in opener.handlers)
    assert any(isinstance(handler, runner._NoRedirect) for handler in opener.handlers)


def test_execute_one_success_records_fingerprint_prompt_output_hash_time_vram_and_exit(tmp_path: Path) -> None:
    graph = _graph()
    workflow = _workflow(graph, "artist")
    output = tmp_path / "codex_validation" / "candidate.png"
    output.parent.mkdir(parents=True)
    output.write_bytes(_png_fixture())
    expected_output_sha = hashlib.sha256(output.read_bytes()).hexdigest()
    client = FakeComfy(_history())

    receipt = _execute(client, graph, workflow, tmp_path)

    run = receipt["run"]
    assert client.submit_count == 1
    assert receipt["runtime"]["submit_count"] == 1
    assert run["prompt_id"] == "prompt-finite-001"
    assert run["history_status"] == "success"
    assert run["history_duration_seconds"] == 2.5
    assert run["outputs"][0]["sha256"] == expected_output_sha
    assert (run["outputs"][0]["width"], run["outputs"][0]["height"]) == (2, 2)
    assert receipt["monitor"]["observed_peak_total_gpu_mib"] == 28_285
    assert run["exit_code"] == 0
    assert run["comfy_process_exit_code"] is None
    assert run["style_selection"] == {"bank": "artist-v1", "artist_name": "sample_artist"}
    serialized = json.dumps(receipt, ensure_ascii=False)
    assert "a private prompt phrase" not in serialized
    assert "low quality" not in serialized
    assert receipt["workflow"]["record_verification"] == "unverified"
    assert receipt["workflow"]["record_active"] is False


def test_runner_receipt_match_resolves_live_history_without_persisting_prompt(tmp_path: Path) -> None:
    graph = _graph()
    settings = runner.comparable_settings(graph)
    receipt = {
        "schema": "kaloscope-runtime-acceptance/v1",
        "run": {
            "prompt_id": "prompt-finite-001",
            "settings": settings,
            "settings_sha256": runner._settings_hash(settings),
        },
    }
    receipt_path = tmp_path / "acceptance.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    client = FakeComfy({"prompt": [1, "client", graph, {}], **_history()})

    match_graph, prompt_id, _ = runner.load_source_graph(receipt_path, client=client, timeout=1)

    assert match_graph == graph
    assert prompt_id == "prompt-finite-001"


def test_truncated_png_is_rejected_even_when_history_succeeds(tmp_path: Path) -> None:
    graph = _graph()
    workflow = _workflow(graph, "artist")
    output = tmp_path / "codex_validation" / "candidate.png"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x02")
    client = FakeComfy(_history())

    receipt = _execute(client, graph, workflow, tmp_path)

    assert client.submit_count == 1
    assert receipt["run"]["exit_code"] == 1
    assert receipt["run"]["history_status"] == "submit_or_poll_error"
    assert receipt["run"]["error"]["category"] == "poll_or_output_error"


def test_reference_checksum_change_fails_and_receipt_has_no_filename(tmp_path: Path) -> None:
    graph = _graph("reference")
    workflow = _workflow(graph, "reference")
    reference = tmp_path / "private-reference.png"
    reference.write_bytes(b"first reference bytes")
    expected = runner._file_fingerprint(reference)
    output = tmp_path / "codex_validation" / "candidate.png"
    output.parent.mkdir(parents=True)
    output.write_bytes(_png_fixture())

    class MutatingComfy(FakeComfy):
        def history(self, prompt_id: str, *, timeout: float | None = None) -> dict[str, Any]:
            reference.write_bytes(b"replacement reference bytes")
            return super().history(prompt_id, timeout=timeout)

    client = MutatingComfy(_history())
    receipt = runner.execute_one(
        client,
        graph=graph,
        workflow=workflow,
        settings=runner.comparable_settings(graph),
        variant="reference",
        source_hash="b" * 64,
        source_prompt_id=None,
        matched_prompt_id="prompt-finite-001",
        output_root=tmp_path,
        compiler_disabled=True,
        timeout_seconds=30,
        reference_path=reference,
        reference_evidence=expected,
        poll_seconds=0,
    )

    assert receipt["reference"] == expected
    assert receipt["run"]["style_selection"] == {
        "reference_bytes": expected["bytes"], "reference_sha256": expected["sha256"]
    }
    assert receipt["run"]["error"]["category"] == "reference_file_changed"
    assert receipt["run"]["exit_code"] == 1
    assert "private-reference.png" not in json.dumps(receipt)


def test_durable_attempt_marker_precedes_submit(tmp_path: Path) -> None:
    graph = _graph()
    workflow = _workflow(graph, "artist")
    client = FakeComfy(_history())
    persisted_counts: list[int] = []

    def fail_on_attempt_marker(receipt: dict[str, Any]) -> None:
        persisted_counts.append(receipt["runtime"]["submit_count"])
        if receipt["runtime"]["submit_count"] == 1:
            raise runner.RunnerError("receipt output could not be persisted")

    try:
        runner.execute_one(
            client,
            graph=graph,
            workflow=workflow,
            settings=runner.comparable_settings(graph),
            variant="artist",
            source_hash="a" * 64,
            source_prompt_id=None,
            matched_prompt_id=None,
            output_root=tmp_path,
            compiler_disabled=True,
            timeout_seconds=30,
            persist=fail_on_attempt_marker,
        )
    except runner.RunnerError:
        pass
    else:
        raise AssertionError("failed durable marker must block submission")

    assert persisted_counts == [0, 1]
    assert client.submit_count == 0


def test_execute_one_aimdo_failure_is_redacted_and_never_retried(tmp_path: Path) -> None:
    graph = _graph()
    workflow = _workflow(graph, "artist")
    client = FakeComfy(_history(error="RuntimeError: aimdo memory compile error at a private path"))

    receipt = _execute(client, graph, workflow, tmp_path)

    assert client.submit_count == 1
    assert receipt["run"]["history_status"] == "error"
    assert receipt["run"]["error"]["category"] == "aimdo_memory_compile_error"
    assert receipt["run"]["error"]["node_type"] == "SamplerCustom"
    assert receipt["run"]["outputs"] == []
    assert receipt["run"]["exit_code"] == 1
    serialized = json.dumps(receipt, ensure_ascii=False)
    assert "private path" not in serialized
    assert "RuntimeError: aimdo memory" not in serialized


def test_execute_one_requires_idle_queue_and_compiler_disabled_before_submit(tmp_path: Path) -> None:
    graph = _graph()
    workflow = _workflow(graph, "artist")
    busy = FakeComfy(_history(), busy=True)
    try:
        _execute(busy, graph, workflow, tmp_path)
    except runner.RunnerError as exc:
        assert "queue must be idle" in str(exc)
    else:
        raise AssertionError("busy queue should be rejected")
    assert busy.submit_count == 0

    idle = FakeComfy(_history())
    try:
        runner.execute_one(
            idle, graph=graph, workflow=workflow, settings=runner.comparable_settings(graph),
            variant="artist", source_hash="a" * 64, source_prompt_id=None,
            matched_prompt_id=None, output_root=tmp_path, compiler_disabled=False,
            timeout_seconds=30,
        )
    except runner.RunnerError as exc:
        assert "--disable-comfy-compiler" in str(exc)
    else:
        raise AssertionError("compiler-enabled runtime should be rejected")
    assert idle.submit_count == 0


def test_execute_one_timeout_is_finite_and_does_not_resubmit(tmp_path: Path) -> None:
    graph = _graph()
    workflow = _workflow(graph, "artist")
    client = FakeComfy({})
    clock = [0.0]
    receipt = runner.execute_one(
        client,
        graph=graph,
        workflow=workflow,
        settings=runner.comparable_settings(graph),
        variant="artist",
        source_hash="a" * 64,
        source_prompt_id=None,
        matched_prompt_id=None,
        output_root=tmp_path,
        compiler_disabled=True,
        timeout_seconds=2,
        poll_seconds=1,
        monotonic=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    assert client.submit_count == 1
    assert receipt["run"]["history_status"] == "timeout"
    assert receipt["run"]["exit_code"] == 1
    assert receipt["runtime"]["submit_count"] == 1


def test_slow_history_response_cannot_turn_a_late_success_into_pass(tmp_path: Path) -> None:
    graph = _graph()
    workflow = _workflow(graph, "artist")
    clock = [0.0]

    class SlowComfy(FakeComfy):
        def history(self, prompt_id: str, *, timeout: float | None = None) -> dict[str, Any]:
            clock[0] += (timeout or 0) + 0.1
            return super().history(prompt_id, timeout=timeout)

    slow = SlowComfy(_history())
    receipt = runner.execute_one(
        slow,
        graph=graph,
        workflow=workflow,
        settings=runner.comparable_settings(graph),
        variant="artist",
        source_hash="a" * 64,
        source_prompt_id=None,
        matched_prompt_id=None,
        output_root=tmp_path,
        compiler_disabled=True,
        timeout_seconds=1,
        monotonic=lambda: clock[0],
        sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    )

    assert slow.submit_count == 1
    assert receipt["run"]["history_status"] == "timeout"
    assert receipt["run"]["exit_code"] == 1
