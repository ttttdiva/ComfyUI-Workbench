"""run 4 の compile 後停止の再現: 大きな compile trace で state が上限を超え、
compile 結果も失敗も保存できず claim が残ったまま再claimを繰り返した。"""

from __future__ import annotations

import asyncio
import json
import re

import pytest
from generation_studio import storyboard_automation as module
from generation_studio.storyboard_automation import (
    StoryboardAutomationError,
    StoryboardAutomationService,
)

from tests.backend.test_storyboard_automation import _service


def _start(automation, sequence_id, key):
    return asyncio.run(
        automation.start(
            {"sequence_id": sequence_id, "operation_idempotency_key": key, "postprocess_enabled": False}
        )
    )


def _stored(service, sequence_id):
    return dict(service.get(sequence_id).provenance["storyboard_automation"])


def test_large_compile_trace_is_compacted_so_compile_result_persists_and_completes():
    service, sequence_id = _service()
    heavy = ["x" * 90_000, "y" * 90_000, "z" * 90_000]

    async def compiler(*, sequence, state, request, context):
        return {
            "items": [
                {
                    "item_id": sequence.items[0].item_id,
                    "visual_prompt": "adult creator at a desk",
                    "negative_prompt": "blur",
                    "trace": {
                        "dictionary_revision": "fixture@rev2",
                        "compiled_prompt": "adult creator at a desk",
                        "source": {"base_positive_prompt": "adult creator"},
                        "shortcode": heavy,
                        "materials": [
                            {
                                "role": "pose",
                                "component_id": "vpc_pose",
                                "positive_segments": [{"rendered_text": "w" * 50_000}],
                            }
                        ],
                    },
                }
            ]
        }

    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)
    result = _start(automation, sequence_id, "automation-large-trace-01")

    assert result["stage"] == "completed"
    trace = result["prompt_compilation"]["items"][0]["trace"]
    assert trace["state_compacted"] is True
    assert trace["dictionary_revision"] == "fixture@rev2"
    assert trace["compiled_prompt"] == "adult creator at a desk"
    assert trace["source"] == {"base_positive_prompt": "adult creator"}
    assert trace["materials"] == [{"role": "pose", "component_id": "vpc_pose"}]
    assert "shortcode" not in trace
    stored = _stored(service, sequence_id)
    assert stored["stage"] == "completed"
    assert len(json.dumps(stored, ensure_ascii=False).encode()) < 180_000


def test_small_trace_is_saved_unchanged():
    trace = {"dictionary_revision": "fixture@rev2", "materials": [{"role": "pose", "positive_segments": []}]}
    assert module._state_trace(trace) == trace


def test_compile_failure_is_persisted_failed_with_safe_error_and_released_claim():
    service, sequence_id = _service()

    async def compiler(*, sequence, state, request, context):
        raise RuntimeError("SECRET compiler detail")

    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)
    result = _start(automation, sequence_id, "automation-compile-fail-01")

    stored = _stored(service, sequence_id)
    for state in (result, stored):
        assert state["stage"] == "failed"
        assert state["last_error"]["exception_type"] == "runtimeerror"
        assert state["claim_released"] is True
    assert stored["claim_expires_at"] is None
    assert "SECRET" not in json.dumps(stored, ensure_ascii=False)


def test_oversized_failure_state_is_slimmed_instead_of_leaving_the_claim(monkeypatch):
    service, sequence_id = _service()
    real_guard = module._state_size_guard

    def guard(state):
        # 失敗保存の1回目だけ「大きすぎる」にする（run 4 の失敗保存も同じ理由で落ちた）。
        if state.get("stage") == "failed" and not (state.get("last_error") or {}).get("state_slimmed"):
            raise StoryboardAutomationError("automation metadata is too large")
        return real_guard(state)

    monkeypatch.setattr(module, "_state_size_guard", guard)

    async def compiler(*, sequence, state, request, context):
        raise StoryboardAutomationError("SECRET compile failure")

    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)
    result = _start(automation, sequence_id, "automation-oversize-fail-01")

    stored = _stored(service, sequence_id)
    assert stored["stage"] == "failed" and result["stage"] == "failed"
    assert stored["last_error"]["code"] == "automation_error"
    assert stored["last_error"]["state_slimmed"] is True
    assert stored["claim_released"] is True and stored["claim_expires_at"] is None
    assert "SECRET" not in json.dumps(stored, ensure_ascii=False)


def test_unpersistable_failure_still_releases_the_stored_claim(monkeypatch):
    service, sequence_id = _service()
    real_guard = module._state_size_guard

    def guard(state):
        # 失敗stateはslim後も保存できない最悪の場合。claim欄だけの解放は通す。
        if state.get("stage") == "failed":
            raise StoryboardAutomationError("automation metadata is too large")
        return real_guard(state)

    monkeypatch.setattr(module, "_state_size_guard", guard)

    async def compiler(*, sequence, state, request, context):
        raise RuntimeError("SECRET compile failure")

    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)
    with pytest.raises(StoryboardAutomationError):
        _start(automation, sequence_id, "automation-unpersistable-fail-01")

    stored = _stored(service, sequence_id)
    assert stored["claim_released"] is True and stored["claim_expires_at"] is None
    assert "SECRET" not in json.dumps(stored, ensure_ascii=False)


def test_failure_last_error_records_safe_frames():
    service, sequence_id = _service()

    async def compiler(*, sequence, state, request, context):
        raise RuntimeError("SECRET compile failure")

    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)
    _start(automation, sequence_id, "automation-frames-fail-01")

    frames = _stored(service, sequence_id)["last_error"]["frames"]
    assert frames and all(re.fullmatch(r"[A-Za-z0-9_.]+:\d+:[A-Za-z0-9_<>]+", f) for f in frames)
    assert any(f.endswith(":compiler") for f in frames)


def test_non_automation_error_on_failure_persist_is_slimmed_and_released(monkeypatch):
    """run 5: 失敗保存が StoryboardAutomationError 以外（ValidationError）で落ちても claim を残さない。"""

    service, sequence_id = _service()
    real_guard = module._state_size_guard

    def guard(state):
        if state.get("stage") == "failed" and not (state.get("last_error") or {}).get("state_slimmed"):
            raise ValueError("SECRET unpersistable value")
        return real_guard(state)

    monkeypatch.setattr(module, "_state_size_guard", guard)

    async def compiler(*, sequence, state, request, context):
        raise ValueError("SECRET compile failure")

    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)
    result = _start(automation, sequence_id, "automation-nonauto-fail-01")

    stored = _stored(service, sequence_id)
    assert stored["stage"] == "failed" and result["stage"] == "failed"
    assert stored["last_error"]["state_slimmed"] is True
    assert stored["claim_released"] is True and stored["claim_expires_at"] is None
    assert "SECRET" not in json.dumps(stored, ensure_ascii=False)


def test_unsafe_trace_value_is_pruned_so_compile_result_persists(caplog):
    """run 5: compile traceにCanvas保存で拒否される値（path形）があり、compile結果も失敗も保存できなかった。"""

    import logging

    from generation_studio.canvas import _safe_tree

    service, sequence_id = _service()
    item_id = service.get(sequence_id).items[0].item_id

    async def compiler(*, sequence, state, request, context):
        return {
            "items": [
                {
                    "item_id": item_id,
                    "visual_prompt": "1girl, compiled",
                    "negative_prompt": "lowres",
                    "trace": {
                        "dictionary_revision": "r1",
                        "materials": [{"role": "pose", "component_id": "vpc_pose", "origin": "C:/SECRET/x.txt"}],
                        "workflow": {"k": "SECRET"},
                    },
                }
            ]
        }

    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)
    with caplog.at_level(logging.WARNING, logger="generation_studio.storyboard_automation"):
        result = _start(automation, sequence_id, "automation-unsafe-trace-01")

    stored = _stored(service, sequence_id)
    assert result["stage"] == "completed" and stored["stage"] == "completed"
    _safe_tree(stored, "stored")
    trace = stored["prompt_compilation"]["items"][0]["trace"]
    assert trace["dictionary_revision"] == "r1"
    assert trace["materials"] == [{"role": "pose", "component_id": "vpc_pose"}]
    assert "workflow" not in trace
    text = json.dumps(stored, ensure_ascii=False)
    assert "SECRET" not in text
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "pruned unsafe state fields" in messages and "trace.workflow" in messages and "origin" in messages
    assert "SECRET" not in messages


def test_unsafe_state_paths_render_keys_only():
    paths = module._unsafe_state_paths({"a": {"token": 1, "ok": "x"}, "b": ["y", "C:/SECRET"], "本文": {"c": "/x"}})
    rendered = {module._render_state_path(p) for p in paths}
    assert rendered == {"a.token", "b[1]", "[redacted].c"}
    pruned = module._prune_unsafe_state({"a": {"token": 1, "ok": "x"}, "b": ["y", "C:/SECRET"]}, where="test")
    assert pruned == {"a": {"ok": "x"}, "b": ["y", None]}


class _CatalogHTTPError(Exception):
    def __init__(self, status_code):
        super().__init__("SECRET catalog detail")
        self.status_code = status_code


def _flaky_compiler(item_id, failures, status_code=422):
    calls = {"n": 0}

    async def compiler(*, sequence, state, request, context):
        calls["n"] += 1
        if calls["n"] <= failures:
            try:
                raise ValueError("SECRET missing selection")
            except ValueError as cause:
                raise _CatalogHTTPError(status_code) from cause
        return {"items": [{"item_id": item_id, "visual_prompt": "1girl, compiled", "negative_prompt": "lowres"}]}

    return compiler, calls


def test_transient_model_resolution_failure_waits_and_then_completes():
    """run 5: live catalog が一時的に空で model 解決が 422 になり、compile ごと failed になった。"""

    service, sequence_id = _service()
    item_id = service.get(sequence_id).items[0].item_id
    compiler, calls = _flaky_compiler(item_id, failures=1)
    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)

    first = _start(automation, sequence_id, "automation-transient-model-01")
    stored = _stored(service, sequence_id)
    assert first["stage"] == "waiting_dependency" and stored["dependency"] == "prompt_compiler"
    assert stored["prompt_compilation"]["model_resolution_retries"] == 1
    assert stored["claim_released"] is True

    final = asyncio.run(automation.resume(sequence_id))
    assert final["stage"] == "completed" and calls["n"] == 2


def test_persistent_model_resolution_failure_fails_after_bounded_retries():
    service, sequence_id = _service()
    item_id = service.get(sequence_id).items[0].item_id
    compiler, calls = _flaky_compiler(item_id, failures=99, status_code=503)
    automation = StoryboardAutomationService(service, prompt_compiler=compiler, postprocessor=None)

    result = _start(automation, sequence_id, "automation-transient-model-02")
    for _ in range(module._MAX_MODEL_RESOLUTION_RETRIES):
        assert result["stage"] == "waiting_dependency"
        result = asyncio.run(automation.resume(sequence_id))
    stored = _stored(service, sequence_id)
    assert result["stage"] == "failed" and stored["stage"] == "failed"
    assert stored["last_error"]["status_code"] == 503
    assert stored["claim_released"] is True
    assert calls["n"] == module._MAX_MODEL_RESOLUTION_RETRIES + 1
    assert "SECRET" not in json.dumps(stored, ensure_ascii=False)
