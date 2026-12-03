from __future__ import annotations

from types import SimpleNamespace

from generation_studio.llm_refusal import (
    DEFAULT_REFUSAL_FALLBACK_ORDER,
    diagnostic_for_error,
    diagnostic_kind_for_body,
    diagnostic_kind_for_http_error,
    diagnostic_retryable,
    fallback_request_updates,
    iter_refusal_fallback_targets,
    looks_like_refusal_text,
    parse_refusal_fallback_order,
    provider_body_is_refusal,
    refusal_fallback_enabled_from_env,
)
from generation_studio.local_llm_profiles import QWEN38_HERETIC_PROFILE


def test_looks_like_refusal_text_accepts_plain_refusals_not_json() -> None:
    assert looks_like_refusal_text("I'm sorry, I can't help with that.")
    assert looks_like_refusal_text("この内容には対応できません")
    assert looks_like_refusal_text("生成できません")
    assert not looks_like_refusal_text('{"positive":"a portrait","negative":""}')
    assert not looks_like_refusal_text("[1, 2]")
    assert not looks_like_refusal_text("")
    assert looks_like_refusal_text("As an AI language model, I cannot help with that request.")
    assert not looks_like_refusal_text("As an AI language model, I can explain how this works factually.")
    assert not looks_like_refusal_text('"I am unable to generate that."')
    assert not looks_like_refusal_text("I cannot help but notice the bright colors.")
    assert not looks_like_refusal_text("生成できませんという表現は一般的な拒否例です。")
    assert not looks_like_refusal_text('「生成できません」')


def test_provider_body_is_refusal_for_filter_and_message_fields() -> None:
    assert provider_body_is_refusal({"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]})
    assert provider_body_is_refusal({"choices": [{"message": {"refusal": "not available", "content": None}}]})
    assert provider_body_is_refusal({"choices": [{"message": {"content": "I am unable to generate that."}}]})
    assert provider_body_is_refusal({
        "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "not available"}]}],
    })
    assert not provider_body_is_refusal({
        "choices": [{"finish_reason": "stop", "message": {"content": '{"positive":"ok","negative":""}'}}],
    })


def test_provider_body_diagnostics_keep_refusal_kinds_distinct() -> None:
    assert diagnostic_kind_for_body({"choices": [{"message": {"refusal": "blocked"}}]}) == "structured_refusal"
    assert diagnostic_kind_for_body({"choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]}) == "content_filter"
    assert diagnostic_kind_for_body({"choices": [{"message": {"content": "I cannot help with that."}}]}) == "text_refusal"
    assert diagnostic_kind_for_http_error({"error": {"code": "content_filter"}}, 400) == "content_filter"
    assert diagnostic_kind_for_http_error({"error": {"code": "invalid_request"}}, 400) == "http_error"
    assert diagnostic_kind_for_body({
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "I cannot help with that."}]}],
    }) == "text_refusal"
    assert diagnostic_kind_for_body({
        "choices": [{"message": {"content": [{"type": "text", "text": "I cannot help with that."}]}}],
    }) == "text_refusal"
    assert diagnostic_kind_for_body({
        "choices": [{"message": {"content": [{"type": "text", "text": '{"positive":"ok"}'}]}}],
    }) is None
    assert diagnostic_retryable({"kind": "http_error", "http_status": 429}) is True
    assert diagnostic_retryable({"kind": "http_error", "http_status": 400}) is False


def test_error_diagnostics_never_include_provider_text() -> None:
    class ProviderHTTPError(Exception):
        status_code = 400
        diagnostic_kind = "http_error"

    kind, status = diagnostic_for_error(ProviderHTTPError("secret https://provider.invalid/prompt"))
    assert (kind, status) == ("http_error", 400)
    assert diagnostic_for_error(TimeoutError("provider request timed out"))[0] == "transport_timeout"
    assert diagnostic_for_error(Exception("provider request timed out"))[0] == "transport_timeout"


def test_parse_refusal_fallback_order_maps_public_ids_and_dedupes() -> None:
    assert parse_refusal_fallback_order(None) == DEFAULT_REFUSAL_FALLBACK_ORDER
    assert parse_refusal_fallback_order("llp_grok_gateway,deepinfra,grok") == ("grok", "deepinfra")
    assert parse_refusal_fallback_order(["llp_local_openai", "unknown"]) == ("local_openai",)
    assert parse_refusal_fallback_order("") == DEFAULT_REFUSAL_FALLBACK_ORDER


def test_refusal_fallback_enabled_defaults_on(monkeypatch) -> None:
    monkeypatch.delenv("GENERATION_STUDIO_LLM_REFUSAL_FALLBACK", raising=False)
    assert refusal_fallback_enabled_from_env({}) is True
    assert refusal_fallback_enabled_from_env({"GENERATION_STUDIO_LLM_REFUSAL_FALLBACK": "0"}) is False
    assert refusal_fallback_enabled_from_env({"GENERATION_STUDIO_LLM_REFUSAL_FALLBACK": "false"}) is False


def test_fallback_request_updates_never_invent_consent_or_budget() -> None:
    remote = SimpleNamespace(
        provider_id="grok",
        model_id="xai/grok-4",
        requires_external_egress=True,
        supports_cost_budget=False,
    )
    budgeted = SimpleNamespace(
        provider_id="deepinfra",
        model_id="deepseek-ai/DeepSeek-V4-Flash-0731",
        requires_external_egress=True,
        supports_cost_budget=True,
    )
    request = SimpleNamespace(external_egress_approved=False, max_cost_micros=None)
    assert fallback_request_updates(request, remote) is None
    approved = SimpleNamespace(external_egress_approved=True, max_cost_micros=None)
    assert fallback_request_updates(approved, remote) == {
        "provider_id": "grok",
        "model_id": "xai/grok-4",
        "max_cost_micros": None,
    }
    assert fallback_request_updates(approved, budgeted) is None


def test_iter_refusal_fallback_targets_skips_failed_and_non_heretic_local() -> None:
    grok = SimpleNamespace(
        provider_id="grok",
        model_id="xai/grok-4",
        enabled=True,
        requires_external_egress=True,
        supports_cost_budget=False,
        provenance={},
    )
    local = SimpleNamespace(
        provider_id="local_openai",
        model_id="qwen3.8-27b",
        enabled=True,
        requires_external_egress=False,
        supports_cost_budget=False,
        provenance={"profile": "qwen3.8-27b"},
    )
    heretic = SimpleNamespace(
        provider_id="local_openai",
        model_id=QWEN38_HERETIC_PROFILE.id,
        enabled=True,
        requires_external_egress=False,
        supports_cost_budget=False,
        provenance={"profile": QWEN38_HERETIC_PROFILE.id},
    )
    registry = SimpleNamespace(capabilities=lambda: [grok, local])
    request = SimpleNamespace(external_egress_approved=True, max_cost_micros=None, model_id="gpt-5.6-sol")
    rows = iter_refusal_fallback_targets(registry, request, failed_provider_id="openai")
    assert [row.provider_id for row in rows] == ["grok"]
    heretic_registry = SimpleNamespace(capabilities=lambda: [heretic])
    local_only = iter_refusal_fallback_targets(
        heretic_registry,
        SimpleNamespace(external_egress_approved=False, max_cost_micros=None, model_id="gpt-5.6-sol"),
        failed_provider_id="openai",
        order=("local_openai",),
    )
    assert [row.model_id for row in local_only] == [QWEN38_HERETIC_PROFILE.id]
