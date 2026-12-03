from generation_studio.provider_refusal_retry import lineage_note, looks_like_provider_refusal


def test_http_400_and_timeouts_are_not_provider_refusals() -> None:
    assert looks_like_provider_refusal("HTTP 400 invalid size") is False
    assert looks_like_provider_refusal("request timed out") is False
    assert looks_like_provider_refusal("content policy violation") is True


def test_retry_note_is_off_unless_configured(monkeypatch) -> None:
    monkeypatch.delenv("GENERATION_STUDIO_PROVIDER_REFUSAL_RETRY", raising=False)
    assert lineage_note("image", "content policy violation") is None
    monkeypatch.setenv("GENERATION_STUDIO_PROVIDER_REFUSAL_RETRY", "on")
    assert lineage_note("image", "content policy violation") == "provider refused; local retry target novelai"
    assert lineage_note("video", "safety system rejected the prompt") == "provider refused; local retry target local_h3"
    assert lineage_note("image", "safety_tolerance must be an integer") is None
